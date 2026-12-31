from __future__ import annotations

import asyncio
import json
import struct
import zlib
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.config import ModelSpec, ProviderProfile
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy, TurnComplete
from the_harness.tools import ToolRegistry
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.widgets import INTERRUPTED_NOTICE, TranscriptNotice, UserMessage
from the_harness.utils.images import DEFAULT_MAX_IMAGES_PER_MESSAGE, ImagePayload

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.session import Session


def _tool_call(call_id: str, name: str, args: dict[str, Any], *, index: int = 0) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _sample_image(label: str = "shot.png", payload: str = "AAAA") -> ImagePayload:
    return ImagePayload(
        mime_type="image/png",
        data_base64=payload,
        size_bytes=3,
        label=label,
    )


def _tiny_png_bytes() -> bytes:
    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


def _text_only_config() -> Any:
    return make_config(
        models={
            "openrouter:anthropic/claude-haiku-4.5": ModelSpec(
                id="anthropic/claude-haiku-4.5",
                provider="openrouter",
                context_window=200_000,
                supports_tools=True,
                supports_vision=False,
                supports_reasoning=True,
            ),
        }
    )


class _GatedTool:
    name = "Slow"
    description = "Wait on gate before finishing"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }

    def __init__(self, started: asyncio.Event, gate: asyncio.Event) -> None:
        self._started = started
        self._gate = gate

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self._started.set()
        await self._gate.wait()
        return f"done:{args.get('id', '')}"


class _FakeCliBackend:
    is_delegated = True

    def __init__(self, gate: asyncio.Event) -> None:
        self._gate = gate
        self.calls: list[str] = []

    async def run(self, session: Session) -> Any:
        prompt = session.messages[-1].content or ""
        self.calls.append(prompt)
        if len(self.calls) == 1:
            await self._gate.wait()
        reply = f"cli:{prompt}"
        session.add_assistant_message(reply)
        yield TurnComplete(turn=1, content=reply)


class TestTuiQueueEdgeCases:
    def test_restore_draft_enforces_max_images_per_message(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                images = [
                    _sample_image(f"img-{i}.png", payload=f"AA{i:02d}")
                    for i in range(DEFAULT_MAX_IMAGES_PER_MESSAGE + 2)
                ]
                composer.restore_draft("draft", images)
                assert len(composer.attached_images) == DEFAULT_MAX_IMAGES_PER_MESSAGE

        asyncio.run(_run())

    def test_busy_staged_image_rejected_immediately_on_text_only_model(
        self, tmp_path: Path
    ) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient(
            [[make_chunk(content="ok", finish_reason="stop")]],
            gate=gate,
        )

        async def _run() -> None:
            harness = Harness(
                config=_text_only_config(),
                workspace_root=tmp_path,
                registry=ToolRegistry(),
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                client=client,
            )
            app = HarnessTuiApp(
                harness,
                include_user_global=False,
                history_path=tmp_path / "history.jsonl",
                git_branch_detector=lambda _root: "main",
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)

                composer.post_message(PromptComposer.Submitted("active"))
                await _wait_for_busy(app)

                img = _sample_image("diagram.png")
                composer.attach_image(img)
                composer.post_message(PromptComposer.Submitted("inspect this", images=(img,)))
                await pilot.pause()

                assert not composer.has_queued_prompts
                assert prompt_input.text == "inspect this"
                assert len(composer.attached_images) == 1
                assert any("vision" in str(n.render()).lower() for n in app.query(TranscriptNotice))

                gate.set()
                await _wait_for_idle(app)
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_steering_vision_rejection_preserves_active_draft_and_warns(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "shot.png").write_bytes(_tiny_png_bytes())
        started = asyncio.Event()
        gate = asyncio.Event()
        tool = _GatedTool(started, gate)
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[_tool_call("tc-1", "Slow", {"id": "a"})],
                        finish_reason="tool_calls",
                    )
                ],
                [make_chunk(content="steered", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            harness = Harness(
                config=_text_only_config(),
                workspace_root=tmp_path,
                registry=ToolRegistry([tool]),
                permission_policy=PermissionPolicy(mode=PermissionMode.auto),
                client=client,
            )
            app = HarnessTuiApp(
                harness,
                include_user_global=False,
                history_path=tmp_path / "history.jsonl",
                git_branch_detector=lambda _root: "main",
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)

                composer.post_message(PromptComposer.Submitted("start"))
                await asyncio.wait_for(started.wait(), timeout=2.0)

                composer.enqueue_prompt("look at @shot.png")
                composer.enqueue_prompt("also fix tests")
                prompt_input.insert("draft in progress")
                await pilot.pause()

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert prompt_input.text == "draft in progress"
                assert not composer.has_attachments
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("look at @shot.png" in n for n in notices)
                assert [u.text for u in app.query(UserMessage)] == ["start", "also fix tests"]

        asyncio.run(_run())

    def test_queued_followup_auto_dispatches_after_shell_without_busy_flicker(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient(
            [[make_chunk(content="after shell", finish_reason="stop", usage=make_usage(5, 5))]]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                transitions: list[bool] = []
                original = composer.set_busy

                def _record_busy(*, busy: bool, label: str = "Working...") -> None:
                    transitions.append(busy)
                    original(busy=busy, label=label)

                composer.set_busy = _record_busy  # type: ignore[method-assign]
                composer.post_message(PromptComposer.Submitted("!sleep 0.15"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("follow up after shell"))
                await pilot.pause()

                await _wait_for_idle(app)
                await pilot.pause()

                assert len(client.requests) == 1
                assert [u.text for u in app.query(UserMessage)] == ["follow up after shell"]
                assert transitions[-1] is False
                assert transitions.count(False) == 1

        asyncio.run(_run())

    def test_queued_followup_auto_dispatches_after_compact_without_busy_flicker(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient(
            [[make_chunk(content="after compact", finish_reason="stop", usage=make_usage(5, 5))]]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            transitions: list[bool] = []

            async def _slow_compact(_session: Session, *, focus: str | None = None) -> Any:
                _ = focus
                await asyncio.sleep(0.1)
                return SimpleNamespace(
                    summarized_messages=0,
                    tokens_before=0,
                    tokens_after=0,
                )

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                app._harness.compact_session = _slow_compact  # type: ignore[method-assign]
                original = composer.set_busy

                def _record_busy(*, busy: bool, label: str = "Working...") -> None:
                    transitions.append(busy)
                    original(busy=busy, label=label)

                composer.set_busy = _record_busy  # type: ignore[method-assign]
                composer.post_message(PromptComposer.Submitted("/compact"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("follow up after compact"))
                await pilot.pause()

                await _wait_for_idle(app)
                await pilot.pause()

                assert len(client.requests) == 1
                assert [u.text for u in app.query(UserMessage)] == ["follow up after compact"]
                assert transitions[-1] is False
                assert transitions.count(False) == 1

        asyncio.run(_run())

    def test_double_escape_clears_queue_then_cancels_turn(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient(
            [[make_chunk(content="done", finish_reason="stop")]],
            gate=gate,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("active"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("queued"))
                await pilot.pause()

                await pilot.press("escape")
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert composer.is_busy is True

                await pilot.press("escape")
                await _wait_for_idle(app)
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE in notices
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_exit_command_works_while_busy(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient(
            [[make_chunk(content="never", finish_reason="stop")]],
            gate=gate,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("active"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("/exit"))
                await pilot.pause()
                assert not app.is_running

        asyncio.run(_run())

    def test_declined_continuation_preserves_queue(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [make_chunk(content="partial", finish_reason="length", usage=make_usage(10, 5))],
                [make_chunk(content="should not run", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("long task"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("follow up"))
                await _wait_for_overlay(app)
                await pilot.press("2")
                await _wait_for_idle(app)
                await pilot.pause()

                assert [q.text for q in composer.queued_prompts] == ["follow up"]
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_ctrl_c_cancels_pending_queued_dispatch(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.set_busy(busy=True)
                pending = composer.enqueue_prompt("next")
                composer.pop_next_queued()
                composer.enqueue_prompt("after next")
                app._pending_queued_dispatch = pending

                await pilot.press("ctrl+c")
                await pilot.pause()

                assert app._pending_queued_dispatch is None
                assert not composer.has_queued_prompts
                assert composer.is_busy is False

        asyncio.run(_run())

    def test_cli_backend_ignores_steering_and_auto_dispatches(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        fake_backend = _FakeCliBackend(gate)
        base_config = make_config()
        cli_profile = ProviderProfile(
            name="agy",
            transport="agy_acp",
            requires_api_key=False,
        )
        cli_config = replace(
            base_config,
            provider="agy",
            model="gemini-test",
            providers={**base_config.providers, "agy": cli_profile},
            models={
                "agy:gemini-test": ModelSpec(
                    id="gemini-test",
                    provider="agy",
                    context_window=200_000,
                    supports_tools=True,
                    supports_vision=True,
                )
            },
        )

        async def _run() -> None:
            harness = Harness(
                config=cli_config,
                workspace_root=tmp_path,
                registry=ToolRegistry(),
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            harness._executor._backends.get_or_create = lambda *_a, **_kw: fake_backend  # type: ignore[method-assign]
            app = HarnessTuiApp(
                harness,
                include_user_global=False,
                history_path=tmp_path / "history.jsonl",
                git_branch_detector=lambda _root: "main",
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("first cli"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("second cli"))
                await pilot.pause()
                assert [q.text for q in composer.queued_prompts] == ["second cli"]

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert fake_backend.calls == ["first cli", "second cli"]
                assert not composer.has_queued_prompts

        asyncio.run(_run())


async def _wait_for_busy(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while not composer.is_busy:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for turn to become busy")


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


async def _wait_for_overlay(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    elapsed = 0.0
    while True:
        prompt = app._overlays._active_continuation
        if prompt is not None and prompt.is_mounted and app.focused is prompt:
            return
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for continuation overlay")
