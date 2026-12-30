from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.harness import Harness
from the_harness.runtime import AgentLoop, PermissionMode, PermissionPolicy, TurnError
from the_harness.session import Session, SessionStore
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.queue import PromptQueue, QueuedPrompt, format_queued_bar
from the_harness.tui.widgets import INTERRUPTED_NOTICE, TranscriptNotice, UserMessage
from the_harness.utils.images import ImagePayload

if TYPE_CHECKING:
    from pathlib import Path


def _tool_call(call_id: str, name: str, args: dict[str, Any], *, index: int = 0) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _sample_image(label: str = "shot.png") -> ImagePayload:
    return ImagePayload(
        mime_type="image/png",
        data_base64="AAAA",
        size_bytes=3,
        label=label,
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
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        self._started.set()
        await self._gate.wait()
        return f"done:{args.get('id', '')}"


class _GatedWriteTool:
    name = "Write"
    description = "Write a workspace file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
    }

    def __init__(self, root: Path, started: asyncio.Event, gate: asyncio.Event) -> None:
        self._root = root
        self._started = started
        self._gate = gate

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        target = self._root / args["file_path"]
        self._started.set()
        await self._gate.wait()
        target.write_text(args["content"], encoding="utf-8")
        return f"Created {args['file_path']}"


class TestPromptQueueUnit:
    def test_fifo_operations_and_formatting(self) -> None:
        queue = PromptQueue()
        assert not queue
        assert len(queue) == 0
        assert queue.pop_next() is None
        assert format_queued_bar(queue.items) == ""

        first = queue.enqueue("check\ntests")
        assert len(queue) == 1
        assert bool(queue)
        assert format_queued_bar(queue.items) == "Queued (1) · Esc to clear: check ⏎ tests"

        queue.enqueue("fix lint", images=(_sample_image(),))
        rendered = format_queued_bar(queue.items)
        assert rendered == (
            "Queued (2) · Esc to clear:\n  1. check ⏎ tests\n  2. fix lint [1 image]"
        )

        assert queue.pop_next() == first
        assert len(queue) == 1
        drained = queue.drain_all()
        assert len(drained) == 1
        assert drained[0].text == "fix lint"
        assert len(queue) == 0

        truncated = format_queued_bar((QueuedPrompt(text="a" * 80),), max_width=40)
        assert len(truncated) <= 40
        assert truncated.endswith("…")

        image_only = format_queued_bar((QueuedPrompt(text="", images=(_sample_image(),)),))
        assert image_only == "Queued (1) · Esc to clear: [1 image]"

        queue.enqueue("discard me")
        cleared = queue.clear()
        assert len(cleared) == 1
        assert not queue


class TestAgentLoopSteering:
    def test_steering_injected_after_tool_batch_and_skipped_on_turn_one(self) -> None:
        seen_turns: list[int] = []

        async def _steer(turn: int, session: Session) -> bool:
            seen_turns.append(turn)
            if turn == 2:
                session.add_user_message("steer: also verify edge cases")
                return True
            return False

        tool_started = asyncio.Event()
        tool_gate = asyncio.Event()
        tool_gate.set()
        tool = _GatedTool(tool_started, tool_gate)
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[_tool_call("tc-1", "Slow", {"id": "a"})],
                        finish_reason="tool_calls",
                    )
                ],
                [make_chunk(content="steered reply", finish_reason="stop")],
            ]
        )
        session = Session()
        loop = AgentLoop(
            make_config(),
            ToolRegistry([tool]),
            ToolContext(),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            steering_callback=_steer,
        )

        async def _run() -> None:
            async with aclosing(loop.run(session, "initial task")) as events:
                async for _event in events:
                    pass

        asyncio.run(_run())
        assert seen_turns == [2]
        assert len(client.requests) == 2
        second_msgs = client.requests[1]["messages"]
        assert [m["role"] for m in second_msgs] == ["user", "assistant", "tool", "user"]
        assert second_msgs[-1]["content"] == "steer: also verify edge cases"


class TestTuiQueueAndSteeringPilot:
    def test_mid_turn_steering_injects_after_tool_batch_with_mentions_and_persists(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "notes.txt").write_text("ALPHA-TOKEN\n", encoding="utf-8")
        started = asyncio.Event()
        gate = asyncio.Event()
        tool = _GatedTool(started, gate)
        store = SessionStore(base_dir=tmp_path / "sessions")
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[_tool_call("tc-1", "Slow", {"id": "step1"})],
                        finish_reason="tool_calls",
                        usage=make_usage(10, 5),
                    )
                ],
                [
                    make_chunk(content="handled steering", finish_reason="stop"),
                    make_chunk(usage=make_usage(20, 5)),
                ],
            ]
        )

        async def _run() -> None:
            harness = Harness(
                config=make_config(),
                workspace_root=tmp_path,
                registry=ToolRegistry([tool]),
                permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
                client=client,
                session_store=store,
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
                queued_bar = app.query_one("#queued-bar", Static)

                prompt_input.insert("start step 1")
                await pilot.press("enter")
                await asyncio.wait_for(started.wait(), timeout=2.0)
                await pilot.pause()
                assert composer.is_busy is True
                assert prompt_input.read_only is False

                prompt_input.insert("please check @notes.txt")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                if composer.is_file_mention_visible or prompt_input.text:
                    await pilot.press("enter")
                    await pilot.pause()
                assert prompt_input.text == ""
                assert len(composer.queued_prompts) == 1
                assert not queued_bar.has_class("hidden")
                assert "Queued (1)" in str(queued_bar.render())
                assert "please check @notes.txt" in str(queued_bar.render())
                assert len(client.requests) == 1

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")
                assert len(client.requests) == 2
                second_msgs = client.requests[1]["messages"]
                roles = [m["role"] for m in second_msgs]
                assert roles == ["system", "user", "assistant", "tool", "user"]
                assert "ALPHA-TOKEN" in second_msgs[-1]["content"]

                user_texts = [u.text for u in app.query(UserMessage)]
                assert user_texts == ["start step 1", "please check @notes.txt"]

                assert app.session is not None
                reloaded = store.load_session(tmp_path, app.session.id)
                assert any(
                    m.role == "user" and "ALPHA-TOKEN" in (m.content or "")
                    for m in reloaded.messages
                )

        asyncio.run(_run())

    def test_queued_followups_auto_dispatch_fifo_after_turn_complete(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient(
            [
                [make_chunk(content="reply 1", finish_reason="stop", usage=make_usage(10, 5))],
                [make_chunk(content="reply 2", finish_reason="stop", usage=make_usage(15, 5))],
                [make_chunk(content="reply 3", finish_reason="stop", usage=make_usage(20, 5))],
            ],
            gate=gate,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("first"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("second"))
                composer.post_message(PromptComposer.Submitted("third"))
                await pilot.pause()

                assert [q.text for q in composer.queued_prompts] == ["second", "third"]
                queued_bar = app.query_one("#queued-bar", Static)
                assert not queued_bar.has_class("hidden")
                assert "Queued (2)" in str(queued_bar.render())

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert len(client.requests) == 3
                assert [u.text for u in app.query(UserMessage)] == ["first", "second", "third"]
                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")

        asyncio.run(_run())

    def test_escape_clears_queue_before_cancelling_and_ctrl_c_cancels_both(
        self, tmp_path: Path
    ) -> None:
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
                queued_bar = app.query_one("#queued-bar", Static)

                composer.post_message(PromptComposer.Submitted("active turn"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("queued 1"))
                await pilot.pause()
                assert len(composer.queued_prompts) == 1

                await pilot.press("escape")
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")
                assert composer.is_busy is True
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE not in notices

                composer.post_message(PromptComposer.Submitted("queued 2"))
                await pilot.pause()
                assert len(composer.queued_prompts) == 1

                await pilot.press("ctrl+c")
                await _wait_for_idle(app)
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE in notices
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_busy_builtin_and_shell_commands_restore_draft_instead_of_queuing(
        self, tmp_path: Path
    ) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient(
            [[make_chunk(content="ok", finish_reason="stop")]],
            gate=gate,
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)

                composer.post_message(PromptComposer.Submitted("active"))
                await _wait_for_busy(app)

                composer.post_message(PromptComposer.Submitted("/clear"))
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert prompt_input.text == "/clear"
                assert any("/clear" in str(n.render()) for n in app.query(TranscriptNotice))

                prompt_input.clear()
                composer.post_message(PromptComposer.Submitted("!echo hi"))
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert prompt_input.text == "!echo hi"
                assert any(
                    "inline shell" in str(n.render()).lower() for n in app.query(TranscriptNotice)
                )

                gate.set()
                await _wait_for_idle(app)
                assert len(client.requests) == 1

        asyncio.run(_run())

    def test_queued_prompts_cleared_across_clear_and_resume(self, tmp_path: Path) -> None:
        store = SessionStore(base_dir=tmp_path / "sessions")
        saved = Session(workspace_root=tmp_path)
        saved.add_user_message("saved hello")
        saved.add_assistant_message("saved reply")
        store.save_session(saved)

        async def _run() -> None:
            harness = Harness(
                config=make_config(),
                workspace_root=tmp_path,
                registry=ToolRegistry(),
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                client=FakeStreamClient([]),
                session_store=store,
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
                queued_bar = app.query_one("#queued-bar", Static)

                composer.enqueue_prompt("stale before clear")
                assert not queued_bar.has_class("hidden")
                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")

                composer.enqueue_prompt("stale before resume")
                assert not queued_bar.has_class("hidden")
                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                await pilot.press("enter")
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert not composer.has_queued_prompts
                assert queued_bar.has_class("hidden")

        asyncio.run(_run())

    def test_turn_error_preserves_queue_without_auto_dispatch(self, tmp_path: Path) -> None:
        gate = asyncio.Event()

        class _ErrorHarness:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            async def stream(self, *_args: Any, **_kwargs: Any) -> Any:
                await gate.wait()
                yield TurnError(turn=1, message="boom", cause="api_error")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            app._harness = _ErrorHarness(app._harness)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                queued_bar = app.query_one("#queued-bar", Static)

                composer.post_message(PromptComposer.Submitted("first"))
                await _wait_for_busy(app)
                composer.post_message(PromptComposer.Submitted("follow up"))
                await pilot.pause()
                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert [q.text for q in composer.queued_prompts] == ["follow up"]
                assert not queued_bar.has_class("hidden")

        asyncio.run(_run())

    def test_steered_writes_stay_within_checkpoint_for_undo(self, tmp_path: Path) -> None:
        started = asyncio.Event()
        gate = asyncio.Event()
        writer = _GatedWriteTool(tmp_path, started, gate)
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Write", {"file_path": "a.txt", "content": "one"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [
                    make_chunk(
                        tool_calls=[
                            _tool_call("tc-2", "Write", {"file_path": "b.txt", "content": "two"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [make_chunk(content="wrote both", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                registry=ToolRegistry([writer]),
                permission_mode=PermissionMode.full_auto,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("write a.txt"))
                await asyncio.wait_for(started.wait(), timeout=2.0)
                composer.post_message(PromptComposer.Submitted("also write b.txt"))
                await pilot.pause()
                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()

                assert (tmp_path / "a.txt").exists()
                assert (tmp_path / "b.txt").exists()
                assert app._harness.checkpoint_depth == 1

                composer.post_message(PromptComposer.Submitted("/undo"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert not (tmp_path / "a.txt").exists()
                assert not (tmp_path / "b.txt").exists()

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
