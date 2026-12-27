from __future__ import annotations

import ast
import asyncio
import logging
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from textual.events import MouseScrollUp
from textual.widgets import Collapsible, Markdown, Static

from the_harness.config import ModelSpec, load_config
from the_harness.harness import Harness
from the_harness.logging import (
    NOISY_THIRD_PARTY_LOGGERS,
    PACKAGE_LOGGER_NAME,
    configure_logging,
)
from the_harness.runtime import PermissionMode, PermissionPolicy, TurnError
from the_harness.tools import ToolRegistry
from the_harness.tui import HarnessTuiApp, StatusSnapshot, ToolCard
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.status import (
    StatusBar,
    format_context_usage,
    format_cost,
    format_status_bar,
    resolve_context_window,
)
from the_harness.tui.widgets import (
    TRUNCATED_NOTICE,
    AssistantMessage,
    ReasoningBlock,
    TranscriptNotice,
    TranscriptView,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from the_harness.config import Config


@pytest.fixture
def restore_logging_state() -> Iterator[None]:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_level = pkg_logger.level
    saved_handlers = list(pkg_logger.handlers)
    saved_filters = list(pkg_logger.filters)
    saved_propagate = pkg_logger.propagate
    saved_third_party = {name: logging.getLogger(name).level for name in NOISY_THIRD_PARTY_LOGGERS}
    saved_tp_handlers = {
        name: list(logging.getLogger(name).handlers) for name in NOISY_THIRD_PARTY_LOGGERS
    }
    pkg_logger.handlers.clear()
    pkg_logger.filters.clear()
    pkg_logger.setLevel(logging.NOTSET)
    try:
        yield
    finally:
        pkg_logger.handlers.clear()
        pkg_logger.handlers.extend(saved_handlers)
        pkg_logger.filters.clear()
        pkg_logger.filters.extend(saved_filters)
        pkg_logger.setLevel(saved_level)
        pkg_logger.propagate = saved_propagate
        for name in NOISY_THIRD_PARTY_LOGGERS:
            tp = logging.getLogger(name)
            tp.handlers.clear()
            tp.handlers.extend(saved_tp_handlers[name])
            tp.setLevel(saved_third_party[name])


def _make_config(
    *,
    provider: str = "openrouter",
    model: str = "anthropic/claude-haiku-4.5",
    models: dict[str, ModelSpec] | None = None,
) -> Config:
    base = load_config(
        env={"OPENROUTER_API_KEY": "test-key", "OPENAI_API_KEY": "test-key"},
        cli_overrides={"provider": provider, "model": model},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )
    if models is not None:
        return replace(base, models=models)
    return base


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> Any:
    model_extra = {"reasoning": reasoning} if reasoning is not None else None
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        refusal=None,
        model_extra=model_extra,
    )
    choices = (
        []
        if finish_reason is None and content is None and reasoning is None and tool_calls is None
        else [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    )
    return SimpleNamespace(choices=choices, usage=usage)


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> Any:
    details = SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens else None
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=details,
    )


class _FakeStreamClient:
    def __init__(self, responses: list[list[Any]], gate: asyncio.Event | None = None) -> None:
        self._responses = list(responses)
        self._gate = gate
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        chunks = self._responses.pop(0)

        async def _gen() -> Any:
            if self._gate is not None:
                await self._gate.wait()
            for item in chunks:
                if isinstance(item, Exception):
                    raise item
                yield item

        return _gen()


class _RecordingWriteTool:
    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        return "wrote"


def _make_app(
    tmp_path: Path,
    client: Any,
    *,
    config: Config | None = None,
    permission_mode: PermissionMode = PermissionMode.ask,
    registry: ToolRegistry | None = None,
    git_branch_detector: Any = lambda _root: "main",
) -> HarnessTuiApp:
    harness = Harness(
        config=config or _make_config(),
        workspace_root=tmp_path,
        registry=registry if registry is not None else ToolRegistry(),
        permission_policy=PermissionPolicy(mode=permission_mode),
        client=client,
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        git_branch_detector=git_branch_detector,
    )


class TestStatusFormatting:
    def test_known_model_unknown_model_unpriced_and_non_git_fallbacks(self, tmp_path: Path) -> None:
        known = _make_config()
        assert resolve_context_window(known) == 200_000
        assert format_context_usage(1_500, 200_000) == "1,500/200,000 (0.8%)"
        assert format_cost(0.0025) == "$0.002500"
        assert format_cost(1.23456) == "$1.2346"

        unknown = _make_config(provider="openai", model="custom-unlisted", models={})
        assert resolve_context_window(unknown) is None
        assert format_context_usage(1_500, None) == "1,500"
        assert "%" not in format_context_usage(1_500, None)
        assert format_cost(None) == "—"
        assert "$0.00" not in format_cost(None)

        snapshot = StatusSnapshot(
            model="custom-unlisted",
            provider="openai",
            workspace_root=tmp_path,
            permission_mode=PermissionMode.plan,
            git_branch=None,
            context_tokens=1_500,
            context_window=None,
            estimated_cost=None,
        )
        rendered = format_status_bar(snapshot)
        assert "openai/custom-unlisted" in rendered
        assert "git:—" in rendered
        assert "ctx:1,500 |" in rendered
        assert "cost:—" in rendered
        assert "mode:plan" in rendered


class TestTuiPilot:
    def test_git_branch_detected_off_event_loop(self, tmp_path: Path) -> None:
        main_thread_id = threading.get_ident()
        detector_threads: list[int] = []

        def _detect(_root: Path) -> str:
            detector_threads.append(threading.get_ident())
            return "feat/tui"

        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]), git_branch_detector=_detect)
            async with app.run_test() as pilot:
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert app.status_snapshot.git_branch == "feat/tui"
                bar_text = str(app.query_one("#status-bar", StatusBar).render())
                assert "git:feat/tui" in bar_text

        asyncio.run(_run())
        assert detector_threads
        assert all(tid != main_thread_id for tid in detector_threads)

    def test_composer_newlines_submit_and_busy_state(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = _FakeStreamClient([[_chunk(content="ok", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = _make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                composer = app.query_one("#composer", PromptComposer)

                await pilot.press("enter")
                await pilot.pause()
                assert client.requests == []

                prompt_input.insert("line1")
                await pilot.press("shift+enter")
                prompt_input.insert("line2")
                await pilot.press("alt+enter")
                prompt_input.insert("line3")
                await pilot.press("ctrl+j")
                prompt_input.insert("line4")
                assert prompt_input.text == "line1\nline2\nline3\nline4"
                assert client.requests == []

                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.text == ""
                assert composer.is_busy is True
                assert prompt_input.disabled is True
                indicator = app.query_one("#busy-indicator", Static)
                assert indicator.has_class("visible")

                gate.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert composer.is_busy is False
                assert prompt_input.disabled is False
                assert not indicator.has_class("visible")
                assert len(client.requests) == 1
                assert client.requests[0]["messages"][-1]["content"] == "line1\nline2\nline3\nline4"

        asyncio.run(_run())

    def test_streaming_markdown_and_collapsible_reasoning_toggle(self, tmp_path: Path) -> None:
        md_chunk_1 = "# Title\n\n- item one\n\n"
        md_chunk_2 = "```python\ndef add(a, b):\n    return a + b\n```\n"
        client = _FakeStreamClient(
            [
                [
                    _chunk(reasoning="first thought "),
                    _chunk(reasoning="second thought"),
                    _chunk(content=md_chunk_1),
                    _chunk(content=md_chunk_2, finish_reason="stop"),
                    _chunk(usage=_usage(1_000, 200)),
                ]
            ]
        )

        async def _run() -> None:
            app = _make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("explain add"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                assistant = app.query_one(AssistantMessage)
                assert assistant.text == md_chunk_1 + md_chunk_2
                assert assistant.query_one(Markdown) is not None

                reasoning = app.query_one(ReasoningBlock)
                assert isinstance(reasoning, Collapsible)
                assert reasoning.collapsed is True
                assert reasoning.content == "first thought second thought"
                assert "28 chars" in reasoning.title

                reasoning.collapsed = False
                await pilot.pause()
                assert reasoning.collapsed is False

                reasoning.collapsed = True
                await pilot.pause()
                assert reasoning.collapsed is True

                assert app.status_snapshot.context_tokens == 1_000
                assert app.status_snapshot.estimated_cost == pytest.approx(0.002)
                bar_text = str(app.query_one("#status-bar", StatusBar).render())
                assert "1,000/200,000 (0.5%)" in bar_text
                assert "cost:$0.002000" in bar_text

        asyncio.run(_run())

    def test_tool_notices_fail_closed_and_error_and_truncation(self, tmp_path: Path) -> None:
        writer = _RecordingWriteTool()
        tool_call = SimpleNamespace(
            index=0,
            id="tc-1",
            function=SimpleNamespace(name="Write", arguments='{"file_path": "a[1].txt"}'),
        )
        client = _FakeStreamClient(
            [
                [
                    _chunk(tool_calls=[tool_call], finish_reason="tool_calls"),
                ],
                [
                    _chunk(content="partial output", finish_reason="length"),
                ],
                [
                    RuntimeError("unexpected boom"),
                ],
            ]
        )

        async def _run() -> None:
            app = _make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.plan,
                registry=ToolRegistry([writer]),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("write a[1].txt"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                assert writer.calls == []
                cards = list(app.query(ToolCard))
                assert len(cards) == 1
                card = cards[0]
                assert card.tool_name == "Write"
                assert "a[1].txt" in card.target
                assert card.state == "denied"
                assert card.elapsed_seconds is not None

                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert TRUNCATED_NOTICE in notices

                # Trigger an API error rendered as a notice (turn error path)
                await app._handle_event(TurnError(turn=1, message="bad [markup] error"))
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("[error] bad [markup] error" in text for text in notices)

        asyncio.run(_run())

    def test_multiturn_persistence_latest_context_tokens_and_clear_and_exit(
        self, tmp_path: Path
    ) -> None:
        client = _FakeStreamClient(
            [
                [
                    _chunk(content="noted COBALT-42", finish_reason="stop"),
                    _chunk(usage=_usage(1_000, 100)),
                ],
                [
                    _chunk(content="it was COBALT-42", finish_reason="stop"),
                    _chunk(usage=_usage(1_500, 100)),
                ],
            ]
        )

        async def _run() -> None:
            app = _make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.session is not None
                system_count = len([m for m in app.session.messages if m.role == "system"])
                assert system_count >= 1
                system_content = app.session.messages[0].content

                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("Remember COBALT-42"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                composer.post_message(PromptComposer.Submitted("What was the token?"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                assert len(client.requests) == 2
                second_roles = [m["role"] for m in client.requests[1]["messages"]]
                assert "assistant" in second_roles
                assert any(
                    "COBALT-42" in (m.get("content") or "")
                    for m in client.requests[1]["messages"]
                    if m["role"] == "user"
                )
                # Latest turn input_tokens replaces context count; cost accumulates.
                assert app.status_snapshot.context_tokens == 1_500
                expected_cost = ((1_000 + 1_500) * 1.0 + 200 * 5.0) / 1_000_000
                assert app.status_snapshot.estimated_cost == pytest.approx(expected_cost)

                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()

                assert len(app.query(UserMessage)) == 0
                assert len(app.query(AssistantMessage)) == 0
                assert app.session is not None
                assert all(m.role == "system" for m in app.session.messages)
                assert app.session.messages[0].content == system_content
                assert app.session.turn_usage == []
                assert app.status_snapshot.context_tokens == 0
                assert app.status_snapshot.estimated_cost is None

                composer.post_message(PromptComposer.Submitted("/exit"))
                await pilot.pause()
                assert app.is_running is False

        asyncio.run(_run())
        assert len(client.requests) == 2

    def test_unknown_model_and_unpriced_status_in_live_tui(self, tmp_path: Path) -> None:
        client = _FakeStreamClient(
            [
                [
                    _chunk(content="hello", finish_reason="stop"),
                    _chunk(usage=_usage(420, 30)),
                ]
            ]
        )
        config = _make_config(provider="openai", model="unlisted-model", models={})

        async def _run() -> None:
            app = _make_app(
                tmp_path,
                client,
                config=config,
                git_branch_detector=lambda _root: None,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("hi"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                bar_text = str(app.query_one("#status-bar", StatusBar).render())
                assert "git:—" in bar_text
                assert "ctx:420 |" in bar_text
                assert "%" not in bar_text
                assert "cost:—" in bar_text
                assert "$0.00" not in bar_text

        asyncio.run(_run())

    def test_transcript_auto_follow_respects_manual_scroll_up(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]))
            async with app.run_test(size=(80, 20)) as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                for idx in range(40):
                    await transcript.mount(UserMessage(f"Line {idx}"))
                transcript.follow_if_enabled()
                await pilot.pause()
                assert transcript.auto_follow is True
                assert transcript.max_scroll_y > 0
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

                transcript.post_message(
                    MouseScrollUp(
                        transcript,
                        5,
                        5,
                        0,
                        0,
                        0,
                        shift=False,
                        meta=False,
                        ctrl=False,
                        screen_x=5,
                        screen_y=5,
                    )
                )
                await pilot.pause()
                assert transcript.auto_follow is False
                assert transcript.scroll_y < transcript.max_scroll_y
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

                scrolled_y = transcript.scroll_y
                await transcript.mount(UserMessage("New streamed line"))
                transcript.follow_if_enabled()
                await pilot.pause()
                assert transcript.scroll_y == scrolled_y
                assert transcript.vertical_scrollbar.position == scrolled_y

                transcript.scroll_end(animate=False)
                await pilot.pause()
                assert transcript.auto_follow is True
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.focus()
                await pilot.pause()
                await pilot.press("pageup")
                await pilot.pause()
                assert transcript.auto_follow is False
                assert transcript.scroll_y < transcript.max_scroll_y
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

                pageup_y = transcript.scroll_y
                await transcript.mount(UserMessage("Another streamed line"))
                transcript.follow_if_enabled()
                await pilot.pause()
                assert transcript.scroll_y == pageup_y

                await pilot.press("pagedown")
                await pilot.pause()
                assert transcript.scroll_y > pageup_y
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

        asyncio.run(_run())

    def test_messages_not_clipped_and_scroll_grows_with_reasoning_and_markdown(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                user = UserMessage("hello")
                await transcript.mount(user)
                for idx in range(15):
                    await transcript.mount(
                        TranscriptNotice(
                            f"[tool] Read file {idx}\nline2\nline3",
                            classes="notice-tool",
                        )
                    )
                assistant = AssistantMessage()
                await transcript.mount(assistant)
                for idx in range(25):
                    await assistant.append_reasoning(f"Thinking step {idx}: " + "word " * 15 + "\n")
                transcript.follow_if_enabled()
                await pilot.pause()

                reasoning = assistant.reasoning_block
                assert reasoning is not None
                assert user.size.height >= 2
                assert assistant.size.height > 1
                assert reasoning.size.height >= 1
                assert reasoning.collapsed is True
                collapsed_max_scroll = transcript.max_scroll_y
                assert transcript.scroll_y == collapsed_max_scroll

                reasoning.collapsed = False
                await pilot.pause()
                await pilot.wait_for_scheduled_animations()
                expanded_max_scroll = transcript.max_scroll_y
                assert expanded_max_scroll > collapsed_max_scroll

                transcript.follow_if_enabled(force=True)
                await pilot.pause()
                for idx in range(30):
                    await assistant.append_text(f"Line {idx}: markdown content\n\n")
                    transcript.follow_if_enabled()
                await assistant.finalize()
                transcript.follow_if_enabled()
                await pilot.pause()

                assert transcript.max_scroll_y > expanded_max_scroll
                assert transcript.scroll_y == transcript.max_scroll_y

        asyncio.run(_run())

    def test_stderr_logging_suppressed_while_mounted_and_restored_on_unmount(
        self,
        tmp_path: Path,
        restore_logging_state: None,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        configure_logging(level=logging.WARNING)
        test_logger = logging.getLogger("the_harness.tui_test")

        async def _run() -> None:
            app = _make_app(tmp_path, _FakeStreamClient([]))
            with caplog.at_level(logging.WARNING, logger="the_harness"):
                async with app.run_test() as pilot:
                    await pilot.pause()
                    test_logger.warning("hidden during tui")
                    assert capsys.readouterr().err == ""

        asyncio.run(_run())
        assert any("hidden during tui" in rec.getMessage() for rec in caplog.records)

        test_logger.warning("visible after unmount")
        assert "visible after unmount" in capsys.readouterr().err

    def test_tui_package_does_not_import_openai(self) -> None:
        tui_dir = Path(__file__).resolve().parent.parent / "src" / "the_harness" / "tui"
        for py_file in sorted(tui_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith("openai") for alias in node.names), (
                        f"{py_file} imports openai"
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("openai"), f"{py_file} imports openai"
