from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from textual.widgets import Static
from textual.widgets.collapsible import CollapsibleTitle

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_usage
from the_harness.runtime import (
    ApprovalRequired,
    CompactionComplete,
    CompactionFailed,
    CompactionStart,
    PermissionMode,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnStart,
)
from the_harness.session import Message, Session
from the_harness.tui import widgets as widgets_mod
from the_harness.tui.activity import (
    AWAITING_CONTINUATION_ACTIVITY_LABEL,
    COMPACTING_ACTIVITY_LABEL,
    DEFAULT_ACTIVITY_LABEL,
    MAX_LIVE_REASONING_BUFFER_CHARS,
    REASONING_PREVIEW_SCAN_CHARS,
    RESPONDING_ACTIVITY_LABEL,
    TurnActivityTracker,
    clean_reasoning_text,
    extract_live_reasoning_snippet,
    extract_reasoning_preview,
    format_activity_elapsed,
    format_busy_line,
    format_reasoning_title,
    format_tool_activity,
)
from the_harness.tui.composer import PromptComposer
from the_harness.tui.continuation import ContinuationPrompt
from the_harness.tui.hydration import hydrate_transcript
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import AssistantMessage, ReasoningBlock, TranscriptView

if TYPE_CHECKING:
    from pathlib import Path


class TestReasoningFormatting:
    def test_clean_reasoning_text_strips_markdown_prefixes_and_inline_wrappers(self) -> None:
        raw = "## **Inspecting** `loop.py`\r\n- Checking **state** and __flow__\r\n> Note line"
        cleaned = clean_reasoning_text(raw)
        assert cleaned == "Inspecting loop.py\nChecking state and flow\nNote line"

    def test_extract_live_reasoning_snippet_tracks_latest_paragraph_and_avoids_jitter(self) -> None:
        first_para = (
            "Baseline unit tests pass successfully. Protocol requirements dictate JSON-RPC."
        )
        assert extract_live_reasoning_snippet(first_para) == first_para

        multi = f"{first_para}\n\nStatus snapshot extensions track backend flags."
        assert (
            extract_live_reasoning_snippet(multi)
            == "Status snapshot extensions track backend flags."
        )

        tiny_start = f"{first_para}\n\nNext"
        assert extract_live_reasoning_snippet(tiny_start) == first_para

        heading_start = f"{first_para}\n\n**Checking tests**"
        assert extract_live_reasoning_snippet(heading_start) == "Checking tests"

    def test_extract_live_reasoning_snippet_windows_long_paragraphs_and_preserves_dots(
        self,
    ) -> None:
        paragraph = (
            "Checking src/runtime/loop.py for JSON-RPC 2.0 handling. "
            "Protocol details look consistent across adapters. "
            "Now updating the status bar rendering logic. "
            "Final verification remains pending."
        )
        assert extract_live_reasoning_snippet(paragraph) == (
            "Now updating the status bar rendering logic. Final verification remains pending."
        )

        tiny_trailing = (
            "First complete sentence here. "
            "Second complete sentence here. "
            "Third complete sentence here. "
            "Now"
        )
        assert extract_live_reasoning_snippet(tiny_trailing) == (
            "Second complete sentence here. Third complete sentence here."
        )

    def test_extract_reasoning_preview_takes_leading_sentences_and_truncates(self) -> None:
        raw = "**Plan.** Checking `a.py` now. Second sentence here. Third sentence omitted."
        assert extract_reasoning_preview(raw) == "Plan. Checking a.py now."

        long_text = " ".join(["investigation"] * 20)
        preview = extract_reasoning_preview(long_text, max_chars=40)
        assert len(preview) <= 40
        assert preview.endswith("…")

    def test_format_activity_elapsed_and_reasoning_title(self) -> None:
        assert format_activity_elapsed(-2.0) == "0s"
        assert format_activity_elapsed(0.4) == "0s"
        assert format_activity_elapsed(0.4, subsecond_label=True) == "<1s"
        assert format_activity_elapsed(12.9) == "12s"
        assert format_activity_elapsed(78.2) == "1m 18s"
        assert format_activity_elapsed(167.0) == "2m 47s"

        assert (
            format_reasoning_title("Checking loop.py now.", elapsed_seconds=None, finalized=False)
            == "Thinking (Checking loop.py now.)"
        )
        assert (
            format_reasoning_title("Checking loop.py now.", elapsed_seconds=0.4, finalized=True)
            == "Thought for <1s (Checking loop.py now.)"
        )
        assert (
            format_reasoning_title("Checking loop.py now.", elapsed_seconds=167.0, finalized=True)
            == "Thought for 2m 47s (Checking loop.py now.)"
        )
        assert (
            format_reasoning_title("Checking loop.py now.", elapsed_seconds=None, finalized=True)
            == "Thought (Checking loop.py now.)"
        )
        assert format_reasoning_title("", elapsed_seconds=5.0, finalized=True) == "Thought for 5s"

    def test_format_tool_activity_covers_builtins_delegated_tools_and_redaction(self) -> None:
        assert format_tool_activity("Read", '{"file_path": "src/app.py"}') == "Reading src/app.py"
        assert (
            format_tool_activity("Bash", '{"command": "uv run pytest"}') == "Running uv run pytest"
        )
        assert format_tool_activity("Edit", "") == "Editing..."
        assert (
            format_tool_activity(
                "mcp_search", '{"query": "token=sk-secret99"}', secrets=("sk-secret99",)
            )
            == "Running mcp_search: token=[REDACTED]"
        )
        assert format_tool_activity("custom_cli_tool", "") == "Running custom_cli_tool..."

    def test_format_tool_activity_redacts_secret_straddling_target_truncation(self) -> None:
        secret = "sk-boundary-secret-123456"
        command = ("a" * 70) + secret
        formatted = format_tool_activity(
            "Bash",
            f'{{"command": "{command}"}}',
            secrets=(secret,),
        )
        assert "sk-boundary" not in formatted
        assert "[REDACTED]" in formatted

    def test_format_busy_line_truncates_body_and_preserves_elapsed_when_space_allows(self) -> None:
        line = format_busy_line(
            "Status snapshot extensions track backend flags and dynamic billing labels.",
            spinner_frame="⠋",
            elapsed_seconds=78.0,
            max_width=40,
        )
        assert len(line) <= 40
        assert line.startswith("⠋ ")
        assert line.endswith(" 1m 18s")
        assert "…" in line

        narrow = format_busy_line(
            "Reading loop.py",
            spinner_frame="⠋",
            elapsed_seconds=78.0,
            max_width=10,
        )
        assert len(narrow) <= 10
        assert narrow.startswith("⠋ ")


class TestTurnActivityTracker:
    def test_delegated_multi_step_lifecycle_resets_stale_reasoning_and_redacts_secrets(
        self,
    ) -> None:
        tracker = TurnActivityTracker(get_secrets=lambda: ("super-secret-value",))
        assert tracker.label == DEFAULT_ACTIVITY_LABEL

        assert tracker.on_turn_start() == DEFAULT_ACTIVITY_LABEL
        assert (
            tracker.on_reasoning_delta("First thought with super-secret-value.")
            == "First thought with [REDACTED]."
        )

        read_start = ToolCallStart(
            turn=1,
            tool_call_id="tc-read",
            name="Read",
            arguments='{"file_path": "loop.py"}',
        )
        assert tracker.on_tool_start(read_start) == "Reading loop.py"

        bash_start = ToolCallStart(
            turn=1,
            tool_call_id="tc-bash",
            name="Bash",
            arguments='{"command": "pytest"}',
        )
        assert tracker.on_tool_start(bash_start) == "Running pytest"

        approval = ApprovalRequired(
            turn=1,
            tool_call_id="tc-bash",
            name="Bash",
            arguments='{"command": "pytest"}',
            reason="execute",
            risk_tier="execute",
            mode=PermissionMode.ask,
        )
        assert tracker.on_approval_required(approval) == "Awaiting approval: Bash"
        assert tracker.on_tool_approved("tc-bash") == "Running pytest"

        assert (
            tracker.on_tool_result(
                ToolCallResult(turn=1, tool_call_id="tc-bash", name="Bash", result="ok")
            )
            == "Reading loop.py"
        )
        assert (
            tracker.on_tool_result(
                ToolCallResult(turn=1, tool_call_id="tc-read", name="Read", result="ok")
            )
            == DEFAULT_ACTIVITY_LABEL
        )

        assert tracker.on_reasoning_delta("Second thought only.") == "Second thought only."
        assert "First thought" not in tracker.label
        assert tracker.on_text_delta("Done") == RESPONDING_ACTIVITY_LABEL
        assert tracker.on_compaction_start() == COMPACTING_ACTIVITY_LABEL
        assert tracker.on_compaction_end() == DEFAULT_ACTIVITY_LABEL
        assert tracker.reset() == DEFAULT_ACTIVITY_LABEL

    def test_on_reasoning_delta_redacts_secret_straddling_buffer_limit(self) -> None:
        secret = "sk-edge-secret-999999"
        prefix = "x" * (MAX_LIVE_REASONING_BUFFER_CHARS - 5)
        tracker = TurnActivityTracker(get_secrets=lambda: (secret,))
        label = tracker.on_reasoning_delta(prefix + secret)
        assert "secret-999999" not in label
        assert "[REDACTED]" in label


class _ControlledStreamClient:
    def __init__(self, steps: list[tuple[asyncio.Event, Any]]) -> None:
        self._steps = steps
        self.chat = self
        self.completions = self

    async def create(self, **_kwargs: Any) -> Any:
        async def _gen() -> Any:
            for gate, chunk in self._steps:
                await gate.wait()
                yield chunk

        return _gen()


class TestTuiActivityIntegration:
    def test_busy_indicator_streams_reasoning_timer_and_freezes_thought_header(
        self, tmp_path: Path
    ) -> None:
        now = [100.0]
        g1, g2, g3, g4 = (asyncio.Event() for _ in range(4))
        client = _ControlledStreamClient(
            [
                (g1, make_chunk(reasoning="Inspecting protocol files.")),
                (g2, make_chunk(reasoning="\n\nUpdating status snapshot logic.")),
                (g3, make_chunk(content="All set.")),
                (g4, make_chunk(finish_reason="stop", usage=make_usage(10, 5))),
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, clock=lambda: now[0])
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                indicator = app.query_one("#busy-indicator", Static)

                composer.post_message(PromptComposer.Submitted("check protocol"))
                await pilot.pause()
                assert composer.is_busy is True

                g1.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                first_line = str(indicator.render())
                assert "Inspecting protocol files." in first_line
                assert first_line.endswith(" 0s")

                now[0] = 178.0
                g2.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                second_line = str(indicator.render())
                assert "Updating status snapshot logic." in second_line
                assert second_line.endswith(" 1m 18s")
                assert "Inspecting protocol files." not in second_line

                now[0] = 190.0
                g3.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert RESPONDING_ACTIVITY_LABEL in str(indicator.render())

                reasoning = app.query_one(ReasoningBlock)
                assert reasoning.elapsed_seconds == 90.0
                assert reasoning.title.startswith("Thought for 1m 30s (")
                assert "Inspecting protocol files." in reasoning.title

                g4.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert composer.is_busy is False
                assert not indicator.has_class("visible")

        asyncio.run(_run())

    def test_delegated_event_stream_updates_activity_and_clears_stale_reasoning(
        self, tmp_path: Path
    ) -> None:
        now = [10.0]

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), clock=lambda: now[0])
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                indicator = app.query_one("#busy-indicator", Static)
                controller = app._event_controller

                composer.set_busy(busy=True)
                await controller.handle_event(TurnStart(turn=1))
                await controller.handle_event(ReasoningDelta(turn=1, delta="Initial analysis."))
                assert "Initial analysis." in str(indicator.render())

                await controller.handle_event(
                    ToolCallStart(
                        turn=1,
                        tool_call_id="acp-1",
                        name="Read",
                        arguments='{"file_path": "docs/ARCHITECTURE.md"}',
                    )
                )
                assert "Reading docs/ARCHITECTURE.md" in str(indicator.render())

                await controller.handle_event(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="acp-1",
                        name="Read",
                        result="ok",
                    )
                )
                assert DEFAULT_ACTIVITY_LABEL in str(indicator.render())

                now[0] = 22.0
                await controller.handle_event(ReasoningDelta(turn=1, delta="Refined step."))
                rendered = str(indicator.render())
                assert "Refined step." in rendered
                assert "Initial analysis." not in rendered

                await controller.handle_event(TextDelta(turn=1, delta="Done"))
                assert RESPONDING_ACTIVITY_LABEL in str(indicator.render())
                await controller.handle_event(TurnComplete(turn=1, content="Done"))
                composer.set_busy(busy=False)

        asyncio.run(_run())

    def test_hydrated_reasoning_block_omits_duration(self, tmp_path: Path) -> None:
        session = Session(
            workspace_root=tmp_path,
            messages=[
                Message(role="user", content="hi"),
                Message(
                    role="assistant",
                    content="hello",
                    reasoning="Reviewing saved context. Drafting reply.",
                ),
            ],
        )

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                await hydrate_transcript(transcript, session)
                await pilot.pause()

                reasoning = app.query_one(ReasoningBlock)
                assert reasoning.title == "Thought (Reviewing saved context. Drafting reply.)"
                assert "Thought for " not in reasoning.title
                assert reasoning.elapsed_seconds is None

        asyncio.run(_run())

    def test_late_reasoning_delta_after_text_re_finalizes_thought_header(
        self, tmp_path: Path
    ) -> None:
        now = [50.0]

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), clock=lambda: now[0])
            async with app.run_test() as pilot:
                await pilot.pause()
                controller = app._event_controller

                await controller.handle_event(TurnStart(turn=1))
                await controller.handle_event(ReasoningDelta(turn=1, delta="First thought."))
                now[0] = 53.0
                await controller.handle_event(TextDelta(turn=1, delta="Partial answer."))
                reasoning = app.query_one(ReasoningBlock)
                assert reasoning.title == "Thought for 3s (First thought.)"

                now[0] = 60.0
                await controller.handle_event(ReasoningDelta(turn=1, delta=" Second thought."))
                assert reasoning.title == "Thinking (First thought. Second thought.)"

                now[0] = 65.0
                await controller.handle_event(TurnComplete(turn=1, content="Partial answer."))
                assert reasoning.elapsed_seconds == 15.0
                assert reasoning.title == "Thought for 15s (First thought. Second thought.)"

        asyncio.run(_run())

    def test_reasoning_block_skips_title_recompute_past_preview_scan_limit(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        calls = 0
        original = widgets_mod.format_reasoning_title

        def _counting_format(*args: Any, **kwargs: Any) -> str:
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(widgets_mod, "format_reasoning_title", _counting_format)

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                block = ReasoningBlock()
                await transcript.mount(block)
                block.append_delta("First sentence. " + ("w" * REASONING_PREVIEW_SCAN_CHARS))
                calls_after_fill = calls
                for _ in range(10):
                    block.append_delta(" more trailing tokens")
                assert calls == calls_after_fill
                block.finalize()
                assert calls == calls_after_fill + 1

        asyncio.run(_run())

    def test_compaction_end_events_reset_activity_label(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                indicator = app.query_one("#busy-indicator", Static)
                controller = app._event_controller

                composer.set_busy(busy=True)
                await controller.handle_event(CompactionStart(1, "auto", 900, 1000))
                assert COMPACTING_ACTIVITY_LABEL in str(indicator.render())
                await controller.handle_event(CompactionComplete(1, "auto", 900, 300, 4))
                assert DEFAULT_ACTIVITY_LABEL in str(indicator.render())

                await controller.handle_event(CompactionStart(2, "auto", 900, 1000))
                assert COMPACTING_ACTIVITY_LABEL in str(indicator.render())
                await controller.handle_event(CompactionFailed(2, "auto", "boom"))
                assert DEFAULT_ACTIVITY_LABEL in str(indicator.render())
                composer.set_busy(busy=False)

        asyncio.run(_run())

    def test_continuation_prompt_updates_busy_activity_label(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [make_chunk(content="cut off", finish_reason="length", usage=make_usage(10, 5))],
                [make_chunk(content="done", finish_reason="stop", usage=make_usage(10, 5))],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                indicator = app.query_one("#busy-indicator", Static)

                composer.post_message(PromptComposer.Submitted("write a long reply"))
                for _ in range(40):
                    await pilot.pause()
                    if app.query(ContinuationPrompt):
                        break
                assert app.query(ContinuationPrompt)
                assert AWAITING_CONTINUATION_ACTIVITY_LABEL in str(indicator.render())

                await pilot.press("enter")
                for _ in range(40):
                    await pilot.pause()
                    if not composer.is_busy:
                        break
                assert composer.is_busy is False
                assert not indicator.has_class("visible")

        asyncio.run(_run())

    def test_reasoning_block_matches_tool_card_alignment_and_clears_default_chrome(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(80, 24)) as pilot:
                transcript = app.query_one("#transcript", TranscriptView)
                tool = ToolCard(
                    ToolCallStart(
                        turn=1,
                        tool_call_id="tc-1",
                        name="Read",
                        arguments='{"file_path": "a.py"}',
                    )
                )
                assistant = AssistantMessage()
                await transcript.mount(tool)
                await transcript.mount(assistant)
                await assistant.append_reasoning("Inspecting code.")
                await assistant.finalize()
                await pilot.pause()

                reasoning = assistant.reasoning_block
                assert reasoning is not None
                title = reasoning.query_one(CollapsibleTitle)
                assert reasoning.styles.border_top == ("", reasoning.styles.border_top[1])
                assert reasoning.styles.background.a == 0
                assert title.styles.background.a == 0
                assert not title.styles.text_style.reverse
                assert reasoning.region.x == tool.region.x
                assert str(title.render()).startswith(f"{ReasoningBlock.REASONING_ICON} ")

                reasoning.collapsed = False
                await pilot.pause()
                body = reasoning.query_one(".reasoning-body")
                assert body.region.x == reasoning.region.x + 3

        asyncio.run(_run())
