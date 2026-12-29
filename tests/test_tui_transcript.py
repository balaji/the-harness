from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from textual.events import MouseScrollUp
from textual.widgets import Collapsible, Markdown

from tests.tui_support import (
    FakeStreamClient,
    RecordingWriteTool,
    make_app,
    make_chunk,
    make_usage,
)
from the_harness.runtime import PermissionMode, TurnError
from the_harness.tools import ToolRegistry
from the_harness.tui import ToolCard
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import (
    TRUNCATED_NOTICE,
    AssistantMessage,
    ReasoningBlock,
    TranscriptNotice,
    TranscriptView,
    UserMessage,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestTranscriptPilot:
    def test_streaming_markdown_and_collapsible_reasoning_toggle(self, tmp_path: Path) -> None:
        md_chunk_1 = "# Title\n\n- item one\n\n"
        md_chunk_2 = "```python\ndef add(a, b):\n    return a + b\n```\n"
        client = FakeStreamClient(
            [
                [
                    make_chunk(reasoning="first thought "),
                    make_chunk(reasoning="second thought"),
                    make_chunk(content=md_chunk_1),
                    make_chunk(content=md_chunk_2, finish_reason="stop"),
                    make_chunk(usage=make_usage(1_000, 200)),
                ]
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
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
                assert reasoning.title.startswith("Thought for ")
                assert "first thought second thought" in reasoning.title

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
        writer = RecordingWriteTool()
        tool_call = SimpleNamespace(
            index=0,
            id="tc-1",
            function=SimpleNamespace(name="Write", arguments='{"file_path": "a[1].txt"}'),
        )
        client = FakeStreamClient(
            [
                [
                    make_chunk(tool_calls=[tool_call], finish_reason="tool_calls"),
                ],
                [
                    make_chunk(content="partial output", finish_reason="length"),
                ],
                [
                    RuntimeError("unexpected boom"),
                ],
            ]
        )

        async def _run() -> None:
            app = make_app(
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

                await app._event_controller.handle_event(
                    TurnError(turn=1, message="bad [markup] error")
                )
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("[error] bad [markup] error" in text for text in notices)

        asyncio.run(_run())

    def test_transcript_auto_follow_respects_manual_scroll_up(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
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

                transcript.scroll_end(animate=False, immediate=True)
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

    def test_pending_follow_scroll_does_not_override_manual_scroll_up(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(80, 20)) as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                for idx in range(40):
                    await transcript.mount(UserMessage(f"Line {idx}"))
                await pilot.pause()
                await pilot.pause()
                assert transcript.auto_follow is True
                assert transcript.scroll_y == transcript.max_scroll_y

                transcript.follow_if_enabled()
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
                await pilot.pause()
                assert transcript.auto_follow is False
                assert transcript.scroll_y < transcript.max_scroll_y
                assert transcript.vertical_scrollbar.position == transcript.scroll_y

        asyncio.run(_run())

    def test_messages_not_clipped_and_scroll_grows_with_reasoning_and_markdown(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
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
                assert user.size.height >= 1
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
