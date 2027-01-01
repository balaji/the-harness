from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from rich.text import Text
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_usage
from the_harness.tui import DiffDialog
from the_harness.tui.autocomplete import (
    BUILTIN_SLASH_COMMANDS,
    SlashAutocomplete,
    SlashCommand,
    extract_slash_query,
    filter_slash_commands,
)
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.session_diff import CLEAN_WORKSPACE_NOTICE, NOT_GIT_REPO_NOTICE
from the_harness.tui.widgets import AssistantMessage, UserMessage

if TYPE_CHECKING:
    from pathlib import Path


class TestComposerAndSessionPilot:
    def test_composer_newlines_submit_and_busy_state(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient([[make_chunk(content="ok", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                composer = app.query_one("#composer", PromptComposer)

                idle_composer_height = composer.size.height
                assert prompt_input.size.height == 1
                assert prompt_input.region.height == 3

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
                await pilot.pause()
                assert prompt_input.text == "line1\nline2\nline3\nline4"
                assert prompt_input.size.height == 4
                assert composer.size.height == idle_composer_height + 3
                assert client.requests == []

                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.text == ""
                assert composer.is_busy is True
                assert prompt_input.read_only is False
                assert prompt_input.has_focus
                assert prompt_input.size.height == 1
                assert composer.size.height == idle_composer_height + 1
                indicator = app.query_one("#busy-indicator", Static)
                assert indicator.has_class("visible")

                gate.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert composer.is_busy is False
                assert prompt_input.read_only is False
                assert composer.size.height == idle_composer_height
                assert not indicator.has_class("visible")
                assert len(client.requests) == 1
                assert client.requests[0]["messages"][-1]["content"] == "line1\nline2\nline3\nline4"

        asyncio.run(_run())

    def test_multiturn_persistence_latest_context_tokens_and_clear_and_exit(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient(
            [
                [
                    make_chunk(content="noted COBALT-42", finish_reason="stop"),
                    make_chunk(usage=make_usage(1_000, 100)),
                ],
                [
                    make_chunk(content="it was COBALT-42", finish_reason="stop"),
                    make_chunk(usage=make_usage(1_500, 100)),
                ],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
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

    def test_alt_f_and_alt_b_move_cursor_by_word(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("hello this is a test")
                prompt_input.move_cursor((0, 0))

                await pilot.press("alt+f")
                assert prompt_input.cursor_location == (0, 5)
                await pilot.press("alt+f")
                assert prompt_input.cursor_location == (0, 10)
                await pilot.press("alt+b")
                assert prompt_input.cursor_location == (0, 6)
                await pilot.press("alt+b")
                assert prompt_input.cursor_location == (0, 0)

        asyncio.run(_run())

    def test_slash_query_extraction_and_filtering(self) -> None:
        assert extract_slash_query("/", (0, 1)) == ""
        assert extract_slash_query("/cl", (0, 3)) == "cl"
        assert extract_slash_query("hello /cl", (0, 9)) is None
        assert extract_slash_query("//clear", (0, 7)) is None
        assert extract_slash_query("line1\n/cl", (1, 3)) is None
        assert extract_slash_query("/clear arg", (0, 10)) is None

        sample = (
            SlashCommand(name="clear", description="Clear"),
            SlashCommand(name="exit", description="Exit"),
            SlashCommand(name="commit", description="Commit"),
        )
        assert [c.name for c in filter_slash_commands("c", sample)] == ["clear", "commit"]

    def test_slash_autocomplete_only_at_start_and_keyboard_flow(self, tmp_path: Path) -> None:
        sample = (
            SlashCommand(name="clear", description="Clear"),
            SlashCommand(name="exit", description="Exit"),
            SlashCommand(name="commit", description="Commit"),
        )

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                composer.set_slash_commands(sample)

                prompt_input.insert("hello /c")
                await pilot.pause()
                assert not popup.is_visible

                prompt_input.clear()
                prompt_input.insert("/")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["clear", "exit", "commit"]

                await pilot.press("down")
                await pilot.pause()
                selected = popup.selected_command()
                assert selected is not None
                assert selected.name == "exit"

                await pilot.press("escape")
                await pilot.pause()
                assert not popup.is_visible
                assert app.is_running is True

                prompt_input.clear()
                prompt_input.insert("/co")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["commit"]

                await pilot.press("tab")
                await pilot.pause()
                assert prompt_input.text == "/commit"
                assert not popup.is_visible

                prompt_input.clear()
                prompt_input.insert("/ex")
                await pilot.pause()
                assert popup.is_visible
                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.text == "/exit"
                assert not popup.is_visible
                assert app.is_running is True

                await pilot.press("enter")
                await pilot.pause()
                assert app.is_running is False

        asyncio.run(_run())

    def test_diff_command_in_autocomplete_and_dispatches_locally(self, tmp_path: Path) -> None:
        assert "diff" in [cmd.name for cmd in BUILTIN_SLASH_COMMANDS]
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                assert app.session is not None
                initial_message_count = len(app.session.messages)

                prompt_input.insert("/")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == [c.name for c in BUILTIN_SLASH_COMMANDS]
                assert "diff" in [c.name for c in popup.matches]

                prompt_input.insert("di")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["diff"]

                await pilot.press("tab")
                await pilot.pause()
                assert prompt_input.text == "/diff"
                assert not popup.is_visible

                await pilot.press("enter")
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert prompt_input.text == ""
                assert client.requests == []
                assert app.session is not None
                assert len(app.session.messages) == initial_message_count
                dialog = app.query_one(DiffDialog)
                body = dialog.body_content
                assert isinstance(body, Text)
                assert body.plain in {CLEAN_WORKSPACE_NOTICE, NOT_GIT_REPO_NOTICE}

        asyncio.run(_run())

    def test_prompt_input_uses_round_border_focused_and_unfocused(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                assert prompt_input.has_focus
                for edge in (
                    prompt_input.styles.border_top,
                    prompt_input.styles.border_right,
                    prompt_input.styles.border_bottom,
                    prompt_input.styles.border_left,
                ):
                    assert edge[0] == "round"

                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/help"))
                await pilot.pause()
                assert not prompt_input.has_focus
                for edge in (
                    prompt_input.styles.border_top,
                    prompt_input.styles.border_right,
                    prompt_input.styles.border_bottom,
                    prompt_input.styles.border_left,
                ):
                    assert edge[0] == "round"

        asyncio.run(_run())

    def test_composer_sits_flush_with_overlays_and_status_bar(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                status_bar = app.query_one("#status-bar")
                assert status_bar.region.y == prompt_input.region.bottom

                prompt_input.insert("/")
                await pilot.pause()
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                assert popup.is_visible
                assert prompt_input.region.y == popup.region.bottom

                prompt_input.clear()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/help"))
                await pilot.pause()
                dialog = app.query_one("#help-dialog")
                assert prompt_input.region.y == dialog.region.bottom

        asyncio.run(_run())

    def test_prompt_input_auto_expands_caps_and_shows_overflow_indicators(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                assert prompt_input.size.height == 1
                assert prompt_input.region.height == 3
                assert prompt_input.border_title in (None, "")
                assert prompt_input.border_subtitle in (None, "")

                prompt_input.load_text("a\nb\nc")
                await pilot.pause()
                assert prompt_input.size.height == 3
                assert prompt_input.max_scroll_y == 0
                assert prompt_input.border_title in (None, "")
                assert prompt_input.border_subtitle in (None, "")

                prompt_input.load_text("\n".join(f"line {i}" for i in range(20)))
                prompt_input.move_cursor((19, 0))
                await pilot.pause()
                assert prompt_input.region.height == 10
                assert prompt_input.size.height == 8
                assert prompt_input.max_scroll_y == 12
                assert prompt_input.border_title == "↑ 12 more lines"
                assert prompt_input.border_subtitle == ""

                prompt_input.move_cursor((10, 0))
                await pilot.pause()
                assert prompt_input.border_title
                assert prompt_input.border_subtitle
                assert prompt_input.border_title.startswith("↑ ")
                assert prompt_input.border_subtitle.startswith("↓ ")

                prompt_input.move_cursor((0, 0))
                await pilot.pause()
                assert prompt_input.border_title == ""
                assert prompt_input.border_subtitle == "↓ 12 more lines"

                prompt_input.clear()
                await pilot.pause()
                assert prompt_input.size.height == 1
                assert prompt_input.region.height == 3
                assert prompt_input.border_title == ""
                assert prompt_input.border_subtitle == ""

        asyncio.run(_run())
