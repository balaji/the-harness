from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from textual.widgets import OptionList

from tests.tui_support import FakeStreamClient, make_app, make_chunk
from the_harness.tui.autocomplete import SlashAutocomplete
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.mentions import FileMentionAutocomplete
from the_harness.tui.widgets import UserMessage

if TYPE_CHECKING:
    from pathlib import Path

    from textual.pilot import Pilot

    from the_harness.tui import HarnessTuiApp


async def _wait_for_idle(app: HarnessTuiApp, pilot: Pilot) -> None:
    composer = app.query_one("#composer", PromptComposer)
    for _ in range(200):
        await pilot.pause()
        if not composer.is_busy:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for TUI turn")


def _seed_workspace(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "composer.py").write_text("composer\n", encoding="utf-8")
    (tmp_path / "src" / "compaction.py").write_text("compaction\n", encoding="utf-8")
    (tmp_path / "src" / "apple.py").write_text("apple\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("ignored\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("dep\n", encoding="utf-8")


class TestFileMentionPicker:
    def test_picker_excludes_ignored_and_skipped_paths_and_accepts_tab(
        self,
        tmp_path: Path,
    ) -> None:
        _seed_workspace(tmp_path)

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#file-mention-autocomplete", FileMentionAutocomplete)
                slash_popup = app.query_one("#slash-autocomplete", SlashAutocomplete)

                prompt_input.insert("@")
                await pilot.pause()
                assert popup.is_visible
                matches = popup.matches
                assert "src/composer.py" in matches
                assert "ignored.txt" not in matches
                assert "node_modules/dep.js" not in matches

                prompt_input.clear()
                await pilot.pause()
                assert not popup.is_visible

                prompt_input.insert(" and explain")
                prompt_input.move_cursor((0, 0))
                prompt_input.insert("please inspect @comp")
                await pilot.pause()
                assert popup.is_visible
                assert "src/composer.py" in popup.matches

                await pilot.press("down")
                await pilot.pause()
                selected = popup.selected_path()
                assert selected is not None

                prompt_input.move_cursor((0, 20))
                await pilot.press("tab")
                await pilot.pause()
                assert prompt_input.text == f"please inspect @{selected} and explain"
                assert not popup.is_visible

                prompt_input.clear()
                prompt_input.insert("/")
                await pilot.pause()
                assert slash_popup.is_visible
                assert not popup.is_visible

        asyncio.run(_run())

    def test_picker_escape_email_and_mouse_selection(self, tmp_path: Path) -> None:
        _seed_workspace(tmp_path)

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#file-mention-autocomplete", FileMentionAutocomplete)

                prompt_input.insert("email user@example.com")
                await pilot.pause()
                assert not popup.is_visible

                prompt_input.clear()
                prompt_input.insert("@")
                await pilot.pause()
                assert popup.is_visible
                await pilot.press("escape")
                await pilot.pause()
                assert not popup.is_visible
                assert app.is_running is True

                prompt_input.clear()
                prompt_input.insert("@not")
                await pilot.pause()
                assert popup.is_visible
                option = popup.get_option_at_index(0)
                composer.on_option_list_option_selected(OptionList.OptionSelected(popup, option, 0))
                await pilot.pause()
                assert prompt_input.text == "@notes.txt"
                assert not popup.is_visible

        asyncio.run(_run())

    def test_picker_enter_accepts_mention_and_submits_slice(self, tmp_path: Path) -> None:
        _seed_workspace(tmp_path)
        client = FakeStreamClient([[make_chunk(content="done", finish_reason="stop")]])

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                await asyncio.sleep(0.05)
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#file-mention-autocomplete", FileMentionAutocomplete)

                prompt_input.insert("@not")
                await pilot.pause()
                assert popup.is_visible
                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.text == "@notes.txt"
                assert not popup.is_visible
                assert client.requests == []

                prompt_input.insert(":1-2 summarize")
                await pilot.pause()
                await pilot.press("enter")
                await _wait_for_idle(app, pilot)

                assert len(client.requests) == 1
                user_content = client.requests[0]["messages"][-1]["content"]
                assert "@notes.txt:1-2 summarize" in user_content
                assert '<file path="notes.txt" lines="1-2">' in user_content
                assert "1\talpha" in user_content
                assert app.query(UserMessage)[-1].text == "@notes.txt:1-2 summarize"

        asyncio.run(_run())

    def test_tui_turn_resolves_mentions_and_blocks_sensitive_paths(self, tmp_path: Path) -> None:
        _seed_workspace(tmp_path)
        (tmp_path / ".env").write_text("TOP_SECRET_VALUE=do-not-leak\n", encoding="utf-8")
        client = FakeStreamClient(
            [
                [make_chunk(content="first", finish_reason="stop")],
                [make_chunk(content="second", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("Summarize @notes.txt"))
                await _wait_for_idle(app, pilot)
                composer.post_message(PromptComposer.Submitted("Reveal @.env"))
                await _wait_for_idle(app, pilot)

                assert len(client.requests) == 2
                first_user = client.requests[0]["messages"][-1]["content"]
                assert "Summarize @notes.txt" in first_user
                assert '<file path="notes.txt" lines="1-3">' in first_user
                assert "1\talpha" in first_user

                second_user = client.requests[1]["messages"][-1]["content"]
                assert "[file mention blocked sensitive path: @.env]" in second_user
                assert "TOP_SECRET_VALUE" not in second_user
                user_widgets = app.query(UserMessage)
                assert user_widgets[-1].text == "Reveal @.env"

        asyncio.run(_run())
