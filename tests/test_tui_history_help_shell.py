from __future__ import annotations

import asyncio
import stat
from types import SimpleNamespace
from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk
from the_harness.tools import ToolRegistry
from the_harness.tools.skill import SkillTool
from the_harness.tui import CostDialog, HelpDialog
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, SlashAutocomplete
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.history import ComposerHistory
from the_harness.tui.shell import (
    EMPTY_SHELL_WARNING,
    ShellCommandView,
    format_shell_status,
    parse_shell_command,
)
from the_harness.tui.widgets import TranscriptNotice
from the_harness.utils.shell import ShellExecutionResult, run_shell_process

if TYPE_CHECKING:
    from pathlib import Path


class TestComposerHistoryUnit:
    def test_persistence_dedup_bound_and_draft_restore(self, tmp_path: Path) -> None:
        history_file = tmp_path / "nested" / "history.jsonl"
        history = ComposerHistory(history_file, max_entries=3)
        history.append("   ")
        history.append("first")
        history.append("first")
        history.append("second\nline2")
        history.append("third")
        history.append("fourth")
        assert history.entries == ("second\nline2", "third", "fourth")
        assert stat.S_IMODE(history_file.stat().st_mode) == 0o600

        reloaded = ComposerHistory(history_file, max_entries=3)
        assert reloaded.entries == ("second\nline2", "third", "fourth")
        assert reloaded.previous("my draft") == "fourth"
        assert reloaded.previous("ignored") == "third"
        assert reloaded.previous("ignored") == "second\nline2"
        assert reloaded.previous("ignored") is None
        assert reloaded.next() == "third"
        assert reloaded.next() == "fourth"
        assert reloaded.next() == "my draft"
        assert reloaded.next() is None

    def test_skips_corrupt_lines_on_load(self, tmp_path: Path) -> None:
        history_file = tmp_path / "history.jsonl"
        history_file.write_text('not-json\n123\n"valid"\n""\n"valid"\n"next"\n', encoding="utf-8")
        history = ComposerHistory(history_file)
        assert history.entries == ("valid", "next")


class TestComposerHistoryPilot:
    def test_history_persists_across_sessions_and_restores_draft(self, tmp_path: Path) -> None:
        history_file = tmp_path / "history.jsonl"
        client1 = FakeStreamClient(
            [
                [make_chunk(content="a", finish_reason="stop")],
                [make_chunk(content="b", finish_reason="stop")],
            ]
        )

        async def _session1() -> None:
            app = make_app(tmp_path, client1, history_path=history_file)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("first prompt")
                await pilot.press("enter")
                await asyncio.sleep(0.05)
                prompt_input.insert("second prompt")
                await pilot.press("enter")
                await asyncio.sleep(0.05)

        async def _session2() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), history_path=history_file)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("draft text")
                await pilot.press("up")
                assert prompt_input.text == "draft text"
                assert prompt_input.cursor_location == (0, len("draft text"))
                await pilot.press("down")
                assert prompt_input.text == "draft text"
                assert prompt_input.cursor_location == (0, len("draft text"))

                prompt_input.clear()
                await pilot.pause()
                await pilot.press("up")
                assert prompt_input.text == "second prompt"
                await pilot.press("up")
                assert prompt_input.text == "first prompt"
                await pilot.press("up")
                assert prompt_input.text == "first prompt"
                assert prompt_input.cursor_location == (0, len("first prompt"))
                await pilot.press("down")
                assert prompt_input.text == "second prompt"
                await pilot.press("down")
                assert prompt_input.text == ""

        asyncio.run(_session1())
        asyncio.run(_session2())

    def test_multiline_cursor_movement_does_not_cycle_history_and_autocomplete_wins(
        self, tmp_path: Path
    ) -> None:
        history_file = tmp_path / "history.jsonl"
        ComposerHistory(history_file).append("old entry")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), history_path=history_file)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("line1\nline2\nline3")
                prompt_input.move_cursor((1, 2))
                await pilot.press("up")
                assert prompt_input.text == "line1\nline2\nline3"
                assert prompt_input.cursor_location == (0, 2)

                await pilot.press("up")
                assert prompt_input.text == "line1\nline2\nline3"
                assert prompt_input.cursor_location == (0, 2)

                await pilot.press("down")
                assert prompt_input.text == "line1\nline2\nline3"
                assert prompt_input.cursor_location == (1, 2)

                await pilot.press("down")
                assert prompt_input.text == "line1\nline2\nline3"
                assert prompt_input.cursor_location == (2, 2)

                await pilot.press("down")
                assert prompt_input.text == "line1\nline2\nline3"
                assert prompt_input.cursor_location == (2, 2)

                prompt_input.clear()
                await pilot.pause()
                await pilot.press("up")
                assert prompt_input.text == "old entry"

                prompt_input.clear()
                prompt_input.insert("/")
                await pilot.pause()
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                assert popup.is_visible
                await pilot.press("down")
                assert prompt_input.text == "/"

        asyncio.run(_run())

    def test_editing_recalled_history_exits_history_navigation(self, tmp_path: Path) -> None:
        history_file = tmp_path / "history.jsonl"
        history = ComposerHistory(history_file)
        history.append("older entry")
        history.append("newer entry")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), history_path=history_file)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                prompt_input = app.query_one("#prompt-input", PromptInput)

                await pilot.press("up")
                assert prompt_input.text == "newer entry"
                assert composer.is_history_navigating is True

                prompt_input.insert(" edited")
                await pilot.pause()
                assert prompt_input.text == "newer entry edited"
                assert composer.is_history_navigating is False

                await pilot.press("up")
                assert prompt_input.text == "newer entry edited"
                await pilot.press("down")
                assert prompt_input.text == "newer entry edited"

                prompt_input.clear()
                await pilot.pause()
                await pilot.press("up")
                assert prompt_input.text == "newer entry"

        asyncio.run(_run())

    def test_multiline_history_recall_cursor_placement(self, tmp_path: Path) -> None:
        history_file = tmp_path / "history.jsonl"
        history = ComposerHistory(history_file)
        history.append("older entry")
        history.append("row1\nrow2\nrow3")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), history_path=history_file)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)

                await pilot.press("up")
                assert prompt_input.text == "row1\nrow2\nrow3"
                assert prompt_input.cursor_location[0] == 0

                await pilot.press("down")
                assert prompt_input.text == "row1\nrow2\nrow3"
                assert prompt_input.cursor_location[0] == 1

                await pilot.press("up")
                assert prompt_input.text == "row1\nrow2\nrow3"
                assert prompt_input.cursor_location[0] == 0

                await pilot.press("up")
                assert prompt_input.text == "older entry"

                await pilot.press("down")
                assert prompt_input.text == "row1\nrow2\nrow3"
                assert prompt_input.cursor_location[0] == 2

                await pilot.press("down")
                assert prompt_input.text == ""

        asyncio.run(_run())

    def test_soft_wrapped_user_text_moves_visually_and_stops_at_top(self, tmp_path: Path) -> None:
        history_file = tmp_path / "history.jsonl"
        ComposerHistory(history_file).append("old entry")

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]), history_path=history_file)
            async with app.run_test(size=(30, 20)) as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("word " * 12)
                await pilot.pause()
                assert (
                    prompt_input.navigator.is_first_wrapped_line(prompt_input.cursor_location)
                    is False
                )

                start_col = prompt_input.cursor_location[1]
                await pilot.press("up")
                assert prompt_input.text == "word " * 12
                assert prompt_input.cursor_location[1] < start_col

                for _ in range(5):
                    await pilot.press("up")
                assert prompt_input.text == "word " * 12
                assert (
                    prompt_input.navigator.is_first_wrapped_line(prompt_input.cursor_location)
                    is True
                )
                top_loc = prompt_input.cursor_location
                await pilot.press("up")
                assert prompt_input.text == "word " * 12
                assert prompt_input.cursor_location == top_loc

        asyncio.run(_run())


class TestHelpCommandPilot:
    def test_help_autocompletes_and_lists_commands_skills_and_keybindings(
        self, tmp_path: Path
    ) -> None:
        skill_dir = tmp_path / ".claude" / "skills" / "demo-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Demo skill description\n---\nBody\n",
            encoding="utf-8",
        )
        assert "help" in [cmd.name for cmd in BUILTIN_SLASH_COMMANDS]
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.session is not None
                initial_count = len(app.session.messages)
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)

                prompt_input.insert("/he")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["help"]
                await pilot.press("tab")
                await pilot.pause()
                assert prompt_input.text == "/help"

                await pilot.press("enter")
                await pilot.pause()
                assert client.requests == []
                assert app.session is not None
                assert len(app.session.messages) == initial_count
                assert list(app.query(TranscriptNotice)) == []
                dialog = app.query_one("#help-dialog", HelpDialog)
                assert isinstance(dialog.body_content, Text)
                body = dialog.query_one("#info-dialog-body", Static).render()
                rendered = str(body)
                assert "/clear" in rendered
                assert "/help" in rendered
                assert "/demo-skill" in rendered
                assert "!<command>" in rendered
                assert "Shift+Tab" in rendered
                assert "Alt+F / Alt+B" in rendered
                assert any("bold" in str(span.style) for span in dialog.body_content.spans)

                await pilot.press("escape")
                await pilot.pause()
                assert list(app.query(HelpDialog)) == []
                assert prompt_input.has_focus

        asyncio.run(_run())

    def test_global_skills_appear_in_slash_autocomplete_and_help(self, tmp_path: Path) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        user_config_dir = tmp_path / "user-cfg"
        global_skill = user_config_dir / "skills" / "global-helper"
        global_skill.mkdir(parents=True)
        (global_skill / "SKILL.md").write_text(
            "---\nname: global-helper\ndescription: Global helper description\n---\nBody\n",
            encoding="utf-8",
        )
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(
                workspace,
                client,
                user_config_dir=user_config_dir,
                include_user_global=True,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)

                prompt_input.insert("/glo")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["global-helper"]

                prompt_input.clear()
                prompt_input.insert("/help")
                await pilot.press("enter")
                await pilot.pause()
                dialog = app.query_one("#help-dialog", HelpDialog)
                rendered = str(dialog.query_one("#info-dialog-body", Static).render())
                assert "/global-helper" in rendered
                assert "Global helper description" in rendered

        asyncio.run(_run())

    def test_tui_skill_tool_respects_user_global_options(self, tmp_path: Path, monkeypatch) -> None:
        workspace = tmp_path / "repo"
        workspace.mkdir()
        fake_home = tmp_path / "home"
        host_skill = fake_home / ".config" / "the-harness" / "skills" / "host-secret"
        host_skill.mkdir(parents=True)
        (host_skill / "SKILL.md").write_text(
            "---\nname: host-secret\ndescription: Host skill\n---\nHOST_BODY\n",
            encoding="utf-8",
        )
        user_config_dir = tmp_path / "user-cfg"
        global_skill = user_config_dir / "skills" / "global-helper"
        global_skill.mkdir(parents=True)
        (global_skill / "SKILL.md").write_text(
            "---\nname: global-helper\ndescription: Global helper\n---\nGLOBAL_BODY_OK\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("pathlib.Path.home", classmethod(lambda _cls: fake_home))

        def _skill_call_chunks(skill_name: str):
            tc = SimpleNamespace(
                index=0,
                id="call-1",
                function=SimpleNamespace(
                    name="Skill",
                    arguments=f'{{"name": "{skill_name}"}}',
                ),
            )
            return [
                [make_chunk(tool_calls=[tc], finish_reason="tool_calls")],
                [make_chunk(content="done", finish_reason="stop")],
            ]

        async def _run(*, skill_name: str, include_user_global: bool) -> list[dict[str, object]]:
            client = FakeStreamClient(_skill_call_chunks(skill_name))
            app = make_app(
                workspace,
                client,
                registry=ToolRegistry([SkillTool()]),
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("use the skill")
                await pilot.press("enter")
                for _ in range(40):
                    await pilot.pause()
                    if len(client.requests) >= 2:
                        break
            return client.requests

        enabled_reqs = asyncio.run(_run(skill_name="global-helper", include_user_global=True))
        assert len(enabled_reqs) == 2
        enabled_tool_msgs = [m for m in enabled_reqs[1]["messages"] if m.get("role") == "tool"]
        assert any("GLOBAL_BODY_OK" in str(m.get("content")) for m in enabled_tool_msgs)

        disabled_reqs = asyncio.run(_run(skill_name="global-helper", include_user_global=False))
        assert len(disabled_reqs) == 2
        disabled_tool_msgs = [m for m in disabled_reqs[1]["messages"] if m.get("role") == "tool"]
        assert any(
            "Error: skill with global-helper not found" in str(m.get("content"))
            for m in disabled_tool_msgs
        )

        host_reqs = asyncio.run(_run(skill_name="host-secret", include_user_global=False))
        assert len(host_reqs) == 2
        host_tool_msgs = [m for m in host_reqs[1]["messages"] if m.get("role") == "tool"]
        assert any(
            "Error: skill with host-secret not found" in str(m.get("content"))
            for m in host_tool_msgs
        )

    def test_help_dialog_scrolls_overflow_and_dismisses(self, tmp_path: Path) -> None:
        skills_root = tmp_path / ".claude" / "skills"
        for idx in range(12):
            skill_dir = skills_root / f"skill-{idx:02d}"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: skill-{idx:02d}\ndescription: Skill description {idx}\n---\nBody\n",
                encoding="utf-8",
            )
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/help"))
                await pilot.pause()

                dialog = app.query_one("#help-dialog", HelpDialog)
                scroll = dialog.query_one("#info-dialog-scroll", VerticalScroll)
                header = dialog.query_one("#info-dialog-header", Static)
                hint = dialog.query_one("#info-dialog-hint", Static)
                assert scroll.max_scroll_y > 0
                assert header.region.y >= dialog.content_region.y
                assert hint.region.bottom <= dialog.content_region.bottom

                await pilot.press("down", "j", "pagedown", "end")
                await pilot.pause(0.2)
                assert scroll.scroll_target_y > 0 or scroll.scroll_y > 0

                await pilot.press("home")
                await pilot.pause(0.2)
                assert scroll.scroll_target_y == 0

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert list(app.query(HelpDialog)) == []
                assert app.query_one("#cost-dialog", CostDialog) is not None

                await pilot.click("#info-dialog-hint")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert composer.query_one("#prompt-input").has_focus

        asyncio.run(_run())
        assert client.requests == []


class TestInlineShellPilot:
    def test_parse_shell_command(self) -> None:
        assert parse_shell_command("hello") is None
        assert parse_shell_command("!") == ""
        assert parse_shell_command("!   ") == ""
        assert parse_shell_command("!pwd") == "pwd"
        assert parse_shell_command("!  echo hi ") == "echo hi"

    def test_format_shell_status_avoids_double_error_prefix(self) -> None:
        timeout_res = ShellExecutionResult(
            stdout="",
            stderr="",
            returncode=None,
            error="command timed out after 5s",
            timed_out=True,
        )
        assert format_shell_status(timeout_res) == ("command timed out after 5s", "status-error")

        os_err_res = ShellExecutionResult(
            stdout="",
            stderr="",
            returncode=None,
            error="Permission denied",
            timed_out=False,
        )
        assert format_shell_status(os_err_res) == ("error: Permission denied", "status-error")

    def test_run_shell_process_missing_cwd_returns_raw_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does-not-exist"
        result = asyncio.run(run_shell_process("echo hi", missing))
        assert result.timed_out is False
        assert result.returncode is None
        assert result.error is not None
        assert not result.error.startswith("Error")
        label, css_class = format_shell_status(result)
        assert label.startswith("error: ")
        assert not label.startswith("error: Error")
        assert css_class == "status-error"

    def test_shell_view_bounds_output_and_separates_streams(self) -> None:
        view = ShellCommandView("cmd", max_output_chars=10)
        view.append_output("abc", stream="stdout")
        view.append_output("def", stream="stderr")
        assert view.output_text == "abc\ndef"

        view.append_output("0123456789", stream="stderr")
        assert "... [" in view.output_text
        assert view.output_text.startswith("abc\nd")
        assert view.output_text.endswith("56789")

    def test_shell_command_success_error_bare_and_git_refresh(self, tmp_path: Path) -> None:
        branch_calls = 0

        def _detect_branch(_root: Path) -> str:
            nonlocal branch_calls
            branch_calls += 1
            return f"branch-{branch_calls}"

        expected_cwd = str(tmp_path.resolve())
        client = FakeStreamClient([])

        async def _run() -> None:
            app = make_app(tmp_path, client, git_branch_detector=_detect_branch)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.session is not None
                initial_count = len(app.session.messages)
                initial_branch_calls = branch_calls
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("!"))
                await pilot.pause()
                notices = app.query(TranscriptNotice)
                assert len(notices) == 1
                assert str(notices[0].render()) == EMPTY_SHELL_WARNING
                assert notices[0].has_class("notice-warning")

                composer.post_message(PromptComposer.Submitted("!pwd"))
                await asyncio.sleep(0.15)
                await pilot.pause()

                composer.post_message(PromptComposer.Submitted("!echo oops >&2; exit 3"))
                await asyncio.sleep(0.15)
                await pilot.pause()

                composer.post_message(PromptComposer.Submitted("!true"))
                await asyncio.sleep(0.15)
                await pilot.pause()

                views = app.query(ShellCommandView)
                assert len(views) == 3
                assert expected_cwd in views[0].output_text
                assert views[0].status_text == "exit 0"
                assert views[0].has_class("status-ok")

                assert "oops" in views[1].output_text
                assert views[1].status_text == "exit 3"
                assert views[1].has_class("status-error")

                assert str(views[2].query_one(".shell-output").render()) == "(no output)"
                assert views[2].status_text == "exit 0"
                assert client.requests == []
                assert len(app.session.messages) == initial_count
                assert branch_calls > initial_branch_calls

        asyncio.run(_run())

    def test_shell_command_timeout_and_escape_cancel(self, tmp_path: Path) -> None:
        client = FakeStreamClient([])

        async def _run_timeout() -> None:
            app = make_app(tmp_path, client, shell_timeout_seconds=1)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("!sleep 5"))
                await asyncio.sleep(1.3)
                await pilot.pause()
                views = app.query(ShellCommandView)
                assert len(views) == 1
                assert "timed out" in views[0].status_text
                assert views[0].has_class("status-error")
                assert composer.is_busy is False

        async def _run_cancel(cancel_key: str) -> None:
            app = make_app(tmp_path, client, shell_timeout_seconds=10)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("!sleep 10"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                assert composer.is_busy is True
                await pilot.press(cancel_key)
                await asyncio.sleep(0.2)
                await pilot.pause()
                views = app.query(ShellCommandView)
                assert len(views) == 1
                assert views[0].status_text == "[cancelled]"
                assert views[0].has_class("status-cancelled")
                assert composer.is_busy is False

        asyncio.run(_run_timeout())
        asyncio.run(_run_cancel("escape"))
        asyncio.run(_run_cancel("ctrl+c"))
