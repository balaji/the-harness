from __future__ import annotations

import asyncio
import json
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING

from rich.text import Text

from tests.tui_support import FakeStreamClient, make_app, make_chunk
from the_harness.runtime import PermissionMode
from the_harness.tools import ToolRegistry, WriteTool
from the_harness.tui import DiffDialog
from the_harness.tui.diff import (
    DIFF_ADD_STYLE,
    DIFF_DEL_STYLE,
    DIFF_HEADER_STYLE,
    DIFF_HUNK_STYLE,
    DIFF_META_STYLE,
)
from the_harness.tui.session_diff import (
    CLEAN_WORKSPACE_NOTICE,
    GIT_UNAVAILABLE_NOTICE,
    MAX_UNTRACKED_DIFF_BYTES,
    NOT_GIT_REPO_NOTICE,
    SESSION_FILES_ONLY_SUFFIX,
    collect_session_diff,
    extract_created_write_path,
    format_session_diff_notice,
    format_session_diff_summary,
    render_session_diff,
    split_git_diff_sections,
    synthesize_new_file_diff,
)
from the_harness.utils.git import collect_git_diff, list_tracked_paths

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )


def _init_repo(path: Path, *, branch: str = "main", commit: bool = True) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", branch)
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test User")
    if commit:
        (path / "tracked.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
        (path / "delete_me.txt").write_text("bye\n", encoding="utf-8")
        _git(path, "add", "tracked.py", "delete_me.txt")
        _git(path, "commit", "-m", "initial commit")


async def _submit_diff(pilot, composer) -> None:
    composer.post_message(composer.Submitted("/diff"))
    await asyncio.sleep(0.1)
    await pilot.pause()


def _diff_body(dialog: DiffDialog) -> Text:
    body = dialog.body_content
    assert isinstance(body, Text)
    return body


def _folded_diff_text() -> str:
    return (
        "▸ tracked.py (+1 -1)\n"
        "  … 6 lines folded\n"
        "▸ session_created.py (+2 -0) [untracked]\n"
        "  … 5 lines folded"
    )


class TestGitAndSessionDiffUnit:
    def test_committed_repo_collects_staged_unstaged_and_deleted(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo)
        (repo / "tracked.py").write_text("alpha = 10\nbeta = 2\n", encoding="utf-8")
        _git(repo, "add", "tracked.py")
        (repo / "tracked.py").write_text("alpha = 10\nbeta = 20\n", encoding="utf-8")
        (repo / "delete_me.txt").unlink()
        (repo / "preexisting.txt").write_text("ignore me\n", encoding="utf-8")

        git_result = collect_git_diff(repo)
        assert git_result.git_root == repo.resolve()
        assert git_result.git_available is True
        assert git_result.error is None

        report = collect_session_diff(repo)
        assert report.has_changes is True
        assert report.file_count == 2
        paths = [entry.path for entry in report.entries]
        assert "tracked.py" in paths
        assert "delete_me.txt" in paths
        assert "preexisting.txt" not in paths
        assert report.total_additions == 2
        assert report.total_deletions == 3
        assert format_session_diff_notice(report) is None
        assert format_session_diff_summary(report) == "Session diff · 2 files changed (+2 -3)"

    def test_unborn_head_collects_single_net_diff(self, tmp_path: Path) -> None:
        repo = tmp_path / "unborn"
        _init_repo(repo, commit=False)
        staged_only = repo / "staged.txt"
        staged_only.write_text("one\ntwo\n", encoding="utf-8")
        staged_and_mod = repo / "both.txt"
        staged_and_mod.write_text("first\n", encoding="utf-8")
        _git(repo, "add", "staged.txt", "both.txt")
        staged_and_mod.write_text("first\nsecond\n", encoding="utf-8")

        report = collect_session_diff(repo)
        assert report.git_root == repo.resolve()
        assert report.file_count == 2
        by_path = {entry.path: entry for entry in report.entries}
        assert by_path["staged.txt"].additions == 2
        assert by_path["both.txt"].additions == 2

    def test_session_created_untracked_and_lifecycle_dedup(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo)
        (repo / "tracked.py").write_text("alpha = 99\nbeta = 2\n", encoding="utf-8")
        (repo / "preexisting.txt").write_text("not ours\n", encoding="utf-8")
        created_untracked = repo / "new_file.py"
        created_untracked.write_text("def hi():\n    return 1\n", encoding="utf-8")
        created_committed = repo / "committed_new.py"
        created_committed.write_text("y = 2\n", encoding="utf-8")
        _git(repo, "add", "committed_new.py")
        _git(repo, "commit", "-m", "commit new file")
        created_staged = repo / "staged_new.py"
        created_staged.write_text("x = 1\n", encoding="utf-8")
        _git(repo, "add", "staged_new.py")
        deleted_created = repo / "gone.py"

        tracked = list_tracked_paths(
            repo,
            [created_untracked, created_staged, created_committed],
        )
        assert tracked == {created_staged.resolve(), created_committed.resolve()}

        report = collect_session_diff(
            repo,
            [
                created_untracked,
                created_untracked,
                created_staged,
                created_committed,
                deleted_created,
            ],
        )
        paths = [entry.path for entry in report.entries]
        assert paths.count("staged_new.py") == 1
        assert paths.count("new_file.py") == 1
        assert "committed_new.py" not in paths
        assert "preexisting.txt" not in paths
        assert "gone.py" not in paths
        by_path = {entry.path: entry for entry in report.entries}
        assert by_path["new_file.py"].is_untracked is True
        assert by_path["staged_new.py"].is_untracked is False
        assert by_path["new_file.py"].additions == 2

    def test_synthesize_edge_cases(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.txt"
        empty.write_text("", encoding="utf-8")
        empty_diff = synthesize_new_file_diff(empty, "empty.txt")
        assert empty_diff is not None
        assert "--- /dev/null" in empty_diff
        assert "+++ b/empty.txt" in empty_diff

        binary = tmp_path / "blob.bin"
        binary.write_bytes(b"\x00\x01\x02")
        binary_diff = synthesize_new_file_diff(binary, "blob.bin")
        assert binary_diff is not None
        assert "Binary files /dev/null and b/blob.bin differ" in binary_diff

        large = tmp_path / "large.txt"
        large.write_bytes(b"a" * (MAX_UNTRACKED_DIFF_BYTES + 1))
        large_diff = synthesize_new_file_diff(large, "large.txt")
        assert large_diff is not None
        assert "skipped:" in large_diff

        no_newline = tmp_path / "nonl.txt"
        no_newline.write_text("hello", encoding="utf-8")
        nonl_diff = synthesize_new_file_diff(no_newline, "nonl.txt")
        assert nonl_diff is not None
        assert "+hello" in nonl_diff
        assert "\\ No newline at end of file" in nonl_diff

        assert synthesize_new_file_diff(tmp_path / "missing.txt", "missing.txt") is None
        assert split_git_diff_sections("   \n") == []

    def test_render_styles_and_truncation(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo)
        (repo / "tracked.py").write_text("alpha = 1\nbeta = 999\ngamma = 3\n", encoding="utf-8")
        new_file = repo / "extra.txt"
        new_file.write_text("\n".join(f"line {i}" for i in range(10)) + "\n", encoding="utf-8")

        report = collect_session_diff(repo, [new_file])
        rendered = render_session_diff(report)
        assert isinstance(rendered, Text)
        styles = {span.style for span in rendered.spans}
        assert DIFF_HEADER_STYLE in styles
        assert DIFF_HUNK_STYLE in styles
        assert DIFF_ADD_STYLE in styles
        assert DIFF_DEL_STYLE in styles

        truncated = render_session_diff(report, max_lines=5)
        assert "... [truncated:" in truncated.plain
        assert DIFF_META_STYLE in {span.style for span in truncated.spans}

    def test_clean_non_git_and_missing_git_notices(self, tmp_path: Path) -> None:
        repo = tmp_path / "clean"
        _init_repo(repo)
        clean_report = collect_session_diff(repo)
        assert clean_report.has_changes is False
        assert format_session_diff_notice(clean_report) == (CLEAN_WORKSPACE_NOTICE, "notice-info")

        non_git = tmp_path / "plain"
        non_git.mkdir()
        non_git_report = collect_session_diff(non_git)
        assert non_git_report.git_root is None
        assert non_git_report.git_available is True
        assert format_session_diff_notice(non_git_report) == (NOT_GIT_REPO_NOTICE, "notice-info")

        created = non_git / "note.txt"
        created.write_text("hello\n", encoding="utf-8")
        non_git_with_file = collect_session_diff(non_git, [created])
        assert non_git_with_file.has_changes is True
        assert format_session_diff_notice(non_git_with_file) == (
            f"{NOT_GIT_REPO_NOTICE}{SESSION_FILES_ONLY_SUFFIX}",
            "notice-info",
        )

        missing = collect_session_diff(
            repo,
            git_executable="definitely-nonexistent-git-binary-12345",
        )
        assert missing.git_root is None
        assert missing.git_available is False
        assert format_session_diff_notice(missing) == (GIT_UNAVAILABLE_NOTICE, "notice-warning")

    def test_extract_created_write_path(self, tmp_path: Path) -> None:
        args = json.dumps({"file_path": "sub/new.py", "content": "x = 1\n"})
        resolved = extract_created_write_path(
            "Write",
            "Created sub/new.py (6 characters, 1 line)",
            args,
            tmp_path,
        )
        assert resolved == (tmp_path / "sub" / "new.py").resolve()
        fallback = extract_created_write_path(
            "Write",
            "Created fallback.txt (0 characters, 0 lines)",
            "",
            tmp_path,
        )
        assert fallback == (tmp_path / "fallback.txt").resolve()
        assert (
            extract_created_write_path("Write", "Updated a.py (no changes)", args, tmp_path) is None
        )
        assert (
            extract_created_write_path("Edit", "Created a.py (1 character, 1 line)", args, tmp_path)
            is None
        )


class TestDiffViewerPilot:
    def _repo_with_three_files(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        _init_repo(repo)
        for name in ("one.py", "two.py", "three.py"):
            (repo / name).write_text(f"{name} = 1\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "add files")
        for name in ("one.py", "two.py", "three.py"):
            (repo / name).write_text(f"{name} = 2\n", encoding="utf-8")
        return repo

    async def _open_diff(self, app, pilot) -> DiffDialog:
        composer = app.query_one("#composer")
        composer.post_message(composer.Submitted("/diff"))
        await asyncio.sleep(0.1)
        await pilot.pause()
        return app.query_one(DiffDialog)

    def test_fold_toggle_and_cursor_vi_navigation(self, tmp_path: Path) -> None:
        repo = self._repo_with_three_files(tmp_path)

        async def _run() -> None:
            app = make_app(repo, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                dialog = await self._open_diff(app, pilot)
                assert dialog.region == app.screen.region
                assert dialog.cursor_row == 0
                rows_folded = dialog.row_count
                assert dialog.is_folded == (0, 1, 2)
                body = _diff_body(dialog)
                assert body.plain.splitlines()[0].startswith("▸ one.py")
                assert "folded" in body.plain.splitlines()[1]

                await pilot.press("enter")
                await pilot.pause()
                assert dialog.is_folded == (1, 2)
                assert dialog.row_count > rows_folded

                await pilot.press("enter")
                await pilot.pause()
                assert dialog.is_folded == (0, 1, 2)
                assert dialog.row_count == rows_folded

                await pilot.press("}")
                await pilot.pause()
                assert dialog.cursor_row == dialog._model.header_row_index(1)
                await pilot.press("}")
                await pilot.pause()
                assert dialog.cursor_row == dialog._model.header_row_index(2)
                await pilot.press("{")
                await pilot.pause()
                assert dialog.cursor_row == dialog._model.header_row_index(1)

                await pilot.press("G")
                await pilot.pause()
                assert dialog.cursor_row == dialog.row_count - 1
                await pilot.press("g")
                await pilot.press("g")
                await pilot.pause()
                assert dialog.cursor_row == 0

                await pilot.press("j")
                await pilot.press("j")
                await pilot.pause()
                assert dialog.cursor_row == 2
                await pilot.press("k")
                await pilot.pause()
                assert dialog.cursor_row == 1

                await pilot.press("q")
                await pilot.pause()
                assert list(app.query(DiffDialog)) == []
                assert app.query_one("#composer").query_one("#prompt-input").has_focus

        asyncio.run(_run())

    def test_half_page_and_cursor_scroll_keep_cursor_visible(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo)
        (repo / "tracked.py").write_text(
            "\n".join(f"alpha = {i}" for i in range(60)) + "\n", encoding="utf-8"
        )

        async def _run() -> None:
            app = make_app(repo, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                dialog = await self._open_diff(app, pilot)
                await pilot.press("enter")
                await pilot.pause()
                scroll = dialog.query_one("#info-dialog-scroll")
                assert scroll.max_scroll_y > 0

                await pilot.press("ctrl+d")
                await pilot.pause()
                assert dialog.cursor_row > 0
                await pilot.press("G")
                await pilot.pause()
                assert dialog.cursor_row == dialog.row_count - 1
                assert scroll.scroll_y > 0

        asyncio.run(_run())

    def test_enter_on_diff_line_does_not_fold(self, tmp_path: Path) -> None:
        repo = self._repo_with_three_files(tmp_path)

        async def _run() -> None:
            app = make_app(repo, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                dialog = await self._open_diff(app, pilot)
                await pilot.press("enter")
                await pilot.pause()
                await pilot.press("j")
                await pilot.pause()
                assert dialog.cursor_row == 1
                assert not dialog._model.rows[1].is_header
                rows_before = dialog.row_count
                await pilot.press("enter")
                await pilot.pause()
                assert dialog.is_folded == (1, 2)
                assert dialog.row_count == rows_before

        asyncio.run(_run())

    def test_click_header_folds_file(self, tmp_path: Path) -> None:
        repo = self._repo_with_three_files(tmp_path)

        async def _run() -> None:
            app = make_app(repo, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                dialog = await self._open_diff(app, pilot)
                header_row = dialog._model.header_row_index(1)
                assert header_row is not None
                body = dialog.query_one("#info-dialog-body")
                await pilot.click("#info-dialog-body", offset=(0, header_row))
                await pilot.pause()
                assert dialog.is_folded == (0, 2)
                assert dialog.cursor_row == header_row
                await pilot.click("#info-dialog-body", offset=(0, header_row))
                await pilot.pause()
                assert dialog.is_folded == (0, 1, 2)
                assert dialog.query_one("#info-dialog-body") is body

                await pilot.click("#info-dialog-hint")
                await pilot.pause()
                assert list(app.query(DiffDialog)) == []

        asyncio.run(_run())


class TestSessionDiffPilot:
    def test_diff_command_shows_tracked_and_session_created_and_clear_resets(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo)
        (repo / "preexisting.txt").write_text("leave me alone\n", encoding="utf-8")

        registry = ToolRegistry()
        registry.register(WriteTool())
        tool_call = SimpleNamespace(
            index=0,
            id="tc-write-1",
            function=SimpleNamespace(
                name="Write",
                arguments=json.dumps(
                    {"file_path": "session_created.py", "content": "value = 42\nprint(value)\n"}
                ),
            ),
        )
        client = FakeStreamClient(
            [
                [make_chunk(tool_calls=[tool_call], finish_reason="tool_calls")],
                [make_chunk(content="Created the file.", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                repo,
                client,
                permission_mode=PermissionMode.auto,
                registry=registry,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer")
                composer.post_message(composer.Submitted("create session_created.py"))
                await asyncio.sleep(0.15)
                await pilot.pause()

                assert app.session_created_files == ((repo / "session_created.py").resolve(),)
                (repo / "tracked.py").write_text("alpha = 1\nbeta = 22\n", encoding="utf-8")
                requests_before_diff = len(client.requests)

                await _submit_diff(pilot, composer)

                assert len(client.requests) == requests_before_diff
                dialog = app.query_one(DiffDialog)
                assert dialog.region == app.screen.region
                assert not composer.query_one("#prompt-input").has_focus
                assert "2 files changed (+3 -1)" in dialog.title_text
                assert _diff_body(dialog).plain == _folded_diff_text()
                await pilot.press("enter")
                await pilot.pause()
                styles = {span.style for span in _diff_body(dialog).spans}
                assert DIFF_ADD_STYLE in styles
                assert DIFF_DEL_STYLE in styles

                await pilot.press("escape")
                await pilot.pause()
                assert list(app.query(DiffDialog)) == []
                assert composer.query_one("#prompt-input").has_focus

                composer.post_message(composer.Submitted("/clear"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                assert app.session_created_files == ()

                await _submit_diff(pilot, composer)
                dialog = app.query_one(DiffDialog)
                assert "1 file changed (+1 -1)" in dialog.title_text
                assert "session_created.py" not in _diff_body(dialog).plain

        asyncio.run(_run())

    def test_diff_clean_repo_and_non_git_fallbacks(self, tmp_path: Path) -> None:
        clean_repo = tmp_path / "clean"
        _init_repo(clean_repo)

        async def _run_clean() -> None:
            app = make_app(clean_repo, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer")
                composer.post_message(composer.Submitted("/diff"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                dialog = app.query_one(DiffDialog)
                assert dialog.title_text == "Session diff"
                body = dialog.body_content
                assert isinstance(body, Text)
                assert body.plain == CLEAN_WORKSPACE_NOTICE

        asyncio.run(_run_clean())

        non_git = tmp_path / "non_git"
        non_git.mkdir()
        created = non_git / "created.txt"
        created.write_text("hello\n", encoding="utf-8")

        async def _run_non_git() -> None:
            app = make_app(non_git, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer")
                composer.post_message(composer.Submitted("/diff"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                dialog = app.query_one(DiffDialog)
                assert dialog.title_text == "Session diff"
                body = dialog.body_content
                assert isinstance(body, Text)
                assert body.plain == NOT_GIT_REPO_NOTICE

                app._event_controller.record_created_file(created.resolve())
                composer.post_message(composer.Submitted("/diff"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                dialog = app.query_one(DiffDialog)
                body = dialog.body_content
                assert isinstance(body, Text)
                body_text = body.plain
                assert body_text.startswith(f"{NOT_GIT_REPO_NOTICE}{SESSION_FILES_ONLY_SUFFIX}\n\n")
                assert "created.txt (+1 -0) [untracked]" in body_text

        asyncio.run(_run_non_git())

    def test_diff_missing_git_executable_shows_warning_notice(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _raise_missing(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(2, "No such file or directory", "git")

        monkeypatch.setattr(subprocess, "run", _raise_missing)

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer")
                composer.post_message(composer.Submitted("/diff"))
                await asyncio.sleep(0.1)
                await pilot.pause()
                dialog = app.query_one(DiffDialog)
                body = dialog.body_content
                assert isinstance(body, Text)
                assert body.plain == GIT_UNAVAILABLE_NOTICE
                assert body.spans[0].style == "yellow"

        asyncio.run(_run())
