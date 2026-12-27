import logging
from typing import TYPE_CHECKING

import pytest

from the_harness.prompt.instructions import load_instructions

if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestLoadInstructions:
    def test_global_and_ancestor_chain_outermost_to_innermost(self, tmp_path: Path) -> None:
        user_dir = tmp_path / "user-config"
        git_root = tmp_path / "repo"
        parent = git_root / "services"
        workspace = parent / "billing"
        workspace.mkdir(parents=True)

        global_file = _write(user_dir / "AGENTS.md", "GLOBAL RULE")
        root_file = _write(git_root / "AGENTS.md", "ROOT RULE")
        parent_file = _write(parent / "CLAUDE.md", "PARENT CLAUDE FALLBACK")
        ws_file = _write(workspace / "AGENTS.md", "BILLING RULE")

        loaded = load_instructions(
            workspace,
            git_root=git_root,
            resolve_git_root=False,
            user_config_dir=user_dir,
        )

        assert [f.resolved_path for f in loaded.files] == [
            global_file.resolve(),
            root_file.resolve(),
            parent_file.resolve(),
            ws_file.resolve(),
        ]
        assert [f.scope for f in loaded.files] == ["user", "project", "project", "project"]
        assert [f.content for f in loaded.files] == [
            "GLOBAL RULE",
            "ROOT RULE",
            "PARENT CLAUDE FALLBACK",
            "BILLING RULE",
        ]
        assert loaded.truncated is False
        assert loaded.omitted_paths == ()

    def test_non_git_workspace_does_not_walk_above_workspace_root(self, tmp_path: Path) -> None:
        user_dir = tmp_path / "user-config"
        parent = tmp_path / "parent"
        workspace = parent / "project"
        workspace.mkdir(parents=True)

        global_file = _write(user_dir / "CLAUDE.md", "GLOBAL CLAUDE")
        _write(parent / "AGENTS.md", "SHOULD NOT LOAD")
        ws_file = _write(workspace / "AGENTS.md", "PROJECT RULE")

        loaded = load_instructions(
            workspace,
            git_root=None,
            resolve_git_root=False,
            user_config_dir=user_dir,
        )

        assert [f.resolved_path for f in loaded.files] == [
            global_file.resolve(),
            ws_file.resolve(),
        ]

    def test_agents_md_suppresses_claude_md_in_same_directory(self, tmp_path: Path) -> None:
        user_dir = tmp_path / "user-config"
        workspace = tmp_path / "ws"
        _write(user_dir / "AGENTS.md", "USER AGENTS")
        _write(user_dir / "CLAUDE.md", "USER CLAUDE IGNORED")
        _write(workspace / "AGENTS.md", "WS AGENTS")
        _write(workspace / "CLAUDE.md", "WS CLAUDE IGNORED")

        loaded = load_instructions(
            workspace,
            git_root=None,
            resolve_git_root=False,
            user_config_dir=user_dir,
        )

        assert [f.content for f in loaded.files] == ["USER AGENTS", "WS AGENTS"]

    def test_empty_agents_md_does_not_fall_back_to_claude_md(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        _write(workspace / "AGENTS.md", "   \n\t  ")
        _write(workspace / "CLAUDE.md", "SHOULD NOT FALL BACK")

        loaded = load_instructions(
            workspace,
            git_root=None,
            resolve_git_root=False,
            include_user_global=False,
        )

        assert loaded.files == ()

    def test_deduplicates_symlinked_instruction_files(self, tmp_path: Path) -> None:
        user_dir = tmp_path / "user-config"
        git_root = tmp_path / "repo"
        child = git_root / "sub"
        user_dir.mkdir(parents=True)
        child.mkdir(parents=True)

        root_file = _write(git_root / "AGENTS.md", "SHARED RULE")
        (user_dir / "AGENTS.md").symlink_to(root_file)
        (child / "AGENTS.md").symlink_to(root_file)

        loaded = load_instructions(
            child,
            git_root=git_root,
            resolve_git_root=False,
            user_config_dir=user_dir,
        )

        assert len(loaded.files) == 1
        assert loaded.files[0].resolved_path == root_file.resolve()
        assert loaded.files[0].content == "SHARED RULE"

    def test_per_file_size_cap_truncates_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        workspace = tmp_path / "ws"
        _write(workspace / "AGENTS.md", "A" * 120)

        with caplog.at_level(logging.WARNING, logger="the_harness"):
            loaded = load_instructions(
                workspace,
                git_root=None,
                resolve_git_root=False,
                include_user_global=False,
                max_file_chars=50,
                max_total_chars=200,
            )

        assert loaded.truncated is True
        assert len(loaded.files) == 1
        assert loaded.files[0].truncated is True
        assert "A" * 50 in loaded.files[0].content
        assert "A" * 51 not in loaded.files[0].content
        assert "exceeded per-file limit of 50 characters" in loaded.files[0].content
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    def test_total_size_cap_truncates_and_omits_later_files(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        user_dir = tmp_path / "user-config"
        git_root = tmp_path / "repo"
        child = git_root / "child"
        _write(user_dir / "AGENTS.md", "U" * 40)
        _write(git_root / "AGENTS.md", "R" * 40)
        child_file = _write(child / "AGENTS.md", "C" * 40)

        with caplog.at_level(logging.WARNING, logger="the_harness"):
            loaded = load_instructions(
                child,
                git_root=git_root,
                resolve_git_root=False,
                user_config_dir=user_dir,
                max_file_chars=100,
                max_total_chars=60,
            )

        assert loaded.truncated is True
        assert len(loaded.files) == 2
        assert loaded.files[0].content == "U" * 40
        assert loaded.files[0].truncated is False
        assert loaded.files[1].truncated is True
        assert "R" * 20 in loaded.files[1].content
        assert "R" * 21 not in loaded.files[1].content
        assert "combined instructions reached total limit of 60 characters" in (
            loaded.files[1].content
        )
        assert loaded.omitted_paths == (child_file,)
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) >= 2

    def test_rejects_non_positive_limits(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="max_file_chars"):
            load_instructions(tmp_path, max_file_chars=0)
        with pytest.raises(ValueError, match="max_total_chars"):
            load_instructions(tmp_path, max_total_chars=-1)
