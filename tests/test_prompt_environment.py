import logging
import subprocess
from typing import TYPE_CHECKING

from the_harness.prompt.environment import collect_workspace_environment, find_git_root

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
        (path / "README.md").write_text("hello\n", encoding="utf-8")
        _git(path, "add", "README.md")
        _git(path, "commit", "-m", "initial commit")


class TestWorkspaceEnvironment:
    def test_non_git_directory_omits_git_metadata_without_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="the_harness"):
            env = collect_workspace_environment(tmp_path, env={"SHELL": "/bin/zsh"})

        assert env.workspace_root == tmp_path.resolve()
        assert env.os_info
        assert env.shell == "/bin/zsh"
        assert env.git_root is None
        assert env.git_branch is None
        assert env.git_dirty is None
        assert caplog.records == []

    def test_missing_git_executable_warns_and_omits_git_metadata(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _raise_missing(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(2, "No such file or directory", "git")

        monkeypatch.setattr(subprocess, "run", _raise_missing)
        with caplog.at_level(logging.WARNING, logger="the_harness"):
            env = collect_workspace_environment(
                tmp_path,
                env={"SHELL": "/bin/bash"},
                git_executable="definitely-nonexistent-git-binary-12345",
            )

        assert env.git_root is None
        assert env.git_branch is None
        assert env.git_dirty is None
        assert any(
            record.levelno == logging.WARNING and "not found" in record.getMessage()
            for record in caplog.records
        )

    def test_unborn_branch_is_detected(self, tmp_path: Path) -> None:
        repo = tmp_path / "unborn"
        _init_repo(repo, branch="feature/unborn", commit=False)

        env = collect_workspace_environment(repo, env={})

        assert env.git_root == repo.resolve()
        assert env.git_branch == "feature/unborn"
        assert env.git_dirty is False
        assert env.shell == "unknown"

    def test_committed_clean_and_dirty_repo(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        _init_repo(repo, branch="feature/test", commit=True)

        clean_env = collect_workspace_environment(repo)
        assert clean_env.git_root == repo.resolve()
        assert clean_env.git_branch == "feature/test"
        assert clean_env.git_dirty is False

        (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        dirty_env = collect_workspace_environment(repo)
        assert dirty_env.git_branch == "feature/test"
        assert dirty_env.git_dirty is True

    def test_detached_head_reports_short_sha(self, tmp_path: Path) -> None:
        repo = tmp_path / "detached"
        _init_repo(repo, branch="main", commit=True)
        sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
        _git(repo, "checkout", "--detach", "HEAD")

        env = collect_workspace_environment(repo)

        assert env.git_branch == f"detached@{sha}"
        assert env.git_dirty is False

    def test_canonicalizes_symlink_workspace_root(self, tmp_path: Path) -> None:
        real_repo = tmp_path / "real-repo"
        _init_repo(real_repo, branch="main", commit=True)
        link = tmp_path / "link-repo"
        link.symlink_to(real_repo)

        assert find_git_root(link) == real_repo.resolve()
        env = collect_workspace_environment(link)
        assert env.workspace_root == real_repo.resolve()
        assert env.git_root == real_repo.resolve()

    def test_shell_falls_back_to_comspec(self, tmp_path: Path) -> None:
        env = collect_workspace_environment(tmp_path, env={"COMSPEC": "cmd.exe"})
        assert env.shell == "cmd.exe"
