from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

_GitErrorMode = Literal["warn", "debug_not_repo", "silent"]

GIT_COMMAND_TIMEOUT_SECONDS = 5.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GitDiffResult:
    """Outcome of collecting uncommitted git diffs for a workspace."""

    git_root: Path | None
    diff_text: str
    git_available: bool = True
    error: str | None = None


def resolve_effective_git_root(
    workspace_root: Path,
    *,
    git_root: Path | None,
    resolve_git_root: bool,
) -> Path | None:
    """Return the resolved git root override, discover it when requested, or return ``None``."""
    if git_root is not None:
        return git_root.resolve()
    if resolve_git_root:
        return find_git_root(workspace_root)
    return None


def find_git_root(workspace_root: Path, *, git_executable: str = "git") -> Path | None:
    """Return the canonical git repository root containing ``workspace_root``, if any."""
    resolved = workspace_root.resolve()
    result = _run_git(
        resolved,
        ("rev-parse", "--show-toplevel"),
        git_executable=git_executable,
        error_mode="debug_not_repo",
    )
    if result is None or result.returncode != 0:
        return None
    output = result.stdout.strip()
    if not output:
        return None
    return Path(output).resolve()


def detect_git_branch(workspace_root: Path, *, git_executable: str = "git") -> str | None:
    """Return the active branch name, or ``detached@<short-sha>`` when HEAD is detached."""
    symbolic = _run_git(
        workspace_root,
        ("symbolic-ref", "--quiet", "--short", "HEAD"),
        git_executable=git_executable,
        error_mode="silent",
    )
    if symbolic is not None and symbolic.returncode == 0:
        branch = symbolic.stdout.strip()
        if branch:
            return branch
    detached = _run_git(
        workspace_root,
        ("rev-parse", "--short", "HEAD"),
        git_executable=git_executable,
    )
    if detached is not None and detached.returncode == 0:
        sha = detached.stdout.strip()
        if sha:
            return f"detached@{sha}"
    return None


def detect_git_dirty(workspace_root: Path, *, git_executable: str = "git") -> bool | None:
    """Return whether ``workspace_root`` has uncommitted changes, or ``None`` on error."""
    result = _run_git(
        workspace_root,
        ("status", "--porcelain"),
        git_executable=git_executable,
    )
    if result is None or result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def collect_git_diff(workspace_root: Path, *, git_executable: str = "git") -> GitDiffResult:
    """Collect uncommitted staged and unstaged git diffs for ``workspace_root``."""
    resolved = workspace_root.resolve()
    root_result = _run_git(
        resolved,
        ("rev-parse", "--show-toplevel"),
        git_executable=git_executable,
        error_mode="debug_not_repo",
    )
    if root_result is None:
        return GitDiffResult(
            git_root=None, diff_text="", git_available=False, error="git is unavailable"
        )
    output = root_result.stdout.strip()
    if root_result.returncode != 0 or not output:
        return GitDiffResult(git_root=None, diff_text="", git_available=True, error=None)
    git_root = Path(output).resolve()
    base_args = _resolve_diff_base_args(git_root, git_executable=git_executable)
    if base_args is None:
        return GitDiffResult(
            git_root=git_root,
            diff_text="",
            git_available=False,
            error="git is unavailable",
        )
    diff_res = _run_git(
        git_root,
        ("-c", "core.quotePath=false", "diff", "--no-color", "--no-ext-diff", *base_args),
        git_executable=git_executable,
    )
    if diff_res is None:
        return GitDiffResult(
            git_root=git_root,
            diff_text="",
            git_available=False,
            error="git diff failed or timed out",
        )
    if diff_res.returncode != 0:
        error = diff_res.stderr.strip() or f"git diff exited {diff_res.returncode}"
        return GitDiffResult(git_root=git_root, diff_text="", git_available=True, error=error)
    return GitDiffResult(
        git_root=git_root, diff_text=diff_res.stdout, git_available=True, error=None
    )


def list_tracked_paths(
    git_root: Path,
    paths: Sequence[Path],
    *,
    git_executable: str = "git",
) -> set[Path] | None:
    """Return the subset of ``paths`` tracked in the git index, or ``None`` on error."""
    root = git_root.resolve()
    rel_paths: list[str] = []
    for path in paths:
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            rel_paths.append(resolved.relative_to(root).as_posix())
    if not rel_paths:
        return set()
    result = _run_git(
        root,
        ("ls-files", "-z", "--", *rel_paths),
        git_executable=git_executable,
    )
    if result is None or result.returncode != 0:
        return None
    return {(root / entry).resolve() for entry in result.stdout.split("\0") if entry}


def _resolve_diff_base_args(
    git_root: Path,
    *,
    git_executable: str = "git",
) -> tuple[str, ...] | None:
    head_res = _run_git(
        git_root,
        ("rev-parse", "--verify", "--quiet", "HEAD"),
        git_executable=git_executable,
        error_mode="silent",
    )
    if head_res is None:
        return None
    if head_res.returncode == 0:
        return ("HEAD",)
    empty_tree = _run_git(
        git_root,
        ("hash-object", "-t", "tree", "--stdin"),
        git_executable=git_executable,
        stdin_text="",
    )
    if empty_tree is None:
        return None
    tree_sha = empty_tree.stdout.strip()
    if empty_tree.returncode == 0 and tree_sha:
        return (tree_sha,)
    return ("--cached",)


def _run_git(
    cwd: Path,
    args: tuple[str, ...],
    *,
    git_executable: str = "git",
    error_mode: _GitErrorMode = "warn",
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str] | None:
    command = [git_executable, *args]
    try:
        result = subprocess.run(  # noqa: S603
            command,
            cwd=cwd,
            input=stdin_text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        logger.warning(
            "Git executable %r not found while inspecting %s: %s",
            git_executable,
            cwd,
            exc,
        )
        return None
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Git command %r failed in %s: %s", command, cwd, exc)
        return None
    if result.returncode != 0:
        _log_git_exit(command, cwd, result, error_mode=error_mode)
    return result


def _log_git_exit(
    command: list[str],
    cwd: Path,
    result: subprocess.CompletedProcess[str],
    *,
    error_mode: _GitErrorMode,
) -> None:
    stderr = result.stderr.strip()
    if error_mode == "debug_not_repo" and "not a git repository" in stderr.lower():
        logger.debug("Directory %s is not inside a git repository", cwd)
    elif error_mode != "silent":
        logger.warning(
            "Git command %r exited %d in %s: %s", command, result.returncode, cwd, stderr
        )
