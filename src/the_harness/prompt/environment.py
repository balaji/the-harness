from __future__ import annotations

import logging
import os
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

GIT_COMMAND_TIMEOUT_SECONDS = 5.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkspaceEnvironment:
    """Session-scoped metadata describing the host and active workspace."""

    os_info: str
    shell: str
    workspace_root: Path
    git_root: Path | None = None
    git_branch: str | None = None
    git_dirty: bool | None = None


def find_git_root(workspace_root: Path, *, git_executable: str = "git") -> Path | None:
    """Return the canonical git repository root containing ``workspace_root``, if any."""
    resolved = workspace_root.resolve()
    result = _run_git(
        resolved,
        ("rev-parse", "--show-toplevel"),
        git_executable=git_executable,
        debug_on_not_repo=True,
    )
    if result is None or result.returncode != 0:
        return None
    output = result.stdout.strip()
    if not output:
        return None
    return Path(output).resolve()


def collect_workspace_environment(
    workspace_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    git_executable: str = "git",
) -> WorkspaceEnvironment:
    """Capture OS, shell, canonical workspace root, and optional git status metadata."""
    resolved_root = (workspace_root or Path.cwd()).resolve()
    source_env = os.environ if env is None else env
    git_root = find_git_root(resolved_root, git_executable=git_executable)
    git_branch: str | None = None
    git_dirty: bool | None = None
    if git_root is not None:
        git_branch = _detect_git_branch(resolved_root, git_executable)
        git_dirty = _detect_git_dirty(resolved_root, git_executable)
    return WorkspaceEnvironment(
        os_info=_detect_os_info(),
        shell=_detect_shell(source_env),
        workspace_root=resolved_root,
        git_root=git_root,
        git_branch=git_branch,
        git_dirty=git_dirty,
    )


def _detect_os_info() -> str:
    system = platform.system().strip()
    release = platform.release().strip()
    machine = platform.machine().strip()
    base = " ".join(part for part in (system, release) if part)
    if base and machine:
        return f"{base} ({machine})"
    return base or machine or "unknown"


def _detect_shell(env: Mapping[str, str]) -> str:
    for key in ("SHELL", "COMSPEC"):
        value = env.get(key, "").strip()
        if value:
            return value
    return "unknown"


def _detect_git_branch(workspace_root: Path, git_executable: str) -> str | None:
    symbolic = _run_git(
        workspace_root,
        ("symbolic-ref", "--quiet", "--short", "HEAD"),
        git_executable=git_executable,
        warn_on_error=False,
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


def _detect_git_dirty(workspace_root: Path, git_executable: str) -> bool | None:
    result = _run_git(
        workspace_root,
        ("status", "--porcelain"),
        git_executable=git_executable,
    )
    if result is None or result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def _run_git(
    cwd: Path,
    args: tuple[str, ...],
    *,
    git_executable: str = "git",
    debug_on_not_repo: bool = False,
    warn_on_error: bool = True,
) -> subprocess.CompletedProcess[str] | None:
    command = [git_executable, *args]
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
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
        _log_git_exit(command, cwd, result, debug_on_not_repo, warn_on_error)
    return result


def _log_git_exit(
    command: list[str],
    cwd: Path,
    result: subprocess.CompletedProcess[str],
    debug_on_not_repo: bool,
    warn_on_error: bool,
) -> None:
    stderr = result.stderr.strip()
    if debug_on_not_repo and "not a git repository" in stderr.lower():
        logger.debug("Directory %s is not inside a git repository", cwd)
    elif warn_on_error:
        logger.warning(
            "Git command %r exited %d in %s: %s", command, result.returncode, cwd, stderr
        )
