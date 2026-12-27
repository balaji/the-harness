from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from the_harness.utils.git import detect_git_branch, detect_git_dirty, find_git_root

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class WorkspaceEnvironment:
    """Session-scoped metadata describing the host and active workspace."""

    os_info: str
    shell: str
    workspace_root: Path
    git_root: Path | None = None
    git_branch: str | None = None
    git_dirty: bool | None = None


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
        git_branch = detect_git_branch(resolved_root, git_executable=git_executable)
        git_dirty = detect_git_dirty(resolved_root, git_executable=git_executable)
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
