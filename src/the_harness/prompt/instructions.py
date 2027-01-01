from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from the_harness.utils.git import resolve_effective_git_root

if TYPE_CHECKING:
    from collections.abc import Sequence

INSTRUCTION_FILENAMES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
DEFAULT_MAX_FILE_CHARS = 16_000
DEFAULT_MAX_TOTAL_CHARS = 32_000
USER_INSTRUCTIONS_SUBDIR = Path(".config") / "the-harness"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InstructionFile:
    """Single instruction file loaded for the session system prompt."""

    path: Path
    resolved_path: Path
    scope: Literal["user", "project"]
    content: str
    truncated: bool = False


@dataclass(frozen=True)
class LoadedInstructions:
    """Collection of hierarchically discovered instruction files and truncation metadata."""

    files: tuple[InstructionFile, ...] = ()
    truncated: bool = False
    omitted_paths: tuple[Path, ...] = ()
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS


@dataclass(frozen=True)
class _InstructionLimits:
    max_file_chars: int
    max_total_chars: int


@dataclass(frozen=True)
class _CandidateFile:
    path: Path
    resolved: Path
    scope: Literal["user", "project"]


def default_user_instructions_dir() -> Path:
    """Return the default user-global instructions directory."""
    return Path.home() / USER_INSTRUCTIONS_SUBDIR


def load_instructions(  # noqa: PLR0913
    workspace_root: Path | None = None,
    *,
    git_root: Path | None = None,
    resolve_git_root: bool = True,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
    extra_files: Sequence[Path] = (),
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> LoadedInstructions:
    """Discover and load instruction files in outermost-to-innermost precedence order."""
    _validate_limits(max_file_chars, max_total_chars)
    resolved_workspace = (workspace_root or Path.cwd()).resolve()
    effective_git_root = resolve_effective_git_root(
        resolved_workspace, git_root=git_root, resolve_git_root=resolve_git_root
    )
    candidates = _candidate_entries(
        resolved_workspace,
        effective_git_root,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
        extra_files=extra_files,
    )
    limits = _InstructionLimits(max_file_chars=max_file_chars, max_total_chars=max_total_chars)
    return _load_candidates(candidates, limits)


def _validate_limits(max_file_chars: int, max_total_chars: int) -> None:
    if max_file_chars <= 0:
        raise ValueError(f"max_file_chars must be positive, got {max_file_chars}")
    if max_total_chars <= 0:
        raise ValueError(f"max_total_chars must be positive, got {max_total_chars}")


def _candidate_entries(
    workspace_root: Path,
    git_root: Path | None,
    *,
    user_config_dir: Path | None,
    include_user_global: bool,
    extra_files: Sequence[Path],
) -> list[tuple[Path, Literal["user", "project"], bool]]:
    candidates: list[tuple[Path, Literal["user", "project"], bool]] = []
    if include_user_global:
        global_dir = (
            user_config_dir if user_config_dir is not None else default_user_instructions_dir()
        )
        candidates.append((global_dir, "user", False))
    candidates.extend((path, "project", True) for path in extra_files)
    candidates.extend(
        (directory, "project", False)
        for directory in _project_directory_chain(workspace_root, git_root)
    )
    return candidates


def _project_directory_chain(workspace_root: Path, git_root: Path | None) -> list[Path]:
    if git_root is None:
        return [workspace_root]
    if not workspace_root.is_relative_to(git_root):
        logger.warning(
            "Git root %s is not an ancestor of workspace %s; using workspace root only",
            git_root,
            workspace_root,
        )
        return [workspace_root]
    chain = [git_root]
    current = git_root
    for part in workspace_root.relative_to(git_root).parts:
        current = current / part
        chain.append(current)
    return chain


def _load_candidates(
    candidates: list[tuple[Path, Literal["user", "project"], bool]],
    limits: _InstructionLimits,
) -> LoadedInstructions:
    seen: set[Path] = set()
    loaded: list[InstructionFile] = []
    omitted_paths: list[Path] = []
    used_chars = 0
    any_truncated = False

    for target, scope, is_file in candidates:
        entry, omitted_path, used_chars, file_truncated = _load_single_candidate(
            target,
            scope,
            seen,
            is_file=is_file,
            used_chars=used_chars,
            limits=limits,
        )
        any_truncated = any_truncated or file_truncated or omitted_path is not None
        if omitted_path is not None:
            omitted_paths.append(omitted_path)
        elif entry is not None:
            loaded.append(entry)

    return LoadedInstructions(
        files=tuple(loaded),
        truncated=any_truncated,
        omitted_paths=tuple(omitted_paths),
        max_file_chars=limits.max_file_chars,
        max_total_chars=limits.max_total_chars,
    )


def _load_single_candidate(  # noqa: PLR0913
    target: Path,
    scope: Literal["user", "project"],
    seen: set[Path],
    *,
    is_file: bool,
    used_chars: int,
    limits: _InstructionLimits,
) -> tuple[InstructionFile | None, Path | None, int, bool]:
    path = (target if target.is_file() else None) if is_file else _select_instruction_file(target)
    if path is None:
        return None, None, used_chars, False
    resolved = path.resolve()
    if resolved in seen:
        logger.debug("Skipping duplicate instruction file %s (resolved to %s)", path, resolved)
        return None, None, used_chars, False
    seen.add(resolved)
    raw = _read_bounded_text(path, limits.max_file_chars)
    if raw is None or not raw.strip():
        return None, None, used_chars, False
    candidate = _CandidateFile(path=path, resolved=resolved, scope=scope)
    entry, new_used, was_omitted, file_truncated = _apply_limits(
        candidate,
        raw,
        used_chars=used_chars,
        limits=limits,
    )
    return entry, (path if was_omitted else None), new_used, file_truncated


def _select_instruction_file(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    for filename in INSTRUCTION_FILENAMES:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def _read_bounded_text(path: Path, max_file_chars: int) -> str | None:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return handle.read(max_file_chars + 1)
    except OSError as exc:
        logger.warning("Failed to read instruction file %s: %s", path, exc)
        return None


def _apply_limits(
    candidate: _CandidateFile,
    raw: str,
    *,
    used_chars: int,
    limits: _InstructionLimits,
) -> tuple[InstructionFile | None, int, bool, bool]:
    file_truncated = len(raw) > limits.max_file_chars
    content = raw[: limits.max_file_chars].rstrip() if file_truncated else raw.strip()
    if file_truncated:
        logger.warning(
            "Truncated instruction file %s to %d characters",
            candidate.path,
            limits.max_file_chars,
        )

    remaining = limits.max_total_chars - used_chars
    if remaining <= 0:
        logger.warning(
            "Omitted instruction file %s: combined instructions reached limit of %d characters",
            candidate.path,
            limits.max_total_chars,
        )
        return None, used_chars, True, True

    if len(content) > remaining:
        entry = _truncate_to_total_cap(candidate, content, remaining, limits.max_total_chars)
        return entry, limits.max_total_chars, False, True

    new_used = used_chars + len(content)
    if file_truncated:
        content = (
            f"{content}\n\n"
            f"[Truncated: instruction file exceeded per-file limit of "
            f"{limits.max_file_chars} characters]"
        )
    entry = InstructionFile(
        candidate.path, candidate.resolved, candidate.scope, content, truncated=file_truncated
    )
    return entry, new_used, False, file_truncated


def _truncate_to_total_cap(
    candidate: _CandidateFile,
    content: str,
    remaining: int,
    max_total_chars: int,
) -> InstructionFile:
    logger.warning(
        "Truncated instruction file %s to %d remaining characters (total limit %d)",
        candidate.path,
        remaining,
        max_total_chars,
    )
    truncated = (
        f"{content[:remaining].rstrip()}\n\n"
        f"[Truncated: combined instructions reached total limit of {max_total_chars} characters]"
    )
    return InstructionFile(
        candidate.path, candidate.resolved, candidate.scope, truncated, truncated=True
    )
