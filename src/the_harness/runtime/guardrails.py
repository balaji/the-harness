from __future__ import annotations

import fnmatch
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.utils.files import is_sensitive_path, resolve_tool_path

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.tools.protocol import ToolContext

_TOOL_PATH_ARGS: dict[str, tuple[str, ...]] = {
    "Read": ("file_path",),
    "Write": ("file_path",),
    "Edit": ("file_path",),
    "Glob": ("path",),
    "Grep": ("path",),
    "LSP": ("filePath",),
    "Bash": ("cwd",),
}
_DEFAULT_ROOT_PATH_TOOLS: frozenset[str] = frozenset({"Glob", "Grep"})
_SHELL_CHAIN_OPERATORS: frozenset[str] = frozenset(
    {";", "&&", "||", "|", "&", ">", ">>", "<", "<<", "(", ")"}
)
_SHELL_OPERATOR_CHARS: frozenset[str] = frozenset({";", "|", "&", ">", "<"})


@dataclass(frozen=True)
class PathInspection:
    """Resolved path classification for a single tool invocation."""

    resolved_paths: tuple[Path, ...]
    external_paths: tuple[Path, ...]
    sensitive_paths: tuple[Path, ...]
    all_allowed_read_paths: bool


def inspect_tool_paths(
    tool_name: str,
    args: dict[str, Any],
    ctx: ToolContext,
) -> PathInspection:
    """Resolve and classify path arguments for ``tool_name`` against ``ctx``."""
    resolved_root = ctx.workspace_root.resolve()
    resolved = _collect_resolved_paths(tool_name, args, resolved_root)
    external_paths = tuple(p for p in resolved if not p.is_relative_to(resolved_root))
    sensitive_paths = tuple(p for p in resolved if is_sensitive_path(p))
    allowed_resolved = {p.resolve() for p in ctx.allowed_read_paths}
    all_allowed_read = bool(external_paths) and all(p in allowed_resolved for p in external_paths)
    return PathInspection(
        resolved_paths=resolved,
        external_paths=external_paths,
        sensitive_paths=sensitive_paths,
        all_allowed_read_paths=all_allowed_read,
    )


def compute_session_scope(
    tool_name: str,
    args: dict[str, Any],
    inspection: PathInspection,
) -> str | None:
    """Compute a session-grant cache key, or ``None`` if caching is disallowed."""
    if inspection.sensitive_paths:
        return None
    if tool_name == "Bash":
        return _bash_session_scope(args.get("command"))
    if inspection.external_paths:
        target = inspection.external_paths[0]
        scope_dir = target if target.is_dir() else target.parent
        return f"{tool_name}:external:{scope_dir}"
    return tool_name


def _collect_resolved_paths(
    tool_name: str,
    args: dict[str, Any],
    resolved_root: Path,
) -> tuple[Path, ...]:
    arg_names = _TOOL_PATH_ARGS.get(tool_name, ())
    seen: set[Path] = set()
    resolved: list[Path] = []
    for key in arg_names:
        raw = args.get(key)
        if isinstance(raw, str) and raw.strip():
            path = resolve_tool_path(raw, resolved_root)
            if path not in seen:
                seen.add(path)
                resolved.append(path)
    if not resolved and tool_name in _DEFAULT_ROOT_PATH_TOOLS and args.get("path") is None:
        return (resolved_root,)
    return tuple(resolved)


def _bash_session_scope(raw_command: Any) -> str | None:
    command = raw_command.strip() if isinstance(raw_command, str) else ""
    if not command:
        return None
    if "\n" in command or "`" in command or "$(" in command:
        return f"Bash:exact:{command}"
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = False
        tokens = list(lexer)
    except ValueError:
        return f"Bash:exact:{command}"
    if not tokens:
        return None
    if _has_shell_operator(tokens) or "=" in tokens[0]:
        return f"Bash:exact:{command}"
    return f"Bash:{tokens[0]}"


def _has_shell_operator(tokens: list[str]) -> bool:
    for token in tokens:
        if token in _SHELL_CHAIN_OPERATORS:
            return True
        if token and all(ch in _SHELL_OPERATOR_CHARS for ch in token):
            return True
    return False


def match_deny_commands(command: str, deny_rules: tuple[str, ...]) -> str | None:
    """Return the first deny prefix matching any chained segment of ``command``."""
    if not deny_rules:
        return None
    for segment in _command_segments(command):
        if segment is None:
            return None
        for rule in deny_rules:
            if _matches_prefix(segment, rule):
                return rule
    return None


def match_allow_command(command: str, allow_rules: tuple[str, ...]) -> str | None:
    """Return the first allow prefix matching an unchained ``command``."""
    if not allow_rules:
        return None
    segments = _command_segments(command)
    if len(segments) != 1 or segments[0] is None:
        return None
    for rule in allow_rules:
        if _matches_prefix(segments[0], rule):
            return rule
    return None


def match_path_rules(paths: tuple[Path, ...], globs: tuple[str, ...]) -> str | None:
    """Return the first glob matching any resolved path, or ``None``."""
    for path in paths:
        for pattern in globs:
            if fnmatch.fnmatch(str(path), pattern):
                return pattern
    return None


def _command_segments(command: str) -> list[str | None]:
    if "\n" in command or "`" in command or "$(" in command:
        return [None]
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = False
        tokens = list(lexer)
    except ValueError:
        return [None]
    segments: list[str | None] = []
    current: list[str] = []
    for token in tokens:
        if token in _SHELL_CHAIN_OPERATORS or (
            token and all(c in _SHELL_OPERATOR_CHARS for c in token)
        ):
            segments.append(" ".join(current) if current else None)
            current = []
        else:
            current.append(token)
    segments.append(" ".join(current) if current else None)
    return segments


def _matches_prefix(segment: str, rule: str) -> bool:
    try:
        rule_tokens = shlex.split(rule)
        segment_tokens = shlex.split(segment)
    except ValueError:
        return False
    if not rule_tokens or len(segment_tokens) < len(rule_tokens):
        return False
    return segment_tokens[: len(rule_tokens)] == rule_tokens
