from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from the_harness.utils.files import resolve_tool_path

if TYPE_CHECKING:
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
_EXEMPT_ENV_NAMES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})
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


def is_sensitive_path(resolved_path: Path) -> bool:
    """Return ``True`` when ``resolved_path`` matches a protected secret path."""
    # Compute dynamically so runtime HOME changes and OS symlinks resolve accurately.
    ssh_dir = (Path.home() / ".ssh").resolve()
    if resolved_path.is_relative_to(ssh_dir):
        return True
    name = resolved_path.name.lower()
    if name in _EXEMPT_ENV_NAMES:
        return False
    return name == ".env" or name.startswith(".env.") or name.endswith((".pem", ".key"))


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
