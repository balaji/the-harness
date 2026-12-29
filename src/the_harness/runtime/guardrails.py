from __future__ import annotations

import fnmatch
import re
import shlex
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from the_harness.utils.files import is_sensitive_path, resolve_tool_path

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
_EXTERNAL_NETWORK_TOOLS: frozenset[str] = frozenset({"WebFetch", "WebSearch"})
_SHELL_CHAIN_OPERATORS: frozenset[str] = frozenset(
    {";", "&&", "||", "|", "&", ">", ">>", "<", "<<", "(", ")"}
)
_SHELL_OPERATOR_CHARS: frozenset[str] = frozenset({";", "|", "&", ">", "<"})
_SHELL_PUNCTUATION_CHARS = "();<>|&\n\r"
_DENY_SEPARATORS: frozenset[str] = _SHELL_CHAIN_OPERATORS | {"{", "}", "\n", "\r"}
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_DENY_FALLBACK_SPLIT_RE = re.compile(r"[;\n\r|&()<>]+")
_GLOB_META_RE = re.compile(r"[*?\[]")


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


def is_external_network_tool(tool_name: str) -> bool:
    """Return ``True`` when ``tool_name`` performs external network requests."""
    return tool_name in _EXTERNAL_NETWORK_TOOLS


def is_mcp_tool(tool_name: str) -> bool:
    """Return ``True`` when ``tool_name`` is a namespaced external MCP tool."""
    return tool_name.startswith("mcp__")


def match_tool_rules(tool_name: str, patterns: tuple[str, ...]) -> str | None:
    """Return the first glob pattern matching ``tool_name``, or ``None``."""
    for pattern in patterns:
        if pattern and fnmatch.fnmatchcase(tool_name, pattern):
            return pattern
    return None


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
    if tool_name == "WebFetch":
        return _web_fetch_session_scope(args.get("url"))
    if tool_name == "WebSearch":
        return "WebSearch"
    if inspection.external_paths:
        target = inspection.external_paths[0]
        scope_dir = target if target.is_dir() else target.parent
        return f"{tool_name}:external:{scope_dir}"
    return tool_name


def match_deny_commands(command: str, deny_rules: tuple[str, ...]) -> str | None:
    """Return the first deny prefix matching any command segment or substitution."""
    if not deny_rules:
        return None
    for segment in _extract_deny_segments(command):
        for rule in deny_rules:
            if _tokens_match_prefix(segment, rule):
                return rule
    return None


def match_allow_command(command: str, allow_rules: tuple[str, ...]) -> str | None:
    """Return the first allow prefix matching an unchained ``command``."""
    if not allow_rules or "\n" in command or "\r" in command or "`" in command or "$(" in command:
        return None
    try:
        tokens = _tokenize_shell(command)
    except ValueError:
        return None
    if not tokens or _has_shell_operator(tokens) or tokens[0] in {"{", "}"} or "=" in tokens[0]:
        return None
    for rule in allow_rules:
        if _tokens_match_prefix(tokens, rule):
            return rule
    return None


def match_path_rules(
    paths: tuple[Path, ...],
    globs: tuple[str, ...],
    *,
    workspace_root: Path | None = None,
) -> str | None:
    """Return the first glob matching any resolved path, or ``None``."""
    if not paths or not globs:
        return None
    resolved_root = workspace_root.resolve() if workspace_root is not None else None
    for pattern in globs:
        if not pattern:
            continue
        norm_pat = _normalize_glob_pattern(pattern)
        patterns = (
            (norm_pat, norm_pat[:-3])
            if norm_pat.endswith("/**") and len(norm_pat) > 3
            else (norm_pat,)
        )
        is_abs = norm_pat.startswith("/")
        for path in paths:
            candidates = _path_candidates(path, resolved_root, is_abs=is_abs)
            if any(cand.full_match(p) for cand in candidates for p in patterns):
                return pattern
    return None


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


def _web_fetch_session_scope(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return None
    return f"WebFetch:host:{hostname}"


def _bash_session_scope(raw_command: Any) -> str | None:
    command = raw_command.strip() if isinstance(raw_command, str) else ""
    if not command:
        return None
    if "\n" in command or "\r" in command or "`" in command or "$(" in command:
        return f"Bash:exact:{command}"
    try:
        tokens = _tokenize_shell(command)
    except ValueError:
        return f"Bash:exact:{command}"
    if not tokens:
        return None
    if _has_shell_operator(tokens) or tokens[0] in {"{", "}"} or "=" in tokens[0]:
        return f"Bash:exact:{command}"
    return f"Bash:{tokens[0]}"


def _tokenize_shell(chunk: str) -> list[str]:
    lexer = shlex.shlex(chunk, posix=True, punctuation_chars=_SHELL_PUNCTUATION_CHARS)
    lexer.whitespace = " \t"
    lexer.whitespace_split = True
    return list(lexer)


def _is_shell_operator(token: str) -> bool:
    return token in _DENY_SEPARATORS or (
        bool(token) and all(ch in _SHELL_OPERATOR_CHARS for ch in token)
    )


def _has_shell_operator(tokens: list[str]) -> bool:
    return any(
        token in _SHELL_CHAIN_OPERATORS
        or (token and all(ch in _SHELL_OPERATOR_CHARS for ch in token))
        for token in tokens
    )


def _extract_deny_segments(command: str) -> list[list[str]]:
    chunks = [command, *_extract_substitutions(command)]
    segments: list[list[str]] = []
    for chunk in chunks:
        try:
            tokens = _tokenize_shell(chunk)
        except ValueError:
            for piece in _DENY_FALLBACK_SPLIT_RE.split(chunk):
                stripped = _strip_env_prefixes(piece.split())
                if stripped:
                    segments.append(stripped)
            continue
        segments.extend(_split_tokens_into_segments(tokens))
    return segments


def _split_tokens_into_segments(tokens: list[str]) -> list[list[str]]:
    segments: list[list[str]] = []
    current: list[str] = []
    for token in (*tokens, ";"):
        if _is_shell_operator(token):
            stripped = _strip_env_prefixes(current)
            if stripped:
                segments.append(stripped)
            current = []
        else:
            current.append(token)
    return segments


def _strip_env_prefixes(tokens: list[str]) -> list[str]:
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    return tokens[idx:]


def _extract_substitutions(text: str) -> list[str]:
    found: list[str] = []
    queue = [text]
    while queue:
        for body in _scan_substitutions(queue.pop(0)):
            found.append(body)
            queue.append(body)
    return found


def _scan_substitutions(text: str) -> list[str]:
    bodies: list[str] = []
    in_single = in_double = False
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if ch == "\\" and not in_single and idx + 1 < len(text):
            idx += 2
            continue
        in_single, in_double = _update_quotes(ch, in_single=in_single, in_double=in_double)
        if not in_single and text.startswith("$(", idx):
            end = _find_matching_paren(text, idx + 2)
            bodies.append(text[idx + 2 : end])
            idx = end + 1
            continue
        if not in_single and ch == "`":
            end = _find_closing_backtick(text, idx + 1)
            bodies.append(text[idx + 1 : end])
            idx = end + 1
            continue
        idx += 1
    return bodies


def _find_matching_paren(text: str, start: int) -> int:
    depth, in_single, in_double, idx = 1, False, False, start
    while idx < len(text):
        ch = text[idx]
        if ch == "\\" and not in_single and idx + 1 < len(text):
            idx += 2
            continue
        in_single, in_double = _update_quotes(ch, in_single=in_single, in_double=in_double)
        if not in_single and not in_double and ch in "()":
            depth += 1 if ch == "(" else -1
            if depth == 0:
                return idx
        idx += 1
    return len(text)


def _update_quotes(ch: str, *, in_single: bool, in_double: bool) -> tuple[bool, bool]:
    if ch == "'" and not in_double:
        return not in_single, in_double
    if ch == '"' and not in_single:
        return in_single, not in_double
    return in_single, in_double


def _find_closing_backtick(text: str, start: int) -> int:
    idx = start
    while idx < len(text):
        if text[idx] == "\\" and idx + 1 < len(text):
            idx += 2
            continue
        if text[idx] == "`":
            return idx
        idx += 1
    return len(text)


def _tokens_match_prefix(tokens: list[str], rule: str) -> bool:
    try:
        rule_tokens = shlex.split(rule)
    except ValueError:
        return False
    if not rule_tokens or len(tokens) < len(rule_tokens):
        return False
    return tokens[: len(rule_tokens)] == rule_tokens


def _normalize_glob_pattern(pattern: str) -> str:
    if pattern == "~" or pattern.startswith("~/"):
        pattern = Path.home().resolve().as_posix() + pattern[1:]
    if not pattern.startswith("/"):
        return pattern
    meta = _GLOB_META_RE.search(pattern)
    if meta is None:
        return Path(pattern).resolve().as_posix()
    slash_idx = pattern.rfind("/", 0, meta.start())
    if slash_idx <= 0:
        return pattern
    static_prefix = pattern[:slash_idx]
    suffix = pattern[slash_idx:]
    return Path(static_prefix).resolve().as_posix().rstrip("/") + suffix


def _path_candidates(
    path: Path,
    resolved_root: Path | None,
    *,
    is_abs: bool,
) -> tuple[PurePosixPath, ...]:
    abs_candidate = PurePosixPath(path.as_posix())
    if not is_abs and resolved_root is not None and path.is_relative_to(resolved_root):
        rel = PurePosixPath(path.relative_to(resolved_root).as_posix())
        return (rel, abs_candidate)
    return (abs_candidate,)
