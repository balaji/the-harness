from __future__ import annotations

import json
from typing import Any

TARGET_MAX_CHARS = 80
COLLAPSE_LINE_THRESHOLD = 6
COLLAPSE_CHAR_THRESHOLD = 360
PREVIEW_LINES = 4
DIFF_COLLAPSE_LINE_THRESHOLD = 16
DIFF_PREVIEW_LINES = 8
MAX_DISPLAY_CHARS = 12_000
INVALID_ARGS_LABEL = "(invalid arguments)"

_FALLBACK_TARGET_KEYS: tuple[str, ...] = (
    "file_path",
    "filePath",
    "path",
    "command",
    "pattern",
    "name",
    "query",
    "url",
)


def parse_tool_arguments(raw_arguments: str) -> dict[str, Any] | None:
    """Parse raw JSON tool arguments into a dictionary, or ``None`` if invalid."""
    if not isinstance(raw_arguments, str) or not raw_arguments.strip():
        return None
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_tool_target(name: str, raw_arguments: str) -> str:
    """Extract a concise display target string from a tool call's raw JSON arguments."""
    if not isinstance(raw_arguments, str) or not raw_arguments.strip():
        return ""
    args = parse_tool_arguments(raw_arguments)
    if args is None:
        return INVALID_ARGS_LABEL
    target = _extract_known_target(name, args) or _extract_fallback_target(args)
    if not target:
        return ""
    return _truncate_single_line(target, TARGET_MAX_CHARS)


def extract_write_content(raw_arguments: str) -> str | None:
    """Return the string ``content`` argument from a ``Write`` call, if valid."""
    args = parse_tool_arguments(raw_arguments)
    if args is None:
        return None
    content = args.get("content")
    return content if isinstance(content, str) else None


def format_elapsed(seconds: float) -> str:
    """Format an elapsed duration in milliseconds, seconds, or minutes and seconds."""
    clamped = max(0.0, seconds)
    if clamped < 1.0:
        return f"{round(clamped * 1000)}ms"
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    mins = int(clamped // 60)
    rem = clamped - mins * 60
    return f"{mins}m {rem:.1f}s"


def count_lines(text: str) -> int:
    """Return the number of lines in ``text`` (0 for an empty string)."""
    return len(text.splitlines()) if text else 0


def is_long_output(
    text: str,
    *,
    max_lines: int = COLLAPSE_LINE_THRESHOLD,
    max_chars: int = COLLAPSE_CHAR_THRESHOLD,
) -> bool:
    """Return whether ``text`` exceeds the compact inline display threshold."""
    return count_lines(text) > max_lines or len(text) > max_chars


def build_preview(
    text: str,
    *,
    max_lines: int = PREVIEW_LINES,
    max_chars: int = COLLAPSE_CHAR_THRESHOLD,
) -> str:
    """Return a compact leading preview of ``text`` capped by line and character counts."""
    lines = text.splitlines()
    preview = "\n".join(lines[:max_lines])
    if len(preview) > max_chars:
        return preview[: max_chars - 1] + "…"
    return preview


def _extract_known_target(name: str, args: dict[str, Any]) -> str:
    if name in {"Read", "Write", "Edit"}:
        return _non_empty_str(args.get("file_path"))
    if name in {"Glob", "Grep"}:
        return _format_search_target(args)
    if name == "Bash":
        return _non_empty_str(args.get("command"))
    if name == "LSP":
        return _format_lsp_target(args)
    if name == "Skill":
        return _format_skill_target(args)
    return ""


def _format_search_target(args: dict[str, Any]) -> str:
    pattern = _non_empty_str(args.get("pattern"))
    path = _non_empty_str(args.get("path"))
    if pattern and path:
        return f"{pattern} in {path}"
    return pattern or path


def _format_lsp_target(args: dict[str, Any]) -> str:
    operation = _non_empty_str(args.get("operation"))
    file_path = _non_empty_str(args.get("filePath"))
    line = args.get("line")
    if file_path and isinstance(line, int) and not isinstance(line, bool):
        file_path = f"{file_path}:{line}"
    if operation and file_path:
        return f"{operation} {file_path}"
    return operation or file_path


def _format_skill_target(args: dict[str, Any]) -> str:
    skill_name = _non_empty_str(args.get("name"))
    extra = _non_empty_str(args.get("args"))
    if skill_name and extra:
        return f"{skill_name} {extra}"
    return skill_name


def _extract_fallback_target(args: dict[str, Any]) -> str:
    for key in _FALLBACK_TARGET_KEYS:
        value = _non_empty_str(args.get(key))
        if value:
            return value
    pairs = [f"{key}={_format_compact_value(value)}" for key, value in args.items()]
    return " ".join(pairs)


def _format_compact_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _non_empty_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _truncate_single_line(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1] + "…"
