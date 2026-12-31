from __future__ import annotations

import json
from collections import deque
from typing import TYPE_CHECKING, Any

from the_harness.runtime import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Iterable

TARGET_MAX_CHARS = 80
COLLAPSE_LINE_THRESHOLD = 6
COLLAPSE_CHAR_THRESHOLD = 360
PREVIEW_LINES = 4
DIFF_COLLAPSE_LINE_THRESHOLD = 16
DIFF_PREVIEW_LINES = 8
MAX_DISPLAY_CHARS = 12_000
LIVE_OUTPUT_MAX_CHARS = 8_000
LIVE_OUTPUT_TAIL_LINES = 8
LIVE_OUTPUT_TAIL_CHARS = 1_200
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
    "prompt",
)


class LiveOutputBuffer:
    """Bounded rolling text buffer that formats a trailing live output preview."""

    def __init__(self, max_chars: int = LIVE_OUTPUT_MAX_CHARS) -> None:
        self._max_chars = max_chars
        self._chunks: deque[str] = deque()
        self._size = 0
        self._truncated = False

    @property
    def has_output(self) -> bool:
        """Return whether any output has been appended."""
        return bool(self._chunks)

    @property
    def truncated(self) -> bool:
        """Return whether earlier output was discarded to stay within ``max_chars``."""
        return self._truncated

    def append(self, chunk: str) -> None:
        """Append ``chunk`` and drop oldest text whenever total length exceeds ``max_chars``."""
        if not chunk:
            return
        self._chunks.append(chunk)
        self._size += len(chunk)
        while self._size > self._max_chars and self._chunks:
            overflow = self._size - self._max_chars
            head = self._chunks[0]
            if len(head) <= overflow:
                self._chunks.popleft()
                self._size -= len(head)
            else:
                self._chunks[0] = head[overflow:]
                self._size -= overflow
            self._truncated = True

    def clear(self) -> None:
        """Discard all buffered output and reset truncation state."""
        self._chunks.clear()
        self._size = 0
        self._truncated = False

    def tail_preview(
        self,
        *,
        max_lines: int = LIVE_OUTPUT_TAIL_LINES,
        max_chars: int = LIVE_OUTPUT_TAIL_CHARS,
        secrets: Iterable[str] = (),
    ) -> str:
        """Return the bounded trailing preview with an ellipsis prefix when truncated."""
        text = "".join(self._chunks)
        if not text:
            return ""
        text = redact_secrets(text, secrets)
        lines = text.splitlines()
        omitted = self._truncated or len(lines) > max_lines
        visible = lines[-max_lines:] if len(lines) > max_lines else lines
        preview = "\n".join(visible)
        if len(preview) > max_chars:
            preview = preview[-(max_chars - 1) :]
            omitted = True
        if omitted:
            return f"…\n{preview}" if "\n" in preview else f"…{preview}"
        return preview


def parse_tool_arguments(raw_arguments: str) -> dict[str, Any] | None:
    """Parse raw JSON tool arguments into a dictionary, or ``None`` if invalid."""
    if not isinstance(raw_arguments, str) or not raw_arguments.strip():
        return None
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_tool_target(
    name: str,
    raw_arguments: str,
    *,
    secrets: Iterable[str] = (),
) -> str:
    """Extract a concise display target string from a tool call's raw JSON arguments."""
    if not isinstance(raw_arguments, str) or not raw_arguments.strip():
        return ""
    args = parse_tool_arguments(raw_arguments)
    if args is None:
        return INVALID_ARGS_LABEL
    target = _extract_known_target(name, args) or _extract_fallback_target(args)
    if not target:
        return ""
    return _truncate_single_line(redact_secrets(target, secrets), TARGET_MAX_CHARS)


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


_SINGLE_KEY_TARGETS: dict[str, str] = {
    "Read": "file_path",
    "Write": "file_path",
    "Edit": "file_path",
    "Bash": "command",
    "TaskOutput": "task_id",
    "TaskStop": "task_id",
    "WebFetch": "url",
    "WebSearch": "query",
}


def _extract_known_target(name: str, args: dict[str, Any]) -> str:
    single_key = _SINGLE_KEY_TARGETS.get(name)
    if single_key is not None:
        return _non_empty_str(args.get(single_key))
    formatter = _TARGET_FORMATTERS.get(name)
    return formatter(args) if formatter is not None else ""


def _format_todo_target(args: dict[str, Any]) -> str:
    todos = args.get("todos")
    if not isinstance(todos, list):
        return ""
    if not todos:
        return "clear"
    done = sum(1 for item in todos if isinstance(item, dict) and item.get("status") == "done")
    active = sum(
        1 for item in todos if isinstance(item, dict) and item.get("status") == "in_progress"
    )
    item_label = "item" if len(todos) == 1 else "items"
    parts = [f"{len(todos)} {item_label}"]
    if done:
        parts.append(f"{done} done")
    if active:
        parts.append(f"{active} active")
    return " · ".join(parts)


def _format_ask_question_target(args: dict[str, Any]) -> str:
    questions = args.get("questions")
    if not isinstance(questions, list) or not questions:
        return ""
    first = questions[0]
    prompt = _non_empty_str(first.get("question")) if isinstance(first, dict) else ""
    if len(questions) == 1:
        return prompt
    return f"{prompt} (+{len(questions) - 1} more)" if prompt else f"{len(questions)} questions"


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


_TARGET_FORMATTERS = {
    "Glob": _format_search_target,
    "Grep": _format_search_target,
    "LSP": _format_lsp_target,
    "Skill": _format_skill_target,
    "AskQuestion": _format_ask_question_target,
    "ask_question": _format_ask_question_target,
    "Todo": _format_todo_target,
}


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
