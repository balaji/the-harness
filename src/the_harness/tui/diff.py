from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.text import Text

from the_harness.runtime import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Iterable

DIFF_HEADER_STYLE = "bold yellow"
DIFF_HUNK_STYLE = "bold cyan"
DIFF_ADD_STYLE = "green"
DIFF_DEL_STYLE = "red"
DIFF_META_STYLE = "dim italic"


@dataclass(frozen=True)
class ParsedUnifiedDiff:
    """Structured representation of a unified diff extracted from a tool result."""

    header: str
    diff_lines: tuple[str, ...]
    additions: int
    deletions: int


def parse_unified_diff(text: str) -> ParsedUnifiedDiff | None:
    """Extract a unified diff and line-change counts from ``text``, if present."""
    lines = text.splitlines()
    start_idx = _find_diff_start(lines)
    if start_idx is None:
        return None
    header = "\n".join(lines[:start_idx]).strip()
    diff_lines = tuple(lines[start_idx:])
    if len(diff_lines) < 2:
        return None
    additions = sum(
        1 for line in diff_lines if line.startswith("+") and not line.startswith("+++ ")
    )
    deletions = sum(
        1 for line in diff_lines if line.startswith("-") and not line.startswith("--- ")
    )
    return ParsedUnifiedDiff(
        header=header,
        diff_lines=diff_lines,
        additions=additions,
        deletions=deletions,
    )


def render_unified_diff(
    diff: ParsedUnifiedDiff,
    *,
    max_lines: int | None = None,
    include_header: bool = True,
    secrets: Iterable[str] = (),
) -> Text:
    """Render ``diff`` as a syntax-colored ``rich.text.Text`` without markup parsing."""
    rendered = Text()
    secret_values = tuple(secrets)
    if include_header and diff.header:
        rendered.append(redact_secrets(diff.header, secret_values), style="bold")
        rendered.append("\n")
    selected = diff.diff_lines if max_lines is None else diff.diff_lines[:max_lines]
    for idx, line in enumerate(selected):
        if idx > 0:
            rendered.append("\n")
        style = _diff_line_style(line)
        rendered.append(redact_secrets(line, secret_values), style=style)
    return rendered


def is_created_write_result(tool_name: str, result: str) -> bool:
    """Return whether ``result`` is a new-file summary produced by ``WriteTool``."""
    return tool_name == "Write" and result.startswith("Created ")


def is_noop_write_result(tool_name: str, result: str) -> bool:
    """Return whether ``result`` is a no-change overwrite summary from ``WriteTool``."""
    return (
        tool_name == "Write" and result.startswith("Updated ") and result.endswith("(no changes)")
    )


def _find_diff_start(lines: list[str]) -> int | None:
    for idx in range(len(lines) - 1):
        if lines[idx].startswith("--- ") and lines[idx + 1].startswith("+++ "):
            return idx
    return None


def _diff_line_style(line: str) -> str:
    if line.startswith(("--- ", "+++ ")):
        return DIFF_HEADER_STYLE
    if line.startswith("@@ "):
        return DIFF_HUNK_STYLE
    if line.startswith("+"):
        return DIFF_ADD_STYLE
    if line.startswith("-"):
        return DIFF_DEL_STYLE
    if line.startswith(("\\ ", "... [truncated")):
        return DIFF_META_STYLE
    return ""
