from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.text import Span, Text

from the_harness.tui.diff import (
    DIFF_META_STYLE,
    render_unified_diff,
)
from the_harness.tui.session_diff import (
    FileDiffEntry,
    SessionDiffReport,
    format_session_diff_notice,
    format_session_diff_summary,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.style import Style

RowKind = Literal["header", "folded", "line"]

_NOTICE_STYLES: dict[str, str] = {
    "notice-info": "dim",
    "notice-warning": "yellow",
    "notice-error": "red",
}
_HEADER_STYLE = "bold"
_FOLDED_STYLE = "dim italic"
_CURSOR_STYLE = "reverse"
_TITLE_FALLBACK = "Session diff"


@dataclass(frozen=True)
class DiffRow:
    """Single visible row of the read-only diff viewer."""

    kind: RowKind
    file_index: int
    text: Text

    @property
    def is_header(self) -> bool:
        """Return whether the row is a collapsible file header."""
        return self.kind == "header"


class DiffViewModel:
    """Visible-row model for a ``SessionDiffReport`` with per-file folding."""

    def __init__(self, report: SessionDiffReport, *, folded: bool = True) -> None:
        self._report = report
        self._entries = tuple(report.entries)
        self._folded: set[int] = set(range(len(self._entries))) if folded else set()
        self._rows: list[DiffRow] = []
        self._rebuild()

    @property
    def report(self) -> SessionDiffReport:
        """Return the underlying session diff report."""
        return self._report

    @property
    def rows(self) -> tuple[DiffRow, ...]:
        """Return the currently visible rows in display order."""
        return tuple(self._rows)

    @property
    def notice(self) -> tuple[str, str] | None:
        """Return ``(message, style)`` for a leading notice banner, if any."""
        formatted = format_session_diff_notice(self._report)
        if formatted is None:
            return None
        message, css_class = formatted
        return (message, _NOTICE_STYLES.get(css_class, "dim"))

    @property
    def title(self) -> str:
        """Return the dialog header title."""
        if self._entries:
            return format_session_diff_summary(self._report)
        return _TITLE_FALLBACK

    @property
    def file_count(self) -> int:
        """Return the number of file entries in the report."""
        return len(self._entries)

    def is_folded(self, file_index: int) -> bool:
        """Return whether ``file_index`` is currently collapsed."""
        return file_index in self._folded

    def header_row_index(self, file_index: int) -> int | None:
        """Return the visible row index of ``file_index``'s header, if visible."""
        for index, row in enumerate(self._rows):
            if row.file_index == file_index and row.is_header:
                return index
        return None

    def next_header_row(self, row_index: int) -> int | None:
        """Return the next file header row index after ``row_index``."""
        for index in range(row_index + 1, len(self._rows)):
            if self._rows[index].is_header:
                return index
        return None

    def previous_header_row(self, row_index: int) -> int | None:
        """Return the previous file header row index before ``row_index``."""
        for index in range(row_index - 1, -1, -1):
            if self._rows[index].is_header:
                return index
        return None

    def toggle_fold(self, row_index: int) -> tuple[int, bool | None]:
        """Toggle folding for the header row at ``row_index``.

        Returns ``(new_row_index, folded)`` where ``folded`` is ``None`` when the
        row at ``row_index`` is not a file header.
        """
        if not (0 <= row_index < len(self._rows)):
            return row_index, None
        row = self._rows[row_index]
        if not row.is_header:
            return row_index, None
        if row.file_index in self._folded:
            self._folded.remove(row.file_index)
        else:
            self._folded.add(row.file_index)
        self._rebuild()
        return self.header_row_index(row.file_index) or row_index, (row.file_index in self._folded)

    def render(self, *, cursor: int | None = None) -> Text:
        """Return the full visible viewer body with an optional cursor highlight."""
        body = Text()
        notice = self.notice
        if notice is not None:
            message, style = notice
            body.append(message, style=style)
            if self._rows:
                body.append("\n\n")
        for index, row in enumerate(self._rows):
            if index > 0:
                body.append("\n")
            body.append_text(_cursor_row(row.text, highlighted=index == cursor))
        return body

    def _rebuild(self) -> None:
        rows: list[DiffRow] = []
        for file_index, entry in enumerate(self._entries):
            folded = file_index in self._folded
            rows.append(DiffRow("header", file_index, _header_line(entry, folded=folded)))
            if folded:
                rows.append(DiffRow("folded", file_index, _folded_line(entry)))
            else:
                rows.extend(DiffRow("line", file_index, line) for line in _entry_lines(entry))
        self._rows = rows


def _cursor_row(text: Text, *, highlighted: bool) -> Text:
    if not highlighted:
        return text
    row = Text(text.plain)
    row.spans = [
        Span(span.start, span.end, _merge_style(span.style, _CURSOR_STYLE)) for span in text.spans
    ]
    if text.style:
        row.stylize(_merge_style(text.style, _CURSOR_STYLE))
    elif not text.spans:
        row.stylize(_CURSOR_STYLE)
    return row


def _merge_style(style: str | Style, extra: str) -> str:
    base = style if isinstance(style, str) else str(style)
    return f"{base} {extra}".strip() if base else extra


def _header_line(entry: FileDiffEntry, *, folded: bool) -> Text:
    marker = "▸" if folded else "▾"
    suffix = " [untracked]" if entry.is_untracked else ""
    return Text(
        f"{marker} {entry.path} (+{entry.additions} -{entry.deletions}){suffix}",
        style=_HEADER_STYLE,
    )


def _folded_line(entry: FileDiffEntry) -> Text:
    count = _line_count(entry)
    noun = "line" if count == 1 else "lines"
    return Text(f"  … {count} {noun} folded", style=_FOLDED_STYLE)


def _line_count(entry: FileDiffEntry) -> int:
    if entry.parsed is not None:
        return len(entry.parsed.diff_lines)
    return len(_metadata_lines(entry.raw_lines))


def _metadata_lines(raw_lines: tuple[str, ...]) -> tuple[str, ...]:
    filtered = tuple(line for line in raw_lines if not line.startswith(("diff --git ", "index ")))
    return filtered or raw_lines


def _entry_lines(entry: FileDiffEntry) -> list[Text]:
    if entry.parsed is not None:
        rendered = render_unified_diff(entry.parsed, include_header=False)
        return [line.copy() for line in rendered.split(allow_blank=True)]
    return [Text(line, style=DIFF_META_STYLE) for line in _metadata_lines(entry.raw_lines)]


__all__: Sequence[str] = ("DiffRow", "DiffViewModel")
