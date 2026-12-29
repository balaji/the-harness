from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import VerticalGroup
from textual.widgets import Static

from the_harness.tui.diff import (
    DIFF_META_STYLE,
    ParsedUnifiedDiff,
    is_created_write_result,
    parse_unified_diff,
    render_unified_diff,
)
from the_harness.tui.styles import SESSION_DIFF_CSS
from the_harness.tui.tool_format import parse_tool_arguments
from the_harness.tui.widgets import TranscriptNotice
from the_harness.utils.files import display_path, resolve_tool_path
from the_harness.utils.git import collect_git_diff, list_tracked_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from textual.app import ComposeResult

    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.widgets import TranscriptView

MAX_SESSION_DIFF_LINES = 500
MAX_UNTRACKED_DIFF_BYTES = 256 * 1024
CLEAN_WORKSPACE_NOTICE = "No uncommitted changes or session-created files to review."
NOT_GIT_REPO_NOTICE = "Not inside a git repository; git diff review is unavailable."
GIT_UNAVAILABLE_NOTICE = "Git is unavailable; git diff review could not be completed."
SESSION_FILES_ONLY_SUFFIX = " Showing session-created files only."

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileDiffEntry:
    """Unified diff metadata and parsed lines for a single changed file."""

    path: str
    parsed: ParsedUnifiedDiff | None
    raw_lines: tuple[str, ...]
    additions: int
    deletions: int
    is_untracked: bool = False


@dataclass(frozen=True)
class SessionDiffReport:
    """Aggregated uncommitted git changes and untracked session-created file diffs."""

    entries: tuple[FileDiffEntry, ...]
    git_root: Path | None
    git_available: bool = True
    error: str | None = None

    @property
    def file_count(self) -> int:
        """Return the total number of changed files in this report."""
        return len(self.entries)

    @property
    def total_additions(self) -> int:
        """Return the total count of added lines across all entries."""
        return sum(entry.additions for entry in self.entries)

    @property
    def total_deletions(self) -> int:
        """Return the total count of removed lines across all entries."""
        return sum(entry.deletions for entry in self.entries)

    @property
    def has_changes(self) -> bool:
        """Return whether at least one file entry is present."""
        return bool(self.entries)


class SessionDiffView(VerticalGroup):
    """Transcript widget rendering a session diff summary and syntax-colored unified diffs."""

    DEFAULT_CSS = SESSION_DIFF_CSS

    def __init__(
        self,
        report: SessionDiffReport,
        *,
        max_lines: int | None = MAX_SESSION_DIFF_LINES,
    ) -> None:
        super().__init__(classes="session-diff")
        self._report = report
        self._summary = format_session_diff_summary(report)
        self._rendered = render_session_diff(report, max_lines=max_lines)

    @property
    def report(self) -> SessionDiffReport:
        """Return the underlying ``SessionDiffReport`` displayed by this widget."""
        return self._report

    @property
    def summary(self) -> str:
        """Return the formatted summary header line."""
        return self._summary

    @property
    def rendered_text(self) -> Text:
        """Return the rendered syntax-colored ``rich.text.Text`` diff body."""
        return self._rendered

    def compose(self) -> ComposeResult:
        """Render the summary header and colored diff body."""
        yield Static(self._summary, classes="session-diff-header", markup=False)
        yield Static(self._rendered, classes="session-diff-body", markup=False)


def extract_created_write_path(
    tool_name: str,
    result: str,
    raw_arguments: str,
    workspace_root: Path,
) -> Path | None:
    """Resolve the absolute path created by a successful ``Write`` tool call, if any."""
    if not is_created_write_result(tool_name, result):
        return None
    args = parse_tool_arguments(raw_arguments)
    if args is not None:
        file_path = args.get("file_path")
        if isinstance(file_path, str) and file_path.strip():
            return resolve_tool_path(file_path, workspace_root)
    fallback = result.removeprefix("Created ").rsplit(" (", 1)[0].strip()
    if fallback:
        return resolve_tool_path(fallback, workspace_root)
    return None


def split_git_diff_sections(diff_text: str) -> list[str]:
    """Split multi-file ``git diff`` output into per-file sections."""
    if not diff_text.strip():
        return []
    sections: list[str] = []
    current: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("diff --git ") and current:
            sections.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current))
    return sections


def synthesize_new_file_diff(path: Path, display: str) -> str | None:
    """Synthesize a git-style unified diff for a newly created untracked file."""
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
    except OSError as exc:
        logger.warning("Failed to stat session-created file %s: %s", path, exc)
        return None
    header = f"diff --git a/{display} b/{display}\nnew file mode 100644"
    if size > MAX_UNTRACKED_DIFF_BYTES:
        return f"{header}\n... [skipped: {display} exceeds {MAX_UNTRACKED_DIFF_BYTES:,} bytes]"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        logger.warning("Failed to read session-created file %s: %s", path, exc)
        return None
    text = _decode_utf8_text(raw)
    if text is None:
        return f"{header}\nBinary files /dev/null and b/{display} differ"
    if text == "":
        body = f"--- /dev/null\n+++ b/{display}"
    else:
        body = _format_added_unified_diff(text, display)
    return f"{header}\n{body}"


def collect_session_diff(
    workspace_root: Path,
    created_files: Sequence[Path] = (),
    *,
    git_executable: str = "git",
) -> SessionDiffReport:
    """Collect uncommitted git diffs and untracked session-created file diffs."""
    git_result = collect_git_diff(workspace_root, git_executable=git_executable)
    entries = [
        _parse_diff_section(section, is_untracked=False)
        for section in split_git_diff_sections(git_result.diff_text)
    ]
    untracked_entries = _collect_untracked_session_entries(
        workspace_root,
        created_files,
        git_root=git_result.git_root,
        git_executable=git_executable,
    )
    entries.extend(untracked_entries)
    return SessionDiffReport(
        entries=tuple(entries),
        git_root=git_result.git_root,
        git_available=git_result.git_available,
        error=git_result.error,
    )


def format_session_diff_summary(report: SessionDiffReport) -> str:
    """Format the summary header line for a ``SessionDiffReport``."""
    noun = "file" if report.file_count == 1 else "files"
    return (
        f"Session diff · {report.file_count} {noun} changed "
        f"(+{report.total_additions} -{report.total_deletions})"
    )


def format_session_diff_notice(report: SessionDiffReport) -> tuple[str, str] | None:
    """Return ``(message, css_class)`` for fallback or empty diff notices, if needed."""
    suffix = SESSION_FILES_ONLY_SUFFIX if report.has_changes else ""
    if report.git_root is None:
        if not report.git_available:
            return (f"{GIT_UNAVAILABLE_NOTICE}{suffix}", "notice-warning")
        return (f"{NOT_GIT_REPO_NOTICE}{suffix}", "notice-info")
    if report.error is not None:
        return (f"Git diff unavailable: {report.error}{suffix}", "notice-warning")
    if not report.has_changes:
        return (CLEAN_WORKSPACE_NOTICE, "notice-info")
    return None


async def present_session_diff(
    report: SessionDiffReport,
    *,
    transcript: TranscriptView,
    composer: PromptComposer,
) -> None:
    """Mount the ``/diff`` notice and diff view into the transcript, then refocus the composer."""
    notice = format_session_diff_notice(report)
    if notice is not None:
        await transcript.mount(TranscriptNotice(notice[0], classes=notice[1]))
    if report.has_changes:
        await transcript.mount(SessionDiffView(report))
    transcript.follow_if_enabled(force=True)
    composer.focus_input()


def render_session_diff(
    report: SessionDiffReport,
    *,
    max_lines: int | None = MAX_SESSION_DIFF_LINES,
) -> Text:
    """Render all entries in ``report`` as a syntax-colored ``rich.text.Text``."""
    rendered = Text()
    used_lines = 0
    for idx, entry in enumerate(report.entries):
        remaining = None if max_lines is None else max_lines - used_lines
        if remaining is not None and remaining <= 0:
            omitted = sum(_entry_line_count(item) for item in report.entries[idx:])
            rendered.append(f"\n... [truncated: {omitted} more lines]", style=DIFF_META_STYLE)
            break
        if idx > 0:
            rendered.append("\n\n")
        _append_entry_header(rendered, entry)
        shown, omitted_here = _append_entry_body(rendered, entry, remaining)
        used_lines += shown
        if omitted_here > 0:
            omitted = omitted_here + sum(
                _entry_line_count(item) for item in report.entries[idx + 1 :]
            )
            rendered.append(f"\n... [truncated: {omitted} more lines]", style=DIFF_META_STYLE)
            break
    return rendered


def _decode_utf8_text(raw: bytes) -> str | None:
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _format_added_unified_diff(text: str, display: str) -> str:
    diff_lines = difflib.unified_diff(
        [],
        text.splitlines(keepends=True),
        fromfile="/dev/null",
        tofile=f"b/{display}",
        n=0,
    )
    normalized: list[str] = []
    for line in diff_lines:
        if line.endswith("\r\n"):
            normalized.append(line[:-2] + "\n")
        elif line.endswith("\n"):
            normalized.append(line)
        else:
            normalized.append(f"{line}\n\\ No newline at end of file\n")
    return "".join(normalized).rstrip("\n")


def _collect_untracked_session_entries(
    workspace_root: Path,
    created_files: Sequence[Path],
    *,
    git_root: Path | None,
    git_executable: str,
) -> list[FileDiffEntry]:
    unique_paths = list(dict.fromkeys(path.resolve() for path in created_files))
    if not unique_paths:
        return []
    tracked: set[Path] | None = None
    if git_root is not None:
        tracked = list_tracked_paths(git_root, unique_paths, git_executable=git_executable)
    display_root = git_root if git_root is not None else workspace_root
    entries: list[FileDiffEntry] = []
    for path in unique_paths:
        if tracked is not None and path in tracked:
            continue
        display = display_path(path, display_root)
        synthesized = synthesize_new_file_diff(path, display)
        if synthesized is not None:
            entries.append(_parse_diff_section(synthesized, is_untracked=True))
    return entries


def _parse_diff_section(section: str, *, is_untracked: bool) -> FileDiffEntry:
    raw_lines = tuple(section.splitlines())
    parsed = parse_unified_diff(section)
    path = _extract_section_path(parsed, raw_lines)
    additions = parsed.additions if parsed is not None else 0
    deletions = parsed.deletions if parsed is not None else 0
    return FileDiffEntry(
        path=path,
        parsed=parsed,
        raw_lines=raw_lines,
        additions=additions,
        deletions=deletions,
        is_untracked=is_untracked,
    )


def _extract_section_path(parsed: ParsedUnifiedDiff | None, raw_lines: tuple[str, ...]) -> str:
    if parsed is not None and len(parsed.diff_lines) >= 2:
        minus_line, plus_line = parsed.diff_lines[0], parsed.diff_lines[1]
        if plus_line.startswith("+++ ") and plus_line != "+++ /dev/null":
            return plus_line.removeprefix("+++ ").removeprefix("b/")
        if minus_line.startswith("--- ") and minus_line != "--- /dev/null":
            return minus_line.removeprefix("--- ").removeprefix("a/")
    for line in raw_lines:
        if line.startswith("rename to "):
            return line.removeprefix("rename to ")
    for line in raw_lines:
        if line.startswith("diff --git "):
            parts = line.split(" b/", 1)
            if len(parts) == 2:
                return parts[1]
    return "(unknown)"


def _metadata_lines(raw_lines: tuple[str, ...]) -> tuple[str, ...]:
    filtered = tuple(line for line in raw_lines if not line.startswith(("diff --git ", "index ")))
    return filtered or raw_lines


def _entry_line_count(entry: FileDiffEntry) -> int:
    if entry.parsed is not None:
        return len(entry.parsed.diff_lines)
    return len(_metadata_lines(entry.raw_lines))


def _append_entry_header(rendered: Text, entry: FileDiffEntry) -> None:
    suffix = " [untracked]" if entry.is_untracked else ""
    rendered.append(
        f"{entry.path} (+{entry.additions} -{entry.deletions}){suffix}\n",
        style="bold",
    )


def _append_entry_body(
    rendered: Text,
    entry: FileDiffEntry,
    remaining: int | None,
) -> tuple[int, int]:
    if entry.parsed is not None:
        total = len(entry.parsed.diff_lines)
        shown = total if remaining is None else min(total, remaining)
        rendered.append_text(
            render_unified_diff(entry.parsed, max_lines=remaining, include_header=False)
        )
        return shown, total - shown
    meta = _metadata_lines(entry.raw_lines)
    total = len(meta)
    selected = meta if remaining is None else meta[:remaining]
    for line_idx, line in enumerate(selected):
        if line_idx > 0:
            rendered.append("\n")
        rendered.append(line, style=DIFF_META_STYLE)
    return len(selected), total - len(selected)
