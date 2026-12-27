from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from the_harness.tui.diff import parse_unified_diff, render_unified_diff
from the_harness.utils.files import build_unified_diff, display_path, resolve_tool_path

if TYPE_CHECKING:
    from pathlib import Path

    from rich.text import Text

    from the_harness.runtime import ApprovalRequest

PreviewKind = Literal["diff", "new_file", "redacted", "note"]

MAX_PREVIEW_LINES = 40
MAX_PREVIEW_CHARS = 4_000
MAX_PREVIEW_FILE_BYTES = 256 * 1024
REDACTED_PREVIEW_MESSAGE = "Content preview redacted for sensitive file."


@dataclass(frozen=True)
class ApprovalPreview:
    """Bounded read-only preview rendered inside an inline approval prompt."""

    kind: PreviewKind
    label: str
    content: str | Text
    truncated: bool = False


def build_approval_preview(
    request: ApprovalRequest,
    workspace_root: Path,
) -> ApprovalPreview | None:
    """Compute a bounded read-only pre-approval preview for ``request``."""
    if request.is_sensitive:
        return ApprovalPreview(
            kind="redacted",
            label="Preview redacted",
            content=REDACTED_PREVIEW_MESSAGE,
        )
    if request.tool_name not in {"Edit", "Write"}:
        return None
    file_path = request.parsed_args.get("file_path")
    if not isinstance(file_path, str) or not file_path.strip():
        return None
    target = resolve_tool_path(file_path, workspace_root)
    display = display_path(target, workspace_root)
    if target.is_dir():
        return _note(f"Preview unavailable: {display} is a directory.")
    if request.tool_name == "Write":
        return _preview_write(request, target, display)
    return _preview_edit(request, target, display)


def _preview_write(
    request: ApprovalRequest,
    target: Path,
    display: str,
) -> ApprovalPreview | None:
    new_text = request.parsed_args.get("content")
    if not isinstance(new_text, str):
        return None
    if not target.exists():
        return _preview_new_file(display, new_text)
    old_text, skip_note = _read_text_for_preview(target, display)
    if skip_note is not None:
        return skip_note
    assert old_text is not None
    if old_text == new_text:
        return _note(f"No changes to {display}.")
    return _build_diff_preview(old_text, new_text, display, f"Overwrite {display}")


def _preview_edit(
    request: ApprovalRequest,
    target: Path,
    display: str,
) -> ApprovalPreview | None:
    old_string = request.parsed_args.get("old_string")
    new_string = request.parsed_args.get("new_string")
    if not isinstance(old_string, str) or not isinstance(new_string, str) or not old_string:
        return None
    if not target.exists():
        return _note(f"Preview unavailable: {display} does not exist.")
    old_text, skip_note = _read_text_for_preview(target, display)
    if skip_note is not None:
        return skip_note
    assert old_text is not None
    replace_all = bool(request.parsed_args.get("replace_all", False))
    updated, error_note = _apply_edit_preview(
        old_text, old_string, new_string, replace_all=replace_all, display=display
    )
    if error_note is not None:
        return error_note
    assert updated is not None
    if updated == old_text:
        return _note(f"No changes to {display}.")
    return _build_diff_preview(old_text, updated, display, f"Edit {display}")


def _read_text_for_preview(
    target: Path,
    display: str,
) -> tuple[str | None, ApprovalPreview | None]:
    try:
        size = target.stat().st_size
    except OSError as exc:
        return None, _note(f"Preview unavailable: cannot stat {display} ({exc}).")
    if size > MAX_PREVIEW_FILE_BYTES:
        return None, _note(f"Preview skipped: {display} exceeds {MAX_PREVIEW_FILE_BYTES:,} bytes.")
    try:
        raw = target.read_bytes()
    except OSError as exc:
        return None, _note(f"Preview unavailable: cannot read {display} ({exc}).")
    if b"\x00" in raw:
        return None, _note(f"Preview skipped: {display} appears to be binary.")
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, _note(f"Preview skipped: {display} is not valid UTF-8.")


def _apply_edit_preview(
    content: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool,
    display: str,
) -> tuple[str | None, ApprovalPreview | None]:
    effective_old, effective_new = _resolve_preview_line_endings(content, old_string, new_string)
    count = content.count(effective_old)
    if count == 0:
        return None, _note(f"Preview unavailable: old_string not found in {display}.")
    if count > 1 and not replace_all:
        return None, _note(f"Preview unavailable: old_string matched {count} times in {display}.")
    updated = (
        content.replace(effective_old, effective_new)
        if replace_all
        else content.replace(effective_old, effective_new, 1)
    )
    return updated, None


def _resolve_preview_line_endings(
    content: str,
    old_string: str,
    new_string: str,
) -> tuple[str, str]:
    effective_old = old_string
    effective_new = new_string
    is_crlf = "\r\n" in content and content.count("\r\n") == content.count("\n")
    if is_crlf and "\r" not in old_string:
        if old_string not in content and "\n" in old_string:
            effective_old = old_string.replace("\n", "\r\n")
        if "\r" not in new_string and "\n" in new_string:
            effective_new = new_string.replace("\n", "\r\n")
    return effective_old, effective_new


def _preview_new_file(display: str, content: str) -> ApprovalPreview:
    lines = content.splitlines()
    selected = "\n".join(lines[:MAX_PREVIEW_LINES])
    truncated = len(lines) > MAX_PREVIEW_LINES
    if len(selected) > MAX_PREVIEW_CHARS:
        selected = selected[: MAX_PREVIEW_CHARS - 1] + "…"
        truncated = True
    body = selected or "(empty file)"
    label = f"New file preview: {display}"
    if truncated:
        label = f"{label} (truncated)"
    return ApprovalPreview(kind="new_file", label=label, content=body, truncated=truncated)


def _build_diff_preview(
    old_text: str,
    new_text: str,
    display: str,
    header: str,
) -> ApprovalPreview:
    raw_diff = build_unified_diff(old_text, new_text, display, header=header)
    parsed = parse_unified_diff(raw_diff)
    if parsed is None:
        return _note(raw_diff)
    truncated = len(parsed.diff_lines) > MAX_PREVIEW_LINES
    rendered = render_unified_diff(parsed, max_lines=MAX_PREVIEW_LINES, include_header=False)
    label = f"{header} (+{parsed.additions} -{parsed.deletions})"
    if truncated:
        label = f"{label} (truncated)"
    return ApprovalPreview(kind="diff", label=label, content=rendered, truncated=truncated)


def _note(message: str) -> ApprovalPreview:
    return ApprovalPreview(kind="note", label="Preview", content=message)
