import asyncio
import stat
from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools._file_utils import (
    atomic_write_text,
    build_unified_diff,
    capture_file_snapshot,
    display_path,
    resolve_tool_path,
    sha256_bytes,
)
from the_harness.tools.protocol import FileSnapshot, RiskTier, ToolContext
from the_harness.utils.string_utils import require_str

_MAX_REPORTED_MATCH_LINES = 10


class EditTool:
    """Tool that performs surgical search-and-replace edits on existing files."""

    name: str = "Edit"
    description: str = (
        "Perform a surgical search-and-replace edit in an existing file. "
        "Fails if old_string is not found or matches multiple times unless replace_all is true."
    )
    risk_tier: RiskTier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["file_path", "old_string", "new_string"],
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to edit (relative to workspace root or absolute).",
            },
            "old_string": {
                "type": "string",
                "description": "Exact text to find and replace (must be non-empty).",
            },
            "new_string": {
                "type": "string",
                "description": (
                    "Replacement text (must differ from old_string; "
                    "empty string is allowed for deletions)."
                ),
            },
            "replace_all": {
                "type": "boolean",
                "description": (
                    "Replace all occurrences of old_string instead of requiring a unique match "
                    "(default false)."
                ),
            },
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Apply a targeted replacement to ``file_path`` relative to ``ctx.workspace_root``."""
        file_path = require_str(args, "file_path")
        old_string = require_str(args, "old_string")
        new_string = require_str(args, "new_string")
        replace_all, bool_error = _parse_replace_all(args)
        if bool_error is not None:
            return bool_error

        validation_error = _validate_edit_inputs(file_path, old_string, new_string)
        if validation_error is not None:
            return validation_error

        target = resolve_tool_path(file_path, ctx.workspace_root)
        display = display_path(target, ctx.workspace_root)
        recorded_snapshot = ctx.file_snapshots.get(target)
        result, changed, new_snapshot = await asyncio.to_thread(
            self._apply_edit,
            target,
            display,
            old_string,
            new_string,
            replace_all,
            recorded_snapshot,
        )
        if new_snapshot is not None:
            ctx.file_snapshots[target] = new_snapshot
        if changed and ctx.lsp_tool is not None:
            ctx.lsp_tool.notify_document_change(str(target))
        return result

    def _apply_edit(
        self,
        target: Path,
        display: str,
        old_string: str,
        new_string: str,
        replace_all: bool,
        recorded_snapshot: FileSnapshot | None,
    ) -> tuple[str, bool, FileSnapshot | None]:
        if not target.exists():
            return f"Error: file not found: {display}. Use Write to create new files.", False, None
        if target.is_dir():
            return f"Error: path is a directory, not a file: {display}", False, None

        content, mode, read_error = _read_checked_content(target, display, recorded_snapshot)
        if read_error is not None:
            return read_error, False, None
        assert content is not None and mode is not None

        effective_old, effective_new = _resolve_match_strings(content, old_string, new_string)
        count = content.count(effective_old)
        if count == 0:
            return _format_no_match_error(content, effective_old, display), False, None
        if count > 1 and not replace_all:
            return _format_ambiguous_error(content, effective_old, count, display), False, None

        updated = (
            content.replace(effective_old, effective_new)
            if replace_all
            else content.replace(effective_old, effective_new, 1)
        )
        try:
            atomic_write_text(target, updated, mode)
            new_snapshot = capture_file_snapshot(target, updated.encode("utf-8"))
        except OSError as exc:
            return f"Error: failed writing file {display}: {exc}", False, None

        header = _edit_header(display, count, replace_all)
        return build_unified_diff(content, updated, display, header), True, new_snapshot


def _parse_replace_all(args: dict[str, Any]) -> tuple[bool, str | None]:
    raw_replace_all = args.get("replace_all", False)
    if raw_replace_all is None:
        return False, None
    if isinstance(raw_replace_all, bool):
        return raw_replace_all, None
    return False, "Error: replace_all must be a boolean"


def _validate_edit_inputs(file_path: str, old_string: str, new_string: str) -> str | None:
    if not file_path:
        return "Error: file_path argument is required"
    if old_string == "":
        return "Error: old_string must not be empty"
    if old_string == new_string:
        return "Error: old_string and new_string are identical; no change to apply"
    return None


def _read_checked_content(
    target: Path,
    display: str,
    recorded_snapshot: FileSnapshot | None,
) -> tuple[str | None, int | None, str | None]:
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
        raw = target.read_bytes()
    except OSError as exc:
        return None, None, f"Error: failed reading file {display}: {exc}"

    if recorded_snapshot is not None and sha256_bytes(raw) != recorded_snapshot.sha256:
        return (
            None,
            None,
            (
                f"Error: {display} has been modified on disk since it was last read. "
                "Read the file again before editing."
            ),
        )

    try:
        return raw.decode("utf-8"), mode, None
    except UnicodeDecodeError:
        return None, None, f"Error: cannot edit non-UTF-8 or binary file: {display}"


def _detect_line_ending(content: str) -> str:
    if "\r\n" in content and content.count("\r\n") == content.count("\n"):
        return "\r\n"
    return "\n"


def _resolve_match_strings(content: str, old_string: str, new_string: str) -> tuple[str, str]:
    effective_old = old_string
    effective_new = new_string
    if _detect_line_ending(content) == "\r\n" and "\r" not in old_string:
        if old_string not in content and "\n" in old_string:
            effective_old = old_string.replace("\n", "\r\n")
        if "\r" not in new_string and "\n" in new_string:
            effective_new = new_string.replace("\n", "\r\n")
    return effective_old, effective_new


def _find_match_lines(
    content: str, needle: str, limit: int = _MAX_REPORTED_MATCH_LINES
) -> list[int]:
    lines: list[int] = []
    start = 0
    while len(lines) < limit:
        idx = content.find(needle, start)
        if idx == -1:
            break
        lines.append(content.count("\n", 0, idx) + 1)
        start = idx + max(1, len(needle))
    return lines


def _format_no_match_error(content: str, old_string: str, display: str) -> str:
    stripped = old_string.strip()
    if stripped and stripped in content:
        return (
            f"Error: old_string was not found in {display}, though a match exists with "
            "different surrounding whitespace or indentation. Read the file to copy the exact "
            "whitespace."
        )
    return (
        f"Error: old_string was not found in {display}. "
        "Read the file to verify the exact text and indentation."
    )


def _format_ambiguous_error(content: str, old_string: str, count: int, display: str) -> str:
    line_numbers = _find_match_lines(content, old_string)
    lines_text = ", ".join(str(line) for line in line_numbers)
    if count > len(line_numbers):
        lines_text = f"{lines_text}, ..."
    return (
        f"Error: old_string matched {count} times in {display} (lines {lines_text}). "
        "Include more surrounding context in old_string to make it unique, or set "
        "replace_all=True."
    )


def _edit_header(display: str, count: int, replace_all: bool) -> str:
    if replace_all:
        noun = "occurrence" if count == 1 else "occurrences"
        return f"Edited {display} (replaced {count} {noun})"
    return f"Edited {display}"
