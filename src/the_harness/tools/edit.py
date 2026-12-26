import asyncio
import difflib
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools.protocol import RiskTier, ToolContext
from the_harness.utils.string_utils import require_str, truncate_output

_MAX_REPORTED_MATCH_LINES = 10
_DIFF_CONTEXT_LINES = 3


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
        raw_replace_all = args.get("replace_all", False)
        if raw_replace_all is None:
            replace_all = False
        elif isinstance(raw_replace_all, bool):
            replace_all = raw_replace_all
        else:
            return "Error: replace_all must be a boolean"

        validation_error = _validate_edit_inputs(file_path, old_string, new_string)
        if validation_error is not None:
            return validation_error

        target = (ctx.workspace_root / Path(file_path).expanduser()).resolve()
        display_path = _display_path(target, ctx.workspace_root)
        result, changed = await asyncio.to_thread(
            self._apply_edit, target, display_path, old_string, new_string, replace_all
        )
        if changed and ctx.lsp_tool is not None:
            ctx.lsp_tool.notify_document_change(str(target))
        return result

    def _apply_edit(
        self,
        target: Path,
        display_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,
    ) -> tuple[str, bool]:
        if not target.exists():
            return f"Error: file not found: {display_path}. Use Write to create new files.", False
        if target.is_dir():
            return f"Error: path is a directory, not a file: {display_path}", False

        content, mode, read_error = _read_file_and_mode(target, display_path)
        if read_error is not None:
            return read_error, False
        assert content is not None and mode is not None

        effective_old, effective_new = _resolve_match_strings(content, old_string, new_string)
        count = content.count(effective_old)
        if count == 0:
            return _format_no_match_error(content, effective_old, display_path), False
        if count > 1 and not replace_all:
            return _format_ambiguous_error(content, effective_old, count, display_path), False

        updated = (
            content.replace(effective_old, effective_new)
            if replace_all
            else content.replace(effective_old, effective_new, 1)
        )
        try:
            _atomic_write_text(target, updated, mode)
        except OSError as e:
            return f"Error: failed writing file {display_path}: {e}", False

        return _build_unified_diff(content, updated, display_path, count, replace_all), True


def _validate_edit_inputs(file_path: str, old_string: str, new_string: str) -> str | None:
    if not file_path:
        return "Error: file_path argument is required"
    if old_string == "":
        return "Error: old_string must not be empty"
    if old_string == new_string:
        return "Error: old_string and new_string are identical; no change to apply"
    return None


def _display_path(target: Path, workspace_root: Path) -> str:
    try:
        return target.relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(target)


def _read_file_and_mode(
    target: Path, display_path: str
) -> tuple[str | None, int | None, str | None]:
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
        with open(target, "r", encoding="utf-8", newline="") as f:
            content = f.read()
        return content, mode, None
    except UnicodeDecodeError:
        return None, None, f"Error: cannot edit non-UTF-8 or binary file: {display_path}"
    except OSError as e:
        return None, None, f"Error: failed reading file {display_path}: {e}"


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


def _format_no_match_error(content: str, old_string: str, display_path: str) -> str:
    stripped = old_string.strip()
    if stripped and stripped in content:
        return (
            f"Error: old_string was not found in {display_path}, though a match exists with "
            "different surrounding whitespace or indentation. Read the file to copy the exact "
            "whitespace."
        )
    return (
        f"Error: old_string was not found in {display_path}. "
        "Read the file to verify the exact text and indentation."
    )


def _format_ambiguous_error(content: str, old_string: str, count: int, display_path: str) -> str:
    line_numbers = _find_match_lines(content, old_string)
    lines_text = ", ".join(str(line) for line in line_numbers)
    if count > len(line_numbers):
        lines_text = f"{lines_text}, ..."
    return (
        f"Error: old_string matched {count} times in {display_path} (lines {lines_text}). "
        "Include more surrounding context in old_string to make it unique, or set "
        "replace_all=True."
    )


def _atomic_write_text(target: Path, content: str, mode: int) -> None:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _build_unified_diff(
    old_text: str,
    new_text: str,
    display_path: str,
    count: int,
    replace_all: bool,
) -> str:
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{display_path}",
        tofile=f"b/{display_path}",
        n=_DIFF_CONTEXT_LINES,
    )
    normalized: list[str] = []
    for line in diff_lines:
        if line.endswith("\r\n"):
            normalized.append(line[:-2] + "\n")
        elif line.endswith("\n"):
            normalized.append(line)
        else:
            normalized.append(f"{line}\n\\ No newline at end of file\n")

    if replace_all:
        noun = "occurrence" if count == 1 else "occurrences"
        header = f"Edited {display_path} (replaced {count} {noun})"
    else:
        header = f"Edited {display_path}"
    body = "".join(normalized).rstrip("\n")
    return truncate_output(f"{header}\n{body}" if body else header)
