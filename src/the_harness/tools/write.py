import asyncio
import stat
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.utils.files import (
    atomic_write_text,
    build_unified_diff,
    capture_file_snapshot,
    display_path,
    resolve_tool_path,
    sha256_bytes,
)
from the_harness.utils.text import require_str

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.tools.protocol import FileSnapshot, RiskTier, ToolContext


class WriteTool:
    """Tool that creates files or updates previously read files with unified diff output."""

    name: str = "Write"
    description: str = (
        "Create a new file or overwrite an existing file previously read in this session. "
        "Refuses to overwrite unread or externally modified files, preserves permissions, "
        "and returns a unified diff for updates."
    )
    risk_tier: RiskTier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["file_path", "content"],
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The path of the file to write to",
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file",
            },
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Write ``content`` to ``file_path`` relative to ``ctx.workspace_root``."""
        file_path = require_str(args, "file_path")
        content = require_str(args, "content")
        if not file_path:
            return "Error: file_path argument is required"

        target = resolve_tool_path(file_path, ctx.workspace_root)
        display = display_path(target, ctx.workspace_root)
        recorded_snapshot = ctx.file_snapshots.get(target)
        result, wrote, new_snapshot = await asyncio.to_thread(
            self._write_file, target, display, content, recorded_snapshot
        )
        if new_snapshot is not None:
            ctx.file_snapshots[target] = new_snapshot
        if wrote and ctx.lsp_tool is not None:
            await asyncio.to_thread(ctx.lsp_tool.notify_document_change, str(target))
        return result

    def _write_file(
        self,
        target: Path,
        display: str,
        content: str,
        recorded_snapshot: FileSnapshot | None,
    ) -> tuple[str, bool, FileSnapshot | None]:
        try:
            if target.is_dir():
                return f"Error: path is a directory, not a file: {display}", False, None
            if not target.exists():
                return _create_new_file(target, display, content)
            return _overwrite_existing_file(target, display, content, recorded_snapshot)
        except OSError as exc:
            return f"Error: failed writing file {display}: {exc}", False, None


def _create_new_file(target: Path, display: str, content: str) -> tuple[str, bool, FileSnapshot]:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    snapshot = capture_file_snapshot(target, content.encode("utf-8"))
    char_count = len(content)
    line_count = len(content.splitlines())
    char_noun = "character" if char_count == 1 else "characters"
    line_noun = "line" if line_count == 1 else "lines"
    return f"Created {display} ({char_count} {char_noun}, {line_count} {line_noun})", True, snapshot


def _overwrite_existing_file(
    target: Path,
    display: str,
    content: str,
    recorded_snapshot: FileSnapshot | None,
) -> tuple[str, bool, FileSnapshot | None]:
    if recorded_snapshot is None:
        return (
            (
                f"Error: {display} already exists and has not been read in this session. "
                "Read the file first before overwriting it."
            ),
            False,
            None,
        )
    st = target.stat()
    mode = stat.S_IMODE(st.st_mode)
    raw_old = target.read_bytes()
    if sha256_bytes(raw_old) != recorded_snapshot.sha256:
        return (
            (
                f"Error: {display} has been modified on disk since it was last read. "
                "Read the file again before writing."
            ),
            False,
            None,
        )
    old_text = raw_old.decode("utf-8", errors="replace")
    atomic_write_text(target, content, mode)
    new_snapshot = capture_file_snapshot(target, content.encode("utf-8"))
    if old_text == content:
        return f"Updated {display} (no changes)", True, new_snapshot
    diff = build_unified_diff(old_text, content, display, header=f"Updated {display}")
    return diff, True, new_snapshot
