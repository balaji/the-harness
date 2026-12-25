from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools.protocol import RiskTier, ToolContext
from the_harness.utils.string_utils import MAX_READ_BYTES, preview_from_bytes, require_str


class ReadTool:
    """Tool that reads and returns a bounded UTF-8 file preview."""

    name: str = "Read"
    description: str = "Read and return the contents of a file"
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The path to the file to read",
            }
        },
        "required": ["file_path"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Read ``file_path`` resolved relative to ``ctx.workspace_root``."""
        file_path = require_str(args, "file_path")
        if not file_path:
            return "Error: file_path argument is required"
        resolved = str(ctx.workspace_root / Path(file_path).expanduser())
        return read_file(resolved)


def read_file(file_path: str | None) -> str:
    """Read a file and return a UTF-8 preview capped by size and character limits.

    Args:
        file_path: Path to the file to read.

    Returns:
        The decoded (and possibly truncated) file preview, or an error message.
    """
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"
    try:
        with open(file_path, "rb") as f:
            raw = f.read(MAX_READ_BYTES + 1)
        return preview_from_bytes(raw)
    except OSError as e:
        return f"Error reading file {file_path}: {e}"
