import os
from pathlib import Path
from typing import Any, ClassVar

from the_harness.tools.lsp import LSPTool
from the_harness.tools.protocol import RiskTier, ToolContext
from the_harness.utils.string_utils import require_str


class WriteTool:
    """Tool that writes UTF-8 text content to a file."""

    name: str = "Write"
    description: str = "Write content to a file"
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
        resolved = str(ctx.workspace_root / Path(file_path).expanduser())
        return exec(ctx.lsp_tool, resolved, content)


def exec(lsp_tool: LSPTool | None, file_path: str | None, contents: str | None) -> str:
    """Write text contents to a file, creating parent directories if needed.

    Args:
        lsp_tool: Optional ``LSPTool`` notified after the file is written.
        file_path: Destination file path.
        contents: UTF-8 text content to write.

    Returns:
        A confirmation message with the number of characters written, or an error message.
    """
    if not isinstance(file_path, str) or not file_path:
        return "Error: file_path argument is required"

    if not isinstance(contents, str):
        return "Error: content argument is required"

    try:
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            written = f.write(contents)
        if lsp_tool:
            lsp_tool.notify_document_change(file_path)
        return f"Wrote {written} characters to {file_path}"
    except OSError as e:
        return f"Error writing file {file_path}: {e}"
