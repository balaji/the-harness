import asyncio
import os
from pathlib import Path
from typing import Any, ClassVar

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
        if not file_path:
            return "Error: file_path argument is required"
        resolved = str(ctx.workspace_root / Path(file_path).expanduser())
        result = await asyncio.to_thread(self._write_file, resolved, content)
        if ctx.lsp_tool and result.startswith("Wrote "):
            ctx.lsp_tool.notify_document_change(resolved)
        return result

    def _write_file(self, resolved: str, content: str) -> str:
        try:
            parent = os.path.dirname(resolved)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(resolved, "w", encoding="utf-8") as f:
                written = f.write(content)
            return f"Wrote {written} characters to {resolved}"
        except OSError as e:
            return f"Error writing file {resolved}: {e}"
