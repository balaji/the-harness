from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.lsp import LSPError, LSPManager, LSPUnavailableError
from the_harness.tools._lsp_format import (
    format_diagnostics,
    format_document_symbols,
    format_hover,
    format_locations,
)
from the_harness.utils.files import display_path, resolve_tool_path
from the_harness.utils.text import require_str

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext

logger = logging.getLogger(__name__)
_POSITION_OPERATIONS: frozenset[str] = frozenset({"goToDefinition", "findReferences", "hover"})
_UNAVAILABLE_MESSAGE = "LSP is disabled or unavailable in this session."


class LSPDispatchTool:
    """Tool adapter exposing LSP navigation and symbol operations via ``ToolRegistry``."""

    name: str = "LSP"
    description: str = (
        "Query a local language server for symbol definitions, references, hover info, "
        "or document symbols. line and character are 1-based and required for "
        "goToDefinition, findReferences, and hover (omit them for documentSymbol)."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["goToDefinition", "findReferences", "hover", "documentSymbol"],
            },
            "filePath": {
                "type": "string",
                "description": (
                    "Absolute path, or a path relative to the agent's current working directory."
                ),
            },
            "line": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based line number of the symbol (required for position ops).",
            },
            "character": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "1-based character offset in UTF-16 code units "
                    "(required for position ops; same as character count for ASCII)."
                ),
            },
        },
        "required": ["operation", "filePath"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Dispatch an LSP operation using ``ctx.lsp_tool`` on a worker thread."""
        if ctx.lsp_tool is None:
            return _UNAVAILABLE_MESSAGE
        operation = require_str(args, "operation")
        file_path = require_str(args, "filePath")
        if operation == "documentSymbol":
            return await asyncio.to_thread(ctx.lsp_tool.document_symbols, file_path)
        if operation in _POSITION_OPERATIONS:
            line, character = _parse_position(args)
            if line is None or character is None:
                return (
                    f"Error: 'line' and 'character' (1-based integers) are required for "
                    f"'{operation}'"
                )
            return await asyncio.to_thread(
                _dispatch_position_op, ctx.lsp_tool, operation, file_path, line, character
            )
        return f"Error: unsupported LSP operation '{operation}'"


class LSPTool:
    """High-level wrapper around ``LSPManager`` providing formatted tool operations."""

    def __init__(self, manager: LSPManager | None, workspace_root: Path | None = None) -> None:
        self.manager = manager
        self.workspace_root = (workspace_root or Path.cwd()).resolve()

    @property
    def opened(self) -> dict[str, int]:
        """Return a snapshot of currently opened document URIs and versions."""
        if self.manager is None:
            return {}
        return self.manager.opened

    def goto_definition(self, file_name: str, line: int, character: int) -> str:
        """Find the definition location(s) of the symbol at a 1-based position."""
        return self._run_position_request(
            "goToDefinition",
            "textDocument/definition",
            file_name,
            line,
            character,
            extra_params={},
            formatter=lambda res: format_locations(
                res, self.workspace_root, empty_message="No definition found"
            ),
        )

    def find_references(self, file_name: str, line: int, character: int) -> str:
        """Find reference locations for the symbol at a 1-based position."""
        return self._run_position_request(
            "findReferences",
            "textDocument/references",
            file_name,
            line,
            character,
            extra_params={"context": {"includeDeclaration": True}},
            formatter=lambda res: format_locations(
                res, self.workspace_root, empty_message="No references found"
            ),
        )

    def hover(self, file_name: str, line: int, character: int) -> str:
        """Fetch hover documentation/type info at a 1-based position."""
        return self._run_position_request(
            "hover",
            "textDocument/hover",
            file_name,
            line,
            character,
            extra_params={},
            formatter=format_hover,
        )

    def document_symbols(self, file_name: str) -> str:
        """List all symbols declared in ``file_name``."""
        if self.manager is None:
            return _UNAVAILABLE_MESSAGE
        target, error = self._resolve_existing_file(file_name)
        if error is not None:
            return error
        assert target is not None
        display = display_path(target, self.workspace_root)
        try:
            response = self.manager.request(
                target,
                "textDocument/documentSymbol",
                {"textDocument": {"uri": target.as_uri()}},
            )
        except LSPUnavailableError as exc:
            return _format_unavailable(exc)
        except (LSPError, OSError) as exc:
            logger.warning("LSP documentSymbol failed for %s: %s", display, exc)
            return f"Error: LSP documentSymbol failed for {display}: {exc}"
        return format_document_symbols(response)

    def notify_document_change(self, file_name: str) -> None:
        """Notify the owning LSP server that ``file_name`` was created or modified."""
        if self.manager is None:
            return
        target = resolve_tool_path(file_name, self.workspace_root)
        try:
            self.manager.notify_document_change(target)
        except (LSPError, OSError) as exc:
            logger.warning("LSP document change notification failed for %s: %s", target, exc)

    def notify_document_close(self, file_name: str) -> None:
        """Notify the owning LSP server that ``file_name`` was deleted or closed."""
        if self.manager is None:
            return
        target = resolve_tool_path(file_name, self.workspace_root)
        try:
            self.manager.notify_document_close(target)
        except (LSPError, OSError) as exc:
            logger.warning("LSP document close notification failed for %s: %s", target, exc)

    def poll_diagnostics(self) -> str:
        """Collect newly published diagnostics across active servers."""
        if self.manager is None:
            return ""
        diagnostics_by_uri = self.manager.drain_diagnostics()
        return format_diagnostics(diagnostics_by_uri, self.workspace_root)

    def close(self) -> None:
        """Shut down all LSP servers owned by this tool wrapper."""
        if self.manager is not None:
            self.manager.close()

    def _run_position_request(  # noqa: PLR0913
        self,
        operation: str,
        method: str,
        file_name: str,
        line: int,
        character: int,
        *,
        extra_params: dict[str, Any],
        formatter: Any,
    ) -> str:
        if self.manager is None:
            return _UNAVAILABLE_MESSAGE
        target, error = self._resolve_existing_file(file_name)
        if error is not None:
            return error
        assert target is not None
        display = display_path(target, self.workspace_root)
        params: dict[str, Any] = {
            "textDocument": {"uri": target.as_uri()},
            "position": {"line": line - 1, "character": character - 1},
            **extra_params,
        }
        try:
            response = self.manager.request(target, method, params)
        except LSPUnavailableError as exc:
            return _format_unavailable(exc)
        except (LSPError, OSError) as exc:
            logger.warning("LSP %s failed for %s: %s", operation, display, exc)
            return f"Error: LSP {operation} failed for {display}: {exc}"
        return formatter(response)

    def _resolve_existing_file(self, file_name: str) -> tuple[Path | None, str | None]:
        target = resolve_tool_path(file_name, self.workspace_root)
        display = display_path(target, self.workspace_root)
        if not target.exists():
            return None, f"Error: file not found: {display}"
        if target.is_dir():
            return None, f"Error: path is a directory, not a file: {display}"
        return target, None


def _dispatch_position_op(
    lsp_tool: LSPTool,
    operation: str,
    file_path: str,
    line: int,
    character: int,
) -> str:
    if operation == "goToDefinition":
        return lsp_tool.goto_definition(file_path, line, character)
    if operation == "findReferences":
        return lsp_tool.find_references(file_path, line, character)
    return lsp_tool.hover(file_path, line, character)


def _parse_position(args: dict[str, Any]) -> tuple[int | None, int | None]:
    line = args.get("line")
    character = args.get("character")
    if (
        isinstance(line, bool)
        or not isinstance(line, int)
        or line < 1
        or isinstance(character, bool)
        or not isinstance(character, int)
        or character < 1
    ):
        return None, None
    return line, character


def _format_unavailable(exc: LSPUnavailableError) -> str:
    return f"LSP unavailable: {exc}. Use Grep or Read instead."
