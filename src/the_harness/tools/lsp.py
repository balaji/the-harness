from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.lsp import LSPCapabilityError, LSPError, LSPManager, LSPUnavailableError
from the_harness.tools._lsp_format import (
    format_call_hierarchy_items,
    format_diagnostics,
    format_document_symbols,
    format_hover,
    format_incoming_calls,
    format_locations,
    format_outgoing_calls,
    format_workspace_symbols,
)
from the_harness.utils.files import display_path, resolve_tool_path
from the_harness.utils.text import require_str

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext

logger = logging.getLogger(__name__)
_POSITION_OP_METHODS: dict[str, str] = {
    "goToDefinition": "goto_definition",
    "findReferences": "find_references",
    "hover": "hover",
    "goToImplementation": "goto_implementation",
    "goToTypeDefinition": "goto_type_definition",
    "prepareCallHierarchy": "prepare_call_hierarchy",
    "incomingCalls": "incoming_calls",
    "outgoingCalls": "outgoing_calls",
}
_POSITION_OPERATIONS: frozenset[str] = frozenset(_POSITION_OP_METHODS)
_CALL_HIERARCHY_METHODS: dict[str, str] = {
    "incomingCalls": "callHierarchy/incomingCalls",
    "outgoingCalls": "callHierarchy/outgoingCalls",
}
_UNAVAILABLE_MESSAGE = "LSP is disabled or unavailable in this session."


class LSPDispatchTool:
    """Tool adapter exposing LSP navigation and symbol operations via ``ToolRegistry``."""

    name: str = "LSP"
    description: str = (
        "Query a local language server for definitions, references, hover info, "
        "implementations, type definitions, document symbols, workspace symbols, or call "
        "hierarchy. line and character are 1-based and required for position operations "
        "(omit them for documentSymbol and workspaceSymbol). workspaceSymbol requires a "
        "query and accepts an optional filePath hint; all other operations require filePath."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": [
                    "goToDefinition",
                    "findReferences",
                    "hover",
                    "documentSymbol",
                    "workspaceSymbol",
                    "goToImplementation",
                    "goToTypeDefinition",
                    "prepareCallHierarchy",
                    "incomingCalls",
                    "outgoingCalls",
                ],
            },
            "filePath": {
                "type": "string",
                "description": (
                    "Absolute path, or a path relative to the agent's current working "
                    "directory. Optional language hint for workspaceSymbol."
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
            "query": {
                "type": "string",
                "description": "Symbol name or fragment to search for (required for workspaceSymbol).",
            },
        },
        "required": ["operation"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Dispatch an LSP operation using ``ctx.lsp_tool`` on a worker thread."""
        if ctx.lsp_tool is None:
            return _UNAVAILABLE_MESSAGE
        operation = require_str(args, "operation")
        error, invocation = _build_invocation(operation, args)
        if error is not None or invocation is None:
            return error or f"Error: unsupported LSP operation '{operation}'"
        return await asyncio.to_thread(invocation, ctx.lsp_tool)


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
            formatter=format_hover,
        )

    def goto_implementation(self, file_name: str, line: int, character: int) -> str:
        """Find implementation location(s) of an interface/protocol at a 1-based position."""
        return self._run_position_request(
            "goToImplementation",
            "textDocument/implementation",
            file_name,
            line,
            character,
            formatter=lambda res: format_locations(
                res, self.workspace_root, empty_message="No implementation found"
            ),
            required_provider="implementationProvider",
        )

    def goto_type_definition(self, file_name: str, line: int, character: int) -> str:
        """Find the definition of the type of the symbol at a 1-based position."""
        return self._run_position_request(
            "goToTypeDefinition",
            "textDocument/typeDefinition",
            file_name,
            line,
            character,
            formatter=lambda res: format_locations(
                res, self.workspace_root, empty_message="No type definition found"
            ),
            required_provider="typeDefinitionProvider",
        )

    def prepare_call_hierarchy(self, file_name: str, line: int, character: int) -> str:
        """Resolve call hierarchy item(s) for the symbol at a 1-based position."""
        return self._run_position_request(
            "prepareCallHierarchy",
            "textDocument/prepareCallHierarchy",
            file_name,
            line,
            character,
            formatter=lambda res: format_call_hierarchy_items(res, self.workspace_root),
            required_provider="callHierarchyProvider",
        )

    def incoming_calls(self, file_name: str, line: int, character: int) -> str:
        """List callers of the symbol at a 1-based position."""
        return self._run_call_hierarchy(file_name, line, character, operation="incomingCalls")

    def outgoing_calls(self, file_name: str, line: int, character: int) -> str:
        """List callees of the symbol at a 1-based position."""
        return self._run_call_hierarchy(file_name, line, character, operation="outgoingCalls")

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
        except (LSPError, OSError) as exc:
            return _format_lsp_failure(exc, "documentSymbol", display)
        return format_document_symbols(response)

    def workspace_symbols(self, query: str, file_name: str | None = None) -> str:
        """Search workspace symbols across relevant servers, optionally hinted by file path."""
        if self.manager is None:
            return _UNAVAILABLE_MESSAGE
        hint: Path | None = None
        if file_name is not None:
            hint, error = self._resolve_existing_file(file_name)
            if error is not None:
                return error
        try:
            responses = self.manager.workspace_request(
                "workspace/symbol",
                {"query": query},
                file_path=hint,
                required_provider="workspaceSymbolProvider",
            )
        except (LSPError, OSError) as exc:
            return _format_lsp_failure(exc, "workspaceSymbol")
        combined: list[Any] = []
        for result in responses.values():
            if isinstance(result, list):
                combined.extend(result)
            elif isinstance(result, dict):
                combined.append(result)
        return format_workspace_symbols(combined, self.workspace_root)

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
        formatter: Any,
        extra_params: dict[str, Any] | None = None,
        required_provider: str | None = None,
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
            **(extra_params or {}),
        }
        try:
            response = self.manager.request(
                target, method, params, required_provider=required_provider
            )
        except (LSPError, OSError) as exc:
            return _format_lsp_failure(exc, operation, display)
        return formatter(response)

    def _run_call_hierarchy(
        self,
        file_name: str,
        line: int,
        character: int,
        *,
        operation: str,
    ) -> str:
        if self.manager is None:
            return _UNAVAILABLE_MESSAGE
        target, error = self._resolve_existing_file(file_name)
        if error is not None:
            return error
        assert target is not None
        display = display_path(target, self.workspace_root)
        try:
            combined = self._collect_call_hierarchy(target, line, character, operation)
        except (LSPError, OSError) as exc:
            return _format_lsp_failure(exc, operation, display)
        if combined is None:
            return f"No call hierarchy item found at {display}:{line}:{character}"
        if operation == "incomingCalls":
            return format_incoming_calls(combined, self.workspace_root)
        return format_outgoing_calls(combined, self.workspace_root)

    def _collect_call_hierarchy(
        self,
        target: Path,
        line: int,
        character: int,
        operation: str,
    ) -> list[Any] | None:
        assert self.manager is not None
        params: dict[str, Any] = {
            "textDocument": {"uri": target.as_uri()},
            "position": {"line": line - 1, "character": character - 1},
        }
        prepared = self.manager.request(
            target,
            "textDocument/prepareCallHierarchy",
            params,
            required_provider="callHierarchyProvider",
        )
        items = _call_hierarchy_items(prepared)
        if not items:
            return None
        combined: list[Any] = []
        method = _CALL_HIERARCHY_METHODS[operation]
        for item in items:
            response = self.manager.request(
                target,
                method,
                {"item": item},
                required_provider="callHierarchyProvider",
            )
            if isinstance(response, list):
                combined.extend(response)
        return combined

    def _resolve_existing_file(self, file_name: str) -> tuple[Path | None, str | None]:
        target = resolve_tool_path(file_name, self.workspace_root)
        display = display_path(target, self.workspace_root)
        if not target.exists():
            return None, f"Error: file not found: {display}"
        if target.is_dir():
            return None, f"Error: path is a directory, not a file: {display}"
        return target, None


def _build_invocation(operation: str, args: dict[str, Any]) -> tuple[str | None, Any]:
    if operation == "workspaceSymbol":
        return _build_workspace_invocation(args)
    file_path = args.get("filePath")
    if not isinstance(file_path, str) or not file_path:
        return f"Error: 'filePath' is required for '{operation}'", None
    if operation == "documentSymbol":
        return None, lambda lsp_tool: lsp_tool.document_symbols(file_path)
    if operation in _POSITION_OPERATIONS:
        return _build_position_invocation(operation, file_path, args)
    return f"Error: unsupported LSP operation '{operation}'", None


def _build_workspace_invocation(args: dict[str, Any]) -> tuple[str | None, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return "Error: 'query' (non-empty string) is required for 'workspaceSymbol'", None
    file_path = args.get("filePath")
    if file_path is not None and not isinstance(file_path, str):
        return "Error: 'filePath' must be a string", None
    stripped = query.strip()
    return None, lambda lsp_tool: lsp_tool.workspace_symbols(stripped, file_path)


def _build_position_invocation(
    operation: str, file_path: str, args: dict[str, Any]
) -> tuple[str | None, Any]:
    line, character = _parse_position(args)
    if line is None or character is None:
        return (
            f"Error: 'line' and 'character' (1-based integers) are required for '{operation}'",
            None,
        )
    return None, lambda lsp_tool: _dispatch_position_op(
        lsp_tool, operation, file_path, line, character
    )


def _dispatch_position_op(
    lsp_tool: LSPTool,
    operation: str,
    file_path: str,
    line: int,
    character: int,
) -> str:
    method_name = _POSITION_OP_METHODS[operation]
    return getattr(lsp_tool, method_name)(file_path, line, character)


def _call_hierarchy_items(result: Any) -> list[Any]:
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    if isinstance(result, dict):
        return [result]
    return []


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


def _format_capability_error(exc: LSPCapabilityError) -> str:
    return f"LSP operation unavailable: {exc}. Use Grep or Read instead."


def _format_lsp_failure(
    exc: LSPError | OSError,
    operation: str,
    display: str | None = None,
) -> str:
    if isinstance(exc, LSPUnavailableError):
        return _format_unavailable(exc)
    if isinstance(exc, LSPCapabilityError):
        return _format_capability_error(exc)
    if display is None:
        logger.warning("LSP %s failed: %s", operation, exc)
        return f"Error: LSP {operation} failed: {exc}"
    logger.warning("LSP %s failed for %s: %s", operation, display, exc)
    return f"Error: LSP {operation} failed for {display}: {exc}"
