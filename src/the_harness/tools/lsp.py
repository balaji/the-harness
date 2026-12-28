import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import unquote, urlparse

from the_harness.utils.text import require_str

if TYPE_CHECKING:
    from the_harness.lsp.lsp_client import LSPClient
    from the_harness.tools.protocol import RiskTier, ToolContext


class LSPDispatchTool:
    """Tool adapter exposing LSP navigation operations through ``ToolRegistry``."""

    name: str = "LSP"
    description: str = (
        "Returns the file, line, and character where a symbol is defined or referenced."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["goToDefinition", "findReferences"]},
            "filePath": {
                "type": "string",
                "description": (
                    "Absolute path, or a path relative to the agent's current working directory."
                ),
            },
            "line": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based line number of the symbol.",
            },
            "character": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "1-based character offset in UTF-16 code units "
                    "(same as character count for ASCII)."
                ),
            },
        },
        "required": ["operation", "filePath", "line", "character"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Dispatch an LSP operation using ``ctx.lsp_tool``."""
        if not ctx.lsp_tool:
            return ""
        operation = require_str(args, "operation")
        file_path = require_str(args, "filePath")
        line = int(args.get("line") or 0)
        character = int(args.get("character") or 0)
        match operation:
            case "goToDefinition":
                return ctx.lsp_tool.goto_definition(file_path, line, character)
            case "findReferences":
                return ctx.lsp_tool.find_references(file_path, line, character)
            case _:
                return ""


class LSPTool:
    """Wrapper around ``LSPClient`` tracking open documents and diagnostics."""

    def __init__(self, client: LSPClient | None, workspace_root: Path | None = None) -> None:
        self.client = client
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.opened: dict[str, int] = {}
        self._diagnostics_cursor = 0

    def find_references(self, file_name: str, line: int, character: int) -> str:
        """Find references to the symbol at a 1-based position.

        Args:
            file_name: Path to the file, absolute or relative to cwd.
            line: 1-based line number.
            character: 1-based character offset.

        Returns:
            Formatted reference locations, or a message if none were found.
        """
        file_path = self._file_path(file_name)
        self._notify(file_path)
        response = self.client.request(
            "textDocument/references",
            {
                "textDocument": {"uri": file_path.as_uri()},
                "position": {"line": line - 1, "character": character - 1},
                "context": {"includeDeclaration": True},
            },
        )
        return self._format_definition(response)

    def goto_definition(self, file_name: str, line: int, character: int) -> str:
        """Find the definition of the symbol at a 1-based position.

        Args:
            file_name: Path to the file, absolute or relative to cwd.
            line: 1-based line number.
            character: 1-based character offset.

        Returns:
            Formatted definition locations, or a message if none were found.
        """
        file_path = self._file_path(file_name)
        self._notify(file_path)
        response = self.client.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": file_path.as_uri()},
                "position": {"line": line - 1, "character": character - 1},
            },
        )
        return self._format_definition(response)

    def notify_document_change(self, file_name: str) -> None:
        """Notify the LSP server that a document was created or changed.

        If the file is not yet open in the LSP session and its extension is
        configured in ``extension_to_language``, sends ``textDocument/didOpen``
        with the current file contents. Otherwise, sends ``textDocument/didChange``
        with an incremented document version.

        Args:
            file_name: Path to the file, absolute or relative to cwd.
        """
        if not self.client:
            return
        file_path = self._file_path(file_name)
        if file_path.suffix not in self.client.extension_to_language:
            return
        uri = file_path.as_uri()
        if uri not in self.opened:
            self._notify(file_path)
            return
        version = self.opened[uri] + 1

        self.client.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": _read_document_text(file_path)}],
            },
        )
        self.opened[uri] = version

    def notify_document_close(self, file_name: str) -> None:
        """Notify the LSP server that a previously opened document was deleted or closed."""
        if not self.client:
            return
        file_path = self._file_path(file_name)
        uri = file_path.as_uri()
        if uri not in self.opened:
            return
        self.client.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
        self.opened.pop(uri, None)

    def poll_diagnostics(self) -> str:
        """Read newly queued current diagnostics notifications from the LSP server.

        Only ``textDocument/publishDiagnostics`` notifications are processed.
        Notifications with a ``version`` that disagrees with the last recorded
        version for an opened document are discarded; notifications without a
        ``version`` (or for unopened documents) are accepted.

        Returns:
            A formatted ``<new-diagnostics>...</new-diagnostics>`` block when
            current diagnostic issues are present, or an empty string otherwise.
        """
        if not self.client:
            return ""

        response = self.client.notifications(after=self._diagnostics_cursor)
        self._diagnostics_cursor = response.get("cursor", self._diagnostics_cursor)

        latest_by_uri: dict[str, list[dict]] = {}
        for notification in response.get("notifications", []):
            if notification.get("method") != "textDocument/publishDiagnostics":
                continue

            params = notification.get("params") or {}
            uri = params.get("uri")
            if not uri:
                continue

            version = params.get("version")
            expected_version = self.opened.get(uri)
            if version is not None and expected_version is not None and version != expected_version:
                continue

            latest_by_uri[uri] = params.get("diagnostics") or []

        return self._format_diagnostics(latest_by_uri)

    def _file_path(self, file_name: str) -> Path:
        return (self.workspace_root / Path(file_name).expanduser()).resolve()

    def _notify(self, file_path: Path) -> None:
        lang = self.client.extension_to_language[file_path.suffix]
        if file_path.as_uri() in self.opened:
            return

        self.client.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": file_path.as_uri(),
                    "languageId": lang,
                    "version": 1,
                    "text": _read_document_text(file_path),
                }
            },
        )
        self.opened[file_path.as_uri()] = 1

    def _format_definition(self, result: dict | list | None) -> str:
        """Convert a textDocument/definition response into model-facing text.

        Handles a single Location, a list of Locations, or a list of
        LocationLinks. Positions are converted from 0-based to 1-based.

        Args:
            result: The parsed JSON result of the definition request.

        Returns:
            One line per location, e.g. "pricing.py:1:5 (line 1, character 5)",
            or a message when no definition was found.
        """
        if not result:
            return "No definition found"
        locations = result if isinstance(result, list) else [result]
        out = []
        for loc in locations:
            # Location has uri/range; LocationLink has targetUri/targetSelectionRange
            target_uri = loc.get("uri") or loc["targetUri"]
            rng = loc.get("range") or loc["targetSelectionRange"]
            path = self._uri_to_path(target_uri)
            out.append(f"{path}:{rng['start']['line'] + 1}:{rng['start']['character'] + 1}")
        return "\n".join(out)

    def _format_diagnostics(self, diagnostics_by_uri: dict[str, list[dict]]) -> str:
        sections: list[str] = []
        for uri, diagnostics in diagnostics_by_uri.items():
            if not diagnostics:
                continue
            path = self._uri_to_path(uri)
            lines = [f"{path}:"]
            for diagnostic in diagnostics:
                start = diagnostic["range"]["start"]
                line = start["line"] + 1
                character = start["character"] + 1
                message = diagnostic["message"]
                lines.append(f"  [Line {line}:{character}] {message}")
            sections.append("\n".join(lines))

        if not sections:
            return ""

        body = "\n\n".join(sections)
        return (
            "<new-diagnostics>The following new diagnostic issues were detected:\n\n"
            f"{body}</new-diagnostics>"
        )

    def _uri_to_path(self, uri: str) -> str:
        return os.path.relpath(unquote(urlparse(uri).path), start=self.workspace_root)


def _read_document_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
