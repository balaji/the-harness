from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from the_harness.lsp import LSPManager, LSPServerSpec, StdioLSPClient
from the_harness.tools._lsp_format import (
    format_diagnostics,
    format_document_symbols,
    format_hover,
    format_locations,
)
from the_harness.tools.lsp import LSPDispatchTool, LSPTool
from the_harness.tools.protocol import ToolContext

FAKE_SERVER = Path(__file__).resolve().parent / "fake_lsp_server.py"


def _make_real_lsp_tool(tmp_path: Path) -> LSPTool:
    spec = LSPServerSpec(
        name="python",
        commands=((sys.executable, str(FAKE_SERVER)),),
        extension_to_language={".py": "python"},
    )
    manager = LSPManager(
        tmp_path,
        servers={"python": spec},
        diagnostics_wait_seconds=1.0,
        client_factory=lambda s, ws, timeout: StdioLSPClient(
            s.commands[0], ws, name=s.name, request_timeout=timeout
        ),
    )
    return LSPTool(manager, workspace_root=tmp_path)


class TestFormatters:
    def test_format_locations_handles_location_and_location_link(self, tmp_path: Path) -> None:
        target = tmp_path / "pkg" / "mod.py"
        loc = {"uri": target.as_uri(), "range": {"start": {"line": 2, "character": 4}}}
        link = {
            "targetUri": target.as_uri(),
            "targetSelectionRange": {"start": {"line": 9, "character": 0}},
        }
        assert (
            format_locations([loc, link], tmp_path, empty_message="none")
            == "pkg/mod.py:3:5\npkg/mod.py:10:1"
        )
        assert format_locations([], tmp_path, empty_message="none") == "none"

    def test_format_hover_variants(self) -> None:
        assert format_hover(None) == "No hover information found"
        assert format_hover({"contents": {"kind": "markdown", "value": "int"}}) == "int"
        assert (
            format_hover({"contents": {"language": "python", "value": "x: int"}})
            == "```python\nx: int\n```"
        )
        assert (
            format_hover({"contents": ["first", {"language": "py", "value": "y = 1"}]})
            == "first\n\n```py\ny = 1\n```"
        )

    def test_format_document_symbols_hierarchical_and_flat(self) -> None:
        hierarchical = [
            {
                "name": "Foo",
                "kind": 5,
                "range": {"start": {"line": 0}, "end": {"line": 4}},
                "children": [
                    {
                        "name": "bar",
                        "kind": 6,
                        "detail": "() -> int",
                        "range": {"start": {"line": 1}, "end": {"line": 3}},
                    }
                ],
            }
        ]
        assert format_document_symbols(hierarchical) == (
            "Class Foo [L1-5]\n  Method bar (() -> int) [L2-4]"
        )

        flat = [
            {
                "name": "baz",
                "kind": 12,
                "containerName": "mod",
                "location": {"range": {"start": {"line": 6}, "end": {"line": 6}}},
            }
        ]
        assert format_document_symbols(flat) == "Function mod.baz [L7]"
        assert format_document_symbols([]) == "No symbols found"

    def test_format_diagnostics_severity_and_cap(self, tmp_path: Path) -> None:
        target = tmp_path / "a.py"
        diags = [
            {
                "range": {"start": {"line": i, "character": 0}},
                "severity": 1 if i == 0 else 2,
                "message": f"issue {i}",
            }
            for i in range(4)
        ]
        out = format_diagnostics({target.as_uri(): diags}, tmp_path, max_per_file=2)
        assert "[Line 1:1] [Error] issue 0" in out
        assert "[Line 2:1] [Warning] issue 1" in out
        assert "... (2 more diagnostics omitted)" in out


class TestLSPDispatchToolEndToEnd:
    def test_all_four_operations_against_real_stdio_server(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        target.write_text("class Sample:\n    def run(self):\n        pass\n", encoding="utf-8")
        lsp_tool = _make_real_lsp_tool(tmp_path)
        dispatch = LSPDispatchTool()
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)
        try:
            defn = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "goToDefinition",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 7,
                    },
                    ctx,
                )
            )
            refs = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "findReferences",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 7,
                    },
                    ctx,
                )
            )
            hover = asyncio.run(
                dispatch.execute(
                    {"operation": "hover", "filePath": "sample.py", "line": 1, "character": 7},
                    ctx,
                )
            )
            symbols = asyncio.run(
                dispatch.execute({"operation": "documentSymbol", "filePath": "sample.py"}, ctx)
            )
        finally:
            lsp_tool.close()

        assert defn == "sample.py:1:5"
        assert refs == "sample.py:1:5\nsample.py:3:8"
        assert "def compute(x: int) -> int" in hover
        assert "Class Sample [L1-3]" in symbols
        assert "Method run (() -> None) [L2-3]" in symbols

    def test_validation_and_unavailable_messages(self, tmp_path: Path) -> None:
        dispatch = LSPDispatchTool()
        no_lsp_ctx = ToolContext(workspace_root=tmp_path, lsp_tool=None)
        assert (
            asyncio.run(
                dispatch.execute({"operation": "documentSymbol", "filePath": "a.py"}, no_lsp_ctx)
            )
            == "LSP is disabled or unavailable in this session."
        )

        lsp_tool = LSPTool(LSPManager(tmp_path), workspace_root=tmp_path)
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)
        missing_pos = asyncio.run(dispatch.execute({"operation": "hover", "filePath": "a.py"}, ctx))
        assert "'line' and 'character'" in missing_pos

        missing_file = asyncio.run(
            dispatch.execute({"operation": "documentSymbol", "filePath": "missing.py"}, ctx)
        )
        assert missing_file == "Error: file not found: missing.py"
