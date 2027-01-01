from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from the_harness.lsp import LSPManager, LSPServerSpec, StdioLSPClient
from the_harness.tools._lsp_format import (
    MAX_SYMBOLS,
    format_call_hierarchy_items,
    format_diagnostics,
    format_document_symbols,
    format_hover,
    format_incoming_calls,
    format_locations,
    format_outgoing_calls,
    format_workspace_symbols,
)
from the_harness.tools.lsp import LSPDispatchTool, LSPTool
from the_harness.tools.protocol import ToolContext

FAKE_SERVER = Path(__file__).resolve().parent / "fake_lsp_server.py"


def _make_real_lsp_tool(tmp_path: Path, *extra_server_args: str) -> LSPTool:
    spec = LSPServerSpec(
        name="python",
        commands=((sys.executable, str(FAKE_SERVER), *extra_server_args),),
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

    def test_format_workspace_symbols_relative_and_bounded(self, tmp_path: Path) -> None:
        target = tmp_path / "pkg" / "mod.py"
        symbols = [
            {
                "name": f"sym{i}",
                "kind": 12,
                "containerName": "mod",
                "location": {
                    "uri": target.as_uri(),
                    "range": {"start": {"line": i, "character": 4}},
                },
            }
            for i in range(3)
        ]
        out = format_workspace_symbols(symbols, tmp_path)
        assert "Function mod.sym0 - pkg/mod.py:1:5" in out
        assert "pkg/mod.py:3:5" in out
        assert format_workspace_symbols([], tmp_path) == "No workspace symbols found"

    def test_format_call_hierarchy_items_and_calls(self, tmp_path: Path) -> None:
        target = tmp_path / "pkg" / "mod.py"
        item = {
            "name": "compute",
            "kind": 12,
            "detail": "() -> int",
            "uri": target.as_uri(),
            "range": {"start": {"line": 0, "character": 4}},
            "selectionRange": {"start": {"line": 0, "character": 4}},
        }
        assert (
            format_call_hierarchy_items(item, tmp_path)
            == "Function compute (() -> int) - pkg/mod.py:1:5"
        )
        assert format_call_hierarchy_items(None, tmp_path) == "No call hierarchy item found"
        caller = {
            **item,
            "name": "caller",
            "selectionRange": {"start": {"line": 3, "character": 4}},
        }
        callee = {
            **item,
            "name": "helper",
            "selectionRange": {"start": {"line": 4, "character": 4}},
        }
        assert (
            format_incoming_calls([{"from": caller, "fromRanges": []}], tmp_path)
            == "Function caller (() -> int) - pkg/mod.py:4:5"
        )
        assert (
            format_outgoing_calls([{"to": callee, "fromRanges": []}], tmp_path)
            == "Function helper (() -> int) - pkg/mod.py:5:5"
        )
        assert format_incoming_calls([], tmp_path) == "No incoming calls found"
        assert format_outgoing_calls([], tmp_path) == "No outgoing calls found"

    def test_new_formatters_report_accurate_omitted_counts(self, tmp_path: Path) -> None:
        target = tmp_path / "pkg" / "mod.py"
        extra = 7
        total = MAX_SYMBOLS + extra
        symbols = [
            {
                "name": f"sym{i}",
                "kind": 12,
                "location": {
                    "uri": target.as_uri(),
                    "range": {"start": {"line": i, "character": 0}},
                },
            }
            for i in range(total)
        ]
        workspace_out = format_workspace_symbols(symbols, tmp_path)
        ws_lines = workspace_out.splitlines()
        assert len(ws_lines) == MAX_SYMBOLS + 1
        assert ws_lines[-1] == f"... ({extra} more symbols omitted)"

        items = [
            {
                "name": f"fn{i}",
                "kind": 12,
                "uri": target.as_uri(),
                "selectionRange": {"start": {"line": i, "character": 0}},
            }
            for i in range(total)
        ]
        prepared_lines = format_call_hierarchy_items(items, tmp_path).splitlines()
        assert len(prepared_lines) == MAX_SYMBOLS + 1
        assert prepared_lines[-1] == f"... ({extra} more call items omitted)"

        incoming_out = format_incoming_calls(
            [{"from": item, "fromRanges": []} for item in items], tmp_path
        )
        incoming_lines = incoming_out.splitlines()
        assert len(incoming_lines) == MAX_SYMBOLS + 1
        assert incoming_lines[-1] == f"... ({extra} more calls omitted)"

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

    def test_new_operations_against_real_stdio_server(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        target.write_text("def compute() -> int:\n    return 1\n", encoding="utf-8")
        lsp_tool = _make_real_lsp_tool(tmp_path)
        dispatch = LSPDispatchTool()
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)
        try:
            impl = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "goToImplementation",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 5,
                    },
                    ctx,
                )
            )
            type_def = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "goToTypeDefinition",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 5,
                    },
                    ctx,
                )
            )
            prepared = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "prepareCallHierarchy",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 5,
                    },
                    ctx,
                )
            )
            incoming = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "incomingCalls",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 5,
                    },
                    ctx,
                )
            )
            outgoing = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "outgoingCalls",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 5,
                    },
                    ctx,
                )
            )
            workspace = asyncio.run(
                dispatch.execute({"operation": "workspaceSymbol", "query": "compute"}, ctx)
            )
            hinted = asyncio.run(
                dispatch.execute(
                    {"operation": "workspaceSymbol", "query": "compute", "filePath": "sample.py"},
                    ctx,
                )
            )
        finally:
            lsp_tool.close()

        assert impl == "sample.py:2:5"
        assert type_def == "sample.py:3:9"
        assert prepared == "Function compute (() -> int) - sample.py:1:5"
        assert incoming == "Function caller (() -> int) - sample.py:4:5"
        assert outgoing == "Function helper (() -> int) - sample.py:5:5"
        assert workspace == "Function sample.compute - sample.py:1:5"
        assert hinted == "Function sample.compute - sample.py:1:5"

    def test_new_operations_empty_results(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        target.write_text("x = 1\n", encoding="utf-8")
        lsp_tool = _make_real_lsp_tool(tmp_path)
        dispatch = LSPDispatchTool()
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)
        try:
            assert (
                asyncio.run(
                    dispatch.execute(
                        {
                            "operation": "goToImplementation",
                            "filePath": "sample.py",
                            "line": 100,
                            "character": 1,
                        },
                        ctx,
                    )
                )
                == "No implementation found"
            )
            assert (
                asyncio.run(
                    dispatch.execute(
                        {
                            "operation": "prepareCallHierarchy",
                            "filePath": "sample.py",
                            "line": 100,
                            "character": 1,
                        },
                        ctx,
                    )
                )
                == "No call hierarchy item found"
            )
            assert (
                asyncio.run(
                    dispatch.execute({"operation": "workspaceSymbol", "query": "missing"}, ctx)
                )
                == "No workspace symbols found"
            )
        finally:
            lsp_tool.close()

    def test_unsupported_capabilities_return_actionable_fallback(self, tmp_path: Path) -> None:
        target = tmp_path / "sample.py"
        target.write_text("x = 1\n", encoding="utf-8")
        lsp_tool = _make_real_lsp_tool(tmp_path, "--restricted-capabilities")
        dispatch = LSPDispatchTool()
        ctx = ToolContext(workspace_root=tmp_path, lsp_tool=lsp_tool)
        try:
            impl = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "goToImplementation",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 1,
                    },
                    ctx,
                )
            )
            calls = asyncio.run(
                dispatch.execute(
                    {
                        "operation": "incomingCalls",
                        "filePath": "sample.py",
                        "line": 1,
                        "character": 1,
                    },
                    ctx,
                )
            )
            workspace = asyncio.run(
                dispatch.execute(
                    {"operation": "workspaceSymbol", "query": "x", "filePath": "sample.py"}, ctx
                )
            )
        finally:
            lsp_tool.close()

        assert "implementationProvider" in impl
        assert "callHierarchyProvider" in calls
        assert "workspaceSymbolProvider" in workspace
        for result in (impl, calls, workspace):
            assert "LSP operation unavailable" in result
            assert "Use Grep or Read instead" in result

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

        missing_query = asyncio.run(dispatch.execute({"operation": "workspaceSymbol"}, ctx))
        assert "'query'" in missing_query

        blank_query = asyncio.run(
            dispatch.execute({"operation": "workspaceSymbol", "query": "   "}, ctx)
        )
        assert "'query'" in blank_query

        missing_file_path = asyncio.run(
            dispatch.execute({"operation": "goToImplementation", "line": 1, "character": 1}, ctx)
        )
        assert "'filePath' is required" in missing_file_path

        bad_position = asyncio.run(
            dispatch.execute(
                {
                    "operation": "incomingCalls",
                    "filePath": "a.py",
                    "line": 0,
                    "character": 1,
                },
                ctx,
            )
        )
        assert "'line' and 'character'" in bad_position

        missing_hint_file = asyncio.run(
            dispatch.execute(
                {"operation": "workspaceSymbol", "query": "x", "filePath": "missing.py"}, ctx
            )
        )
        assert missing_hint_file == "Error: file not found: missing.py"

        unknown = asyncio.run(dispatch.execute({"operation": "rename", "filePath": "a.py"}, ctx))
        assert unknown == "Error: unsupported LSP operation 'rename'"
