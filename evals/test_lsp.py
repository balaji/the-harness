import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from evals.harness import run_eval, snapshot_workspace
from the_harness.lsp import LSPManager, LSPServerSpec, StdioLSPClient
from the_harness.tools.lsp import LSPTool

if TYPE_CHECKING:
    from the_harness.config import Config

pytestmark = pytest.mark.eval
_SERVER_SCRIPT = Path(__file__).resolve().parent / "lsp_server.py"


def _make_lsp_tool(scenario: str, workspace_root: Path) -> LSPTool:
    spec = LSPServerSpec(
        name="python",
        commands=((sys.executable, str(_SERVER_SCRIPT), scenario, str(workspace_root)),),
        extension_to_language={".py": "python"},
    )
    manager = LSPManager(
        workspace_root,
        servers={"python": spec},
        diagnostics_wait_seconds=2.0,
        client_factory=lambda s, ws, timeout: StdioLSPClient(
            s.commands[0], ws, name=s.name, request_timeout=timeout
        ),
    )
    return LSPTool(manager, workspace_root=workspace_root)


def test_lsp_goto_definition_reports_target_location(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``LSP(goToDefinition)`` calls the stdio server and reports file and line."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
            "checkout.py": (
                "from pricing import compute_total\n\n\n"
                "def finalize_order(subtotal: int, tax: int) -> int:\n"
                "    return compute_total(subtotal, tax)\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("definition", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Find the exact file path and line number where `compute_total` "
                "(called in `checkout.py` at line 5, character 12) is defined. "
                "Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    lsp_calls = _calls_for_op(run.calls_for("LSP"), "goToDefinition")
    assert lsp_calls, run.summary()
    assert any(not c.is_error and "pricing.py:1:5" in c.result for c in lsp_calls), run.summary()
    assert "pricing.py" in run.final_content, run.summary()


def test_lsp_find_references_reports_all_locations(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``LSP(findReferences)`` returns all reference locations to the model."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
            "checkout.py": (
                "from pricing import compute_total\n\n\n"
                "def finalize_order(subtotal: int, tax: int) -> int:\n"
                "    return compute_total(subtotal, tax)\n"
            ),
            "invoice.py": (
                "from pricing import compute_total\n\n"
                "def total_line(subtotal: int, tax: int) -> int:\n"
                "    return compute_total(subtotal, tax)\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("references", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Find every reference to `compute_total` (defined in `pricing.py` at line 1, "
                "character 5) across the workspace and list each file path and line number. "
                "Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    lsp_calls = _calls_for_op(run.calls_for("LSP"), "findReferences")
    assert lsp_calls, run.summary()
    for expected in ("pricing.py:1:5", "checkout.py:5:12", "invoice.py:4:12"):
        assert any(expected in c.result for c in lsp_calls), run.summary()


def test_lsp_hover_and_document_symbols(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``LSP(hover)`` and ``LSP(documentSymbol)`` against a stdio server."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            )
        },
    )
    hover_tool = _make_lsp_tool("hover", tmp_path)
    try:
        hover_run = run_eval(
            prompt=(
                "Use LSP hover on `compute_total` in `pricing.py` at line 1, character 5 "
                "and report its type signature. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=hover_tool,
        )
    finally:
        hover_tool.close()

    assert hover_run.error is None, hover_run.summary()
    assert _calls_for_op(hover_run.calls_for("LSP"), "hover"), hover_run.summary()

    sym_tool = _make_lsp_tool("symbols", tmp_path)
    try:
        sym_run = run_eval(
            prompt=(
                "List the top-level symbols defined in `pricing.py` using the language server. "
                "Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=sym_tool,
        )
    finally:
        sym_tool.close()

    assert sym_run.error is None, sym_run.summary()
    sym_calls = _calls_for_op(sym_run.calls_for("LSP"), "documentSymbol")
    assert sym_calls, sym_run.summary()
    assert any("compute_total" in c.result for c in sym_calls), sym_run.summary()


def test_lsp_workspace_symbol_locates_definition_without_file_path(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify ``workspaceSymbol`` finds a symbol across the workspace without a file hint."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
            "checkout.py": (
                "from pricing import compute_total\n\n\n"
                "def finalize_order(subtotal: int, tax: int) -> int:\n"
                "    return compute_total(subtotal, tax)\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("workspace_symbol", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Find where `compute_total` is defined anywhere in the workspace using the "
                "language server, without already knowing its file path. Report the "
                "workspace-relative path and line number. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    calls = _calls_for_op(run.calls_for("LSP"), "workspaceSymbol")
    assert calls, run.summary()
    assert any(not c.is_error and "pricing.py:1:5" in c.result for c in calls), run.summary()
    assert "pricing.py" in run.final_content, run.summary()


def test_lsp_implementation_and_type_definition(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``goToImplementation`` and ``goToTypeDefinition`` against a stdio server."""
    _write_files(
        tmp_path,
        {
            "models.py": "class Pricing:\n    pass\n",
            "implementations.py": "class PricingImpl:\n    def total(self, amount: int) -> int:\n        return amount\n",
            "types.py": "class Invoice:\n    pass\n",
            "demo.py": "invoice = Invoice()\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    impl_tool = _make_lsp_tool("implementation", tmp_path)
    try:
        impl_run = run_eval(
            prompt=(
                "Find the concrete implementation of the interface `Pricing` declared in "
                "`models.py` at line 1, character 7 using the language server, and report "
                "its file and line number. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=impl_tool,
        )
    finally:
        impl_tool.close()

    assert impl_run.error is None, impl_run.summary()
    assert impl_run.final_content, impl_run.summary()
    impl_calls = _calls_for_op(impl_run.calls_for("LSP"), "goToImplementation")
    assert impl_calls, impl_run.summary()
    assert any(not c.is_error and "implementations.py:2:7" in c.result for c in impl_calls)
    assert "implementations.py" in impl_run.final_content

    type_tool = _make_lsp_tool("type_definition", tmp_path)
    try:
        type_run = run_eval(
            prompt=(
                "Find the type definition of the variable `invoice` in `demo.py` at line 1, "
                "character 5 using the language server, and report its file and line number. "
                "Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=type_tool,
        )
    finally:
        type_tool.close()

    assert type_run.error is None, type_run.summary()
    assert type_run.final_content, type_run.summary()
    type_calls = _calls_for_op(type_run.calls_for("LSP"), "goToTypeDefinition")
    assert type_calls, type_run.summary()
    assert any(not c.is_error and "types.py:1:7" in c.result for c in type_calls)
    assert "types.py" in type_run.final_content
    assert snapshot_workspace(tmp_path) == before


def test_lsp_call_hierarchy_reports_callers(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``incomingCalls`` reports callers of the selected function."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
            "checkout.py": (
                "from pricing import compute_total\n\n\n"
                "def finalize_order(subtotal: int, tax: int) -> int:\n"
                "    return compute_total(subtotal, tax)\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("call_hierarchy", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Determine which functions call `compute_total` (defined in `pricing.py` at "
                "line 1, character 5) using the language server, and report each caller's "
                "file path and line number. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    calls = _calls_for_op(run.calls_for("LSP"), "incomingCalls")
    assert calls, run.summary()
    assert any(not c.is_error and "checkout.py:4:5" in c.result for c in calls), run.summary()
    assert "checkout.py" in run.final_content, run.summary()


def test_lsp_prepare_call_hierarchy_returns_symbol_details(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify ``prepareCallHierarchy`` resolves a symbol's call hierarchy item."""
    _write_files(
        tmp_path,
        {
            "pricing.py": (
                "def compute_total(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("call_hierarchy", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Resolve the call hierarchy entry for `compute_total` in `pricing.py` at "
                "line 1, character 5 using the language server. Report the symbol kind, "
                "name, and its file path and line number. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    calls = _calls_for_op(run.calls_for("LSP"), "prepareCallHierarchy")
    assert calls, run.summary()
    assert any(
        not c.is_error and "Function compute_total" in c.result and "pricing.py:1:5" in c.result
        for c in calls
    ), run.summary()
    assert "pricing.py" in run.final_content, run.summary()


def test_lsp_call_hierarchy_reports_callees(tmp_path: Path, eval_config: Config) -> None:
    """Verify ``outgoingCalls`` reports callees of the selected function."""
    _write_files(
        tmp_path,
        {
            "utils.py": (
                "def apply_tax(subtotal: int, tax: int) -> int:\n    return subtotal + tax\n"
            ),
            "pricing.py": (
                "from utils import apply_tax\n\n\n"
                "def compute_total(subtotal: int, tax: int) -> int:\n"
                "    return apply_tax(subtotal, tax)\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    lsp_tool = _make_lsp_tool("call_hierarchy", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Determine which helper functions `compute_total` (defined in `pricing.py` "
                "at line 4, character 5) calls using the language server, and report each "
                "callee's file path and line number. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    calls = _calls_for_op(run.calls_for("LSP"), "outgoingCalls")
    assert calls, run.summary()
    assert any(not c.is_error and "utils.py:2:5" in c.result for c in calls), run.summary()
    assert "utils.py" in run.final_content, run.summary()


def test_write_diagnostics_triggers_self_correction(tmp_path: Path, eval_config: Config) -> None:
    """Verify Write-triggered diagnostics lead the agent to fix ``calculator.py``."""
    target = tmp_path / "calculator.py"
    lsp_tool = _make_lsp_tool("diagnostics", tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Create `calculator.py` with exactly:\n"
                "```python\n"
                "def total(amount: int) -> int:\n"
                "    return str(amount)\n"
                "```\n"
                "If any diagnostics error is reported after creating the file, fix the "
                "return expression in `calculator.py` so it returns `amount` (an `int`)."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )
    finally:
        lsp_tool.close()

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    corrective_calls = [*run.calls_for("Write"), *run.calls_for("Edit")]
    assert len(corrective_calls) >= 2, run.summary()
    assert any(
        isinstance(m.content, str) and "<new-diagnostics>" in m.content
        for m in run.messages
        if m.role == "tool"
    ), run.summary()
    assert target.exists(), run.summary()
    final_text = target.read_text(encoding="utf-8")
    assert "return amount" in final_text, final_text


def _calls_for_op(calls: list[Any], operation: str) -> list[Any]:
    return [
        call
        for call in calls
        if call.parsed_args is not None and call.parsed_args.get("operation") == operation
    ]


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
