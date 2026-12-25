from pathlib import Path
from typing import Any

import pytest

from evals.harness import run_eval, snapshot_workspace
from evals.lsp_server import LocalLSPServer
from the_harness.config import Config
from the_harness.lsp.lsp_client import LSPClient
from the_harness.tools.lsp import LSPTool

pytestmark = pytest.mark.eval


def test_lsp_goto_definition_reports_target_location(
    tmp_path: Path, eval_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ``LSP(goToDefinition)`` calls the server and reports file and line."""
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
    target_loc = _location(tmp_path / "pricing.py", line=0, character=4)

    def on_request(method: str, _params: dict[str, Any]) -> Any:
        return target_loc if method == "textDocument/definition" else None

    with LocalLSPServer(on_request=on_request) as server:
        lsp_tool = _connect_lsp(server.url, tmp_path, monkeypatch)
        run = run_eval(
            prompt=(
                "Use the LSP tool with operation `goToDefinition` on the `compute_total` call "
                "in `checkout.py` at line 5, character 12. Report the exact file path and line "
                "number where `compute_total` is defined. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    lsp_calls = _calls_for_op(run.calls_for("LSP"), "goToDefinition")
    assert lsp_calls, run.summary()
    assert any(not c.is_error and "pricing.py:1:5" in c.result for c in lsp_calls), run.summary()
    assert "pricing.py" in run.final_content, run.summary()
    assert "1" in run.final_content, run.summary()
    assert any(method == "textDocument/definition" for method, _ in server.requests)
    assert any(method == "textDocument/didOpen" for method, _ in server.notifications)


def test_lsp_find_references_reports_all_locations(
    tmp_path: Path, eval_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    locations = [
        _location(tmp_path / "pricing.py", line=0, character=4),
        _location(tmp_path / "checkout.py", line=4, character=11),
        _location(tmp_path / "invoice.py", line=3, character=11),
    ]

    def on_request(method: str, _params: dict[str, Any]) -> Any:
        return locations if method == "textDocument/references" else None

    with LocalLSPServer(on_request=on_request) as server:
        lsp_tool = _connect_lsp(server.url, tmp_path, monkeypatch)
        run = run_eval(
            prompt=(
                "Use the LSP tool with operation `findReferences` on `compute_total` in "
                "`pricing.py` at line 1, character 5. List every file path and line number "
                "returned. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    lsp_calls = _calls_for_op(run.calls_for("LSP"), "findReferences")
    assert lsp_calls, run.summary()
    for expected in ("pricing.py:1:5", "checkout.py:5:12", "invoice.py:4:12"):
        assert any(expected in c.result for c in lsp_calls), run.summary()
    for filename in ("pricing.py", "checkout.py", "invoice.py"):
        assert filename in run.final_content, run.summary()
    assert any(method == "textDocument/references" for method, _ in server.requests)


def test_write_diagnostics_triggers_self_correction(
    tmp_path: Path, eval_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Write-triggered diagnostics lead the agent to fix ``calculator.py``."""
    target = tmp_path / "calculator.py"

    with LocalLSPServer(on_notify=_calculator_diagnostics) as server:
        lsp_tool = _connect_lsp(server.url, tmp_path, monkeypatch)
        run = run_eval(
            prompt=(
                "Create `calculator.py` using the Write tool with exactly:\n"
                "```python\n"
                "def total(amount: int) -> int:\n"
                "    return str(amount)\n"
                "```\n"
                "Then, if any `<new-diagnostics>` error appears in the tool response, fix the "
                "return expression in `calculator.py` with a follow-up Write call so it returns "
                "`amount` (an `int`)."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            lsp_tool=lsp_tool,
        )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert len(run.calls_for("Write")) >= 2, run.summary()
    assert any(
        isinstance(m.content, str) and "<new-diagnostics>" in m.content
        for m in run.messages
        if m.role == "tool"
    ), run.summary()
    assert [m for m, _ in server.notifications[:2]] == [
        "textDocument/didOpen",
        "textDocument/didChange",
    ]
    assert target.exists(), run.summary()
    final_text = target.read_text(encoding="utf-8")
    assert "def total(amount: int) -> int:" in final_text, final_text
    assert "str(amount)" not in final_text, final_text
    assert "return amount" in final_text, final_text


def _calculator_diagnostics(method: str, params: dict[str, Any]) -> list[dict[str, Any]] | None:
    if method not in {"textDocument/didOpen", "textDocument/didChange"}:
        return None
    doc = params["textDocument"]
    text = doc["text"] if method == "textDocument/didOpen" else params["contentChanges"][0]["text"]
    diagnostics = (
        [
            {
                "range": {
                    "start": {"line": 1, "character": 11},
                    "end": {"line": 1, "character": 22},
                },
                "severity": 1,
                "message": "Type 'str' is not assignable to return type 'int'",
            }
        ]
        if "str(amount)" in text
        else []
    )
    return [
        {
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": doc["uri"], "version": doc["version"], "diagnostics": diagnostics},
        }
    ]


def _connect_lsp(url: str, workspace_root: Path, monkeypatch: pytest.MonkeyPatch) -> LSPTool:
    monkeypatch.setenv("CODECRAFTERS_LSP_URL", url)
    client = LSPClient.from_environment()
    assert client is not None
    return LSPTool(client, workspace_root=workspace_root)


def _location(path: Path, *, line: int, character: int) -> dict[str, Any]:
    return {
        "uri": path.resolve().as_uri(),
        "range": {
            "start": {"line": line, "character": character},
            "end": {"line": line, "character": character + 13},
        },
    }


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
