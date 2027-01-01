"""Stdio JSON-RPC 2.0 mock LSP server for live LLM evaluation tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _send(payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    sys.stdout.buffer.flush()


def _read() -> dict[str, Any] | None:
    content_length: int | None = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            content_length = int(value.strip())
    if content_length is None:
        return None
    buf = b""
    while len(buf) < content_length:
        chunk = sys.stdin.buffer.read(content_length - len(buf))
        if not chunk:
            return None
        buf += chunk
    return json.loads(buf.decode("utf-8"))


def _location(path: Path, line: int, character: int) -> dict[str, Any]:
    return {
        "uri": path.resolve().as_uri(),
        "range": {
            "start": {"line": line, "character": character},
            "end": {"line": line, "character": character + 13},
        },
    }


def _range(line: int, character: int) -> dict[str, Any]:
    return {
        "start": {"line": line, "character": character},
        "end": {"line": line, "character": character + 13},
    }


def _publish_calculator_diags(uri: str, version: int, text: str) -> None:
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
    _send(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "version": version, "diagnostics": diagnostics},
        }
    )


def _handle_request(msg: dict[str, Any], scenario: str, workspace: Path) -> None:
    req_id = msg["id"]
    method = msg["method"]
    if method == "initialize":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "capabilities": {
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "hoverProvider": True,
                        "documentSymbolProvider": True,
                        "workspaceSymbolProvider": True,
                        "implementationProvider": True,
                        "typeDefinitionProvider": True,
                        "callHierarchyProvider": True,
                    }
                },
            }
        )
    elif method == "shutdown":
        _send({"jsonrpc": "2.0", "id": req_id, "result": None})
    elif method == "textDocument/definition" and scenario == "definition":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": _location(workspace / "pricing.py", 0, 4),
            }
        )
    elif method == "textDocument/references" and scenario == "references":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": [
                    _location(workspace / "pricing.py", 0, 4),
                    _location(workspace / "checkout.py", 4, 11),
                    _location(workspace / "invoice.py", 3, 11),
                ],
            }
        )
    elif method == "textDocument/hover" and scenario == "hover":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": "```python\ndef compute_total(subtotal: int, tax: int) -> int\n```",
                    }
                },
            }
        )
    elif method == "textDocument/documentSymbol" and scenario == "symbols":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": [
                    {
                        "name": "compute_total",
                        "kind": 12,
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 1, "character": 0},
                        },
                        "selectionRange": {
                            "start": {"line": 0, "character": 4},
                            "end": {"line": 0, "character": 17},
                        },
                    }
                ],
            }
        )
    elif _handle_advanced_request(req_id, method, scenario, workspace):
        return
    else:
        _send({"jsonrpc": "2.0", "id": req_id, "result": None})


def _handle_advanced_request(req_id: Any, method: str, scenario: str, workspace: Path) -> bool:
    if method == "workspace/symbol" and scenario == "workspace_symbol":
        _send_workspace_symbol(req_id, workspace)
    elif method == "textDocument/implementation" and scenario == "implementation":
        _send_location(req_id, workspace / "implementations.py", 1, 6)
    elif method == "textDocument/typeDefinition" and scenario == "type_definition":
        _send_location(req_id, workspace / "types.py", 0, 6)
    elif method == "textDocument/prepareCallHierarchy" and scenario == "call_hierarchy":
        _send_prepare_call_hierarchy(req_id, workspace)
    elif method == "callHierarchy/incomingCalls" and scenario == "call_hierarchy":
        _send_incoming_calls(req_id, workspace)
    elif method == "callHierarchy/outgoingCalls" and scenario == "call_hierarchy":
        _send_outgoing_calls(req_id, workspace)
    else:
        return False
    return True


def _send_location(req_id: Any, path: Path, line: int, character: int) -> None:
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": _location(path, line, character),
        }
    )


def _send_workspace_symbol(req_id: Any, workspace: Path) -> None:
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": [
                {
                    "name": "compute_total",
                    "kind": 12,
                    "containerName": "pricing",
                    "location": _location(workspace / "pricing.py", 0, 4),
                }
            ],
        }
    )


def _send_prepare_call_hierarchy(req_id: Any, workspace: Path) -> None:
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "name": "compute_total",
                "kind": 12,
                "detail": "(subtotal: int, tax: int) -> int",
                "uri": (workspace / "pricing.py").resolve().as_uri(),
                "range": _range(0, 4),
                "selectionRange": _range(0, 4),
            },
        }
    )


def _send_incoming_calls(req_id: Any, workspace: Path) -> None:
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": [
                {
                    "from": {
                        "name": "finalize_order",
                        "kind": 12,
                        "detail": "(subtotal: int, tax: int) -> int",
                        "uri": (workspace / "checkout.py").resolve().as_uri(),
                        "range": _range(3, 4),
                        "selectionRange": _range(3, 4),
                    },
                    "fromRanges": [_range(4, 11)],
                }
            ],
        }
    )


def _send_outgoing_calls(req_id: Any, workspace: Path) -> None:
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": [
                {
                    "to": {
                        "name": "apply_tax",
                        "kind": 12,
                        "detail": "(subtotal: int, tax: int) -> int",
                        "uri": (workspace / "utils.py").resolve().as_uri(),
                        "range": _range(1, 4),
                        "selectionRange": _range(1, 4),
                    },
                    "fromRanges": [_range(1, 11)],
                }
            ],
        }
    )


def main() -> None:
    scenario = sys.argv[1]
    workspace = Path(sys.argv[2]).resolve()
    while True:
        msg = _read()
        if msg is None:
            return
        method = msg.get("method")
        if "id" in msg and method is not None:
            _handle_request(msg, scenario, workspace)
        elif method == "exit":
            return
        elif scenario == "diagnostics" and method == "textDocument/didOpen":
            doc = msg["params"]["textDocument"]
            _publish_calculator_diags(doc["uri"], doc["version"], doc["text"])
        elif scenario == "diagnostics" and method == "textDocument/didChange":
            doc = msg["params"]["textDocument"]
            text = msg["params"]["contentChanges"][0]["text"]
            _publish_calculator_diags(doc["uri"], doc["version"], text)


if __name__ == "__main__":
    main()
