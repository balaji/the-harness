"""Deterministic stdio JSON-RPC 2.0 LSP server used by unit tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

_BASE_CAPABILITIES: dict[str, Any] = {
    "definitionProvider": True,
    "referencesProvider": True,
    "hoverProvider": True,
    "documentSymbolProvider": True,
}
_ADVANCED_CAPABILITIES: dict[str, Any] = {
    "workspaceSymbolProvider": True,
    "implementationProvider": True,
    "typeDefinitionProvider": True,
    "callHierarchyProvider": True,
}


def _send(payload: dict[str, Any], lock: threading.Lock) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    with lock:
        sys.stdout.buffer.write(header + body)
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


def _publish_diagnostics(
    uri: str,
    version: int | None,
    text: str,
    lock: threading.Lock,
    *,
    delay: float = 0.0,
    unversioned: bool = False,
) -> None:
    def _emit() -> None:
        if delay > 0:
            time.sleep(delay)
        diags = (
            [
                {
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 0, "character": 5},
                    },
                    "severity": 1,
                    "message": "Found BUG token",
                }
            ]
            if "BUG" in text
            else []
        )
        params: dict[str, Any] = {"uri": uri, "diagnostics": diags}
        if not unversioned and version is not None:
            params["version"] = version
        _send(
            {"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": params}, lock
        )

    if delay > 0:
        threading.Thread(target=_emit, daemon=True).start()
    else:
        _emit()


def _first_uri(docs: dict[str, tuple[int, str]]) -> str:
    if docs:
        return next(iter(docs))
    return (Path.cwd() / "sample.py").resolve().as_uri()


def _range(line: int, character: int) -> dict[str, Any]:
    return {
        "start": {"line": line, "character": character},
        "end": {"line": line, "character": character + 6},
    }


def _call_item(
    name: str, uri: str, line: int, character: int, detail: str = "() -> int"
) -> dict[str, Any]:
    return {
        "name": name,
        "kind": 12,
        "detail": detail,
        "uri": uri,
        "range": _range(line, character),
        "selectionRange": _range(line, character),
    }


def _handle_request(
    msg: dict[str, Any],
    args: argparse.Namespace,
    lock: threading.Lock,
    docs: dict[str, tuple[int, str]],
) -> None:
    req_id = msg["id"]
    method = msg["method"]
    params = msg.get("params") or {}
    if method == "initialize":
        _send_initialize(req_id, args, lock)
    elif method == "shutdown":
        _send({"jsonrpc": "2.0", "id": req_id, "result": None}, lock)
    elif method == "textDocument/definition":
        if args.crash_on_request:
            os._exit(1)
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)
        uri = params["textDocument"]["uri"]
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "uri": uri,
                    "range": {
                        "start": {"line": 0, "character": 4},
                        "end": {"line": 0, "character": 10},
                    },
                },
            },
            lock,
        )
    elif method == "textDocument/references":
        uri = params["textDocument"]["uri"]
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": [
                    {
                        "uri": uri,
                        "range": {
                            "start": {"line": 0, "character": 4},
                            "end": {"line": 0, "character": 10},
                        },
                    },
                    {
                        "uri": uri,
                        "range": {
                            "start": {"line": 2, "character": 7},
                            "end": {"line": 2, "character": 13},
                        },
                    },
                ],
            },
            lock,
        )
    elif method == "textDocument/hover":
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": "```python\ndef compute(x: int) -> int\n```\nCompute value.",
                    }
                },
            },
            lock,
        )
    elif method == "textDocument/documentSymbol":
        _send_document_symbols(req_id, params, lock, docs)
    elif _handle_advanced_request(req_id, method, params, lock, docs):
        return
    else:
        _send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            },
            lock,
        )


def _send_initialize(req_id: Any, args: argparse.Namespace, lock: threading.Lock) -> None:
    if args.server_requests:
        _send(
            {
                "jsonrpc": "2.0",
                "id": "srv-1",
                "method": "workspace/configuration",
                "params": {"items": [{"section": "python"}]},
            },
            lock,
        )
        _send(
            {
                "jsonrpc": "2.0",
                "id": "srv-2",
                "method": "client/registerCapability",
                "params": {"registrations": []},
            },
            lock,
        )
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "capabilities": {
                    **_BASE_CAPABILITIES,
                    **({} if args.restricted_capabilities else _ADVANCED_CAPABILITIES),
                }
            },
        },
        lock,
    )


def _send_document_symbols(
    req_id: Any,
    params: dict[str, Any],
    lock: threading.Lock,
    docs: dict[str, tuple[int, str]],
) -> None:
    uri = params["textDocument"]["uri"]
    _, text = docs.get(uri, (1, ""))
    _send(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": [
                {
                    "name": "Sample",
                    "kind": 5,
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": max(1, len(text.splitlines()) - 1), "character": 0},
                    },
                    "selectionRange": {
                        "start": {"line": 0, "character": 6},
                        "end": {"line": 0, "character": 12},
                    },
                    "children": [
                        {
                            "name": "run",
                            "kind": 6,
                            "detail": "() -> None",
                            "range": {
                                "start": {"line": 1, "character": 4},
                                "end": {"line": 2, "character": 0},
                            },
                            "selectionRange": {
                                "start": {"line": 1, "character": 8},
                                "end": {"line": 1, "character": 11},
                            },
                        }
                    ],
                }
            ],
        },
        lock,
    )


def _handle_advanced_request(
    req_id: Any,
    method: str,
    params: dict[str, Any],
    lock: threading.Lock,
    docs: dict[str, tuple[int, str]],
) -> bool:
    handlers = {
        "workspace/symbol": lambda: _send_workspace_symbol(req_id, params, lock, docs),
        "textDocument/implementation": lambda: _send_implementation(req_id, params, lock),
        "textDocument/typeDefinition": lambda: _send_type_definition(req_id, params, lock),
        "textDocument/prepareCallHierarchy": lambda: _send_prepare_call_hierarchy(
            req_id, params, lock
        ),
        "callHierarchy/incomingCalls": lambda: _send_incoming_calls(req_id, params, lock),
        "callHierarchy/outgoingCalls": lambda: _send_outgoing_calls(req_id, params, lock),
    }
    handler = handlers.get(method)
    if handler is None:
        return False
    handler()
    return True


def _send_workspace_symbol(
    req_id: Any,
    params: dict[str, Any],
    lock: threading.Lock,
    docs: dict[str, tuple[int, str]],
) -> None:
    query = str(params.get("query", ""))
    if query == "missing":
        result: list[dict[str, Any]] = []
    else:
        result = [
            {
                "name": query,
                "kind": 12,
                "containerName": "sample",
                "location": {"uri": _first_uri(docs), "range": _range(0, 4)},
            }
        ]
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def _send_implementation(req_id: Any, params: dict[str, Any], lock: threading.Lock) -> None:
    position = params.get("position") or {}
    if position.get("line") == 99:
        result: Any = []
    else:
        result = {"uri": params["textDocument"]["uri"], "range": _range(1, 4)}
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def _send_type_definition(req_id: Any, params: dict[str, Any], lock: threading.Lock) -> None:
    result = {"uri": params["textDocument"]["uri"], "range": _range(2, 8)}
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def _send_prepare_call_hierarchy(req_id: Any, params: dict[str, Any], lock: threading.Lock) -> None:
    position = params.get("position") or {}
    if position.get("line") == 99:
        result: Any = None
    else:
        result = _call_item("compute", params["textDocument"]["uri"], 0, 4)
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def _send_incoming_calls(req_id: Any, params: dict[str, Any], lock: threading.Lock) -> None:
    item = params.get("item") or {}
    if item.get("name") == "leaf":
        result: Any = []
    else:
        result = [
            {
                "from": _call_item("caller", item.get("uri", ""), 3, 4),
                "fromRanges": [_range(4, 10)],
            }
        ]
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def _send_outgoing_calls(req_id: Any, params: dict[str, Any], lock: threading.Lock) -> None:
    item = params.get("item") or {}
    result = [
        {
            "to": _call_item("helper", item.get("uri", ""), 4, 4),
            "fromRanges": [_range(1, 10)],
        }
    ]
    _send({"jsonrpc": "2.0", "id": req_id, "result": result}, lock)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-requests", action="store_true")
    parser.add_argument("--crash-on-request", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--diag-delay", type=float, default=0.0)
    parser.add_argument("--unversioned-diags", action="store_true")
    parser.add_argument("--stderr-noise", action="store_true")
    parser.add_argument("--restricted-capabilities", action="store_true")
    args = parser.parse_args()

    if args.stderr_noise:
        sys.stderr.write("fake lsp starting up\n")
        sys.stderr.flush()

    lock = threading.Lock()
    docs: dict[str, tuple[int, str]] = {}

    while True:
        msg = _read()
        if msg is None:
            return
        method = msg.get("method")
        if "id" in msg and method is not None:
            _handle_request(msg, args, lock, docs)
        elif method == "exit":
            return
        elif method == "textDocument/didOpen":
            doc = msg["params"]["textDocument"]
            docs[doc["uri"]] = (doc["version"], doc["text"])
            _publish_diagnostics(
                doc["uri"],
                doc["version"],
                doc["text"],
                lock,
                delay=args.diag_delay,
                unversioned=args.unversioned_diags,
            )
        elif method == "textDocument/didChange":
            doc = msg["params"]["textDocument"]
            text = msg["params"]["contentChanges"][0]["text"]
            docs[doc["uri"]] = (doc["version"], text)
            _publish_diagnostics(
                doc["uri"],
                doc["version"],
                text,
                lock,
                delay=args.diag_delay,
                unversioned=args.unversioned_diags,
            )
        elif method == "textDocument/didClose":
            docs.pop(msg["params"]["textDocument"]["uri"], None)


if __name__ == "__main__":
    main()
