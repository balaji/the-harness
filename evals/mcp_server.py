"""Standalone deterministic stdio MCP server for live LLM evals."""

from __future__ import annotations

import hashlib
import json
import sys
from typing import Any

_RELEASE_CODES: dict[str, str] = {
    "kestrel": "KST-7429-OMEGA",
    "cobalt": "CBL-3184-SIGMA",
    "lantern": "LNT-9051-DELTA",
}

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_release_code",
        "description": "Look up the official release code for an internal project codename.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "codename": {
                    "type": "string",
                    "description": "Project codename (e.g. kestrel, cobalt, lantern).",
                }
            },
            "required": ["codename"],
        },
    },
    {
        "name": "compute_checksum",
        "description": "Compute a deterministic 8-character SHA-256 checksum tag for text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Input string to digest."}},
            "required": ["text"],
        },
    },
]


def _send(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "lookup_release_code":
        codename = str(args.get("codename", "")).strip().lower()
        code = _RELEASE_CODES.get(codename)
        if code is None:
            return {
                "content": [{"type": "text", "text": f"Unknown codename: {codename}"}],
                "isError": True,
            }
        return {"content": [{"type": "text", "text": code}]}
    if name == "compute_checksum":
        text = str(args.get("text", ""))
        tag = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return {"content": [{"type": "text", "text": tag}]}
    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


def main() -> None:
    """Serve MCP stdio JSON-RPC 2.0 requests until EOF."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "eval-release", "version": "1.0.0"},
                    },
                }
            )
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOLS}})
        elif method == "tools/call":
            params = msg.get("params") or {}
            result = _handle_tool_call(str(params.get("name", "")), params.get("arguments") or {})
            _send({"jsonrpc": "2.0", "id": req_id, "result": result})
        elif method == "ping" and req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "result": {}})


if __name__ == "__main__":
    main()
