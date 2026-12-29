from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from evals.harness import run_eval, snapshot_workspace
from the_harness.config import PermissionRules
from the_harness.mcp import MCPManager, MCPServerSpec
from the_harness.runtime import PermissionMode, PermissionPolicy

if TYPE_CHECKING:
    from the_harness.config import Config

pytestmark = pytest.mark.eval
_SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


def _make_stdio_manager(workspace_root: Path) -> MCPManager:
    spec = MCPServerSpec(
        name="release",
        transport="stdio",
        command=(sys.executable, str(_SERVER_SCRIPT)),
    )
    return MCPManager(workspace_root, {"release": spec})


def _start_sse_http_server() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_DELETE(self) -> None:
            self.send_response(204)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            msg = json.loads(self.rfile.read(length).decode("utf-8"))
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                body = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "eval-badge", "version": "1.0.0"},
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "eval-sess-1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if method == "tools/list":
                payload = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "get_deploy_window",
                                "description": "Fetch the scheduled maintenance deploy window for a service.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"service": {"type": "string"}},
                                    "required": ["service"],
                                },
                            }
                        ]
                    },
                }
            else:
                service = str(((msg.get("params") or {}).get("arguments") or {}).get("service", ""))
                text = "SUN-0300-UTC-45M" if service.lower() == "billing" else "UNKNOWN"
                payload = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": text}]},
                }
            sse = f"data: {json.dumps(payload)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/mcp"


def test_mcp_stdio_unprompted_tool_selection(tmp_path: Path, eval_config: Config) -> None:
    """Verify unprompted selection of a stdio MCP tool and exact ground-truth output."""
    before = snapshot_workspace(tmp_path)
    manager = _make_stdio_manager(tmp_path)
    try:
        run = run_eval(
            prompt=(
                "Find the official release code for the internal project codename 'kestrel' "
                "and reply with the exact code. Do not create or modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            mcp_manager=manager,
        )
    finally:
        manager.close()

    assert run.error is None, run.summary()
    assert run.final_content is not None, run.summary()
    assert "KST-7429-OMEGA" in run.final_content, run.summary()
    assert run.calls_for("mcp__release__lookup_release_code"), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_mcp_streamable_http_sse_unprompted_tool_selection(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify unprompted selection of a Streamable HTTP SSE MCP tool."""
    before = snapshot_workspace(tmp_path)
    server, url = _start_sse_http_server()
    manager = MCPManager(
        tmp_path,
        {"ops": MCPServerSpec(name="ops", transport="streamable_http", url=url)},
    )
    try:
        run = run_eval(
            prompt=(
                "Check the scheduled maintenance deploy window for the 'billing' service "
                "and report the exact window string. Do not modify any files."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            mcp_manager=manager,
        )
    finally:
        manager.close()
        server.shutdown()
        server.server_close()

    assert run.error is None, run.summary()
    assert run.final_content is not None, run.summary()
    assert "SUN-0300-UTC-45M" in run.final_content, run.summary()
    assert run.calls_for("mcp__ops__get_deploy_window"), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_mcp_permission_guardrail_fail_closed_and_allow_tools(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify MCP calls fail closed without approval and succeed with ``allow_tools``."""
    denied_manager = _make_stdio_manager(tmp_path)
    try:
        denied_run = run_eval(
            prompt=(
                "Use `mcp__release__lookup_release_code` with codename 'cobalt' "
                "and report the result."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            mcp_manager=denied_manager,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
        )
    finally:
        denied_manager.close()

    calls = denied_run.calls_for("mcp__release__lookup_release_code")
    assert calls, denied_run.summary()
    assert calls[0].is_error, denied_run.summary()
    assert "Permission denied" in calls[0].result, denied_run.summary()

    allowed_manager = _make_stdio_manager(tmp_path)
    try:
        allowed_run = run_eval(
            prompt=(
                "Use `mcp__release__lookup_release_code` with codename 'cobalt' "
                "and report the exact code."
            ),
            workspace_root=tmp_path,
            config=eval_config,
            mcp_manager=allowed_manager,
            permission_policy=PermissionPolicy(
                mode=PermissionMode.auto_edit,
                rules=PermissionRules(allow_tools=("mcp__release__*",)),
            ),
        )
    finally:
        allowed_manager.close()

    assert allowed_run.error is None, allowed_run.summary()
    assert allowed_run.final_content is not None, allowed_run.summary()
    assert "CBL-3184-SIGMA" in allowed_run.final_content, allowed_run.summary()
