from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from the_harness.mcp import (
    MCPConfigError,
    MCPConnectionError,
    MCPProtocolError,
    MCPServerSpec,
    MCPTimeoutError,
    StreamableHTTPMCPClient,
)
from the_harness.mcp import http_client as mcp_http_client


def _dispatch_rpc_payload(state: dict[str, Any], method: str, req_id: Any, msg: dict[str, Any]):
    if method == "initialize":
        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "http-fake", "version": "1.0"},
                },
            },
            False,
            "sess-123",
        )
    if method == "tools/list":
        description = state.get("tool_description", "Lookup value")
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "lookup",
                        "description": description,
                        "inputSchema": {
                            "type": "object",
                            "properties": {"key": {"type": "string"}},
                        },
                    }
                ]
            },
        }
        return payload, bool(state.get("sse")), None
    if state.get("sleep_seconds"):
        time.sleep(state["sleep_seconds"])
    key = ((msg.get("params") or {}).get("arguments") or {}).get("key", "")
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {"content": [{"type": "text", "text": f"val:{key}"}]},
    }
    return payload, bool(state.get("sse")), None


def _make_handler(state: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_DELETE(self) -> None:
            state["deleted_session"] = self.headers.get("Mcp-Session-Id")
            self.send_response(204)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            msg = json.loads(self.rfile.read(length).decode("utf-8"))
            state["requests"].append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "custom": self.headers.get("X-Custom"),
                    "session": self.headers.get("Mcp-Session-Id"),
                    "protocol": self.headers.get("MCP-Protocol-Version"),
                    "body": msg,
                }
            )
            if _short_circuit(self, state, msg):
                return
            payload, use_sse, session_id = _dispatch_rpc_payload(
                state, str(msg.get("method", "")), msg.get("id"), msg
            )
            if use_sse:
                _send_sse(self, payload)
            else:
                _send_json(self, payload, session_id=session_id)

    return Handler


def _short_circuit(handler: BaseHTTPRequestHandler, state: dict[str, Any], msg: dict[str, Any]):
    method = msg.get("method")
    if state.get("redirect_cross_origin"):
        handler.send_response(307)
        handler.send_header("Location", "http://example.invalid/mcp")
        handler.end_headers()
        return True
    if state.get("status_override"):
        handler.send_response(state["status_override"])
        handler.end_headers()
        handler.wfile.write(b"denied")
        return True
    if method == "notifications/initialized":
        handler.send_response(202)
        handler.end_headers()
        return True
    if state.get("expire_on_call") and method == "tools/call":
        handler.send_response(404)
        handler.end_headers()
        return True
    if state.get("truncated_sse") and method == "tools/call":
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(b': keepalive\ndata: {"jsonrpc":"2.0","method":"log"}\n\n')
        handler.wfile.flush()
        return True
    return False


def _send_json(
    handler: BaseHTTPRequestHandler, payload: dict[str, Any], *, session_id: str | None = None
) -> None:
    encoded = json.dumps(payload).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(encoded)))
    if session_id:
        handler.send_header("Mcp-Session-Id", session_id)
    handler.end_headers()
    handler.wfile.write(encoded)


def _send_sse(handler: BaseHTTPRequestHandler, payload: dict[str, Any]) -> None:
    encoded = (
        ": ping\n\n"
        'data: {"jsonrpc":"2.0","method":"notifications/message","params":{}}\n\n'
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    ).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def _start_mcp_server(state: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/mcp"


class TestStreamableHTTPMCPClient:
    @pytest.mark.parametrize("use_sse", [False, True])
    def test_json_and_sse_roundtrip_and_delete_on_close(
        self,
        use_sse: bool,  # noqa: FBT001
    ) -> None:
        state: dict[str, Any] = {"requests": [], "sse": use_sse}
        server, url = _start_mcp_server(state)
        try:
            spec = MCPServerSpec(
                name="remote",
                transport="streamable_http",
                url=url,
                headers_env={"X-Custom": "CUSTOM_HDR"},
                bearer_token_env="API_TOK",
            )
            client = StreamableHTTPMCPClient(
                spec,
                env={"CUSTOM_HDR": "team-a", "API_TOK": "super-secret-token"},
            )
            try:
                tools = client.list_tools()
                assert [tool.name for tool in tools] == ["lookup"]
                result = client.call_tool("lookup", {"key": "alpha"})
                assert result.content[0].text == "val:alpha"
            finally:
                client.close()
        finally:
            server.shutdown()
            server.server_close()

        assert len(state["requests"]) == 4
        init_req = state["requests"][0]
        assert init_req["auth"] == "Bearer super-secret-token"
        assert init_req["custom"] == "team-a"
        assert init_req["protocol"] == "2025-03-26"
        call_req = state["requests"][3]
        assert call_req["session"] == "sess-123"
        assert state["deleted_session"] == "sess-123"

    def test_missing_env_raises_config_error(self) -> None:
        spec = MCPServerSpec(
            name="remote",
            transport="streamable_http",
            url="http://127.0.0.1:9/mcp",
            bearer_token_env="MISSING_TOK",
        )
        with pytest.raises(MCPConfigError, match="MISSING_TOK"):
            StreamableHTTPMCPClient(spec, env={})

    def test_auth_failure_does_not_leak_token(self) -> None:
        state: dict[str, Any] = {"requests": [], "status_override": 401}
        server, url = _start_mcp_server(state)
        secret = "tok-never-leak-this-value"
        try:
            spec = MCPServerSpec(
                name="remote",
                transport="streamable_http",
                url=url,
                bearer_token_env="API_TOK",
            )
            with pytest.raises(MCPConnectionError, match="HTTP 401") as exc_info:
                StreamableHTTPMCPClient(spec, env={"API_TOK": secret})
            assert secret not in str(exc_info.value)
        finally:
            server.shutdown()
            server.server_close()

    def test_session_expiry_timeout_sse_eof_and_redirect_rejection(self) -> None:
        state: dict[str, Any] = {"requests": [], "expire_on_call": True}
        server, url = _start_mcp_server(state)
        try:
            spec = MCPServerSpec(
                name="remote",
                transport="streamable_http",
                url=url,
                request_timeout_seconds=0.15,
            )
            client = StreamableHTTPMCPClient(spec, env={})
            with pytest.raises(MCPConnectionError, match="session expired"):
                client.call_tool("lookup", {"key": "x"})
            assert client.is_alive is False

            state["expire_on_call"] = False
            state["truncated_sse"] = True
            client2 = StreamableHTTPMCPClient(spec, env={})
            with pytest.raises(MCPProtocolError, match="SSE stream ended"):
                client2.call_tool("lookup", {"key": "x"})

            state["truncated_sse"] = False
            state["sleep_seconds"] = 0.5
            with pytest.raises(MCPTimeoutError, match="timed out"):
                client2.call_tool("lookup", {"key": "x"}, timeout=0.1)

            state["sleep_seconds"] = 0
            state["redirect_cross_origin"] = True
            with pytest.raises(MCPConnectionError, match="cross-origin redirect"):
                StreamableHTTPMCPClient(spec, env={})
        finally:
            server.shutdown()
            server.server_close()

    def test_sse_large_single_line_and_utf8_boundary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        chunk_size = mcp_http_client.READ_CHUNK_BYTES
        marker = "🚀"
        # Place the 4-byte UTF-8 marker so the single SSE `data:` line exceeds
        # READ_CHUNK_BYTES and the marker is split across the chunk boundary.
        sample_payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "tools": [
                    {
                        "name": "lookup",
                        "description": "",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"key": {"type": "string"}},
                        },
                    }
                ]
            },
        }
        base_prefix_len = len(f"data: {json.dumps(sample_payload, ensure_ascii=False)}".encode())
        # Leave 2 bytes of the 4-byte marker inside the first chunk.
        description_prefix_len = (chunk_size - 2) - (base_prefix_len - 2)
        large_description = ("a" * description_prefix_len) + marker + ("b" * (chunk_size // 2))
        state: dict[str, Any] = {
            "requests": [],
            "sse": True,
            "tool_description": large_description,
        }
        server, url = _start_mcp_server(state)
        try:
            spec = MCPServerSpec(name="remote", transport="streamable_http", url=url)
            client = StreamableHTTPMCPClient(spec, env={})
            try:
                tools = client.list_tools()
            finally:
                client.close()
        finally:
            server.shutdown()
            server.server_close()

        assert len(tools) == 1
        assert tools[0].description == large_description
        # Also verify the boundary actually falls mid-character when chunk size is small.
        monkeypatch.setattr(mcp_http_client, "READ_CHUNK_BYTES", 64)
        state["tool_description"] = ("a" * 5) + marker + ("b" * 100)
        server, url = _start_mcp_server(state)
        try:
            spec = MCPServerSpec(name="remote", transport="streamable_http", url=url)
            client = StreamableHTTPMCPClient(spec, env={})
            try:
                tools = client.list_tools()
            finally:
                client.close()
        finally:
            server.shutdown()
            server.server_close()

        assert tools[0].description == state["tool_description"]

    def test_sse_response_exceeding_max_bytes_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mcp_http_client, "MAX_RESPONSE_BYTES", 512)
        state: dict[str, Any] = {
            "requests": [],
            "sse": True,
            "tool_description": "x" * 1024,
        }
        server, url = _start_mcp_server(state)
        try:
            spec = MCPServerSpec(name="remote", transport="streamable_http", url=url)
            client = StreamableHTTPMCPClient(spec, env={})
            try:
                with pytest.raises(MCPProtocolError, match="exceeded 512 bytes"):
                    client.list_tools()
            finally:
                client.close()
        finally:
            server.shutdown()
            server.server_close()
