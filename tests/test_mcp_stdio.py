from __future__ import annotations

import base64
import json
import os
import sys
import textwrap
import time
from typing import TYPE_CHECKING

import pytest

from the_harness.mcp import (
    MCPConfigError,
    MCPConnectionError,
    MCPServerSpec,
    MCPTimeoutError,
    StdioMCPClient,
)

if TYPE_CHECKING:
    from pathlib import Path

_FAKE_SERVER_SOURCE = textwrap.dedent(
    """
    import json
    import os
    import sys
    import time

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
    pid_file = sys.argv[2] if len(sys.argv) > 2 else ""
    if pid_file:
        with open(pid_file, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))

    if mode == "banner":
        sys.stdout.write("starting fake mcp server...\\n")
        sys.stdout.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "1.0"},
                },
            })
        elif method == "notifications/initialized":
            if mode == "ping":
                send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping", "params": {}})
        elif method == "tools/list":
            cursor = (msg.get("params") or {}).get("cursor")
            if cursor is None:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [{"name": "echo", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}],
                        "nextCursor": "page-2",
                    },
                })
            else:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [{"name": "inspect_env", "description": "Inspect env", "inputSchema": {"type": "object"}}],
                    },
                })
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "slow":
                time.sleep(2.0)
                send({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "late"}]}})
            elif name == "crash":
                sys.stderr.write("fatal boom\\n")
                sys.stderr.flush()
                os._exit(2)
            elif name == "inspect_env":
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"DECLARED": os.environ.get("DECLARED"), "OPENROUTER_API_KEY": os.environ.get("OPENROUTER_API_KEY")})}],
                    },
                })
            elif name == "rich":
                png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": "ok"},
                            {"type": "image", "data": png, "mimeType": "image/png"},
                            {"type": "resource", "resource": {"uri": "mem://doc", "text": "resource body"}},
                        ],
                        "structuredContent": {"answer": 42},
                    },
                })
            elif name == "fail":
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": "nope"}], "isError": True},
                })
            else:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": str(args.get("text", ""))}]},
                })
    """
)


def _write_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mcp_stdio.py"
    script.write_text(_FAKE_SERVER_SOURCE, encoding="utf-8")
    return script


def _wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


class TestStdioMCPClient:
    def test_handshake_pagination_banner_and_clean_shutdown(self, tmp_path: Path) -> None:
        script = _write_server(tmp_path)
        pid_file = tmp_path / "server.pid"
        spec = MCPServerSpec(
            name="demo",
            transport="stdio",
            command=(sys.executable, str(script), "banner", str(pid_file)),
            env_vars={"DECLARED": "HOST_DECLARED"},
        )
        client = StdioMCPClient(
            spec,
            tmp_path,
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOST_DECLARED": "visible",
                "OPENROUTER_API_KEY": "sk-secret-must-not-leak",
            },
        )
        try:
            assert client.is_alive is True
            tools = client.list_tools()
            assert [tool.name for tool in tools] == ["echo", "inspect_env"]
            echo_res = client.call_tool("echo", {"text": "hello"})
            assert echo_res.is_error is False
            assert echo_res.content[0].text == "hello"

            env_res = client.call_tool("inspect_env", {})
            env_data = json.loads(env_res.content[0].text or "{}")
            assert env_data["DECLARED"] == "visible"
            assert env_data["OPENROUTER_API_KEY"] is None

            rich = client.call_tool("rich", {})
            assert [item.type for item in rich.content] == ["text", "image", "resource"]
            assert rich.content[1].data is not None
            assert base64.b64decode(rich.content[1].data).startswith(b"\x89PNG")
            assert rich.content[2].uri == "mem://doc"
            assert rich.structured_content == {"answer": 42}

            err_res = client.call_tool("fail", {})
            assert err_res.is_error is True
        finally:
            client.close()

        assert client.is_alive is False
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_gone(pid), f"Expected stdio MCP subprocess {pid} to exit"

    def test_handles_server_ping_request(self, tmp_path: Path) -> None:
        script = _write_server(tmp_path)
        spec = MCPServerSpec(
            name="ping", transport="stdio", command=(sys.executable, str(script), "ping")
        )
        client = StdioMCPClient(spec, tmp_path)
        try:
            assert [t.name for t in client.list_tools()] == ["echo", "inspect_env"]
        finally:
            client.close()

    def test_missing_env_var_raises_config_error(self, tmp_path: Path) -> None:
        script = _write_server(tmp_path)
        spec = MCPServerSpec(
            name="demo",
            transport="stdio",
            command=(sys.executable, str(script)),
            env_vars={"REQUIRED_VAR": "HOST_MISSING"},
        )
        with pytest.raises(MCPConfigError, match="HOST_MISSING"):
            StdioMCPClient(spec, tmp_path, env={"PATH": os.environ.get("PATH", "")})

    def test_bad_binary_raises_connection_error(self, tmp_path: Path) -> None:
        spec = MCPServerSpec(
            name="missing",
            transport="stdio",
            command=("definitely-nonexistent-mcp-binary-xyz",),
        )
        with pytest.raises(MCPConnectionError, match="Failed to start"):
            StdioMCPClient(spec, tmp_path)

    def test_timeout_and_crash_disconnect(self, tmp_path: Path) -> None:
        script = _write_server(tmp_path)
        spec = MCPServerSpec(
            name="demo",
            transport="stdio",
            command=(sys.executable, str(script)),
            request_timeout_seconds=0.5,
        )
        slow_client = StdioMCPClient(spec, tmp_path)
        try:
            with pytest.raises(MCPTimeoutError, match="timed out"):
                slow_client.call_tool("slow", {}, timeout=0.15)
        finally:
            slow_client.close()

        crash_client = StdioMCPClient(spec, tmp_path)
        try:
            with pytest.raises(MCPConnectionError, match="closed stdout unexpectedly"):
                crash_client.call_tool("crash", {})
            assert crash_client.is_alive is False
        finally:
            crash_client.close()
