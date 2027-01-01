from __future__ import annotations

import json
import logging
import threading
import weakref
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.mcp._process import (
    build_mcp_subprocess_env,
    build_server_request_response,
    close_pipe,
    spawn_mcp_process,
    terminate_process_group,
)
from the_harness.mcp.protocol import (
    MAX_TOOLS_LIST_PAGES,
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPServerSpec,
    MCPTimeoutError,
    MCPToolCallResult,
    MCPToolInfo,
    build_initialize_params,
    extract_jsonrpc_response,
    parse_tool_call_result,
    parse_tools_list_result,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)
MAX_STDERR_LINES = 50
THREAD_JOIN_TIMEOUT = 1.0


@dataclass
class _PendingRequest:
    event: threading.Event = field(default_factory=threading.Event)
    payload: dict[str, Any] | None = None
    error: MCPError | None = None


class StdioMCPClient:
    """Thread-safe MCP client speaking newline-delimited JSON-RPC 2.0 over stdio."""

    def __init__(
        self,
        spec: MCPServerSpec,
        workspace_root: Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._spec = spec
        self._name = spec.name
        self._cwd = (spec.cwd or workspace_root).resolve()
        self._request_timeout = spec.request_timeout_seconds
        self._startup_timeout = spec.startup_timeout_seconds
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, _PendingRequest] = {}
        self._stderr_lines: deque[str] = deque(maxlen=MAX_STDERR_LINES)
        self._next_id = 1
        self._closed = False
        self._dead = False
        child_env = build_mcp_subprocess_env(spec.env_vars, env)
        if spec.env_literals:
            child_env.update(spec.env_literals)
        self._proc = spawn_mcp_process(spec.command, self._cwd, child_env)
        self._finalizer = weakref.finalize(self, terminate_process_group, self._proc)
        self._stdout_thread = threading.Thread(
            target=self._stdout_reader_loop, name=f"mcp-stdout-{self._name}", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_drain_loop, name=f"mcp-stderr-{self._name}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        try:
            self._initialize()
        except Exception:
            self.close()
            raise

    @property
    def is_alive(self) -> bool:
        """Return ``True`` when the subprocess is running and the transport is open."""
        return not self._closed and not self._dead and self._proc.poll() is None

    def list_tools(self) -> list[MCPToolInfo]:
        """List all tools from the server, following pagination cursors."""
        tools: list[MCPToolInfo] = []
        seen_cursors: set[str] = set()
        cursor: str | None = None
        for _ in range(MAX_TOOLS_LIST_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            result = self._request("tools/list", params, timeout=self._request_timeout)
            page_tools, next_cursor = parse_tools_list_result(result)
            tools.extend(page_tools)
            if next_cursor is None or next_cursor in seen_cursors:
                return tools
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise MCPProtocolError(
            f"MCP server '{self._name}' exceeded maximum 'tools/list' pagination limit"
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> MCPToolCallResult:
        """Invoke a remote MCP tool and return its normalized result."""
        wait_timeout = self._request_timeout if timeout is None else timeout
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=wait_timeout,
        )
        return parse_tool_call_result(result)

    def close(self) -> None:
        """Shut down the stdio MCP subprocess and fail any pending requests."""
        if self._closed:
            return
        self._closed = True
        self._fail_all_pending(MCPConnectionError(f"MCP server '{self._name}' closed"))
        self._finalizer()
        close_pipe(self._proc.stdout)
        close_pipe(self._proc.stderr)
        if self._stdout_thread is not threading.current_thread():
            self._stdout_thread.join(timeout=THREAD_JOIN_TIMEOUT)
        if self._stderr_thread is not threading.current_thread():
            self._stderr_thread.join(timeout=THREAD_JOIN_TIMEOUT)

    def _initialize(self) -> None:
        result = self._request(
            "initialize",
            build_initialize_params(),
            timeout=self._startup_timeout,
        )
        if not isinstance(result, Mapping):
            raise MCPProtocolError(
                f"MCP server '{self._name}' returned invalid 'initialize' result"
            )
        self._notify("notifications/initialized", {})

    def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> Any:
        if not self.is_alive:
            raise MCPConnectionError(self._dead_message("is not running"))
        request_id, entry = self._register_pending()
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        try:
            self._send_message(payload)
        except OSError as exc:
            self._pop_pending(request_id)
            self._mark_dead(f"write failed: {exc}")
            raise MCPConnectionError(self._dead_message(f"write failed: {exc}")) from exc
        if not entry.event.wait(timeout=timeout):
            self._pop_pending(request_id)
            raise MCPTimeoutError(
                f"MCP request '{method}' to '{self._name}' timed out after {timeout:g}s"
            )
        if entry.error is not None:
            raise entry.error
        assert entry.payload is not None
        return extract_jsonrpc_response(entry.payload, server_name=self._name, method=method)

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.is_alive:
            return
        try:
            self._send_message({"jsonrpc": "2.0", "method": method, "params": params})
        except OSError as exc:
            logger.debug("MCP[%s] notify '%s' failed: %s", self._name, method, exc)
            self._mark_dead(f"write failed: {exc}")

    def _send_message(self, payload: Mapping[str, Any]) -> None:
        stdin = self._proc.stdin
        if stdin is None or stdin.closed:
            raise BrokenPipeError("MCP server stdin is closed")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            stdin.write(encoded)
            stdin.flush()

    def _stdout_reader_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._mark_dead("stdout unavailable")
            return
        try:
            while not self._closed:
                raw_line = stdout.readline()
                if not raw_line:
                    self._mark_dead("closed stdout unexpectedly")
                    return
                self._handle_stdout_line(raw_line)
        except (OSError, ValueError) as exc:
            if not self._closed:
                self._mark_dead(f"stdout read error: {exc}")

    def _handle_stdout_line(self, raw_line: bytes) -> None:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            return
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            logger.debug("MCP[%s] ignoring non-JSON stdout line", self._name)
            return
        if not isinstance(message, dict):
            logger.debug("MCP[%s] ignoring non-object JSON stdout line", self._name)
            return
        if "method" in message and "id" in message:
            self._handle_server_request(message["id"], str(message["method"]))
            return
        if "id" in message and ("result" in message or "error" in message):
            self._resolve_pending(message)

    def _handle_server_request(self, request_id: Any, method: str) -> None:
        response = build_server_request_response(request_id, method)
        try:
            self._send_message(response)
        except OSError as exc:
            logger.debug(
                "MCP[%s] failed replying to server request '%s': %s", self._name, method, exc
            )

    def _stderr_drain_loop(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            for raw_line in stderr:
                text = raw_line.decode("utf-8", errors="replace").strip()
                if text:
                    self._stderr_lines.append(text)
        except OSError, ValueError:
            pass

    def _register_pending(self) -> tuple[int, _PendingRequest]:
        entry = _PendingRequest()
        with self._pending_lock:
            request_id = self._next_id
            self._next_id += 1
            self._pending[request_id] = entry
        return request_id, entry

    def _pop_pending(self, request_id: int) -> _PendingRequest | None:
        with self._pending_lock:
            return self._pending.pop(request_id, None)

    def _resolve_pending(self, message: dict[str, Any]) -> None:
        req_id = message.get("id")
        if not isinstance(req_id, int) or isinstance(req_id, bool):
            return
        entry = self._pop_pending(req_id)
        if entry is not None:
            entry.payload = message
            entry.event.set()

    def _mark_dead(self, reason: str) -> None:
        if self._dead:
            return
        self._dead = True
        if not self._closed:
            logger.debug("MCP[%s] %s", self._name, reason)
            self._fail_all_pending(MCPConnectionError(self._dead_message(reason)))

    def _fail_all_pending(self, error: MCPError) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for entry in pending:
            entry.error = error
            entry.event.set()

    def _dead_message(self, reason: str) -> str:
        detail = " | ".join(list(self._stderr_lines)[-3:])
        if detail:
            return f"MCP server '{self._name}' {reason}: {detail}"
        return f"MCP server '{self._name}' {reason}"
