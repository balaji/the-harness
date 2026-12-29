from __future__ import annotations

import http.client
import json
import logging
import os
import ssl
import threading
import time
import urllib.parse
from typing import TYPE_CHECKING, Any

from the_harness.mcp.protocol import (
    MAX_TOOLS_LIST_PAGES,
    MCP_PROTOCOL_VERSION,
    MCPConfigError,
    MCPConnectionError,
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
    from collections.abc import Mapping

logger = logging.getLogger(__name__)
MAX_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 4_096
MAX_REDIRECTS = 3
DELETE_TIMEOUT_SECONDS = 2.0
READ_CHUNK_BYTES = 65_536


class StreamableHTTPMCPClient:
    """MCP client implementing the Streamable HTTP transport using stdlib ``http.client``."""

    def __init__(
        self,
        spec: MCPServerSpec,
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not spec.url:
            raise MCPConfigError(f"MCP Streamable HTTP server '{spec.name}' is missing 'url'")
        self._spec = spec
        self._name = spec.name
        self._url = spec.url
        self._request_timeout = spec.request_timeout_seconds
        self._startup_timeout = spec.startup_timeout_seconds
        self._auth_headers = _resolve_http_headers(spec, env)
        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: str | None = None
        self._protocol_version = MCP_PROTOCOL_VERSION
        self._closed = False
        self._dead = False
        try:
            self._initialize()
        except Exception:
            self._dead = True
            raise

    @property
    def is_alive(self) -> bool:
        """Return ``True`` when the HTTP session has not been closed or invalidated."""
        return not self._closed and not self._dead

    def list_tools(self) -> list[MCPToolInfo]:
        """List all tools from the HTTP MCP server, following pagination cursors."""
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
        """Invoke a remote MCP tool over Streamable HTTP."""
        wait_timeout = self._request_timeout if timeout is None else timeout
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=wait_timeout,
        )
        return parse_tool_call_result(result)

    def close(self) -> None:
        """Send a best-effort HTTP DELETE to terminate the session if one was established."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            session_id = self._session_id
            was_dead = self._dead
            self._session_id = None
        if not session_id or was_dead:
            return
        headers = {
            **self._auth_headers,
            "MCP-Protocol-Version": self._protocol_version,
            "Mcp-Session-Id": session_id,
        }
        try:
            conn, target = _open_connection(self._url, DELETE_TIMEOUT_SECONDS)
            try:
                conn.request("DELETE", target, headers=headers)
                resp = conn.getresponse()
                resp.read(MAX_ERROR_BODY_BYTES)
            finally:
                conn.close()
        except (OSError, http.client.HTTPException, ssl.SSLError, TimeoutError) as exc:
            logger.debug("MCP[%s] session DELETE failed during close: %s", self._name, exc)

    def _initialize(self) -> None:
        result = self._request(
            "initialize",
            build_initialize_params(),
            timeout=self._startup_timeout,
        )
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"MCP server '{self._name}' returned invalid 'initialize' result"
            )
        negotiated = result.get("protocolVersion")
        if isinstance(negotiated, str) and negotiated.strip():
            with self._lock:
                self._protocol_version = negotiated.strip()
        self._notify("notifications/initialized", {})

    def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> Any:
        if not self.is_alive:
            raise MCPConnectionError(f"MCP server '{self._name}' session is closed")
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        response_payload = self._send_post(payload, request_id=request_id, timeout=timeout)
        assert response_payload is not None
        return extract_jsonrpc_response(response_payload, server_name=self._name, method=method)

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.is_alive:
            return
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        self._send_post(payload, request_id=None, timeout=self._startup_timeout)

    def _send_post(
        self,
        payload: dict[str, Any],
        *,
        request_id: int | None,
        timeout: float,
    ) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        current_url = self._url
        for _ in range(MAX_REDIRECTS + 1):
            remaining = _remaining_timeout(deadline, self._name, timeout)
            headers = self._build_request_headers()
            try:
                conn, target = _open_connection(current_url, remaining)
                try:
                    conn.request("POST", target, body=body, headers=headers)
                    resp = conn.getresponse()
                    redirect_url = self._maybe_redirect(current_url, resp)
                    if redirect_url is not None:
                        resp.read(MAX_ERROR_BODY_BYTES)
                        current_url = redirect_url
                        continue
                    return self._handle_response(resp, request_id=request_id, deadline=deadline)
                finally:
                    conn.close()
            except TimeoutError as exc:
                raise MCPTimeoutError(
                    f"MCP HTTP request to '{self._name}' timed out after {timeout:g}s"
                ) from exc
            except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
                raise MCPConnectionError(
                    f"MCP HTTP request to '{self._name}' failed: {exc}"
                ) from exc
        raise MCPConnectionError(f"MCP server '{self._name}' exceeded maximum redirects")

    def _build_request_headers(self) -> dict[str, str]:
        with self._lock:
            session_id = self._session_id
            protocol_version = self._protocol_version
        headers = {
            **self._auth_headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Accept-Encoding": "identity",
            "MCP-Protocol-Version": protocol_version,
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        return headers

    def _maybe_redirect(self, current_url: str, resp: http.client.HTTPResponse) -> str | None:
        if resp.status not in {307, 308}:
            return None
        location = resp.getheader("Location")
        if not location:
            raise MCPConnectionError(
                f"MCP server '{self._name}' returned redirect without Location"
            )
        next_url = urllib.parse.urljoin(current_url, location)
        if _origin(next_url) != _origin(current_url):
            raise MCPConnectionError(f"MCP server '{self._name}' rejected cross-origin redirect")
        return next_url

    def _handle_response(
        self,
        resp: http.client.HTTPResponse,
        *,
        request_id: int | None,
        deadline: float,
    ) -> dict[str, Any] | None:
        new_session = resp.getheader("Mcp-Session-Id")
        if new_session and new_session.strip():
            with self._lock:
                self._session_id = new_session.strip()
        status = resp.status
        if status in {401, 403}:
            resp.read(MAX_ERROR_BODY_BYTES)
            raise MCPConnectionError(
                f"MCP server '{self._name}' authentication failed (HTTP {status})"
            )
        if status == 404:
            resp.read(MAX_ERROR_BODY_BYTES)
            with self._lock:
                had_session = self._session_id is not None
                if had_session:
                    self._dead = True
            if had_session:
                raise MCPConnectionError(
                    f"MCP server '{self._name}' session expired or not found (HTTP 404)"
                )
            raise MCPConnectionError(f"MCP server '{self._name}' endpoint not found (HTTP 404)")
        if status < 200 or status >= 300:
            detail = resp.read(MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace").strip()
            suffix = f": {detail[:200]}" if detail else ""
            raise MCPConnectionError(f"MCP server '{self._name}' returned HTTP {status}{suffix}")
        if request_id is None and status in {200, 202, 204}:
            resp.read(MAX_ERROR_BODY_BYTES)
            return None
        content_type = (resp.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type == "text/event-stream":
            return self._read_sse_response(resp, request_id=request_id, deadline=deadline)
        return self._read_json_response(resp, request_id=request_id)

    def _read_json_response(
        self, resp: http.client.HTTPResponse, *, request_id: int | None
    ) -> dict[str, Any]:
        raw = _read_bounded_body(resp, MAX_RESPONSE_BYTES, self._name)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MCPProtocolError(
                f"MCP server '{self._name}' returned invalid JSON: {exc}"
            ) from exc
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict) and entry.get("id") == request_id:
                    return entry
        raise MCPProtocolError(f"MCP server '{self._name}' JSON response missing id {request_id!r}")

    def _read_sse_response(
        self,
        resp: http.client.HTTPResponse,
        *,
        request_id: int | None,
        deadline: float,
    ) -> dict[str, Any]:
        data_lines: list[str] = []
        line_buf = bytearray()
        total_bytes = 0
        while True:
            if time.monotonic() > deadline:
                raise MCPTimeoutError(
                    f"MCP SSE stream from '{self._name}' exceeded request timeout"
                )
            remaining = MAX_RESPONSE_BYTES - total_bytes + 1
            raw_chunk = resp.readline(min(READ_CHUNK_BYTES, remaining))
            if not raw_chunk:
                if line_buf:
                    _append_sse_line(bytes(line_buf), data_lines)
                    line_buf.clear()
                match = self._dispatch_sse_event(data_lines, request_id)
                if match is not None:
                    return match
                raise MCPProtocolError(
                    f"MCP server '{self._name}' SSE stream ended before response for id {request_id!r}"
                )
            total_bytes += len(raw_chunk)
            if total_bytes > MAX_RESPONSE_BYTES:
                raise MCPProtocolError(
                    f"MCP server '{self._name}' SSE response exceeded {MAX_RESPONSE_BYTES} bytes"
                )
            line_buf.extend(raw_chunk)
            if not raw_chunk.endswith(b"\n"):
                continue
            raw_line = bytes(line_buf)
            line_buf.clear()
            line = _append_sse_line(raw_line, data_lines)
            if not line:
                match = self._dispatch_sse_event(data_lines, request_id)
                data_lines.clear()
                if match is not None:
                    return match

    def _dispatch_sse_event(
        self, data_lines: list[str], request_id: int | None
    ) -> dict[str, Any] | None:
        if not data_lines:
            return None
        raw = "\n".join(data_lines)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MCPProtocolError(
                f"MCP server '{self._name}' emitted invalid JSON in SSE event: {exc}"
            ) from exc
        if isinstance(parsed, dict) and parsed.get("id") == request_id:
            return parsed
        return None


def _resolve_http_headers(spec: MCPServerSpec, env: Mapping[str, str] | None) -> dict[str, str]:
    source = os.environ if env is None else env
    headers: dict[str, str] = {}
    for header_name, env_name in spec.headers_env.items():
        value = source.get(env_name, "").strip()
        if not value:
            raise MCPConfigError(
                f"Missing environment variable '{env_name}' for header '{header_name}' "
                f"on MCP server '{spec.name}'"
            )
        headers[header_name] = value
    if spec.bearer_token_env:
        token = source.get(spec.bearer_token_env, "").strip()
        if not token:
            raise MCPConfigError(
                f"Missing environment variable '{spec.bearer_token_env}' for bearer token "
                f"on MCP server '{spec.name}'"
            )
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _open_connection(url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    if not host:
        raise MCPConfigError(f"Invalid MCP server URL: {url!r}")
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    if parsed.scheme.lower() == "https":
        return http.client.HTTPSConnection(host, port=port, timeout=timeout), target
    return http.client.HTTPConnection(host, port=port, timeout=timeout), target


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _remaining_timeout(deadline: float, server_name: str, original_timeout: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MCPTimeoutError(
            f"MCP HTTP request to '{server_name}' timed out after {original_timeout:g}s"
        )
    return remaining


def _append_sse_line(raw_line: bytes, data_lines: list[str]) -> str:
    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
    if line.startswith("data:"):
        data_lines.append(line[5:].lstrip(" "))
    return line


def _read_bounded_body(resp: http.client.HTTPResponse, max_bytes: int, server_name: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(READ_CHUNK_BYTES)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            raise MCPProtocolError(
                f"MCP server '{server_name}' response exceeded {max_bytes} bytes"
            )
        chunks.append(chunk)
