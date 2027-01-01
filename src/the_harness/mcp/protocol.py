from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

MCP_PROTOCOL_VERSION = "2025-03-26"
CLIENT_NAME = "the-harness"
CLIENT_VERSION = "0.1.0"
MAX_TOOL_NAME_LENGTH = 64
MAX_TOOLS_LIST_PAGES = 100
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 15.0

_TOOL_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")


class MCPError(RuntimeError):
    """Base error raised for MCP client configuration, transport, or protocol failures."""


class MCPConfigError(MCPError):
    """Raised when an MCP server specification or referenced environment variable is invalid."""


class MCPConnectionError(MCPError):
    """Raised when connecting to or communicating with an MCP server fails."""


class MCPTimeoutError(MCPError):
    """Raised when an MCP request exceeds its configured timeout."""


class MCPProtocolError(MCPError):
    """Raised when an MCP server returns an invalid payload or JSON-RPC error object."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class MCPServerSpec:
    """Resolved connection specification for a single MCP server."""

    name: str
    transport: Literal["stdio", "streamable_http"]
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    env_literals: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers_env: dict[str, str] = field(default_factory=dict)
    bearer_token_env: str | None = None
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS


@dataclass(frozen=True)
class MCPToolInfo:
    """Tool metadata returned by an MCP server's ``tools/list`` endpoint."""

    name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPDiscoveredTool:
    """MCP tool bound to its owning server and namespaced harness identifier."""

    server_name: str
    tool_name: str
    qualified_name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPContentItem:
    """Single content entry returned inside an MCP ``tools/call`` result."""

    type: str
    text: str | None = None
    data: str | None = None
    mime_type: str | None = None
    uri: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class MCPToolCallResult:
    """Normalized result of invoking a remote MCP tool."""

    content: tuple[MCPContentItem, ...]
    is_error: bool = False
    structured_content: Any = None


class MCPClient(Protocol):
    """Unified transport interface implemented by stdio and Streamable HTTP clients."""

    @property
    def is_alive(self) -> bool:
        """Return ``True`` when the underlying connection is open and usable."""
        ...

    def list_tools(self) -> list[MCPToolInfo]:
        """Discover all tools exposed by the MCP server."""
        ...

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> MCPToolCallResult:
        """Invoke ``name`` with ``arguments`` and return the normalized result."""
        ...

    def close(self) -> None:
        """Shut down the client transport and release any resources."""
        ...


def build_initialize_params() -> dict[str, Any]:
    """Build standard MCP ``initialize`` request parameters."""
    return {
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
    }


def extract_jsonrpc_response(
    payload: Mapping[str, Any],
    *,
    server_name: str,
    method: str,
) -> Any:
    """Extract ``result`` from a JSON-RPC 2.0 response or raise ``MCPProtocolError``."""
    error = payload.get("error")
    if error is not None:
        if isinstance(error, Mapping):
            code = error.get("code")
            raw_code = code if isinstance(code, int) and not isinstance(code, bool) else None
            message = str(error.get("message") or "Unknown MCP error")
            raise MCPProtocolError(
                f"MCP server '{server_name}' error for '{method}': {message}",
                code=raw_code,
            )
        raise MCPProtocolError(f"MCP server '{server_name}' error for '{method}': {error}")
    if "result" not in payload:
        raise MCPProtocolError(
            f"MCP server '{server_name}' returned neither 'result' nor 'error' for '{method}'"
        )
    return payload["result"]


def parse_tools_list_result(result: Any) -> tuple[list[MCPToolInfo], str | None]:
    """Parse an MCP ``tools/list`` payload into tool descriptors and optional cursor."""
    if not isinstance(result, Mapping):
        raise MCPProtocolError("MCP 'tools/list' result must be an object")
    raw_tools = result.get("tools", [])
    if not isinstance(raw_tools, list):
        raise MCPProtocolError("MCP 'tools/list' field 'tools' must be a list")
    tools: list[MCPToolInfo] = []
    for entry in raw_tools:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        description = entry.get("description")
        input_schema = entry.get("inputSchema")
        annotations = entry.get("annotations")
        tools.append(
            MCPToolInfo(
                name=name.strip(),
                description=description.strip() if isinstance(description, str) else "",
                input_schema=dict(input_schema) if isinstance(input_schema, Mapping) else {},
                annotations=dict(annotations) if isinstance(annotations, Mapping) else {},
            )
        )
    raw_cursor = result.get("nextCursor")
    next_cursor = raw_cursor if isinstance(raw_cursor, str) and raw_cursor else None
    return tools, next_cursor


def parse_tool_call_result(result: Any) -> MCPToolCallResult:
    """Parse an MCP ``tools/call`` payload into a normalized ``MCPToolCallResult``."""
    if not isinstance(result, Mapping):
        raise MCPProtocolError("MCP 'tools/call' result must be an object")
    raw_content = result.get("content", [])
    items: list[MCPContentItem] = []
    if isinstance(raw_content, list):
        for entry in raw_content:
            item = _parse_content_item(entry)
            if item is not None:
                items.append(item)
    return MCPToolCallResult(
        content=tuple(items),
        is_error=bool(result.get("isError", False)),
        structured_content=result.get("structuredContent"),
    )


def build_server_specs(
    raw_servers: Mapping[str, Mapping[str, Any]],
    workspace_root: Path,
) -> dict[str, MCPServerSpec]:
    """Convert plain config spec mappings into typed ``MCPServerSpec`` objects."""
    specs: dict[str, MCPServerSpec] = {}
    for name, raw in raw_servers.items():
        transport = raw.get("transport")
        if transport not in {"stdio", "streamable_http"}:
            raise MCPConfigError(f"MCP server '{name}' has invalid transport {transport!r}")
        raw_cwd = raw.get("cwd")
        cwd = _resolve_cwd(raw_cwd, workspace_root) if isinstance(raw_cwd, str) else None
        raw_command = raw.get("command") or ()
        command = tuple(str(part) for part in raw_command)
        specs[name] = MCPServerSpec(
            name=name,
            transport=transport,
            command=command,
            cwd=cwd,
            env_vars=dict(raw.get("env_vars") or {}),
            env_literals=dict(raw.get("env_literals") or {}),
            url=raw.get("url"),
            headers_env=dict(raw.get("headers_env") or {}),
            bearer_token_env=raw.get("bearer_token_env"),
            request_timeout_seconds=float(
                raw.get("request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS)
            ),
            startup_timeout_seconds=float(
                raw.get("startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS)
            ),
        )
    return specs


def format_mcp_tool_name(
    server_name: str,
    tool_name: str,
    *,
    used_names: set[str] | None = None,
) -> str:
    """Build a deterministic, collision-safe ``mcp__<server>__<tool>`` identifier."""
    sanitized = _TOOL_NAME_SANITIZE_RE.sub("_", tool_name.strip()).strip("_") or "tool"
    prefix = f"mcp__{server_name}__"
    candidate = f"{prefix}{sanitized}"
    digest = hashlib.sha256(f"{server_name}\0{tool_name}".encode()).hexdigest()[:6]
    if len(candidate) > MAX_TOOL_NAME_LENGTH:
        candidate = _truncate_with_digest(prefix, sanitized, digest)
    if used_names is not None and candidate in used_names:
        candidate = _truncate_with_digest(prefix, sanitized, digest)
        counter = 1
        while candidate in used_names:
            salt = hashlib.sha256(f"{server_name}\0{tool_name}\0{counter}".encode()).hexdigest()[:6]
            candidate = _truncate_with_digest(prefix, sanitized, salt)
            counter += 1
    if used_names is not None:
        used_names.add(candidate)
    return candidate


def parse_mcp_tool_name(qualified_name: str) -> tuple[str, str] | None:
    """Parse ``mcp__<server>__<tool>`` into ``(server, tool)``, or ``None`` if invalid."""
    if not qualified_name.startswith("mcp__"):
        return None
    parts = qualified_name.split("__", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


def _truncate_with_digest(prefix: str, sanitized: str, digest: str) -> str:
    suffix = f"_{digest}"
    max_body = max(1, MAX_TOOL_NAME_LENGTH - len(prefix) - len(suffix))
    body = sanitized[:max_body].rstrip("_") or "t"
    return f"{prefix}{body}{suffix}"


def _resolve_cwd(raw_cwd: str, workspace_root: Path) -> Path:
    path = Path(raw_cwd).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (workspace_root / path).resolve()


def _parse_content_item(entry: Any) -> MCPContentItem | None:
    if not isinstance(entry, Mapping):
        return None
    item_type = entry.get("type")
    if not isinstance(item_type, str) or not item_type:
        return None
    if item_type == "resource" and isinstance(entry.get("resource"), Mapping):
        resource = entry["resource"]
        return MCPContentItem(
            type="resource",
            text=resource.get("text") if isinstance(resource.get("text"), str) else None,
            data=resource.get("blob") if isinstance(resource.get("blob"), str) else None,
            mime_type=resource.get("mimeType")
            if isinstance(resource.get("mimeType"), str)
            else None,
            uri=resource.get("uri") if isinstance(resource.get("uri"), str) else None,
        )
    return MCPContentItem(
        type=item_type,
        text=entry.get("text") if isinstance(entry.get("text"), str) else None,
        data=entry.get("data") if isinstance(entry.get("data"), str) else None,
        mime_type=entry.get("mimeType") if isinstance(entry.get("mimeType"), str) else None,
        uri=entry.get("uri") if isinstance(entry.get("uri"), str) else None,
        name=entry.get("name") if isinstance(entry.get("name"), str) else None,
    )
