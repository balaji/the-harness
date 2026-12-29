from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from the_harness.mcp.http_client import StreamableHTTPMCPClient
from the_harness.mcp.protocol import (
    MCPClient,
    MCPConnectionError,
    MCPDiscoveredTool,
    MCPError,
    MCPServerSpec,
    MCPToolCallResult,
    format_mcp_tool_name,
)
from the_harness.mcp.stdio_client import StdioMCPClient

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)
type ClientFactory = Callable[[MCPServerSpec, Path, Mapping[str, str] | None], MCPClient]


def _default_client_factory(
    spec: MCPServerSpec,
    workspace_root: Path,
    env: Mapping[str, str] | None,
) -> MCPClient:
    if spec.transport == "stdio":
        return StdioMCPClient(spec, workspace_root, env=env)
    return StreamableHTTPMCPClient(spec, env=env)


class MCPManager:
    """Manages connections, tool discovery, reconnection, and cleanup for MCP servers."""

    def __init__(
        self,
        workspace_root: Path,
        servers: Mapping[str, MCPServerSpec],
        *,
        env: Mapping[str, str] | None = None,
        client_factory: ClientFactory | None = None,
    ) -> None:
        self._workspace_root = workspace_root.resolve()
        self._servers = dict(servers)
        self._env = env
        self._client_factory = client_factory or _default_client_factory
        self._lock = threading.Lock()
        self._clients: dict[str, MCPClient] = {}
        self._failed_servers: dict[str, str] = {}
        self._discovered_tools: list[MCPDiscoveredTool] = []

    @property
    def connected_servers(self) -> tuple[str, ...]:
        """Return names of currently connected MCP servers."""
        with self._lock:
            return tuple(sorted(self._clients))

    @property
    def failed_servers(self) -> dict[str, str]:
        """Return a mapping of server names that failed startup to error summaries."""
        with self._lock:
            return dict(self._failed_servers)

    @property
    def discovered_tools(self) -> tuple[MCPDiscoveredTool, ...]:
        """Return all tools discovered during the most recent ``connect_all`` call."""
        with self._lock:
            return tuple(self._discovered_tools)

    def connect_all(self) -> list[MCPDiscoveredTool]:
        """Connect to all configured servers, isolate failures, and return discovered tools."""
        used_names: set[str] = set()
        discovered: list[MCPDiscoveredTool] = []
        for server_name in sorted(self._servers):
            spec = self._servers[server_name]
            try:
                client = self._get_or_connect_client(spec)
                raw_tools = client.list_tools()
            except (MCPError, OSError) as exc:
                logger.warning("MCP server '%s' unavailable: %s", server_name, exc)
                with self._lock:
                    self._failed_servers[server_name] = str(exc)
                    stale = self._clients.pop(server_name, None)
                if stale is not None:
                    _safe_close(server_name, stale)
                continue
            with self._lock:
                self._failed_servers.pop(server_name, None)
            for tool in sorted(raw_tools, key=lambda item: item.name):
                qualified = format_mcp_tool_name(server_name, tool.name, used_names=used_names)
                discovered.append(
                    MCPDiscoveredTool(
                        server_name=server_name,
                        tool_name=tool.name,
                        qualified_name=qualified,
                        description=tool.description,
                        input_schema=tool.input_schema,
                        annotations=tool.annotations,
                    )
                )
            logger.info("Connected MCP server '%s' (%d tool(s))", server_name, len(raw_tools))
        with self._lock:
            self._discovered_tools = list(discovered)
        return discovered

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPToolCallResult:
        """Invoke a tool on ``server_name``, reconnecting once if the client disconnected."""
        spec = self._servers.get(server_name)
        if spec is None:
            raise MCPConnectionError(f"Unknown MCP server '{server_name}'")
        client = self._ensure_live_client(spec)
        try:
            return client.call_tool(tool_name, arguments, timeout=spec.request_timeout_seconds)
        except MCPConnectionError:
            with self._lock:
                if self._clients.get(server_name) is client:
                    self._clients.pop(server_name, None)
            _safe_close(server_name, client)
            raise

    def close(self) -> None:
        """Close all connected MCP server clients safely and idempotently."""
        with self._lock:
            clients = list(self._clients.items())
            self._clients.clear()
        for server_name, client in clients:
            _safe_close(server_name, client)

    def _get_or_connect_client(self, spec: MCPServerSpec) -> MCPClient:
        with self._lock:
            existing = self._clients.get(spec.name)
            if existing is not None and existing.is_alive:
                return existing
        client = self._client_factory(spec, self._workspace_root, self._env)
        with self._lock:
            self._clients[spec.name] = client
        return client

    def _ensure_live_client(self, spec: MCPServerSpec) -> MCPClient:
        with self._lock:
            existing = self._clients.get(spec.name)
            if existing is not None and existing.is_alive:
                return existing
            stale = self._clients.pop(spec.name, None)
        if stale is not None:
            _safe_close(spec.name, stale)
        logger.info("Reconnecting to MCP server '%s'", spec.name)
        client = self._client_factory(spec, self._workspace_root, self._env)
        with self._lock:
            self._clients[spec.name] = client
            self._failed_servers.pop(spec.name, None)
        return client


def _safe_close(server_name: str, client: MCPClient) -> None:
    try:
        client.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Error closing MCP server '%s': %s", server_name, exc)
