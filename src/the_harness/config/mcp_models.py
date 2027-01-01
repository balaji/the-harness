import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

MCPTransportKind = Literal["stdio", "streamable_http"]
MCPServerSource = Literal["user", "project", "plugin"]
VALID_MCP_TRANSPORTS: frozenset[str] = frozenset({"stdio", "streamable_http"})
MCP_TRANSPORT_ALIASES: dict[str, MCPTransportKind] = {"http": "streamable_http"}
DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class MCPServerConfig:
    """User, project, or plugin configuration for a single stdio or Streamable HTTP MCP server."""

    enabled: bool | None = None
    transport: MCPTransportKind | None = None
    command: tuple[str, ...] | None = None
    args: tuple[str, ...] | None = None
    cwd: str | None = None
    env_vars: dict[str, str] | None = None
    env_literals: dict[str, str] | None = None
    url: str | None = None
    headers_env: dict[str, str] | None = None
    bearer_token_env: str | None = None
    request_timeout_seconds: float | None = None
    startup_timeout_seconds: float | None = None
    source: MCPServerSource = "user"
    source_path: Path | None = None

    def requires_project_trust(self) -> bool:
        """Return ``True`` when this server spawns a local process from project/plugin config."""
        return self.source in {"project", "plugin"} and self.effective_transport() == "stdio"

    def effective_transport(self) -> MCPTransportKind | None:
        """Return the explicit or inferred transport kind, or ``None`` if unset/ambiguous."""
        if self.transport is not None:
            return self.transport
        has_command = self.command is not None
        has_url = self.url is not None
        if has_command and not has_url:
            return "stdio"
        if has_url and not has_command:
            return "streamable_http"
        return None

    def effective_command(self) -> tuple[str, ...] | None:
        """Return the full argv tuple combining ``command`` and ``args``."""
        if self.command is None:
            return None
        return (*self.command, *(self.args or ()))

    def merged_with(self, other: MCPServerConfig) -> MCPServerConfig:
        """Return a new config with fields from ``other`` layered onto ``self``."""
        switched = _switches_transport(self, other)
        env_vars = _merge_optional_dict(None if switched else self.env_vars, other.env_vars)
        env_literals = _merge_optional_dict(
            None if switched else self.env_literals, other.env_literals
        )
        headers_env = _merge_optional_dict(
            None if switched else self.headers_env, other.headers_env
        )
        base_command = None if switched else self.command
        base_args = None if switched else self.args
        base_cwd = None if switched else self.cwd
        base_url = None if switched else self.url
        base_bearer = None if switched else self.bearer_token_env
        base_transport = None if switched else self.transport
        return MCPServerConfig(
            enabled=other.enabled if other.enabled is not None else self.enabled,
            transport=other.transport if other.transport is not None else base_transport,
            command=other.command if other.command is not None else base_command,
            args=other.args if other.args is not None else base_args,
            cwd=other.cwd if other.cwd is not None else base_cwd,
            env_vars=env_vars,
            env_literals=env_literals,
            url=other.url if other.url is not None else base_url,
            headers_env=headers_env,
            bearer_token_env=other.bearer_token_env
            if other.bearer_token_env is not None
            else base_bearer,
            request_timeout_seconds=other.request_timeout_seconds
            if other.request_timeout_seconds is not None
            else self.request_timeout_seconds,
            startup_timeout_seconds=other.startup_timeout_seconds
            if other.startup_timeout_seconds is not None
            else self.startup_timeout_seconds,
            source=other.source,
            source_path=other.source_path if other.source_path is not None else self.source_path,
        )

    def to_spec_mapping(
        self,
        *,
        default_request_timeout: float,
        default_startup_timeout: float,
    ) -> dict[str, Any]:
        """Return a plain dict representation suitable for ``build_server_specs``."""
        transport = self.effective_transport()
        return {
            "transport": transport,
            "command": self.effective_command() or (),
            "cwd": self.cwd,
            "env_vars": dict(self.env_vars) if self.env_vars else {},
            "env_literals": dict(self.env_literals) if self.env_literals else {},
            "url": self.url,
            "headers_env": dict(self.headers_env) if self.headers_env else {},
            "bearer_token_env": self.bearer_token_env,
            "request_timeout_seconds": (
                self.request_timeout_seconds
                if self.request_timeout_seconds is not None
                else default_request_timeout
            ),
            "startup_timeout_seconds": (
                self.startup_timeout_seconds
                if self.startup_timeout_seconds is not None
                else default_startup_timeout
            ),
        }


@dataclass(frozen=True)
class MCPConfig:
    """Layered configuration for MCP client servers."""

    enabled: bool = True
    request_timeout_seconds: float = DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS
    startup_timeout_seconds: float = DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS
    servers: dict[str, MCPServerConfig] = field(default_factory=dict)

    def resolve_secret_values(self, env: Mapping[str, str] | None = None) -> tuple[str, ...]:
        """Return non-empty env values referenced by enabled MCP servers for redaction."""
        if not self.enabled:
            return ()
        source = os.environ if env is None else env
        values: list[str] = []
        for server in self.servers.values():
            if server.enabled is False:
                continue
            values.extend(_server_secret_values(server, source))
        return tuple(dict.fromkeys(values))

    def skipped_untrusted_servers(
        self,
        *,
        trust_project_stdio: bool,
    ) -> dict[str, MCPServerConfig]:
        """Return enabled project/plugin stdio servers skipped when workspace is untrusted."""
        if not self.enabled or trust_project_stdio:
            return {}
        return {
            name: server
            for name, server in self.servers.items()
            if server.enabled is not False and server.requires_project_trust()
        }

    def to_spec_mappings(self, *, trust_project_stdio: bool = True) -> dict[str, dict[str, Any]]:
        """Return plain spec mappings for all enabled (and trusted) servers."""
        if not self.enabled:
            return {}
        return {
            name: server.to_spec_mapping(
                default_request_timeout=self.request_timeout_seconds,
                default_startup_timeout=self.startup_timeout_seconds,
            )
            for name, server in self.servers.items()
            if server.enabled is not False
            and (trust_project_stdio or not server.requires_project_trust())
        }


def _server_secret_values(server: MCPServerConfig, source: Mapping[str, str]) -> list[str]:
    env_names: list[str] = []
    if server.bearer_token_env:
        env_names.append(server.bearer_token_env)
    if server.headers_env:
        env_names.extend(server.headers_env.values())
    if server.env_vars:
        env_names.extend(server.env_vars.values())
    values = [raw for name in env_names if (raw := source.get(name, "").strip())]
    if server.env_literals:
        values.extend(raw for literal in server.env_literals.values() if (raw := literal.strip()))
    return values


def _switches_transport(base: MCPServerConfig, other: MCPServerConfig) -> bool:
    base_transport = base.effective_transport()
    if other.transport is not None and base_transport is not None:
        return other.transport != base_transport
    if other.url is not None and base.command is not None and other.command is None:
        return True
    return other.command is not None and base.url is not None and other.url is None


def _merge_optional_dict(
    base: dict[str, str] | None,
    other: dict[str, str] | None,
) -> dict[str, str] | None:
    if base is None and other is None:
        return None
    merged = dict(base) if base is not None else {}
    if other is not None:
        merged.update(other)
    return merged
