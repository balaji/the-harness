from __future__ import annotations

import math
import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from the_harness.config.mcp_models import (
    MCP_TRANSPORT_ALIASES,
    VALID_MCP_TRANSPORTS,
    MCPConfig,
    MCPServerConfig,
    MCPTransportKind,
)
from the_harness.config.models import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_FORBIDDEN_MCP_KEYS = frozenset(
    {"api_key", "token", "secret", "password", "bearer_token", "auth_token"}
)
_FORBIDDEN_SERVER_SECRET_KEYS = _FORBIDDEN_MCP_KEYS | {"authorization"}
_MCP_KEYS = frozenset({"enabled", "request_timeout_seconds", "startup_timeout_seconds", "servers"})
_MCP_SERVER_KEYS = frozenset(
    {
        "enabled",
        "transport",
        "command",
        "args",
        "cwd",
        "env_vars",
        "url",
        "headers_env",
        "bearer_token_env",
        "request_timeout_seconds",
        "startup_timeout_seconds",
    }
)


def reject_mcp_embedded_secrets(data: Mapping[str, Any], path: Path) -> None:
    """Reject raw secret keys, ``env``, or ``headers`` tables inside ``[mcp]`` config."""
    raw_mcp = data.get("mcp")
    if not isinstance(raw_mcp, Mapping):
        return
    for key in sorted(_FORBIDDEN_MCP_KEYS):
        if key in raw_mcp:
            raise ConfigError(
                f"'[mcp]' in '{path}' must not define '{key}'; configure env var references "
                "under '[mcp.servers.<name>]' instead"
            )
    raw_servers = raw_mcp.get("servers")
    if not isinstance(raw_servers, Mapping):
        return
    for name, raw in raw_servers.items():
        if not isinstance(raw, Mapping):
            continue
        _reject_server_secrets(name, raw, path)


def merge_mcp_config(base: MCPConfig, data: Mapping[str, Any], path: Path) -> MCPConfig:
    """Parse an optional ``[mcp]`` TOML table and layer it onto ``base``."""
    raw = data.get("mcp")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'mcp' in '{path}' must be a table")
    _reject_unknown_keys(raw, _MCP_KEYS, "[mcp]", path)
    enabled = _optional_bool(raw, "enabled", path, "[mcp]", default=base.enabled)
    request_timeout = _optional_positive_number(
        raw, "request_timeout_seconds", path, "[mcp]", default=base.request_timeout_seconds
    )
    startup_timeout = _optional_positive_number(
        raw, "startup_timeout_seconds", path, "[mcp]", default=base.startup_timeout_seconds
    )
    servers = _merge_servers(base.servers, raw.get("servers"), path)
    return MCPConfig(
        enabled=enabled,
        request_timeout_seconds=request_timeout,
        startup_timeout_seconds=startup_timeout,
        servers=servers,
    )


def apply_mcp_env_overrides(env: Mapping[str, str], mcp: MCPConfig) -> MCPConfig:
    """Apply ``HARNESS_MCP_ENABLED`` environment variable overrides onto ``mcp``."""
    raw = env.get("HARNESS_MCP_ENABLED", "").strip().lower()
    if not raw:
        return mcp
    if raw in {"1", "true", "yes"}:
        return replace(mcp, enabled=True)
    if raw in {"0", "false", "no"}:
        return replace(mcp, enabled=False)
    raise ConfigError(f"HARNESS_MCP_ENABLED must be a boolean (true/false/1/0/yes/no), got {raw!r}")


def validate_mcp_config(mcp: MCPConfig) -> None:
    """Validate cross-field transport invariants for every enabled MCP server."""
    for name, server in mcp.servers.items():
        if server.enabled is False:
            continue
        transport = server.effective_transport()
        if transport is None:
            if server.command is not None and server.url is not None:
                raise ConfigError(
                    f"MCP server '{name}' defines both 'command' and 'url'; "
                    "keep only one or set 'transport' explicitly"
                )
            raise ConfigError(
                f"MCP server '{name}' must define 'command' (stdio) or 'url' (streamable_http)"
            )
        if transport == "stdio":
            _validate_stdio_server(name, server)
        else:
            _validate_http_server(name, server)


def _reject_server_secrets(name: str, raw: Mapping[str, Any], path: Path) -> None:
    section = f"[mcp.servers.{name}]"
    for key in sorted(_FORBIDDEN_SERVER_SECRET_KEYS):
        if key in raw:
            raise ConfigError(
                f"'{section}' in '{path}' must not define '{key}'; "
                "use 'env_vars', 'headers_env', or 'bearer_token_env' instead"
            )
    if "env" in raw:
        raise ConfigError(
            f"'{section}' in '{path}' must not define raw 'env'; "
            "use 'env_vars = [\"VAR\"]' or 'env_vars = { CHILD = \"HOST_VAR\" }' instead"
        )
    if "headers" in raw:
        raise ConfigError(
            f"'{section}' in '{path}' must not define raw 'headers'; "
            "use 'headers_env = { \"Header\" = \"HOST_VAR\" }' or 'bearer_token_env' instead"
        )


def _validate_stdio_server(name: str, server: MCPServerConfig) -> None:
    if not server.command:
        raise ConfigError(f"MCP stdio server '{name}' is missing required 'command'")
    if server.url is not None or server.headers_env is not None or server.bearer_token_env:
        raise ConfigError(
            f"MCP stdio server '{name}' must not define HTTP fields "
            "('url', 'headers_env', or 'bearer_token_env')"
        )


def _validate_http_server(name: str, server: MCPServerConfig) -> None:
    if not server.url:
        raise ConfigError(f"MCP Streamable HTTP server '{name}' is missing required 'url'")
    if (
        server.command is not None
        or server.args is not None
        or server.cwd is not None
        or server.env_vars is not None
    ):
        raise ConfigError(
            f"MCP Streamable HTTP server '{name}' must not define stdio fields "
            "('command', 'args', 'cwd', or 'env_vars')"
        )
    if server.bearer_token_env and server.headers_env:
        has_auth = any(key.lower() == "authorization" for key in server.headers_env)
        if has_auth:
            raise ConfigError(
                f"MCP server '{name}' must not set both 'bearer_token_env' and an "
                "'Authorization' entry in 'headers_env'"
            )


def _merge_servers(
    base_servers: Mapping[str, MCPServerConfig],
    raw_servers: Any,
    path: Path,
) -> dict[str, MCPServerConfig]:
    merged = dict(base_servers)
    if raw_servers is None:
        return merged
    if not isinstance(raw_servers, Mapping):
        raise ConfigError(f"'servers' in '[mcp]' of '{path}' must be a table")
    for name, raw_server in raw_servers.items():
        _validate_server_name(name, path)
        if not isinstance(raw_server, Mapping):
            raise ConfigError(f"'[mcp.servers.{name}]' in '{path}' must be a table")
        override = _parse_server_config(name, raw_server, path)
        existing = merged.get(name)
        merged[name] = existing.merged_with(override) if existing is not None else override
    return merged


def _validate_server_name(name: str, path: Path) -> None:
    if not isinstance(name, str) or "__" in name or not _SERVER_NAME_RE.match(name):
        raise ConfigError(
            f"Invalid MCP server name {name!r} in '{path}': use letters, digits, '-', or '_' "
            "without '__' and starting with a letter or digit"
        )


def _parse_server_config(name: str, raw: Mapping[str, Any], path: Path) -> MCPServerConfig:
    section = f"[mcp.servers.{name}]"
    _reject_unknown_keys(raw, _MCP_SERVER_KEYS, section, path)
    enabled = (
        _optional_bool(raw, "enabled", path, section, default=True)
        if "enabled" in raw and raw["enabled"] is not None
        else None
    )
    transport = _parse_transport(raw, path, section)
    command = _parse_command(raw, path, section)
    args = _parse_args(raw, path, section)
    cwd = _parse_optional_nonempty_str(raw, "cwd", path, section)
    env_vars = _parse_env_vars(raw, path, section)
    url = _parse_url(raw, path, section)
    headers_env = _parse_headers_env(raw, path, section)
    bearer_token_env = _parse_optional_env_name(raw, "bearer_token_env", path, section)
    request_timeout = _parse_optional_positive_number(raw, "request_timeout_seconds", path, section)
    startup_timeout = _parse_optional_positive_number(raw, "startup_timeout_seconds", path, section)
    return MCPServerConfig(
        enabled=enabled,
        transport=transport,
        command=command,
        args=args,
        cwd=cwd,
        env_vars=env_vars,
        url=url,
        headers_env=headers_env,
        bearer_token_env=bearer_token_env,
        request_timeout_seconds=request_timeout,
        startup_timeout_seconds=startup_timeout,
    )


def _parse_transport(raw: Mapping[str, Any], path: Path, section: str) -> MCPTransportKind | None:
    if "transport" not in raw or raw["transport"] is None:
        return None
    value = raw["transport"]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'transport' in '{section}' of '{path}' must be a string")
    normalized = value.strip().lower()
    normalized = MCP_TRANSPORT_ALIASES.get(normalized, normalized)
    if normalized not in VALID_MCP_TRANSPORTS:
        valid = ", ".join(sorted(VALID_MCP_TRANSPORTS | set(MCP_TRANSPORT_ALIASES)))
        raise ConfigError(
            f"'transport' in '{section}' of '{path}' must be one of {valid}, got {value!r}"
        )
    return cast("MCPTransportKind", normalized)


def _parse_command(raw: Mapping[str, Any], path: Path, section: str) -> tuple[str, ...] | None:
    if "command" not in raw or raw["command"] is None:
        return None
    value = raw["command"]
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ConfigError(
                f"'command' in '{section}' of '{path}' must be a non-empty string or list"
            )
        return (cleaned,)
    if not isinstance(value, list) or not value:
        raise ConfigError(
            f"'command' in '{section}' of '{path}' must be a non-empty string or list"
        )
    cleaned_items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"'command' in '{section}' of '{path}' must contain non-empty strings"
            )
        cleaned_items.append(item.strip())
    return tuple(cleaned_items)


def _parse_args(raw: Mapping[str, Any], path: Path, section: str) -> tuple[str, ...] | None:
    if "args" not in raw or raw["args"] is None:
        return None
    value = raw["args"]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"'args' in '{section}' of '{path}' must be a list of strings")
    return tuple(value)


def _parse_env_vars(raw: Mapping[str, Any], path: Path, section: str) -> dict[str, str] | None:
    if "env_vars" not in raw or raw["env_vars"] is None:
        return None
    value = raw["env_vars"]
    if isinstance(value, list):
        mapping: dict[str, str] = {}
        for item in value:
            name = _validate_env_name(item, "env_vars", path, section)
            mapping[name] = name
        return mapping
    if isinstance(value, Mapping):
        mapping = {}
        for child_key, host_key in value.items():
            child_name = _validate_env_name(child_key, "env_vars", path, section)
            host_name = _validate_env_name(host_key, "env_vars", path, section)
            mapping[child_name] = host_name
        return mapping
    raise ConfigError(
        f"'env_vars' in '{section}' of '{path}' must be a list of env var names "
        "or a table mapping child env names to host env names"
    )


def _parse_url(raw: Mapping[str, Any], path: Path, section: str) -> str | None:
    if "url" not in raw or raw["url"] is None:
        return None
    value = raw["url"]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'url' in '{section}' of '{path}' must be a non-empty string")
    cleaned = value.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.hostname:
        raise ConfigError(f"'url' in '{section}' of '{path}' must be an http or https URL")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError(
            f"'url' in '{section}' of '{path}' must not embed credentials; "
            "use 'bearer_token_env' or 'headers_env' instead"
        )
    return cleaned


def _parse_headers_env(raw: Mapping[str, Any], path: Path, section: str) -> dict[str, str] | None:
    if "headers_env" not in raw or raw["headers_env"] is None:
        return None
    value = raw["headers_env"]
    if not isinstance(value, Mapping):
        raise ConfigError(f"'headers_env' in '{section}' of '{path}' must be a table")
    parsed: dict[str, str] = {}
    for header, env_name in value.items():
        if not isinstance(header, str) or not header.strip() or any(ch in header for ch in "\r\n:"):
            raise ConfigError(f"Invalid header name {header!r} in '{section}' of '{path}'")
        parsed[header.strip()] = _validate_env_name(env_name, "headers_env", path, section)
    return parsed


def _parse_optional_env_name(
    raw: Mapping[str, Any], key: str, path: Path, section: str
) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    return _validate_env_name(raw[key], key, path, section)


def _validate_env_name(value: Any, key: str, path: Path, section: str) -> str:
    if not isinstance(value, str) or not _ENV_VAR_NAME_RE.match(value.strip()):
        raise ConfigError(
            f"Invalid environment variable name {value!r} in '{key}' of '{section}' in '{path}'"
        )
    return value.strip()


def _parse_optional_nonempty_str(
    raw: Mapping[str, Any], key: str, path: Path, section: str
) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a non-empty string")
    return value.strip()


def _reject_unknown_keys(
    raw: Mapping[str, Any], allowed: frozenset[str], section: str, path: Path
) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        valid = ", ".join(sorted(allowed))
        bad = ", ".join(unknown)
        raise ConfigError(f"Unknown key(s) in '{section}' of '{path}': {bad}. Valid keys: {valid}")


def _optional_bool(
    raw: Mapping[str, Any], key: str, path: Path, section: str, *, default: bool
) -> bool:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a boolean")
    return value


def _optional_positive_number(
    raw: Mapping[str, Any], key: str, path: Path, section: str, *, default: float
) -> float:
    parsed = _parse_optional_positive_number(raw, key, path, section)
    return default if parsed is None else parsed


def _parse_optional_positive_number(
    raw: Mapping[str, Any], key: str, path: Path, section: str
) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a positive number")
    return float(value)
