from __future__ import annotations

import json
import logging
import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from the_harness.config.mcp_models import MCPConfig, MCPServerConfig, MCPServerSource
from the_harness.config.models import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no"})
logger = logging.getLogger(__name__)


def load_agents_mcp_file(
    path: Path,
    *,
    source: MCPServerSource,
    default_cwd: Path | None = None,
) -> dict[str, MCPServerConfig]:
    """Parse an Antigravity-compatible ``mcp_config.json`` file into server configs."""
    if not path.is_file():
        return {}
    raw = _read_mcp_json(path)
    if raw is None:
        return {}
    raw_servers = raw.get("mcpServers")
    if raw_servers is None:
        return {}
    if not isinstance(raw_servers, Mapping):
        logger.warning("'mcpServers' in %s must be a JSON object", path)
        return {}
    servers: dict[str, MCPServerConfig] = {}
    for name, entry in raw_servers.items():
        if not _is_valid_server_name(name, path):
            continue
        if not isinstance(entry, Mapping):
            logger.warning("MCP server '%s' in %s must be a JSON object", name, path)
            continue
        parsed = _parse_server_entry(name, entry, path, source=source, default_cwd=default_cwd)
        if parsed is not None:
            servers[name] = parsed
    return servers


def merge_mcp_servers_first_wins(
    base: MCPConfig,
    incoming: Mapping[str, MCPServerConfig],
) -> MCPConfig:
    """Merge ``incoming`` MCP servers into ``base``, preserving earlier layers on collision."""
    if not incoming:
        return base
    merged = dict(base.servers)
    for name, server in incoming.items():
        if name in merged:
            logger.warning(
                "Skipping duplicate MCP server '%s' from %s; already defined by %s",
                name,
                server.source_path or server.source,
                merged[name].source_path or merged[name].source,
            )
            continue
        merged[name] = server
    return MCPConfig(
        enabled=base.enabled,
        request_timeout_seconds=base.request_timeout_seconds,
        startup_timeout_seconds=base.startup_timeout_seconds,
        servers=merged,
    )


def apply_mcp_env_overrides(env: Mapping[str, str], mcp: MCPConfig) -> MCPConfig:
    """Apply ``HARNESS_MCP_ENABLED`` environment variable overrides onto ``mcp``."""
    raw = env.get("HARNESS_MCP_ENABLED", "").strip().lower()
    if not raw:
        return mcp
    if raw in _TRUE_VALUES:
        return replace(mcp, enabled=True)
    if raw in _FALSE_VALUES:
        return replace(mcp, enabled=False)
    raise ConfigError(f"HARNESS_MCP_ENABLED must be a boolean (true/false/1/0/yes/no), got {raw!r}")


def _read_mcp_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse MCP config %s: %s", path, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("MCP config %s must contain a JSON object", path)
        return None
    return raw


def _is_valid_server_name(name: Any, path: Path) -> bool:
    if not isinstance(name, str) or "__" in name or not _SERVER_NAME_RE.match(name):
        logger.warning(
            "Skipping invalid MCP server name %r in %s: use letters, digits, '-', or '_' without '__'",
            name,
            path,
        )
        return False
    return True


def _parse_server_entry(
    name: str,
    entry: Mapping[str, Any],
    path: Path,
    *,
    source: MCPServerSource,
    default_cwd: Path | None,
) -> MCPServerConfig | None:
    raw_command = entry.get("command")
    raw_url = entry.get("url") if entry.get("url") is not None else entry.get("serverUrl")
    has_command = raw_command is not None
    has_url = raw_url is not None
    if has_command and has_url:
        logger.warning(
            "Skipping MCP server '%s' in %s: defines both 'command' and 'url'", name, path
        )
        return None
    if has_command:
        return _parse_stdio_entry(
            name, entry, raw_command, path, source=source, default_cwd=default_cwd
        )
    if has_url:
        return _parse_http_entry(name, entry, raw_url, path, source=source)
    logger.warning("Skipping MCP server '%s' in %s: must define 'command' or 'url'", name, path)
    return None


def _parse_stdio_entry(  # noqa: PLR0913
    name: str,
    entry: Mapping[str, Any],
    raw_command: Any,
    path: Path,
    *,
    source: MCPServerSource,
    default_cwd: Path | None,
) -> MCPServerConfig | None:
    command = _parse_command(name, raw_command, path)
    if command is None:
        return None
    args = _parse_args(name, entry.get("args"), path)
    if args is None:
        return None
    env_literals = _parse_env_literals(name, entry.get("env"), path)
    if env_literals is None and entry.get("env") is not None:
        return None
    raw_cwd = entry.get("cwd")
    cwd = (
        raw_cwd.strip()
        if isinstance(raw_cwd, str) and raw_cwd.strip()
        else (str(default_cwd) if default_cwd is not None else None)
    )
    return MCPServerConfig(
        enabled=True,
        transport="stdio",
        command=command,
        args=args,
        cwd=cwd,
        env_literals=env_literals,
        source=source,
        source_path=path,
    )


def _parse_http_entry(
    name: str,
    entry: Mapping[str, Any],
    raw_url: Any,
    path: Path,
    *,
    source: MCPServerSource,
) -> MCPServerConfig | None:
    if not isinstance(raw_url, str) or not raw_url.strip():
        logger.warning(
            "Skipping MCP server '%s' in %s: 'url' must be a non-empty string", name, path
        )
        return None
    cleaned = raw_url.strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.hostname:
        logger.warning(
            "Skipping MCP server '%s' in %s: 'url' must be an http or https URL", name, path
        )
        return None
    if parsed.username is not None or parsed.password is not None:
        logger.warning(
            "Skipping MCP server '%s' in %s: 'url' must not embed credentials", name, path
        )
        return None
    auth = _parse_http_auth_env(name, entry, path)
    if auth is None:
        return None
    bearer_token_env, headers_env = auth
    return MCPServerConfig(
        enabled=True,
        transport="streamable_http",
        url=cleaned,
        headers_env=headers_env,
        bearer_token_env=bearer_token_env,
        source=source,
        source_path=path,
    )


def _parse_http_auth_env(
    name: str,
    entry: Mapping[str, Any],
    path: Path,
) -> tuple[str | None, dict[str, str] | None] | None:
    raw_bearer = entry.get("bearer_token_env")
    bearer_token_env = _parse_bearer_token_env(name, raw_bearer, path)
    if bearer_token_env is None and raw_bearer is not None:
        return None
    raw_headers = entry.get("headers_env")
    headers_env = _parse_headers_env(name, raw_headers, path)
    if headers_env is None and raw_headers is not None:
        return None
    if bearer_token_env and headers_env and any(k.lower() == "authorization" for k in headers_env):
        logger.warning(
            "Skipping MCP server '%s' in %s: cannot set both 'bearer_token_env' and 'Authorization' in 'headers_env'",
            name,
            path,
        )
        return None
    return bearer_token_env, headers_env


def _parse_bearer_token_env(name: str, raw: Any, path: Path) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not _ENV_VAR_NAME_RE.match(raw.strip()):
        logger.warning(
            "Skipping MCP server '%s' in %s: invalid 'bearer_token_env' %r", name, path, raw
        )
        return None
    return raw.strip()


def _parse_headers_env(name: str, raw: Any, path: Path) -> dict[str, str] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        logger.warning(
            "Skipping MCP server '%s' in %s: 'headers_env' must be a JSON object", name, path
        )
        return None
    parsed: dict[str, str] = {}
    for header, env_name in raw.items():
        if not isinstance(header, str) or not header.strip() or any(ch in header for ch in "\r\n:"):
            logger.warning(
                "Skipping MCP server '%s' in %s: invalid header name %r in 'headers_env'",
                name,
                path,
                header,
            )
            return None
        if not isinstance(env_name, str) or not _ENV_VAR_NAME_RE.match(env_name.strip()):
            logger.warning(
                "Skipping MCP server '%s' in %s: invalid env var %r for header %r",
                name,
                path,
                env_name,
                header,
            )
            return None
        parsed[header.strip()] = env_name.strip()
    return parsed


def _parse_command(name: str, raw: Any, path: Path) -> tuple[str, ...] | None:
    if isinstance(raw, str) and raw.strip():
        return (raw.strip(),)
    if (
        isinstance(raw, list)
        and raw
        and all(isinstance(item, str) and item.strip() for item in raw)
    ):
        return tuple(item.strip() for item in raw)
    logger.warning(
        "Skipping MCP server '%s' in %s: 'command' must be a non-empty string or list", name, path
    )
    return None


def _parse_args(name: str, raw: Any, path: Path) -> tuple[str, ...] | None:
    if raw is None:
        return ()
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return tuple(raw)
    logger.warning("Skipping MCP server '%s' in %s: 'args' must be a list of strings", name, path)
    return None


def _parse_env_literals(name: str, raw: Any, path: Path) -> dict[str, str] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        logger.warning("Skipping MCP server '%s' in %s: 'env' must be a JSON object", name, path)
        return None
    parsed: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(value, str):
            logger.warning(
                "Skipping MCP server '%s' in %s: 'env' entries must map strings to strings",
                name,
                path,
            )
            return None
        parsed[key.strip()] = value
    return parsed
