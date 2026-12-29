from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.config.models import ConfigError, LSPConfig, LSPServerOverride

if TYPE_CHECKING:
    from pathlib import Path

_LSP_KEYS = frozenset({"enabled", "request_timeout_seconds", "diagnostics_wait_seconds", "servers"})
_LSP_SERVER_KEYS = frozenset(
    {
        "enabled",
        "command",
        "extensions",
        "language_id",
        "extension_to_language",
        "initialization_options",
    }
)


def merge_lsp_config(base: LSPConfig, data: Mapping[str, Any], path: Path) -> LSPConfig:
    """Parse an optional ``[lsp]`` TOML table and layer it onto ``base``."""
    raw = data.get("lsp")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'lsp' in '{path}' must be a table")
    _reject_unknown_keys(raw, _LSP_KEYS, "[lsp]", path)
    enabled = _optional_bool(raw, "enabled", path, "[lsp]", default=base.enabled)
    request_timeout = _optional_number(
        raw,
        "request_timeout_seconds",
        path,
        default=base.request_timeout_seconds,
        allow_zero=False,
    )
    diagnostics_wait = _optional_number(
        raw,
        "diagnostics_wait_seconds",
        path,
        default=base.diagnostics_wait_seconds,
        allow_zero=True,
    )
    servers = _merge_servers(base.servers, raw.get("servers"), path)
    return LSPConfig(
        enabled=enabled,
        request_timeout_seconds=request_timeout,
        diagnostics_wait_seconds=diagnostics_wait,
        servers=servers,
    )


def _merge_servers(
    base_servers: Mapping[str, LSPServerOverride],
    raw_servers: Any,
    path: Path,
) -> dict[str, LSPServerOverride]:
    merged = dict(base_servers)
    if raw_servers is None:
        return merged
    if not isinstance(raw_servers, Mapping):
        raise ConfigError(f"'servers' in '[lsp]' of '{path}' must be a table")
    for name, raw_override in raw_servers.items():
        if not isinstance(raw_override, Mapping):
            raise ConfigError(f"'[lsp.servers.{name}]' in '{path}' must be a table")
        override = _parse_server_override(name, raw_override, path)
        existing = merged.get(name)
        merged[name] = existing.merged_with(override) if existing is not None else override
    return merged


def _parse_server_override(
    name: str,
    raw: Mapping[str, Any],
    path: Path,
) -> LSPServerOverride:
    section = f"[lsp.servers.{name}]"
    _reject_unknown_keys(raw, _LSP_SERVER_KEYS, section, path)
    enabled = (
        _optional_bool(raw, "enabled", path, section, default=True)
        if "enabled" in raw and raw["enabled"] is not None
        else None
    )
    command = _parse_string_list(raw, "command", path, section, require_dot=False)
    extensions = _parse_string_list(raw, "extensions", path, section, require_dot=True)
    language_id = _parse_optional_nonempty_str(raw, "language_id", path, section)
    ext_map = _parse_ext_map(raw, path, section)
    init_options = _parse_init_options(raw, path, section)
    return LSPServerOverride(
        enabled=enabled,
        command=command,
        extensions=extensions,
        language_id=language_id,
        extension_to_language=ext_map,
        initialization_options=init_options,
    )


def _reject_unknown_keys(
    raw: Mapping[str, Any],
    allowed: frozenset[str],
    section: str,
    path: Path,
) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        valid = ", ".join(sorted(allowed))
        bad = ", ".join(unknown)
        raise ConfigError(f"Unknown key(s) in '{section}' of '{path}': {bad}. Valid keys: {valid}")


def _optional_bool(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    section: str,
    *,
    default: bool,
) -> bool:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a boolean")
    return value


def _optional_number(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    *,
    default: float,
    allow_zero: bool,
) -> float:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{key}' in '[lsp]' of '{path}' must be a number")
    result = float(value)
    if (allow_zero and result < 0) or (not allow_zero and result <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"'{key}' in '[lsp]' of '{path}' must be {qualifier}")
    return result


def _parse_string_list(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    section: str,
    *,
    require_dot: bool,
) -> tuple[str, ...] | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if not isinstance(value, list) or not value:
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a non-empty list of strings")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"'{key}' in '{section}' of '{path}' must be a non-empty list of strings"
            )
        stripped = item.strip()
        if require_dot and (not stripped.startswith(".") or len(stripped) < 2):
            raise ConfigError(
                f"Extension {stripped!r} in '{section}' of '{path}' must start with '.'"
            )
        cleaned.append(stripped.lower() if require_dot else stripped)
    return tuple(cleaned)


def _parse_optional_nonempty_str(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    section: str,
) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{key}' in '{section}' of '{path}' must be a non-empty string")
    return value.strip()


def _parse_ext_map(
    raw: Mapping[str, Any],
    path: Path,
    section: str,
) -> dict[str, str] | None:
    if "extension_to_language" not in raw or raw["extension_to_language"] is None:
        return None
    value = raw["extension_to_language"]
    if not isinstance(value, Mapping) or not value:
        raise ConfigError(f"'extension_to_language' in '{section}' of '{path}' must be a table")
    parsed: dict[str, str] = {}
    for ext, lang in value.items():
        if not isinstance(ext, str) or not ext.startswith(".") or len(ext) < 2:
            raise ConfigError(
                f"Extension key {ext!r} in '{section}' of '{path}' must start with '.'"
            )
        if not isinstance(lang, str) or not lang.strip():
            raise ConfigError(
                f"Language ID for {ext!r} in '{section}' of '{path}' must be a non-empty string"
            )
        parsed[ext.lower()] = lang.strip()
    return parsed


def _parse_init_options(
    raw: Mapping[str, Any],
    path: Path,
    section: str,
) -> dict[str, Any] | None:
    if "initialization_options" not in raw or raw["initialization_options"] is None:
        return None
    value = raw["initialization_options"]
    if not isinstance(value, Mapping):
        raise ConfigError(f"'initialization_options' in '{section}' of '{path}' must be a table")
    return dict(value)
