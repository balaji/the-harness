from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

from the_harness.config.models import ConfigError
from the_harness.config.sandbox_models import (
    VALID_MISSING_BINARY_POLICIES,
    SandboxConfig,
    SandboxMissingBinaryPolicy,
)

ConfigSource = Literal["user", "project"]

_SANDBOX_KEYS: frozenset[str] = frozenset(
    {"enabled", "allow_network", "writable_paths", "on_missing_binary"}
)
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes"})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no"})


def merge_sandbox_config(
    base: SandboxConfig,
    data: Mapping[str, Any],
    path: Path,
    *,
    source: ConfigSource = "user",
    workspace_root: Path | None = None,
) -> SandboxConfig:
    """Parse an optional ``[sandbox]`` TOML table and layer it onto ``base``."""
    raw = data.get("sandbox")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'sandbox' in '{path}' must be a table")
    _reject_unknown_keys(raw, path)

    parsed_enabled = _optional_bool(raw, "enabled", path, default=None)
    parsed_network = _optional_bool(raw, "allow_network", path, default=None)
    parsed_missing = _optional_missing_policy(raw, path)
    parsed_writable = _parse_writable_paths(raw, path)

    if source == "project" and base.enabled:
        _reject_project_weakening(
            base,
            path,
            enabled=parsed_enabled,
            allow_network=parsed_network,
            on_missing_binary=parsed_missing,
            writable_paths=parsed_writable,
            workspace_root=workspace_root,
        )

    enabled = base.enabled if parsed_enabled is None else parsed_enabled
    allow_network = base.allow_network if parsed_network is None else parsed_network
    on_missing_binary = base.on_missing_binary if parsed_missing is None else parsed_missing
    writable_paths = tuple(dict.fromkeys((*base.writable_paths, *parsed_writable)))
    return SandboxConfig(
        enabled=enabled,
        allow_network=allow_network,
        writable_paths=writable_paths,
        on_missing_binary=on_missing_binary,
    )


def apply_sandbox_env_overrides(
    env: Mapping[str, str],
    base: SandboxConfig,
) -> SandboxConfig:
    """Apply ``HARNESS_SANDBOX_*`` environment variable overrides onto ``base``."""
    updated = base
    enabled = _parse_env_bool(env, "HARNESS_SANDBOX_ENABLED")
    if enabled is not None:
        updated = replace(updated, enabled=enabled)
    allow_network = _parse_env_bool(env, "HARNESS_SANDBOX_ALLOW_NETWORK")
    if allow_network is not None:
        updated = replace(updated, allow_network=allow_network)
    raw_missing = env.get("HARNESS_SANDBOX_ON_MISSING_BINARY", "").strip().lower()
    if raw_missing:
        if raw_missing not in VALID_MISSING_BINARY_POLICIES:
            valid = ", ".join(sorted(VALID_MISSING_BINARY_POLICIES))
            raise ConfigError(
                f"HARNESS_SANDBOX_ON_MISSING_BINARY must be one of {valid}, got {raw_missing!r}"
            )
        updated = replace(
            updated,
            on_missing_binary=cast("SandboxMissingBinaryPolicy", raw_missing),
        )
    return updated


def _reject_unknown_keys(raw: Mapping[str, Any], path: Path) -> None:
    unknown = sorted(set(raw) - _SANDBOX_KEYS)
    if unknown:
        valid = ", ".join(sorted(_SANDBOX_KEYS))
        bad = ", ".join(unknown)
        raise ConfigError(f"Unknown key(s) in '[sandbox]' of '{path}': {bad}. Valid keys: {valid}")


def _reject_project_weakening(  # noqa: PLR0913
    base: SandboxConfig,
    path: Path,
    *,
    enabled: bool | None,
    allow_network: bool | None,
    on_missing_binary: SandboxMissingBinaryPolicy | None,
    writable_paths: tuple[str, ...],
    workspace_root: Path | None,
) -> None:
    if enabled is False:
        raise ConfigError(
            f"Project config '{path}' must not disable user-configured '[sandbox]'; "
            "override via user config (~/.config/the-harness/config.toml) or --no-sandbox"
        )
    if allow_network is True and not base.allow_network:
        raise ConfigError(
            f"Project config '{path}' must not enable '[sandbox] allow_network' when "
            "user config disables network access"
        )
    if on_missing_binary == "warn" and base.on_missing_binary == "error":
        raise ConfigError(
            f"Project config '{path}' must not weaken '[sandbox] on_missing_binary' "
            "from 'error' to 'warn'"
        )
    _reject_project_external_writable_paths(
        base.writable_paths, writable_paths, path, workspace_root
    )


def _reject_project_external_writable_paths(
    base_paths: tuple[str, ...],
    project_paths: tuple[str, ...],
    path: Path,
    workspace_root: Path | None,
) -> None:
    allowed = set(base_paths)
    resolved_root = workspace_root.resolve() if workspace_root is not None else None
    for entry in project_paths:
        if entry in allowed:
            continue
        candidate = Path(entry).expanduser()
        if resolved_root is not None:
            resolved = (
                candidate if candidate.is_absolute() else resolved_root / candidate
            ).resolve()
            if resolved.is_relative_to(resolved_root):
                continue
        elif not candidate.is_absolute() and ".." not in candidate.parts:
            continue
        raise ConfigError(
            f"Project config '{path}' must not add '[sandbox] writable_paths' entry "
            f"{entry!r} outside the workspace when user config enables sandboxing"
        )


def _optional_bool(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    *,
    default: bool | None,
) -> bool | None:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '[sandbox]' of '{path}' must be a boolean")
    return value


def _optional_missing_policy(
    raw: Mapping[str, Any],
    path: Path,
) -> SandboxMissingBinaryPolicy | None:
    if "on_missing_binary" not in raw or raw["on_missing_binary"] is None:
        return None
    value = raw["on_missing_binary"]
    if not isinstance(value, str) or value.strip().lower() not in VALID_MISSING_BINARY_POLICIES:
        valid = ", ".join(sorted(VALID_MISSING_BINARY_POLICIES))
        raise ConfigError(
            f"'on_missing_binary' in '[sandbox]' of '{path}' must be one of {valid}, got {value!r}"
        )
    return cast("SandboxMissingBinaryPolicy", value.strip().lower())


def _parse_writable_paths(raw: Mapping[str, Any], path: Path) -> tuple[str, ...]:
    if "writable_paths" not in raw or raw["writable_paths"] is None:
        return ()
    value = raw["writable_paths"]
    if not isinstance(value, list):
        raise ConfigError(f"'writable_paths' in '[sandbox]' of '{path}' must be a list of strings")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"'writable_paths' in '[sandbox]' of '{path}' must contain only non-empty strings"
            )
        stripped = item.strip()
        if "\x00" in stripped or "\n" in stripped or "\r" in stripped:
            raise ConfigError(
                f"Invalid control character in '[sandbox] writable_paths' of '{path}': {stripped!r}"
            )
        expanded = Path(stripped).expanduser()
        if expanded.is_absolute():
            resolved = expanded.resolve()
            if resolved == Path(resolved.anchor):
                raise ConfigError(
                    f"'writable_paths' in '[sandbox]' of '{path}' must not grant "
                    f"write access to filesystem root {stripped!r}"
                )
        cleaned.append(stripped)
    return tuple(dict.fromkeys(cleaned))


def _parse_env_bool(env: Mapping[str, str], name: str) -> bool | None:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ConfigError(f"{name} must be a boolean (true/false/1/0/yes/no), got {raw!r}")
