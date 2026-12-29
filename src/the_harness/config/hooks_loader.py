from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from the_harness.config.hooks_models import (
    HOOK_EVENT_NAMES,
    MAX_HOOK_TIMEOUT_SECONDS,
    TOOL_HOOK_EVENTS,
    HookDefinition,
    HookEventName,
    HooksConfig,
    HookSource,
)
from the_harness.config.models import ConfigError

_TRUST_KEYS = frozenset({"allow_project_hooks", "trusted_project_roots"})
_SETTINGS_KEYS = frozenset({"enabled", "default_timeout_seconds", *_TRUST_KEYS})
_ALLOWED_HOOKS_KEYS = _SETTINGS_KEYS | frozenset(HOOK_EVENT_NAMES)
_TOOL_ENTRY_KEYS = frozenset({"command", "matcher", "timeout_seconds", "enabled"})
_LIFECYCLE_ENTRY_KEYS = frozenset({"command", "timeout_seconds", "enabled"})
_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no"})


def merge_hooks_config(
    base: HooksConfig,
    data: Mapping[str, Any],
    path: Path,
    *,
    source: HookSource,
) -> HooksConfig:
    """Parse an optional ``[hooks]`` TOML table and layer it onto ``base``."""
    raw = data.get("hooks")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'hooks' in '{path}' must be a table")
    _reject_unknown_hooks_keys(raw, path)
    if source == "project":
        _reject_project_trust_keys(raw, path)

    layer_enabled = _optional_bool(raw, "enabled", path, "[hooks]", default=True)
    enabled = layer_enabled if source == "user" else base.enabled
    entries_enabled = True if source == "user" else layer_enabled
    default_timeout = _parse_timeout(
        raw,
        "default_timeout_seconds",
        path,
        "[hooks]",
        default=base.default_timeout_seconds,
    )
    allow_project = (
        _optional_bool(
            raw, "allow_project_hooks", path, "[hooks]", default=base.allow_project_hooks
        )
        if source == "user"
        else base.allow_project_hooks
    )
    trusted_roots = (
        _parse_trusted_roots(raw, path, default=base.trusted_project_roots)
        if source == "user"
        else base.trusted_project_roots
    )

    pre = base.pre_tool_use + _parse_event_hooks(
        raw, "PreToolUse", path, default_timeout, source, layer_enabled=entries_enabled
    )
    post = base.post_tool_use + _parse_event_hooks(
        raw, "PostToolUse", path, default_timeout, source, layer_enabled=entries_enabled
    )
    start = base.session_start + _parse_event_hooks(
        raw, "SessionStart", path, default_timeout, source, layer_enabled=entries_enabled
    )
    complete = base.turn_complete + _parse_event_hooks(
        raw, "TurnComplete", path, default_timeout, source, layer_enabled=entries_enabled
    )
    return HooksConfig(
        enabled=enabled,
        default_timeout_seconds=default_timeout,
        allow_project_hooks=allow_project,
        trusted_project_roots=trusted_roots,
        pre_tool_use=pre,
        post_tool_use=post,
        session_start=start,
        turn_complete=complete,
    )


def apply_hooks_env_overrides(env: Mapping[str, str], base: HooksConfig) -> HooksConfig:
    """Apply ``HARNESS_HOOKS_ENABLED`` and ``HARNESS_ALLOW_PROJECT_HOOKS`` env overrides."""
    updated = base
    enabled = _parse_env_bool(env, "HARNESS_HOOKS_ENABLED")
    if enabled is not None:
        updated = replace(updated, enabled=enabled)
    allow_project = _parse_env_bool(env, "HARNESS_ALLOW_PROJECT_HOOKS")
    if allow_project is not None:
        updated = replace(updated, allow_project_hooks=allow_project)
    return updated


def _reject_unknown_hooks_keys(raw: Mapping[str, Any], path: Path) -> None:
    unknown = sorted(set(raw) - _ALLOWED_HOOKS_KEYS)
    if unknown:
        settings = ", ".join(sorted(_SETTINGS_KEYS))
        events = ", ".join(HOOK_EVENT_NAMES)
        bad = ", ".join(unknown)
        raise ConfigError(
            f"Unknown key(s) in '[hooks]' of '{path}': {bad}. "
            f"Valid settings: {settings}. Valid events: {events}"
        )


def _reject_project_trust_keys(raw: Mapping[str, Any], path: Path) -> None:
    forbidden = sorted(set(raw) & _TRUST_KEYS)
    if forbidden:
        names = ", ".join(forbidden)
        raise ConfigError(
            f"Project config '{path}' must not define hook trust setting(s) ({names}); "
            "configure them only in user config (~/.config/the-harness/config.toml)"
        )


def _parse_event_hooks(  # noqa: PLR0913
    raw: Mapping[str, Any],
    event: HookEventName,
    path: Path,
    default_timeout: float,
    source: HookSource,
    *,
    layer_enabled: bool = True,
) -> tuple[HookDefinition, ...]:
    if event not in raw or raw[event] is None:
        return ()
    entries = raw[event]
    if not isinstance(entries, list):
        raise ConfigError(f"'hooks.{event}' in '{path}' must be a list of tables")
    parsed: list[HookDefinition] = []
    for index, entry in enumerate(entries):
        section = f"[hooks.{event}[{index}]]"
        if not isinstance(entry, Mapping):
            raise ConfigError(f"'{section}' in '{path}' must be a table")
        parsed.append(
            _parse_hook_entry(
                event,
                entry,
                path,
                section=section,
                default_timeout=default_timeout,
                source=source,
                layer_enabled=layer_enabled,
            )
        )
    return tuple(parsed)


def _parse_hook_entry(  # noqa: PLR0913
    event: HookEventName,
    entry: Mapping[str, Any],
    path: Path,
    *,
    section: str,
    default_timeout: float,
    source: HookSource,
    layer_enabled: bool = True,
) -> HookDefinition:
    is_tool_event = event in TOOL_HOOK_EVENTS
    if not is_tool_event and "matcher" in entry:
        raise ConfigError(
            f"'matcher' in '{section}' of '{path}' is only supported for "
            "PreToolUse and PostToolUse hooks"
        )
    allowed = _TOOL_ENTRY_KEYS if is_tool_event else _LIFECYCLE_ENTRY_KEYS
    unknown = sorted(set(entry) - allowed)
    if unknown:
        valid = ", ".join(sorted(allowed))
        bad = ", ".join(unknown)
        raise ConfigError(f"Unknown key(s) in '{section}' of '{path}': {bad}. Valid keys: {valid}")

    command = _parse_command(entry, path, section)
    matchers = _parse_matcher(entry, path, section) if is_tool_event else ()
    timeout = _parse_timeout(entry, "timeout_seconds", path, section, default=default_timeout)
    enabled = _optional_bool(entry, "enabled", path, section, default=True) and layer_enabled
    return HookDefinition(
        event=event,
        command=command,
        matchers=matchers,
        timeout_seconds=timeout,
        enabled=enabled,
        source=source,
    )


def _parse_command(entry: Mapping[str, Any], path: Path, section: str) -> str:
    value = entry.get("command")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'command' in '{section}' of '{path}' must be a non-empty string")
    return value.strip()


def _parse_matcher(entry: Mapping[str, Any], path: Path, section: str) -> tuple[str, ...]:
    if "matcher" not in entry or entry["matcher"] is None:
        return ()
    value = entry["matcher"]
    if isinstance(value, str):
        parts = [segment.strip() for segment in value.split("|")]
        if not parts or any(not part for part in parts):
            raise ConfigError(
                f"'matcher' in '{section}' of '{path}' must be a non-empty string "
                "with no empty '|' segments"
            )
        return tuple(dict.fromkeys(parts))
    if isinstance(value, list):
        if not value:
            raise ConfigError(
                f"'matcher' in '{section}' of '{path}' must be a non-empty list of strings"
            )
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ConfigError(
                    f"'matcher' in '{section}' of '{path}' must contain only non-empty strings"
                )
            stripped = item.strip()
            parts = [segment.strip() for segment in stripped.split("|")]
            if any(not part for part in parts):
                raise ConfigError(
                    f"'matcher' in '{section}' of '{path}' must not contain empty '|' segments"
                )
            cleaned.extend(parts)
        return tuple(dict.fromkeys(cleaned))
    raise ConfigError(f"'matcher' in '{section}' of '{path}' must be a string or a list of strings")


def _parse_trusted_roots(
    raw: Mapping[str, Any],
    path: Path,
    *,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    if "trusted_project_roots" not in raw or raw["trusted_project_roots"] is None:
        return default
    value = raw["trusted_project_roots"]
    if not isinstance(value, list):
        raise ConfigError(
            f"'trusted_project_roots' in '[hooks]' of '{path}' must be a list of strings"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"'trusted_project_roots' in '[hooks]' of '{path}' must contain only non-empty strings"
            )
        stripped = item.strip()
        if not Path(stripped).expanduser().is_absolute():
            raise ConfigError(
                f"'trusted_project_roots' in '[hooks]' of '{path}' must contain only "
                f"absolute (or '~'-prefixed) paths, got {stripped!r}"
            )
        cleaned.append(stripped)
    return tuple(dict.fromkeys(cleaned))


def _parse_timeout(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    section: str,
    *,
    default: float,
) -> float:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ConfigError(
            f"'{key}' in '{section}' of '{path}' must be a finite number "
            f"between 0 and {MAX_HOOK_TIMEOUT_SECONDS:g}"
        )
    result = float(value)
    if result <= 0 or result > MAX_HOOK_TIMEOUT_SECONDS:
        raise ConfigError(
            f"'{key}' in '{section}' of '{path}' must be greater than 0 "
            f"and at most {MAX_HOOK_TIMEOUT_SECONDS:g}"
        )
    return result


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


def _parse_env_bool(env: Mapping[str, str], name: str) -> bool | None:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ConfigError(f"{name} must be a boolean (true/false/1/0/yes/no), got {raw!r}")
