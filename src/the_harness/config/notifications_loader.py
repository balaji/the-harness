from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.config.models import ConfigError, NotificationsConfig

if TYPE_CHECKING:
    from pathlib import Path

_NOTIFICATIONS_KEYS: frozenset[str] = frozenset(
    {"enabled", "bell", "osc", "only_when_unfocused", "min_duration_seconds"}
)


def merge_notifications_config(
    base: NotificationsConfig,
    data: Mapping[str, Any],
    path: Path,
) -> NotificationsConfig:
    """Parse an optional ``[notifications]`` TOML table and layer it onto ``base``."""
    raw = data.get("notifications")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'notifications' in '{path}' must be a table")
    _reject_unknown_keys(raw, path)
    return NotificationsConfig(
        enabled=_optional_bool(raw, "enabled", path, default=base.enabled),
        bell=_optional_bool(raw, "bell", path, default=base.bell),
        osc=_optional_bool(raw, "osc", path, default=base.osc),
        only_when_unfocused=_optional_bool(
            raw, "only_when_unfocused", path, default=base.only_when_unfocused
        ),
        min_duration_seconds=_optional_non_negative_number(
            raw, "min_duration_seconds", path, default=base.min_duration_seconds
        ),
    )


def _reject_unknown_keys(raw: Mapping[str, Any], path: Path) -> None:
    unknown = sorted(set(raw) - _NOTIFICATIONS_KEYS)
    if unknown:
        valid = ", ".join(sorted(_NOTIFICATIONS_KEYS))
        bad = ", ".join(unknown)
        raise ConfigError(
            f"Unknown key(s) in '[notifications]' of '{path}': {bad}. Valid keys: {valid}"
        )


def _optional_bool(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    *,
    default: bool,
) -> bool:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '[notifications]' of '{path}' must be a boolean")
    return value


def _optional_non_negative_number(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    *,
    default: float,
) -> float:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{key}' in '[notifications]' of '{path}' must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ConfigError(
            f"'{key}' in '[notifications]' of '{path}' must be a finite non-negative number"
        )
    return result
