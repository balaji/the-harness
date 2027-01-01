from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from the_harness.config.hooks_models import (
    MAX_HOOK_TIMEOUT_SECONDS,
    TOOL_HOOK_EVENTS,
    HookDefinition,
    HookEventName,
    HooksConfig,
    HookSource,
)
from the_harness.config.models import ConfigError

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_AGENTS_HOOK_TIMEOUT_SECONDS: float = 30.0
ANTIGRAVITY_TOOL_ALIASES: dict[str, str] = {
    "edit_file": "Edit",
    "write_file": "Write",
    "read_file": "Read",
    "run_command": "Bash",
}

_FLAT_EVENT_MAP: dict[str, HookEventName] = {
    "SessionStart": "SessionStart",
    "TurnComplete": "TurnComplete",
    "Stop": "TurnComplete",
}
_UNSUPPORTED_EVENTS = frozenset({"PreInvocation", "PostInvocation"})
_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no"})
logger = logging.getLogger(__name__)


def load_agents_hooks_file(
    path: Path,
    *,
    source: HookSource,
    cwd: Path,
    plugin_root: Path | None = None,
) -> tuple[HookDefinition, ...]:
    """Parse an Antigravity-compatible ``hooks.json`` file into ``HookDefinition`` entries."""
    if not path.is_file():
        return ()
    data = _read_hooks_json(path)
    if data is None:
        return ()
    extra_env: tuple[tuple[str, str], ...] = (
        (("PLUGIN_ROOT", str(plugin_root)),) if plugin_root is not None else ()
    )
    parsed: list[HookDefinition] = []
    for group_name, group_spec in data.items():
        if not isinstance(group_spec, Mapping):
            logger.warning("Ignoring hook group '%s' in %s: expected JSON object", group_name, path)
            continue
        if not _is_group_enabled(group_name, group_spec, path):
            continue
        parsed.extend(
            _parse_hook_group(
                group_name,
                group_spec,
                path,
                source=source,
                cwd=cwd,
                extra_env=extra_env,
            )
        )
    return tuple(parsed)


def merge_hooks_definitions(
    base: HooksConfig, definitions: tuple[HookDefinition, ...]
) -> HooksConfig:
    """Append ``definitions`` onto ``base`` grouped by lifecycle event."""
    if not definitions:
        return base
    pre = (*base.pre_tool_use, *(h for h in definitions if h.event == "PreToolUse"))
    post = (*base.post_tool_use, *(h for h in definitions if h.event == "PostToolUse"))
    start = (*base.session_start, *(h for h in definitions if h.event == "SessionStart"))
    complete = (*base.turn_complete, *(h for h in definitions if h.event == "TurnComplete"))
    return HooksConfig(
        enabled=base.enabled,
        default_timeout_seconds=base.default_timeout_seconds,
        allow_project_hooks=base.allow_project_hooks,
        trusted_project_roots=base.trusted_project_roots,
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


def _read_hooks_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse hooks config %s: %s", path, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("Hooks config %s must contain a JSON object", path)
        return None
    return raw


def _is_group_enabled(group_name: str, group_spec: Mapping[str, Any], path: Path) -> bool:
    raw = group_spec.get("enabled", True)
    if not isinstance(raw, bool):
        logger.warning(
            "Invalid 'enabled' flag for hook group '%s' in %s; skipping group", group_name, path
        )
        return False
    return raw


def _parse_hook_group(  # noqa: PLR0913
    group_name: str,
    group_spec: Mapping[str, Any],
    path: Path,
    *,
    source: HookSource,
    cwd: Path,
    extra_env: tuple[tuple[str, str], ...],
) -> list[HookDefinition]:
    hooks: list[HookDefinition] = []
    for key, value in group_spec.items():
        if key == "enabled":
            continue
        if key in _UNSUPPORTED_EVENTS:
            logger.warning(
                "Skipping unsupported hook event '%s' in group '%s' of %s", key, group_name, path
            )
            continue
        if key in TOOL_HOOK_EVENTS:
            event: HookEventName = "PreToolUse" if key == "PreToolUse" else "PostToolUse"
            hooks.extend(
                _parse_grouped_tool_event(
                    event,
                    value,
                    group_name,
                    path,
                    source=source,
                    cwd=cwd,
                    extra_env=extra_env,
                )
            )
            continue
        mapped = _FLAT_EVENT_MAP.get(key)
        if mapped is None:
            logger.warning(
                "Skipping unknown hook event '%s' in group '%s' of %s", key, group_name, path
            )
            continue
        hooks.extend(
            _parse_flat_event(
                mapped,
                value,
                group_name,
                path,
                source=source,
                cwd=cwd,
                extra_env=extra_env,
            )
        )
    return hooks


def _parse_grouped_tool_event(  # noqa: PLR0913
    event: HookEventName,
    entries: Any,
    group_name: str,
    path: Path,
    *,
    source: HookSource,
    cwd: Path,
    extra_env: tuple[tuple[str, str], ...],
) -> list[HookDefinition]:
    if not isinstance(entries, list):
        logger.warning(
            "Event '%s' in hook group '%s' of %s must be a list", event, group_name, path
        )
        return []
    parsed: list[HookDefinition] = []
    for wrapper in entries:
        if not isinstance(wrapper, Mapping):
            logger.warning(
                "Ignoring non-object %s matcher group in '%s' of %s", event, group_name, path
            )
            continue
        matchers = _expand_tool_matchers(wrapper.get("matcher"), path, group_name, event)
        if matchers is None:
            continue
        handlers = wrapper.get("hooks")
        if not isinstance(handlers, list):
            logger.warning("Missing 'hooks' list in %s group '%s' of %s", event, group_name, path)
            continue
        for handler in handlers:
            hook = _parse_handler(
                event,
                handler,
                matchers=matchers,
                path=path,
                group_name=group_name,
                source=source,
                cwd=cwd,
                extra_env=extra_env,
            )
            if hook is not None:
                parsed.append(hook)
    return parsed


def _parse_flat_event(  # noqa: PLR0913
    event: HookEventName,
    entries: Any,
    group_name: str,
    path: Path,
    *,
    source: HookSource,
    cwd: Path,
    extra_env: tuple[tuple[str, str], ...],
) -> list[HookDefinition]:
    if not isinstance(entries, list):
        logger.warning(
            "Event '%s' in hook group '%s' of %s must be a list", event, group_name, path
        )
        return []
    parsed: list[HookDefinition] = []
    for handler in entries:
        hook = _parse_handler(
            event,
            handler,
            matchers=(),
            path=path,
            group_name=group_name,
            source=source,
            cwd=cwd,
            extra_env=extra_env,
        )
        if hook is not None:
            parsed.append(hook)
    return parsed


def _parse_handler(  # noqa: PLR0913
    event: HookEventName,
    handler: Any,
    *,
    matchers: tuple[str, ...],
    path: Path,
    group_name: str,
    source: HookSource,
    cwd: Path,
    extra_env: tuple[tuple[str, str], ...],
) -> HookDefinition | None:
    if not isinstance(handler, Mapping):
        logger.warning("Ignoring non-object %s handler in '%s' of %s", event, group_name, path)
        return None
    hook_type = handler.get("type", "command")
    if hook_type != "command":
        logger.warning(
            "Skipping unsupported hook type %r for %s in '%s' of %s",
            hook_type,
            event,
            group_name,
            path,
        )
        return None
    command = handler.get("command")
    if not isinstance(command, str) or not command.strip():
        logger.warning("Skipping empty command for %s in '%s' of %s", event, group_name, path)
        return None
    timeout = _parse_timeout(handler.get("timeout"), path, group_name, event)
    if timeout is None:
        return None
    return HookDefinition(
        event=event,
        command=command.strip(),
        matchers=matchers,
        timeout_seconds=timeout,
        enabled=True,
        source=source,
        cwd=cwd,
        extra_env=extra_env,
        source_path=path,
        matcher_is_regex=True,
    )


def _expand_tool_matchers(
    raw_matcher: Any,
    path: Path,
    group_name: str,
    event: HookEventName,
) -> tuple[str, ...] | None:
    if raw_matcher is None:
        return ()
    if not isinstance(raw_matcher, str):
        logger.warning(
            "Invalid matcher %r for %s in '%s' of %s; expected string",
            raw_matcher,
            event,
            group_name,
            path,
        )
        return None
    stripped = raw_matcher.strip()
    if not stripped or stripped == "*":
        return ()
    expanded: list[str] = []
    for part in stripped.split("|"):
        segment = part.strip()
        if not segment:
            continue
        if segment == "*":
            return ()
        try:
            re.compile(segment)
        except re.error as exc:
            logger.warning(
                "Invalid regex matcher %r for %s in '%s' of %s: %s",
                segment,
                event,
                group_name,
                path,
                exc,
            )
            return None
        expanded.append(segment)
        alias = ANTIGRAVITY_TOOL_ALIASES.get(segment)
        if alias is not None:
            expanded.append(re.escape(alias))
    return tuple(dict.fromkeys(expanded))


def _parse_timeout(
    raw: Any,
    path: Path,
    group_name: str,
    event: HookEventName,
) -> float | None:
    if raw is None:
        return DEFAULT_AGENTS_HOOK_TIMEOUT_SECONDS
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        logger.warning("Invalid timeout %r for %s in '%s' of %s", raw, event, group_name, path)
        return None
    value = float(raw)
    if value <= 0 or value > MAX_HOOK_TIMEOUT_SECONDS:
        logger.warning(
            "Timeout %r out of bounds (0, %g] for %s in '%s' of %s",
            raw,
            MAX_HOOK_TIMEOUT_SECONDS,
            event,
            group_name,
            path,
        )
        return None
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
