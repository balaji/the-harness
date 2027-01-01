from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.config.defaults import AGENTS_PLUGINS_RELATIVE_PATH
from the_harness.config.models import ConfigError
from the_harness.config.plugins_models import PluginManifest, PluginsConfig

if TYPE_CHECKING:
    from pathlib import Path

_PLUGIN_OVERRIDE_KEYS = frozenset({"enabled"})
_PRIORITY_RULE_NAMES: tuple[str, ...] = ("AGENTS.md", "GEMINI.md")
logger = logging.getLogger(__name__)


def merge_plugins_config(
    base: PluginsConfig,
    data: Mapping[str, Any],
    path: Path,
) -> PluginsConfig:
    """Parse optional ``[plugins.<name>]`` TOML overrides and layer them onto ``base``."""
    raw = data.get("plugins")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'plugins' in '{path}' must be a table")
    overrides = dict(base.enabled_overrides)
    for name, entry in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Plugin name in '[plugins]' of '{path}' must be a non-empty string")
        section = f"[plugins.{name}]"
        if not isinstance(entry, Mapping):
            raise ConfigError(f"'{section}' in '{path}' must be a table")
        unknown = sorted(set(entry) - _PLUGIN_OVERRIDE_KEYS)
        if unknown:
            bad = ", ".join(unknown)
            raise ConfigError(
                f"Unknown key(s) in '{section}' of '{path}': {bad}. Valid keys: enabled"
            )
        if "enabled" in entry and entry["enabled"] is not None:
            value = entry["enabled"]
            if not isinstance(value, bool):
                raise ConfigError(f"'enabled' in '{section}' of '{path}' must be a boolean")
            overrides[name] = value
    return PluginsConfig(enabled_overrides=overrides, discovered=base.discovered)


def discover_agents_plugins(
    workspace_root: Path,
    plugins_config: PluginsConfig,
) -> PluginsConfig:
    """Discover ``.agents/plugins/<name>/`` bundles containing a valid ``plugin.json``."""
    plugins_root = workspace_root / AGENTS_PLUGINS_RELATIVE_PATH
    if not plugins_root.is_dir():
        return PluginsConfig(
            enabled_overrides=dict(plugins_config.enabled_overrides), discovered=()
        )
    manifests: list[PluginManifest] = []
    for entry in sorted(plugins_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        manifest = _load_plugin_manifest(entry, plugins_config.enabled_overrides)
        if manifest is not None:
            manifests.append(manifest)
    return PluginsConfig(
        enabled_overrides=dict(plugins_config.enabled_overrides),
        discovered=tuple(manifests),
    )


def _load_plugin_manifest(
    plugin_dir: Path,
    enabled_overrides: Mapping[str, bool],
) -> PluginManifest | None:
    manifest_path = plugin_dir / "plugin.json"
    if not manifest_path.is_file():
        return None
    data = _read_manifest_json(manifest_path)
    if data is None:
        return None
    disabled_raw = data.get("disabled", False)
    if not isinstance(disabled_raw, bool):
        logger.warning(
            "Invalid 'disabled' value in plugin manifest %s; expected boolean", manifest_path
        )
        return None
    dir_name = plugin_dir.name
    display_raw = data.get("name")
    display_name = (
        display_raw.strip() if isinstance(display_raw, str) and display_raw.strip() else dir_name
    )
    enabled = enabled_overrides.get(dir_name, not disabled_raw)
    skills_dir = plugin_dir / "skills"
    hooks_path = plugin_dir / "hooks.json"
    mcp_path = plugin_dir / "mcp_config.json"
    return PluginManifest(
        name=dir_name,
        display_name=display_name,
        root=plugin_dir,
        manifest_path=manifest_path,
        disabled_in_manifest=disabled_raw,
        enabled=enabled,
        author=_extract_optional_str_or_name(data.get("author")),
        homepage=_extract_optional_str(data.get("homepage")),
        repository=_extract_optional_str_or_url(data.get("repository")),
        skills_dir=skills_dir if skills_dir.is_dir() else None,
        rules_files=_discover_rule_files(plugin_dir / "rules"),
        hooks_path=hooks_path if hooks_path.is_file() else None,
        mcp_config_path=mcp_path if mcp_path.is_file() else None,
    )


def _read_manifest_json(manifest_path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse plugin manifest %s: %s", manifest_path, exc)
        return None
    if not isinstance(parsed, dict):
        logger.warning("Plugin manifest %s must contain a JSON object", manifest_path)
        return None
    return parsed


def _discover_rule_files(rules_dir: Path) -> tuple[Path, ...]:
    if not rules_dir.is_dir():
        return ()
    candidates = [path for path in rules_dir.iterdir() if path.is_file() and path.suffix == ".md"]
    priority = {name: idx for idx, name in enumerate(_PRIORITY_RULE_NAMES)}
    ordered = sorted(
        candidates, key=lambda path: (priority.get(path.name, len(priority)), path.name)
    )
    return tuple(ordered)


def _extract_optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _extract_optional_str_or_name(value: Any) -> str | None:
    direct = _extract_optional_str(value)
    if direct is not None:
        return direct
    if isinstance(value, Mapping):
        return _extract_optional_str(value.get("name"))
    return None


def _extract_optional_str_or_url(value: Any) -> str | None:
    direct = _extract_optional_str(value)
    if direct is not None:
        return direct
    if isinstance(value, Mapping):
        return _extract_optional_str(value.get("url"))
    return None
