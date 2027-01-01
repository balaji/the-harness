from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class PluginManifest:
    """Discovered ``.agents/plugins/<name>/`` bundle metadata and resource paths."""

    name: str
    display_name: str
    root: Path
    manifest_path: Path
    disabled_in_manifest: bool = False
    enabled: bool = True
    author: str | None = None
    homepage: str | None = None
    repository: str | None = None
    skills_dir: Path | None = None
    rules_files: tuple[Path, ...] = ()
    hooks_path: Path | None = None
    mcp_config_path: Path | None = None


@dataclass(frozen=True)
class PluginsConfig:
    """Configured ``[plugins.<name>]`` overrides and discovered workspace plugin bundles."""

    enabled_overrides: dict[str, bool] = field(default_factory=dict)
    discovered: tuple[PluginManifest, ...] = ()

    def active_plugins(self) -> tuple[PluginManifest, ...]:
        """Return discovered plugins that are currently enabled."""
        return tuple(plugin for plugin in self.discovered if plugin.enabled)

    def skill_dirs(self) -> tuple[Path, ...]:
        """Return ``skills/`` directories for all active plugins in discovery order."""
        return tuple(
            plugin.skills_dir for plugin in self.active_plugins() if plugin.skills_dir is not None
        )

    def rule_files(self) -> tuple[Path, ...]:
        """Return ordered rule Markdown files for all active plugins in discovery order."""
        files: list[Path] = []
        for plugin in self.active_plugins():
            files.extend(plugin.rules_files)
        return tuple(files)
