from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from the_harness.config import (
    DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS,
    ConfigError,
    load_config,
)

if TYPE_CHECKING:
    from pathlib import Path


def _load(
    tmp_path: Path,
    *,
    user_toml: str = "",
    project_toml: str = "",
    env: dict[str, str] | None = None,
):
    user_path = tmp_path / "user.toml"
    project_path = tmp_path / "project.toml"
    if user_toml:
        user_path.write_text(user_toml, encoding="utf-8")
    if project_toml:
        project_path.write_text(project_toml, encoding="utf-8")
    return load_config(
        cwd=tmp_path,
        user_config_path=user_path,
        project_config_path=project_path,
        user_hooks_path=tmp_path / "no-user-hooks.json",
        user_mcp_path=tmp_path / "no-user-mcp.json",
        trusted_workspaces_path=tmp_path / "trusted_workspaces.json",
        env=env or {},
        catalog_cache_dir=tmp_path / "cache",
    )


class TestMCPTomlRemoved:
    def test_defaults_when_absent(self, tmp_path: Path) -> None:
        config = _load(tmp_path)
        assert config.mcp.enabled is True
        assert config.mcp.request_timeout_seconds == DEFAULT_MCP_REQUEST_TIMEOUT_SECONDS
        assert config.mcp.startup_timeout_seconds == DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS
        assert config.mcp.servers == {}

    @pytest.mark.parametrize(
        "body",
        [
            "[mcp]\nenabled = true\n",
            '[mcp.servers.files]\ncommand = ["npx", "-y", "server-fs"]\n',
            'mcp = "invalid"\n',
        ],
    )
    def test_rejects_mcp_table_in_user_and_project_toml(self, tmp_path: Path, body: str) -> None:
        with pytest.raises(ConfigError, match=r"mcp_config\.json"):
            _load(tmp_path, user_toml=body)
        with pytest.raises(ConfigError, match=r"mcp_config\.json"):
            _load(tmp_path, project_toml=body)

    @pytest.mark.parametrize(
        ("raw", "expected"), [("true", True), ("1", True), ("false", False), ("0", False)]
    )
    def test_env_override_enabled(
        self,
        tmp_path: Path,
        raw: str,
        expected: bool,  # noqa: FBT001
    ) -> None:
        config = _load(tmp_path, env={"HARNESS_MCP_ENABLED": raw})
        assert config.mcp.enabled is expected

    def test_env_override_invalid_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="HARNESS_MCP_ENABLED"):
            _load(tmp_path, env={"HARNESS_MCP_ENABLED": "maybe"})


class TestPermissionToolRulesConfig:
    def test_allow_and_deny_tools_layer_additively(self, tmp_path: Path) -> None:
        config = _load(
            tmp_path,
            user_toml='[permissions]\nallow_tools = ["mcp__docs__*"]\n',
            project_toml=(
                '[permissions]\nallow_tools = ["mcp__calc__add"]\ndeny_tools = ["mcp__calc__rm"]\n'
            ),
        )
        assert config.permission_rules.allow_tools == ("mcp__docs__*", "mcp__calc__add")
        assert config.permission_rules.deny_tools == ("mcp__calc__rm",)
        assert bool(config.permission_rules) is True
