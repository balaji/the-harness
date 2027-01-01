from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from the_harness.config import (
    DEFAULT_HOOK_TIMEOUT_SECONDS,
    ConfigError,
    HookDefinition,
    HooksConfig,
    load_config,
    load_trusted_workspaces,
    save_trusted_workspace,
)

if TYPE_CHECKING:
    from pathlib import Path


def _load(
    tmp_path: Path,
    *,
    user_toml: str = "",
    project_toml: str = "",
    env: dict[str, str] | None = None,
    trusted_path: Path | None = None,
) -> HooksConfig:
    user_path = tmp_path / "user.toml"
    project_path = tmp_path / "project.toml"
    if user_toml:
        user_path.write_text(user_toml, encoding="utf-8")
    if project_toml:
        project_path.write_text(project_toml, encoding="utf-8")
    cfg = load_config(
        cwd=tmp_path,
        user_config_path=user_path,
        project_config_path=project_path,
        user_hooks_path=tmp_path / "no-user-hooks.json",
        user_mcp_path=tmp_path / "no-user-mcp.json",
        trusted_workspaces_path=trusted_path or (tmp_path / "trusted_workspaces.json"),
        env=env or {"OPENROUTER_API_KEY": "test-key"},
    )
    return cfg.hooks


class TestHooksTomlRemoved:
    def test_defaults_when_absent(self, tmp_path: Path) -> None:
        hooks = _load(tmp_path)
        assert not hooks
        assert hooks.enabled is True
        assert hooks.default_timeout_seconds == DEFAULT_HOOK_TIMEOUT_SECONDS
        assert hooks.allow_project_hooks is False
        assert hooks.trusted_project_roots == ()
        assert hooks.all_hooks() == ()

    @pytest.mark.parametrize(
        "toml_text",
        [
            "[hooks]\nenabled = true\n",
            '[[hooks.PreToolUse]]\ncommand = "echo hi"\n',
            'hooks = "bad"\n',
        ],
    )
    def test_rejects_hooks_table_in_user_and_project_toml(
        self, tmp_path: Path, toml_text: str
    ) -> None:
        with pytest.raises(ConfigError, match=r"hooks\.json"):
            _load(tmp_path, user_toml=toml_text)
        with pytest.raises(ConfigError, match=r"hooks\.json"):
            _load(tmp_path, project_toml=toml_text)


class TestHooksEnvAndTrust:
    def test_env_overrides_valid(self, tmp_path: Path) -> None:
        hooks = _load(
            tmp_path,
            env={
                "OPENROUTER_API_KEY": "test-key",
                "HARNESS_HOOKS_ENABLED": "false",
                "HARNESS_ALLOW_PROJECT_HOOKS": "1",
            },
        )
        assert hooks.enabled is False
        assert hooks.allow_project_hooks is True

    @pytest.mark.parametrize(
        ("var", "value"),
        [
            ("HARNESS_HOOKS_ENABLED", "maybe"),
            ("HARNESS_ALLOW_PROJECT_HOOKS", "2"),
        ],
    )
    def test_env_overrides_invalid(self, tmp_path: Path, var: str, value: str) -> None:
        with pytest.raises(ConfigError, match=var):
            _load(tmp_path, env={"OPENROUTER_API_KEY": "test-key", var: value})

    def test_trusted_workspaces_store_roundtrip_and_corrupt_handling(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        trust_file = tmp_path / "state" / "trusted_workspaces.json"
        workspace = tmp_path / "repo"
        workspace.mkdir()
        assert load_trusted_workspaces(trust_file) == ()

        saved = save_trusted_workspace(trust_file, workspace)
        assert saved == (str(workspace.resolve()),)
        assert (trust_file.stat().st_mode & 0o777) == 0o600
        assert load_trusted_workspaces(trust_file) == saved
        hooks = _load(tmp_path, trusted_path=trust_file)
        assert hooks.is_project_trusted(workspace) is True

        trust_file.write_text("{not-json", encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert load_trusted_workspaces(trust_file) == ()
        assert any("Failed to load trusted workspaces" in rec.message for rec in caplog.records)

        trust_file.write_text(
            json.dumps({"trustedWorkspaces": ["relative/path", "", 123, str(workspace)]}),
            encoding="utf-8",
        )
        assert load_trusted_workspaces(trust_file) == (str(workspace.resolve()),)

    def test_is_project_trusted_rules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trusted_root = tmp_path / "trusted"
        sub_dir = trusted_root / "subproject"
        sibling = tmp_path / "trusted-evil"
        for directory in (trusted_root, sub_dir, sibling):
            directory.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HOME", str(tmp_path))

        cfg = HooksConfig(trusted_project_roots=("~/trusted",))
        assert cfg.is_project_trusted(trusted_root) is True
        assert cfg.is_project_trusted(sub_dir) is True
        assert cfg.is_project_trusted(sibling) is False
        assert cfg.is_project_trusted(tmp_path) is False

        allow_all = HooksConfig(allow_project_hooks=True)
        assert allow_all.is_project_trusted(sibling) is True

    def test_active_and_skipped_project_hooks(self, tmp_path: Path) -> None:
        user_hook = HookDefinition(event="PreToolUse", command="echo u", source="user")
        proj_hook = HookDefinition(event="PreToolUse", command="echo p", source="project")
        disabled_proj = HookDefinition(
            event="PreToolUse", command="echo d", enabled=False, source="project"
        )
        cfg = HooksConfig(pre_tool_use=(user_hook, proj_hook, disabled_proj))

        assert cfg.active_hooks_for("PreToolUse", workspace_root=tmp_path) == (user_hook,)
        assert cfg.skipped_project_hooks(tmp_path) == (proj_hook,)

        trusted_cfg = HooksConfig(
            trusted_project_roots=(str(tmp_path),),
            pre_tool_use=(user_hook, proj_hook, disabled_proj),
        )
        assert trusted_cfg.active_hooks_for("PreToolUse", workspace_root=tmp_path) == (
            user_hook,
            proj_hook,
        )
        assert trusted_cfg.skipped_project_hooks(tmp_path) == ()
