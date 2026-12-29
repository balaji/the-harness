from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from the_harness.config import (
    DEFAULT_HOOK_TIMEOUT_SECONDS,
    ConfigError,
    HookDefinition,
    HooksConfig,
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
        env=env or {"OPENROUTER_API_KEY": "test-key"},
    )
    return cfg.hooks


class TestHooksConfigParsing:
    def test_defaults_when_absent(self, tmp_path: Path) -> None:
        hooks = _load(tmp_path)
        assert not hooks
        assert hooks.enabled is True
        assert hooks.default_timeout_seconds == DEFAULT_HOOK_TIMEOUT_SECONDS
        assert hooks.allow_project_hooks is False
        assert hooks.trusted_project_roots == ()
        assert hooks.all_hooks() == ()

    def test_parses_all_events_and_matcher_forms(self, tmp_path: Path) -> None:
        user_toml = """
[hooks]
enabled = true
default_timeout_seconds = 15.5
trusted_project_roots = ["~/work", "/opt/repo", "~/work"]

[[hooks.PreToolUse]]
command = "  python3 check.py  "
matcher = "Write|Edit|Write"
timeout_seconds = 5

[[hooks.PostToolUse]]
command = "ruff format"
matcher = ["Write", "Edit|Bash"]
enabled = false

[[hooks.SessionStart]]
command = "echo start"

[[hooks.TurnComplete]]
command = "echo done"
timeout_seconds = 20
"""
        hooks = _load(tmp_path, user_toml=user_toml)
        assert bool(hooks) is True
        assert hooks.default_timeout_seconds == 15.5
        assert hooks.trusted_project_roots == ("~/work", "/opt/repo")

        assert len(hooks.pre_tool_use) == 1
        pre = hooks.pre_tool_use[0]
        assert pre.command == "python3 check.py"
        assert pre.matchers == ("Write", "Edit")
        assert pre.timeout_seconds == 5.0
        assert pre.enabled is True
        assert pre.source == "user"

        assert len(hooks.post_tool_use) == 1
        post = hooks.post_tool_use[0]
        assert post.matchers == ("Write", "Edit", "Bash")
        assert post.timeout_seconds == 15.5
        assert post.enabled is False

        assert len(hooks.session_start) == 1
        assert hooks.session_start[0].timeout_seconds == 15.5
        assert hooks.session_start[0].matchers == ()

        assert len(hooks.turn_complete) == 1
        assert hooks.turn_complete[0].timeout_seconds == 20.0

    def test_additive_merge_user_then_project(self, tmp_path: Path) -> None:
        user_toml = """
[[hooks.PreToolUse]]
command = "echo user"
"""
        project_toml = """
[[hooks.PreToolUse]]
command = "echo project"
"""
        hooks = _load(tmp_path, user_toml=user_toml, project_toml=project_toml)
        assert [(h.command, h.source) for h in hooks.pre_tool_use] == [
            ("echo user", "user"),
            ("echo project", "project"),
        ]

    def test_project_cannot_reenable_globally_disabled_hooks(self, tmp_path: Path) -> None:
        user_toml = """
[hooks]
enabled = false
"""
        project_toml = """
[hooks]
enabled = true

[[hooks.SessionStart]]
command = "echo nope"
"""
        hooks = _load(tmp_path, user_toml=user_toml, project_toml=project_toml)
        assert hooks.enabled is False
        assert hooks.active_hooks_for("SessionStart", workspace_root=tmp_path) == ()

    def test_project_enabled_false_only_disables_project_hooks(self, tmp_path: Path) -> None:
        user_toml = """
[[hooks.PreToolUse]]
command = "echo user"
"""
        project_toml = """
[hooks]
enabled = false

[[hooks.PreToolUse]]
command = "echo project"
"""
        hooks = _load(tmp_path, user_toml=user_toml, project_toml=project_toml)
        assert hooks.enabled is True
        assert [(h.command, h.enabled, h.source) for h in hooks.pre_tool_use] == [
            ("echo user", True, "user"),
            ("echo project", False, "project"),
        ]
        trusted = HooksConfig(
            enabled=hooks.enabled,
            allow_project_hooks=True,
            pre_tool_use=hooks.pre_tool_use,
        )
        assert [
            h.command for h in trusted.active_hooks_for("PreToolUse", workspace_root=tmp_path)
        ] == ["echo user"]


class TestHooksConfigValidation:
    @pytest.mark.parametrize(
        ("toml_text", "match"),
        [
            ('hooks = "bad"', "must be a table"),
            ("[hooks]\nunknown = 1", "Unknown key"),
            ('[hooks]\nBadEvent = [{ command = "x" }]', "BadEvent"),
            ('[hooks]\nPreToolUse = "not-a-list"', "must be a list of tables"),
            ('[hooks]\nPreToolUse = ["not-a-table"]', "must be a table"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nextra = 1", "Unknown key"),
            ("[[hooks.PreToolUse]]\ncommand = '   '", "non-empty string"),
            ("[[hooks.PreToolUse]]\nmatcher = 'Write'", "non-empty string"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = ''", "non-empty string"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = 'Write|'", "empty '|' segments"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = '|Edit'", "empty '|' segments"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = []", "non-empty list"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = ['Write', '']", "non-empty strings"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = ['Write|']", "empty '|' segments"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nmatcher = 123", "string or a list"),
            ("[[hooks.SessionStart]]\ncommand = 'x'\nmatcher = 'Read'", "only supported"),
            ("[[hooks.TurnComplete]]\ncommand = 'x'\nmatcher = 'Write'", "only supported"),
            ("[hooks]\ndefault_timeout_seconds = 0", "greater than 0"),
            ("[hooks]\ndefault_timeout_seconds = -1", "greater than 0"),
            ("[hooks]\ndefault_timeout_seconds = 601", "at most 600"),
            ("[hooks]\ndefault_timeout_seconds = true", "finite number"),
            ("[hooks]\ndefault_timeout_seconds = nan", "finite number"),
            ("[hooks]\ndefault_timeout_seconds = inf", "finite number"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\ntimeout_seconds = 0", "greater than 0"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\ntimeout_seconds = 999", "at most 600"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\ntimeout_seconds = false", "finite number"),
            ("[[hooks.PreToolUse]]\ncommand = 'x'\nenabled = 'yes'", "must be a boolean"),
            ("[hooks]\nenabled = 1", "must be a boolean"),
            ("[hooks]\nallow_project_hooks = 'true'", "must be a boolean"),
            ("[hooks]\ntrusted_project_roots = 'foo'", "list of strings"),
            ("[hooks]\ntrusted_project_roots = ['   ']", "non-empty strings"),
            ("[hooks]\ntrusted_project_roots = ['.']", "absolute"),
            ("[hooks]\ntrusted_project_roots = ['relative/dir']", "absolute"),
        ],
    )
    def test_invalid_user_config_rejected(self, tmp_path: Path, toml_text: str, match: str) -> None:
        with pytest.raises(ConfigError, match=match):
            _load(tmp_path, user_toml=toml_text)

    @pytest.mark.parametrize(
        "trust_line",
        [
            "allow_project_hooks = true",
            'trusted_project_roots = ["/tmp"]',
        ],
    )
    def test_project_config_cannot_declare_trust_settings(
        self, tmp_path: Path, trust_line: str
    ) -> None:
        with pytest.raises(ConfigError, match="user config"):
            _load(tmp_path, project_toml=f"[hooks]\n{trust_line}\n")


class TestHooksEnvAndTrust:
    def test_env_overrides_valid(self, tmp_path: Path) -> None:
        hooks = _load(
            tmp_path,
            user_toml="[hooks]\nenabled = false\nallow_project_hooks = false\n",
            env={
                "OPENROUTER_API_KEY": "test-key",
                "HARNESS_HOOKS_ENABLED": "true",
                "HARNESS_ALLOW_PROJECT_HOOKS": "1",
            },
        )
        assert hooks.enabled is True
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

    def test_is_project_trusted_rules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trusted_root = tmp_path / "trusted"
        sub_dir = trusted_root / "subproject"
        sibling = tmp_path / "trusted-evil"
        for d in (trusted_root, sub_dir, sibling):
            d.mkdir(parents=True, exist_ok=True)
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
