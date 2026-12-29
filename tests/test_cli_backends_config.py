from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from the_harness.app import _warn_if_unpriced_budget
from the_harness.config import (
    DEFAULT_PROVIDERS,
    ConfigError,
    PermissionRules,
    ProviderProfile,
    catalog_source_names_for_providers,
    load_config,
    resolve_catalog_provider,
)
from the_harness.harness import Harness
from the_harness.runtime import (
    PermissionMode,
    PermissionPolicy,
    build_subprocess_env,
    format_cost_report,
)
from the_harness.runtime.backends import normalize_delegated_tool
from the_harness.runtime.backends._acp_protocol import select_acp_permission_option
from the_harness.runtime.backends.permissions import _DelegatedTool
from the_harness.session import Session, TokenUsage
from the_harness.tools.protocol import ToolContext


def _write_toml(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestCliBackendConfig:
    def test_builtin_claude_and_agy_profiles(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        assert "claude" in config.providers
        assert "agy" in config.providers
        claude = config.providers["claude"]
        agy = config.providers["agy"]
        assert claude.transport == "claude_cli"
        assert claude.requires_api_key is False
        assert claude.is_cli_backend is True
        assert agy.transport == "agy_acp"
        assert agy.requires_api_key is False
        assert agy.is_cli_backend is True

    def test_catalog_ignores_cli_backends(self) -> None:
        assert resolve_catalog_provider(DEFAULT_PROVIDERS["claude"]) is None
        assert resolve_catalog_provider(DEFAULT_PROVIDERS["agy"]) is None
        sources = catalog_source_names_for_providers(DEFAULT_PROVIDERS)
        assert "models_dev_claude" not in sources
        assert "models_dev_agy" not in sources

    def test_toml_parses_cli_transport_fields(self, tmp_path: Path) -> None:
        cfg_path = _write_toml(
            tmp_path / "config.toml",
            """
provider = "my-claude"

[providers.my-claude]
transport = "claude_cli"
command = ["/usr/local/bin/claude", "--extra"]
args = ["--verbose"]
inherit_api_key_env = true
""",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=cfg_path,
            env={},
            catalog_cache_dir=tmp_path / "cache",
        )
        profile = config.active_provider()
        assert profile.transport == "claude_cli"
        assert profile.requires_api_key is False
        assert profile.command == ("/usr/local/bin/claude", "--extra")
        assert profile.args == ("--verbose",)
        assert profile.inherit_api_key_env is True
        assert config.billing_label == "api-key"

    def test_toml_rejects_invalid_transport_and_command(self, tmp_path: Path) -> None:
        bad_transport = _write_toml(
            tmp_path / "bad_transport.toml",
            '[providers.foo]\ntransport = "bogus"\n',
        )
        with pytest.raises(ConfigError, match="transport"):
            load_config(cwd=tmp_path, user_config_path=bad_transport, env={})

        bad_cmd = _write_toml(
            tmp_path / "bad_cmd.toml",
            '[providers.foo]\ntransport = "claude_cli"\ncommand = []\n',
        )
        with pytest.raises(ConfigError, match="command"):
            load_config(cwd=tmp_path, user_config_path=bad_cmd, env={})

        bad_args = _write_toml(
            tmp_path / "bad_args.toml",
            '[providers.foo]\ntransport = "agy_acp"\nargs = [123]\n',
        )
        with pytest.raises(ConfigError, match="args"):
            load_config(cwd=tmp_path, user_config_path=bad_args, env={})

    def test_env_stripping_default_and_opt_in(self) -> None:
        base_env = {
            "ANTHROPIC_API_KEY": "sk-ant-123",
            "ANTHROPIC_AUTH_TOKEN": "tok-123",
            "GEMINI_API_KEY": "gem-123",
            "GOOGLE_API_KEY": "goog-123",
            "PATH": "/usr/bin",
        }
        claude_sub = ProviderProfile(name="claude", transport="claude_cli", requires_api_key=False)
        sanitized_claude = build_subprocess_env(claude_sub, base_env)
        assert "ANTHROPIC_API_KEY" not in sanitized_claude
        assert "ANTHROPIC_AUTH_TOKEN" not in sanitized_claude
        assert sanitized_claude["PATH"] == "/usr/bin"

        claude_api = ProviderProfile(
            name="claude",
            transport="claude_cli",
            requires_api_key=False,
            inherit_api_key_env=True,
        )
        inherited_claude = build_subprocess_env(claude_api, base_env)
        assert inherited_claude["ANTHROPIC_API_KEY"] == "sk-ant-123"
        assert inherited_claude["ANTHROPIC_AUTH_TOKEN"] == "tok-123"

        agy_sub = ProviderProfile(name="agy", transport="agy_acp", requires_api_key=False)
        sanitized_agy = build_subprocess_env(agy_sub, base_env)
        assert "GEMINI_API_KEY" not in sanitized_agy
        assert "GOOGLE_API_KEY" not in sanitized_agy

    def test_warn_if_unpriced_budget_skips_cli_backend(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            env={},
            cli_overrides={"provider": "claude"},
            catalog_cache_dir=tmp_path / "cache",
        )
        _warn_if_unpriced_budget(config, 1.50)
        err = capsys.readouterr().err
        assert "--max-budget-usd" in err
        assert "claude_cli" in err

    def test_backend_switch_guard(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            env={"OPENROUTER_API_KEY": "sk-test"},
            cli_overrides={"provider": "claude"},
            catalog_cache_dir=tmp_path / "cache",
        )
        harness = Harness(config=config, workspace_root=tmp_path)
        empty_session = harness.create_session()
        switched = harness.switch_model(
            "openrouter:deepseek/deepseek-v4.1-flash-1214", session=empty_session
        )
        assert switched.provider == "openrouter"
        assert empty_session.backend_transport is None

        harness.switch_model("claude:default", session=empty_session)
        empty_session.add_user_message("hello")
        with pytest.raises(ConfigError, match="Cannot switch backends mid-conversation"):
            harness.switch_model(
                "openrouter:deepseek/deepseek-v4.1-flash-1214", session=empty_session
            )
        with pytest.raises(ConfigError, match="Cannot switch backends mid-conversation"):
            harness.switch_model("agy:default", session=empty_session)
        # Same CLI provider model switch is allowed
        same_provider = harness.switch_model("claude:sonnet", session=empty_session)
        assert same_provider.model == "sonnet"

    def test_subscription_cost_report(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            env={},
            cli_overrides={"provider": "claude"},
            catalog_cache_dir=tmp_path / "cache",
        )
        session = Session(
            workspace_root=tmp_path, backend_transport="claude_cli", backend_provider="claude"
        )
        session.record_usage(TokenUsage(input_tokens=100, output_tokens=50, cached_tokens=20))
        report = format_cost_report(session, config)
        assert "subscription" in report
        assert "input=100" in report
        assert "output=50" in report

    def test_normalize_delegated_tool_human_acp_titles_and_locations(self, tmp_path: Path) -> None:
        rules = PermissionRules(deny_commands=("rm -rf",), deny_paths=("secrets/**",))
        policy = PermissionPolicy(mode=PermissionMode.full_auto, rules=rules)
        ctx = ToolContext(workspace_root=tmp_path)

        # Human ACP title + kind="execute" must enforce deny_commands
        name, tier, args = normalize_delegated_tool(
            "Run command", {"command": "rm -rf /"}, kind="execute"
        )
        assert name == "Bash"
        assert tier == "execute"
        verdict = policy.evaluate(_DelegatedTool(name=name, risk_tier=tier), args, ctx)  # type: ignore[arg-type]
        assert verdict.action == "deny"

        # Human ACP title + kind="edit" must enforce sensitive-path protection
        name_e, tier_e, args_e = normalize_delegated_tool(
            "Edit File", {"path": ".env"}, kind="edit"
        )
        assert name_e == "Edit"
        assert tier_e == "write"
        verdict_e = policy.evaluate(_DelegatedTool(name=name_e, risk_tier=tier_e), args_e, ctx)  # type: ignore[arg-type]
        assert verdict_e.action == "ask"
        assert verdict_e.is_sensitive is True

        # Locations hint without rawInput path must still enforce sensitive-path and deny_paths
        name_l, tier_l, args_l = normalize_delegated_tool(
            "Modify file", {}, kind="edit", locations=[{"path": ".env"}]
        )
        verdict_l = policy.evaluate(_DelegatedTool(name=name_l, risk_tier=tier_l), args_l, ctx)  # type: ignore[arg-type]
        assert verdict_l.action == "ask"
        assert verdict_l.is_sensitive is True

        name_d, tier_d, args_d = normalize_delegated_tool(
            "Modify file", {}, kind="edit", locations=[{"path": "secrets/key.txt"}]
        )
        verdict_d = policy.evaluate(_DelegatedTool(name=name_d, risk_tier=tier_d), args_d, ctx)  # type: ignore[arg-type]
        assert verdict_d.action == "deny"

    def test_select_acp_permission_option_does_not_escalate_allow_once(self) -> None:
        only_always = [{"optionId": "opt-always", "kind": "allow_always"}]
        assert select_acp_permission_option(only_always, allowed=True, allow_session=False) is None
        assert (
            select_acp_permission_option(only_always, allowed=True, allow_session=True)
            == "opt-always"
        )

    def test_bind_resumed_session_rejects_mismatched_or_missing_backends(
        self, tmp_path: Path
    ) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            env={},
            cli_overrides={"provider": "claude"},
            catalog_cache_dir=tmp_path / "cache",
        )
        harness = Harness(config=config, workspace_root=tmp_path)

        missing_cli = Session(
            workspace_root=tmp_path,
            backend_transport="claude_cli",
            backend_provider="work-claude",
            backend_session_id="sess-999",
        )
        with pytest.raises(ConfigError, match="not configured in this workspace"):
            harness.bind_resumed_session(missing_cli)

        api_session = Session(workspace_root=tmp_path)
        with pytest.raises(ConfigError, match="OpenAI-compatible session"):
            harness.bind_resumed_session(api_session)

        matching_cli = Session(
            workspace_root=tmp_path,
            backend_transport="claude_cli",
            backend_provider="claude",
            backend_session_id="sess-123",
        )
        assert harness.bind_resumed_session(matching_cli) is False

        other_cli = Session(
            workspace_root=tmp_path,
            backend_transport="agy_acp",
            backend_provider="agy",
            backend_session_id="agy-123",
        )
        assert harness.bind_resumed_session(other_cli) is True
        assert harness.config.provider == "agy"
