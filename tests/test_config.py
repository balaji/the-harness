import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from the_harness.config import (
    DEFAULT_CONTEXT_SAFETY_RESERVE,
    ConfigError,
    ModelSpec,
    PermissionRules,
    ProviderProfile,
    load_config,
)
from the_harness.config.models import PermissionRules as ModelPermissionRules

if TYPE_CHECKING:
    from pathlib import Path


class TestImportSideEffects:
    def test_importing_app_and_config_has_no_side_effects(self) -> None:
        code = (
            "import subprocess\n"
            "import dotenv\n"
            "def boom(*args, **kwargs): raise AssertionError('unexpected side effect')\n"
            "dotenv.load_dotenv = boom\n"
            "subprocess.Popen = boom\n"
            "import the_harness.config\n"
            "import the_harness.app as app\n"
            "assert not hasattr(app, 'API_KEY')\n"
            "assert not hasattr(app, 'BASE_URL')\n"
            "assert not hasattr(app, 'MODEL')\n"
            "assert not hasattr(app, 'LSP_TOOL')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], check=False, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


class TestConfigDefaults:
    def test_builtin_providers_and_missing_files(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={},
        )
        assert set(config.providers) >= {"openrouter", "openai", "google", "ollama"}
        assert config.providers["openrouter"].catalog_provider == "openrouter"
        assert config.providers["openai"].catalog_provider == "openai"
        assert config.providers["google"].catalog_provider == "google"
        assert config.providers["ollama"].catalog_provider is None
        assert config.provider == "openrouter"
        assert config.base_url == "https://openrouter.ai/api/v1"
        assert config.model == "deepseek/deepseek-v4.1-flash-1214"
        assert config.providers["openai"].default_model == "gpt-6-luna"
        assert config.providers["google"].default_model == "gemini-helium"
        assert config.enabled_providers == frozenset({"openrouter"})
        assert set(config.active_providers()) == {"openrouter"}
        assert config.context_safety_reserve == DEFAULT_CONTEXT_SAFETY_RESERVE
        assert isinstance(config.active_provider(), ProviderProfile)
        spec = config.active_model_spec()
        assert isinstance(spec, ModelSpec)
        assert spec.is_fallback is True
        assert spec.context_window == 0
        assert spec.input_cost_per_million is None

    def test_enabled_providers_include_toml_active_and_env_keyed(self, tmp_path: Path) -> None:
        project_cfg = tmp_path / "project.toml"
        project_cfg.write_text("[providers.ollama]\n", encoding="utf-8")
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=project_cfg,
            env={"GEMINI_API_KEY": "g-key"},
            cli_overrides={"provider": "openai"},
        )
        assert config.enabled_providers == frozenset({"openai", "google", "ollama"})
        assert set(config.active_providers()) == {"openai", "google", "ollama"}

    def test_ollama_allows_missing_api_key(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={},
            cli_overrides={"provider": "ollama"},
        )
        assert config.resolve_api_key(env={}) == "not-required"

    def test_api_key_not_stored_or_repr_logged(self, tmp_path: Path) -> None:
        secret = "sk-super-secret-value-12345"
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
            env={"OPENROUTER_API_KEY": secret},
        )
        assert secret not in repr(config)
        assert config.resolve_api_key(env={"OPENROUTER_API_KEY": secret}) == secret


class TestConfigPrecedence:
    def test_layered_precedence_cli_env_project_user_defaults(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / ".harness" / "config.toml"
        project_cfg.parent.mkdir(parents=True)

        user_cfg.write_text(
            'provider = "openai"\nmodel = "gpt-4o"\nrequest_timeout_seconds = 60\n',
            encoding="utf-8",
        )
        project_cfg.write_text(
            'provider = "google"\nmodel = "gemini-2.5-pro"\nrequest_timeout_seconds = 90\n',
            encoding="utf-8",
        )

        from_project = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )
        assert from_project.provider == "google"
        assert from_project.model == "gemini-2.5-pro"
        assert from_project.request_timeout_seconds == 90

        from_env = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={
                "HARNESS_PROVIDER": "openrouter",
                "OPENROUTER_MODEL": "anthropic/claude-sonnet-4.5",
                "OPENROUTER_BASE_URL": "https://proxy.example.com/v1",
                "HARNESS_REQUEST_TIMEOUT_SECONDS": "45",
            },
        )
        assert from_env.provider == "openrouter"
        assert from_env.model == "anthropic/claude-sonnet-4.5"
        assert from_env.base_url == "https://proxy.example.com/v1"
        assert from_env.request_timeout_seconds == 45

        from_cli = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={
                "HARNESS_PROVIDER": "openrouter",
                "OPENROUTER_MODEL": "anthropic/claude-sonnet-4.5",
            },
            cli_overrides={
                "provider": "openai",
                "model": "gpt-4.1",
                "base_url": "https://cli.example.com/v1",
                "request_timeout_seconds": 30,
            },
        )
        assert from_cli.provider == "openai"
        assert from_cli.model == "gpt-4.1"
        assert from_cli.base_url == "https://cli.example.com/v1"
        assert from_cli.request_timeout_seconds == 30

    def test_custom_provider_allowlist_and_catalog_provider_via_toml(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text(
            """
[providers.custom]
base_url = "https://custom.example.com/v1"
api_key_env = "CUSTOM_API_KEY"
default_model = "my-model"
catalog_provider = "openai"
models = ["gpt-4o", "gpt-4.1", "gpt-4o", "  my-model  "]

[providers.openrouter]
models = ["anthropic/claude-haiku-4.5"]
""",
            encoding="utf-8",
        )
        project_cfg.write_text(
            """
provider = "custom"
""",
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={
                "CUSTOM_API_KEY": "secret",
                "OPENROUTER_BASE_URL": "https://proxy.openrouter.example/v1",
            },
        )
        assert config.base_url == "https://custom.example.com/v1"
        assert config.providers["custom"].catalog_provider == "openai"
        assert config.providers["custom"].models == ("gpt-4o", "gpt-4.1", "my-model")
        assert config.providers["openrouter"].base_url == "https://proxy.openrouter.example/v1"
        assert config.providers["openrouter"].models == ("anthropic/claude-haiku-4.5",)
        assert config.providers["openrouter"].catalog_provider == "openrouter"
        assert config.resolve_api_key(env={"CUSTOM_API_KEY": "secret"}) == "secret"

        override_cfg = tmp_path / "override.toml"
        override_cfg.write_text(
            """
[providers.custom]
models = []
""",
            encoding="utf-8",
        )
        cleared = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=override_cfg,
            env={},
        )
        assert cleared.providers["custom"].models == ()
        assert cleared.providers["custom"].catalog_provider == "openai"

    def test_context_safety_reserve_precedence(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text("context_safety_reserve = 2048\n", encoding="utf-8")
        project_cfg.write_text("context_safety_reserve = 1024\n", encoding="utf-8")
        from_user = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=tmp_path / "missing.toml",
            env={},
        )
        assert from_user.context_safety_reserve == 2048

        from_project = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )
        assert from_project.context_safety_reserve == 1024

        from_env = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={"HARNESS_CONTEXT_SAFETY_RESERVE": "512"},
        )
        assert from_env.context_safety_reserve == 512

        from_cli = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={"HARNESS_CONTEXT_SAFETY_RESERVE": "512"},
            cli_overrides={"context_safety_reserve": 256},
        )
        assert from_cli.context_safety_reserve == 256


class TestConfigErrors:
    def test_invalid_toml_raises_config_error(self, tmp_path: Path) -> None:
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text("provider = [\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="Invalid TOML"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    def test_embedded_api_key_in_toml_is_rejected(self, tmp_path: Path) -> None:
        bad_cfg = tmp_path / "secret.toml"
        bad_cfg.write_text(
            '[providers.custom]\nbase_url = "https://x/v1"\ndefault_model = "m"\napi_key = "nope"\n',
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="api_key_env"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    def test_missing_api_key_raises_config_error(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            project_config_path=tmp_path / "missing2.toml",
            env={},
        )
        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            config.resolve_api_key(env={})

    def test_unknown_provider_raises_config_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="Unknown provider"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=tmp_path / "missing2.toml",
                env={},
                cli_overrides={"provider": "nonexistent"},
            )

    def test_unknown_model_spec_returns_conservative_unpriced_fallback(
        self, tmp_path: Path
    ) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            project_config_path=tmp_path / "missing2.toml",
            env={},
        )
        spec = config.get_model_spec("does-not-exist")
        assert spec == ModelSpec(
            id="does-not-exist",
            provider="openrouter",
            context_window=0,
            input_cost_per_million=None,
            output_cost_per_million=None,
            cache_read_cost_per_million=None,
            supports_tools=True,
            supports_vision=False,
            supports_reasoning=False,
            context_safety_reserve=None,
            is_fallback=True,
        )

    @pytest.mark.parametrize("raw_value", ["0", "-10", "true", '"abc"'])
    def test_invalid_toml_model_catalog_ttl_rejected(self, tmp_path: Path, raw_value: str) -> None:
        bad_cfg = tmp_path / "bad_ttl.toml"
        bad_cfg.write_text(f"model_catalog_ttl_seconds = {raw_value}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="positive integer"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    @pytest.mark.parametrize("env_value", ["0", "-5", "not-an-int"])
    def test_invalid_env_model_catalog_ttl_rejected(self, tmp_path: Path, env_value: str) -> None:
        with pytest.raises(ConfigError, match="HARNESS_MODEL_CATALOG_TTL_SECONDS"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=tmp_path / "missing2.toml",
                env={"HARNESS_MODEL_CATALOG_TTL_SECONDS": env_value},
            )

    @pytest.mark.parametrize("raw_value", ["0", "-10", "true", '"abc"'])
    def test_invalid_toml_context_safety_reserve_rejected(
        self, tmp_path: Path, raw_value: str
    ) -> None:
        bad_cfg = tmp_path / "bad_reserve.toml"
        bad_cfg.write_text(f"context_safety_reserve = {raw_value}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="positive integer"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    @pytest.mark.parametrize("env_value", ["0", "-5", "not-an-int"])
    def test_invalid_env_context_safety_reserve_rejected(
        self, tmp_path: Path, env_value: str
    ) -> None:
        with pytest.raises(ConfigError, match="HARNESS_CONTEXT_SAFETY_RESERVE"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=tmp_path / "missing2.toml",
                env={"HARNESS_CONTEXT_SAFETY_RESERVE": env_value},
            )

    @pytest.mark.parametrize("cli_value", [0, -1, True, False, "100"])
    def test_invalid_cli_context_safety_reserve_rejected(
        self, tmp_path: Path, cli_value: object
    ) -> None:
        with pytest.raises(ConfigError, match="context_safety_reserve"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=tmp_path / "missing2.toml",
                env={},
                cli_overrides={"context_safety_reserve": cli_value},
            )

    @pytest.mark.parametrize(
        "content",
        [
            '[models]\nfoo = "bar"\n',
            '[models."custom:tiny"]\nprovider = "custom"\ncontext_window = 1000\n',
        ],
    )
    def test_models_table_in_toml_is_rejected(self, tmp_path: Path, content: str) -> None:
        bad_cfg = tmp_path / "models_table.toml"
        bad_cfg.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError, match=r"\[models\]"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    @pytest.mark.parametrize(
        "models_toml",
        [
            'models = "gpt-4o"',
            'models = ["gpt-4o", ""]',
            'models = ["   "]',
            "models = [123]",
        ],
    )
    def test_invalid_provider_models_allowlist_rejected(
        self, tmp_path: Path, models_toml: str
    ) -> None:
        bad_cfg = tmp_path / "bad_allowlist.toml"
        bad_cfg.write_text(f"[providers.openai]\n{models_toml}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="list of non-empty strings"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )

    @pytest.mark.parametrize(
        "catalog_provider_toml",
        [
            'catalog_provider = ""',
            'catalog_provider = "   "',
            "catalog_provider = 42",
        ],
    )
    def test_invalid_provider_catalog_provider_rejected(
        self, tmp_path: Path, catalog_provider_toml: str
    ) -> None:
        bad_cfg = tmp_path / "bad_catalog_provider.toml"
        bad_cfg.write_text(f"[providers.openai]\n{catalog_provider_toml}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="catalog_provider"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=bad_cfg,
                env={},
            )


class TestPermissionRules:
    def _load(self, tmp_path: Path, user_toml: str = "", project_toml: str = ""):
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text(user_toml, encoding="utf-8")
        project_cfg.write_text(project_toml, encoding="utf-8")
        return load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )

    def test_no_permissions_table_yields_empty_rules(self, tmp_path: Path) -> None:
        config = self._load(tmp_path)
        assert config.permission_rules.allow_commands == ()
        assert config.permission_rules.deny_paths == ()
        assert not config.permission_rules

    def test_project_rules_merge_additively_with_user_rules(self, tmp_path: Path) -> None:
        config = self._load(
            tmp_path,
            user_toml='[permissions]\nallow_commands = ["git status", "pytest"]\n'
            'deny_commands = ["rm -rf /"]\n',
            project_toml='[permissions]\nallow_commands = ["ruff"]\ndeny_paths = ["**/.env*"]\n',
        )
        rules = config.permission_rules
        assert rules.allow_commands == ("git status", "pytest", "ruff")
        assert rules.deny_commands == ("rm -rf /",)
        assert rules.allow_paths == ()
        assert rules.deny_paths == ("**/.env*",)

    @pytest.mark.parametrize(
        "toml",
        [
            'allow_commands = [""]',
            "allow_commands = [42]",
            'deny_commands = ["  "]',
            "allow_paths = [1]",
            "deny_paths = [true]",
        ],
    )
    def test_invalid_rule_lists_raise_config_error(self, tmp_path: Path, toml: str) -> None:
        cfg = tmp_path / "bad.toml"
        cfg.write_text(f"[permissions]\n{toml}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="permissions"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=cfg,
                env={},
            )

    def test_permissions_not_a_table_rejected(self, tmp_path: Path) -> None:
        cfg = tmp_path / "bad.toml"
        cfg.write_text("permissions = 3\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="must be a table"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=cfg,
                env={},
            )

    def test_unknown_permissions_key_rejected(self, tmp_path: Path) -> None:
        cfg = tmp_path / "bad.toml"
        cfg.write_text('[permissions]\ndeny_command = ["rm -rf"]\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="deny_command"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=cfg,
                env={},
            )

    @pytest.mark.parametrize(
        "toml",
        [
            'allow_commands = ["git commit -m \'unterminated"]',
            'deny_commands = ["rm -rf \\"unterminated"]',
        ],
    )
    def test_malformed_command_rule_quotes_rejected(self, tmp_path: Path, toml: str) -> None:
        cfg = tmp_path / "bad.toml"
        cfg.write_text(f"[permissions]\n{toml}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="Invalid command rule"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=cfg,
                env={},
            )

    def test_permission_rules_exported_from_config_package(self) -> None:
        assert PermissionRules is ModelPermissionRules


class TestLSPConfig:
    def test_layered_lsp_config_preserves_user_scalars_when_project_adds_server(
        self, tmp_path: Path
    ) -> None:
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text(
            "[lsp]\nenabled = false\nrequest_timeout_seconds = 30\n"
            "diagnostics_wait_seconds = 2.5\n"
            '[lsp.servers.python]\ncommand = ["pyright-langserver", "--stdio"]\n',
            encoding="utf-8",
        )
        proj_cfg = tmp_path / "project.toml"
        proj_cfg.write_text(
            '[lsp.servers.zig]\ncommand = ["zls"]\nextensions = [".zig"]\nlanguage_id = "zig"\n',
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=proj_cfg,
            env={},
        )
        assert config.lsp.enabled is False
        assert config.lsp.request_timeout_seconds == 30.0
        assert config.lsp.diagnostics_wait_seconds == 2.5
        assert config.lsp.servers["python"].command == ("pyright-langserver", "--stdio")
        assert config.lsp.servers["zig"].command == ("zls",)
        assert config.lsp.servers["zig"].extensions == (".zig",)
        assert config.lsp.servers["zig"].language_id == "zig"

    def test_harness_lsp_enabled_env_override(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text("[lsp]\nenabled = true\n", encoding="utf-8")
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=tmp_path / "missing.toml",
            env={"HARNESS_LSP_ENABLED": "false"},
        )
        assert config.lsp.enabled is False

        with pytest.raises(ConfigError, match="HARNESS_LSP_ENABLED"):
            load_config(
                cwd=tmp_path,
                user_config_path=user_cfg,
                project_config_path=tmp_path / "missing.toml",
                env={"HARNESS_LSP_ENABLED": "maybe"},
            )

    @pytest.mark.parametrize(
        ("toml", "match"),
        [
            ("[lsp]\nbogus = true\n", "Unknown key"),
            ("[lsp]\nrequest_timeout_seconds = 0\n", "positive"),
            ("[lsp]\ndiagnostics_wait_seconds = -1\n", "non-negative"),
            ('[lsp.servers.py]\nextensions = ["py"]\n', "must start with '.'"),
            ("[lsp.servers.py]\ncommand = []\n", "non-empty list"),
        ],
    )
    def test_invalid_lsp_config_rejected(self, tmp_path: Path, toml: str, match: str) -> None:
        cfg = tmp_path / "bad.toml"
        cfg.write_text(toml, encoding="utf-8")
        with pytest.raises(ConfigError, match=match):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=cfg,
                env={},
            )
