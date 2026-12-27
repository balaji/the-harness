import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from the_harness.config import ConfigError, ModelSpec, ProviderProfile, load_config

if TYPE_CHECKING:
    from pathlib import Path


class TestImportSideEffects:
    def test_importing_app_and_config_has_no_side_effects(self) -> None:
        code = (
            "import sys\n"
            "import dotenv\n"
            "from the_harness.lsp.lsp_client import LSPClient\n"
            "def boom(*args, **kwargs): raise AssertionError('unexpected side effect')\n"
            "dotenv.load_dotenv = boom\n"
            "LSPClient.from_environment = staticmethod(boom)\n"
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
        assert set(config.providers) >= {"openrouter", "openai", "gemini", "ollama"}
        assert config.provider == "openrouter"
        assert config.base_url == "https://openrouter.ai/api/v1"
        assert config.model == "anthropic/claude-haiku-4.5"
        assert isinstance(config.active_provider(), ProviderProfile)
        assert isinstance(config.active_model_spec(), ModelSpec)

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
            'provider = "gemini"\nmodel = "gemini-2.5-pro"\nrequest_timeout_seconds = 90\n',
            encoding="utf-8",
        )

        from_project = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )
        assert from_project.provider == "gemini"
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

    def test_custom_provider_and_model_spec_via_toml(self, tmp_path: Path) -> None:
        project_cfg = tmp_path / "config.toml"
        project_cfg.write_text(
            """
provider = "custom"

[providers.custom]
base_url = "https://custom.example.com/v1"
api_key_env = "CUSTOM_API_KEY"
default_model = "my-model"

[models."custom:my-model"]
context_window = 64000
input_cost_per_million = 0.5
output_cost_per_million = 1.5
supports_tools = true
supports_vision = true
supports_reasoning = false
""",
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            project_config_path=project_cfg,
            env={"CUSTOM_API_KEY": "secret"},
        )
        spec = config.active_model_spec()
        assert config.base_url == "https://custom.example.com/v1"
        assert spec.id == "my-model"
        assert spec.provider == "custom"
        assert spec.context_window == 64000
        assert spec.supports_vision is True
        assert config.resolve_api_key(env={"CUSTOM_API_KEY": "secret"}) == "secret"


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

    def test_unknown_model_spec_raises_config_error(self, tmp_path: Path) -> None:
        config = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing.toml",
            project_config_path=tmp_path / "missing2.toml",
            env={},
        )
        with pytest.raises(ConfigError, match="Unknown model"):
            config.get_model_spec("does-not-exist")
