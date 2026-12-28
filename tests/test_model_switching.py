from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from the_harness.config import (
    Config,
    ConfigError,
    ModelSpec,
    list_configured_models,
    load_config,
    resolve_model_target,
    switch_config_model,
)
from the_harness.harness import Harness


def _base_config(
    *, base_url: str | None = None, models: dict[str, ModelSpec] | None = None
) -> Config:
    overrides: dict[str, Any] = {"provider": "openrouter", "model": "anthropic/claude-haiku-4.5"}
    if base_url is not None:
        overrides["base_url"] = base_url
    cfg = load_config(
        env={"OPENROUTER_API_KEY": "or-key", "OPENAI_API_KEY": "oa-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        cli_overrides=overrides,
    )
    default_models = {
        **cfg.models,
        "openrouter:nvidia/nemotron-3.5-super-vl:free": ModelSpec(
            id="nvidia/nemotron-3.5-super-vl:free",
            provider="openrouter",
            context_window=1_000_000,
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
            supports_reasoning=True,
        ),
        "openai:gpt-4o": ModelSpec(
            id="gpt-4o",
            provider="openai",
            context_window=128_000,
            input_cost_per_million=2.5,
            output_cost_per_million=10.0,
            supports_reasoning=False,
        ),
    }
    return replace(cfg, models=default_models if models is None else models)


class TestModelListingAndResolution:
    def test_list_configured_models_deduplicates_and_marks_active(self) -> None:
        cfg = _base_config()
        items = list_configured_models(
            cfg, extra_models=[("openrouter", "anthropic/claude-haiku-4.5")]
        )
        pairs = [(item.provider, item.model_id) for item in items]
        assert pairs == sorted(set(pairs))
        assert ("openrouter", "anthropic/claude-haiku-4.5") in pairs
        assert ("openrouter", "nvidia/nemotron-3.5-super-vl:free") in pairs
        assert ("openai", "gpt-4o") in pairs
        assert ("gemini", "gemini-2.5-flash") in pairs
        assert ("ollama", "llama3.2") in pairs
        active = [item for item in items if item.is_active]
        assert len(active) == 1
        assert active[0].qualified_id == "openrouter:anthropic/claude-haiku-4.5"

    def test_resolve_handles_bare_colon_model_qualified_and_index(self) -> None:
        cfg = _base_config()
        assert resolve_model_target(cfg, "nvidia/nemotron-3.5-super-vl:free") == (
            "openrouter",
            "nvidia/nemotron-3.5-super-vl:free",
        )
        assert resolve_model_target(cfg, "openrouter:nvidia/nemotron-3.5-super-vl:free") == (
            "openrouter",
            "nvidia/nemotron-3.5-super-vl:free",
        )
        assert resolve_model_target(cfg, "gpt-4o") == ("openai", "gpt-4o")
        assert resolve_model_target(cfg, "openai:gpt-4o") == ("openai", "gpt-4o")

        # Colon model id matched on another provider when active provider changes.
        openai_cfg = switch_config_model(cfg, "openai:gpt-4o")
        assert resolve_model_target(openai_cfg, "nvidia/nemotron-3.5-super-vl:free") == (
            "openrouter",
            "nvidia/nemotron-3.5-super-vl:free",
        )

        listed = list_configured_models(cfg)
        assert resolve_model_target(cfg, "1") == (listed[0].provider, listed[0].model_id)

    def test_resolve_rejects_unknown_ambiguous_and_invalid_targets(self) -> None:
        cfg = _base_config()
        with pytest.raises(ConfigError, match="Invalid model target"):
            resolve_model_target(cfg, "   ")
        with pytest.raises(ConfigError, match="Invalid model target"):
            resolve_model_target(cfg, "openai gpt-4o")
        with pytest.raises(ConfigError, match="Missing model id"):
            resolve_model_target(cfg, "openai:")
        with pytest.raises(ConfigError, match="Unknown model 'missing' for provider 'openai'"):
            resolve_model_target(cfg, "openai:missing")
        with pytest.raises(ConfigError, match="Unknown provider 'bogus'"):
            resolve_model_target(cfg, "bogus:gpt-4o")
        with pytest.raises(ConfigError, match="Unknown model 'org/missing:free'"):
            resolve_model_target(cfg, "org/missing:free")
        with pytest.raises(ConfigError, match="Unknown model 'nope'"):
            resolve_model_target(cfg, "nope")

        ambiguous_models = {
            **cfg.models,
            "openai:shared-model": ModelSpec(id="shared-model", provider="openai"),
            "openrouter:shared-model": ModelSpec(id="shared-model", provider="openrouter"),
        }
        amb_cfg = replace(cfg, models=ambiguous_models)
        # Switch active provider away so active-provider exact match doesn't win.
        gemini_cfg = switch_config_model(amb_cfg, "gemini:gemini-2.5-flash")
        with pytest.raises(ConfigError, match="Ambiguous model 'shared-model'"):
            resolve_model_target(gemini_cfg, "shared-model")

    def test_switch_config_model_is_immutable_and_updates_connection_only_cross_provider(
        self,
    ) -> None:
        cfg = _base_config(base_url="https://proxy.example.com/v1")
        same_provider = switch_config_model(cfg, "nvidia/nemotron-3.5-super-vl:free")
        assert cfg.model == "anthropic/claude-haiku-4.5"
        assert same_provider.provider == "openrouter"
        assert same_provider.model == "nvidia/nemotron-3.5-super-vl:free"
        assert same_provider.base_url == "https://proxy.example.com/v1"

        cross_provider = switch_config_model(same_provider, "openai:gpt-4o")
        assert cross_provider.provider == "openai"
        assert cross_provider.model == "gpt-4o"
        assert cross_provider.base_url == "https://api.openai.com/v1"
        assert cross_provider.api_key_env == "OPENAI_API_KEY"


class TestHarnessSwitchModel:
    def test_reuses_client_same_provider_and_rebinds_cross_provider(self) -> None:
        cfg = _base_config()
        initial_client = SimpleNamespace(name="initial")
        created: list[tuple[str, str]] = []

        def _factory(next_cfg: Config) -> Any:
            created.append((next_cfg.provider, next_cfg.model))
            return SimpleNamespace(name=f"{next_cfg.provider}:{next_cfg.model}")

        harness = Harness(config=cfg, client=initial_client, client_factory=_factory)  # type: ignore[arg-type]

        harness.switch_model("nvidia/nemotron-3.5-super-vl:free")
        assert harness.config.model == "nvidia/nemotron-3.5-super-vl:free"
        assert harness._client is initial_client
        assert created == []

        harness.switch_model("openai:gpt-4o")
        assert harness.config.provider == "openai"
        assert harness.config.model == "gpt-4o"
        assert created == [("openai", "gpt-4o")]
        assert harness._client.name == "openai:gpt-4o"  # type: ignore[union-attr]

    def test_missing_api_key_does_not_mutate_active_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = _base_config()
        harness = Harness(config=cfg)
        with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
            harness.switch_model("gemini:gemini-2.5-flash")
        assert harness.config.provider == "openrouter"
        assert harness.config.model == "anthropic/claude-haiku-4.5"
