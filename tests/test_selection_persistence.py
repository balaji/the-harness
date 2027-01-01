from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from the_harness.config import (
    SELECTION_FILE_MODE,
    Config,
    ModelSpec,
    PersistedSelection,
    SelectionStore,
    load_config,
)
from the_harness.harness import Harness
from the_harness.runtime import ReasoningEffort

if TYPE_CHECKING:
    import pytest

_REASONING_SPEC = ModelSpec(
    id="anthropic/claude-haiku-4.5",
    provider="openrouter",
    context_window=200_000,
    input_cost_per_million=1.0,
    output_cost_per_million=5.0,
    supports_reasoning=True,
    reasoning_efforts=("none", "low", "high"),
    default_reasoning_effort="none",
)


def _config(*, model: str = "anthropic/claude-haiku-4.5") -> Config:
    cfg = load_config(
        cwd=Path("/nonexistent/workspace"),
        env={"OPENROUTER_API_KEY": "or-key", "OPENAI_API_KEY": "oa-key"},
        cli_overrides={"provider": "openrouter", "model": model},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )
    return replace(
        cfg,
        models={
            "openrouter:anthropic/claude-haiku-4.5": _REASONING_SPEC,
            "openrouter:nvidia/nemotron-3.5-super-vl:free": ModelSpec(
                id="nvidia/nemotron-3.5-super-vl:free",
                provider="openrouter",
                context_window=1_000_000,
                supports_reasoning=True,
            ),
            "openai:gpt-4o": ModelSpec(
                id="gpt-4o",
                provider="openai",
                context_window=128_000,
                supports_reasoning=False,
            ),
        },
    )


def _store(tmp_path: Path) -> SelectionStore:
    return SelectionStore(tmp_path / "selection.json")


def _payload(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))


class TestSelectionStore:
    def test_round_trips_model_and_effort_for_shared_api_scope(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        cfg = _config()
        store.save_model(replace(cfg, model="nvidia/nemotron-3.5-super-vl:free"))
        store.save_effort(cfg, "high")

        assert _payload(tmp_path)["shared"] == {
            "provider": "openrouter",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "effort": "high",
        }
        assert (tmp_path / "selection.json").stat().st_mode & 0o777 == SELECTION_FILE_MODE

        persisted = store.read(_config())
        assert persisted.provider == "openrouter"
        assert persisted.model == "nvidia/nemotron-3.5-super-vl:free"
        assert persisted.effort == "high"

    def test_shared_scope_exposes_model_from_other_provider(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        store.save_model(replace(_config(), provider="openai", model="gpt-4o"))

        persisted = store.read(_config())
        assert (persisted.provider, persisted.model) == ("openai", "gpt-4o")

    def test_empty_corrupt_or_non_object_payload_reads_as_empty(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        assert store.read(_config()) == PersistedSelection()

        (tmp_path / "selection.json").write_text("{not json", encoding="utf-8")
        assert store.read(_config()) == PersistedSelection()

        (tmp_path / "selection.json").write_text("[]", encoding="utf-8")
        assert store.read(_config()) == PersistedSelection()

    def test_cli_backend_keeps_its_own_scope(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        api_cfg = _config()
        agy_cfg = replace(
            api_cfg,
            provider="agy",
            model="default",
            base_url="",
            api_key_env=None,
            requires_api_key=False,
        )
        store.save_model(agy_cfg)
        store.save_effort(agy_cfg, "medium")
        store.save_model(api_cfg)

        payload = _payload(tmp_path)
        assert payload["agy_acp"] == {
            "provider": "agy",
            "model": "default",
            "effort": "medium",
        }
        assert payload["shared"]["model"] == "anthropic/claude-haiku-4.5"

        api_selection = store.read(api_cfg)
        assert api_selection.model == "anthropic/claude-haiku-4.5"
        assert api_selection.effort is None


class TestHarnessSelectionPersistence:
    def test_switch_model_persists_provider_and_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        store = _store(tmp_path)
        harness = Harness(config=_config(), selection_store=store)
        harness.switch_model("openai:gpt-4o")

        assert _payload(tmp_path)["shared"] == {"provider": "openai", "model": "gpt-4o"}

    def test_set_reasoning_effort_persists_and_cycle_effort_persists(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        harness = Harness(config=_config(), selection_store=store)
        harness.set_reasoning_effort(ReasoningEffort.high)
        assert _payload(tmp_path)["shared"]["effort"] == "high"

        harness.cycle_reasoning_effort()
        assert _payload(tmp_path)["shared"]["effort"] == harness.reasoning_effort.value

    def test_restore_applies_persisted_model_and_effort(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        store.save_model(replace(_config(), model="nvidia/nemotron-3.5-super-vl:free"))
        store.save_effort(_config(), "high")

        harness = Harness(config=_config(), selection_store=store)
        assert harness.restore_persisted_selection() is True
        assert harness.config.model == "nvidia/nemotron-3.5-super-vl:free"
        assert harness.reasoning_effort is ReasoningEffort.high

    def test_restore_clamps_persisted_effort_to_restored_model_levels(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        store.save_effort(_config(), "max")

        harness = Harness(config=_config(), selection_store=store)
        harness.restore_persisted_selection()
        # "max" is above the active model's allowed levels (none/low/high) -> clamped to default.
        assert harness.reasoning_effort is ReasoningEffort.off

    def test_restore_reports_no_change_when_selection_matches_active_config(
        self, tmp_path: Path
    ) -> None:
        store = _store(tmp_path)
        store.save_model(_config())
        harness = Harness(config=_config(), selection_store=store)
        assert harness.restore_persisted_selection() is False

    def test_restore_respects_explicit_constructor_effort(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        store.save_effort(_config(), "high")
        harness = Harness(
            config=_config(),
            selection_store=store,
            reasoning_effort=ReasoningEffort.low,
        )
        harness.restore_persisted_selection()
        assert harness.reasoning_effort is ReasoningEffort.low

    def test_restore_rebuilds_client_when_provider_changes(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        store.save_model(replace(_config(), provider="openai", model="gpt-4o"))
        created: list[tuple[str, str]] = []

        def _factory(cfg: Config) -> Any:
            created.append((cfg.provider, cfg.model))
            return SimpleNamespace(name=f"{cfg.provider}:{cfg.model}")

        harness = Harness(
            config=_config(),
            client=SimpleNamespace(name="initial"),
            client_factory=_factory,
            selection_store=store,
        )
        assert harness.restore_persisted_selection() is True
        assert created == [("openai", "gpt-4o")]
        assert harness.config.provider == "openai"

    def test_no_store_means_no_persistence(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
        harness = Harness(config=_config())
        harness.switch_model("openai:gpt-4o")
        harness.set_reasoning_effort(ReasoningEffort.high)
        assert harness.restore_persisted_selection() is False

    def test_restore_ignores_persisted_provider_with_missing_api_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        store = _store(tmp_path)
        store.save_model(replace(_config(), provider="openai", model="gpt-4o"))
        harness = Harness(config=_config(), selection_store=store)
        harness._backends.preflight_verified_provider = "openrouter"

        assert harness.restore_persisted_selection() is False
        assert harness.config.provider == "openrouter"
        assert harness.config.model == "anthropic/claude-haiku-4.5"
        assert harness._backends.preflight_verified_provider == "openrouter"

    def test_load_config_sets_explicit_selection_for_env_cli_and_toml(self, tmp_path: Path) -> None:
        default_cfg = load_config(
            cwd=tmp_path,
            env={"OPENROUTER_API_KEY": "or-key"},
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
        )
        assert default_cfg.explicit_selection is False

        env_cfg = load_config(
            cwd=tmp_path,
            env={"OPENROUTER_API_KEY": "or-key", "HARNESS_MODEL": "openai/gpt-4o-mini"},
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
        )
        assert env_cfg.explicit_selection is True

        cli_cfg = load_config(
            cwd=tmp_path,
            env={"OPENROUTER_API_KEY": "or-key"},
            cli_overrides={"model": "openai/gpt-4o-mini"},
            user_config_path=tmp_path / "missing-user.toml",
            project_config_path=tmp_path / "missing-project.toml",
        )
        assert cli_cfg.explicit_selection is True

        user_toml = tmp_path / "user.toml"
        user_toml.write_text('model = "openai/gpt-4o-mini"\n', encoding="utf-8")
        toml_cfg = load_config(
            cwd=tmp_path,
            env={"OPENROUTER_API_KEY": "or-key"},
            user_config_path=user_toml,
            project_config_path=tmp_path / "missing-project.toml",
        )
        assert toml_cfg.explicit_selection is True
