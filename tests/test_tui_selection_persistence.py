from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from tests.tui_support import FakeStreamClient, make_config
from the_harness.config import Config, ModelSpec, SelectionStore
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy, ReasoningEffort
from the_harness.tools import ToolRegistry
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _config() -> Config:
    base = make_config()
    return replace(
        base,
        models={
            **base.models,
            "openai:gpt-4o": ModelSpec(
                id="gpt-4o",
                provider="openai",
                context_window=128_000,
                supports_reasoning=False,
            ),
            "openrouter:deepseek/deepseek-reasoner": ModelSpec(
                id="deepseek/deepseek-reasoner",
                provider="openrouter",
                context_window=64_000,
                supports_reasoning=True,
                reasoning_efforts=("none", "low", "high"),
                default_reasoning_effort="none",
            ),
        },
    )


def _make_app(tmp_path: Path, store: SelectionStore) -> HarnessTuiApp:
    harness = Harness(
        config=_config(),
        workspace_root=tmp_path,
        registry=ToolRegistry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        client=FakeStreamClient([]),
        selection_store=store,
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        history_path=tmp_path / "history.jsonl",
        git_branch_detector=lambda _root: "main",
    )


class TestTuiSelectionPersistence:
    def test_model_and_effort_switches_survive_restart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        store = SelectionStore(tmp_path / "selection.json")

        async def _first_run() -> None:
            app = _make_app(tmp_path, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/model deepseek/deepseek-reasoner"))
                await pilot.pause()
                assert app.status_snapshot.model == "deepseek/deepseek-reasoner"

                composer.post_message(PromptComposer.Submitted("/effort high"))
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high

        asyncio.run(_first_run())

        restored = Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            selection_store=store,
        )
        assert restored.restore_persisted_selection() is True
        assert restored.config.model == "deepseek/deepseek-reasoner"
        assert restored.reasoning_effort is ReasoningEffort.high

    def test_ctrl_t_cycle_persists_effort(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        store = SelectionStore(tmp_path / "selection.json")

        async def _run() -> ReasoningEffort:
            app = _make_app(tmp_path, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                await pilot.press("ctrl+t")
                await pilot.pause()
                return app.status_snapshot.reasoning_effort

        cycled = asyncio.run(_run())

        restored = Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            selection_store=store,
        )
        restored.restore_persisted_selection()
        assert restored.reasoning_effort is cycled

    def test_model_switch_clamps_effort_to_new_model_levels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        store = SelectionStore(tmp_path / "selection.json")

        async def _run() -> None:
            app = _make_app(tmp_path, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/effort high"))
                await pilot.pause()
                composer.post_message(PromptComposer.Submitted("/model gpt-4o"))
                await pilot.pause()
                assert app.status_snapshot.model == "gpt-4o"
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high

        asyncio.run(_run())
        restored = Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            selection_store=store,
        )
        assert restored.restore_persisted_selection() is True
        assert restored.config.model == "gpt-4o"
        # ``gpt-4o`` reports supports_reasoning=false, so high is passed through unchanged.
        assert restored.reasoning_effort is ReasoningEffort.high

    def test_restore_clamps_persisted_effort_to_restored_model_levels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        store = SelectionStore(tmp_path / "selection.json")
        store.save_effort(_config(), "max")

        restored = Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            selection_store=store,
        )
        assert restored.restore_persisted_selection() is False
        assert restored.reasoning_effort is ReasoningEffort.off
