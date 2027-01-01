from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from textual.widgets import Input, Static

from tests.tui_support import FakeStreamClient, make_chunk, make_config, make_usage
from the_harness.config import Config, ModelSpec
from the_harness.harness import Harness
from the_harness.runtime import (
    ApprovalRequest,
    PermissionMode,
    PermissionPolicy,
    ReasoningEffort,
)
from the_harness.tools import ToolRegistry
from the_harness.tui import CostDialog, HarnessTuiApp, ModelPicker, ReasoningPicker
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS
from the_harness.tui.composer import PromptComposer
from the_harness.tui.reasoning_picker import off_effort_description
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path


def _rich_config() -> Config:
    base = make_config()
    models = {
        **base.models,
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
    return replace(base, models=models)


def _make_rich_app(
    tmp_path: Path,
    client: Any,
    *,
    client_factory: Any = None,
    config: Config | None = None,
) -> HarnessTuiApp:
    harness = Harness(
        config=config or _rich_config(),
        workspace_root=tmp_path,
        registry=ToolRegistry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        client=client,
        client_factory=client_factory,
    )
    return HarnessTuiApp(
        harness,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
    )


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


class TestBuiltinSlashCommands:
    def test_autocomplete_includes_model_cost_and_reasoning(self) -> None:
        names = {cmd.name for cmd in BUILTIN_SLASH_COMMANDS}
        assert {"clear", "cost", "effort", "exit", "model"} <= names

    def test_model_picker_opens_navigates_filters_and_cancels(self, tmp_path: Path) -> None:
        base = _rich_config()
        many_models = dict(base.models)
        for idx in range(30):
            model_id = f"acme/model-{idx:02d}"
            many_models[f"openrouter:{model_id}"] = ModelSpec(
                id=model_id,
                provider="openrouter",
                context_window=128_000,
                input_cost_per_million=1.0,
                output_cost_per_million=2.0,
            )
        cfg = replace(base, models=many_models)
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client, config=cfg)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/model"))
                await pilot.pause()
                picker = app.query_one("#model-picker", ModelPicker)
                # All enabled-provider models are navigable (no static 25-row truncation).
                assert len(picker.visible_models) == len(many_models) + 2
                ids = {item.qualified_id for item in picker.visible_models}
                assert "openrouter:nvidia/nemotron-3.5-super-vl:free" in ids
                assert "openai:gpt-4o" in ids
                assert "openai:gpt-6-luna" in ids
                assert all(not item.startswith(("google:", "ollama:")) for item in ids)

                await pilot.press("down")
                await pilot.pause()
                assert picker.highlighted_model == picker.visible_models[1]
                await pilot.press("pagedown")
                await pilot.pause()
                await pilot.press("up")
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                assert list(app.query(ModelPicker)) == []
                assert app.status_snapshot.model == "anthropic/claude-haiku-4.5"

                composer.post_message(PromptComposer.Submitted("/model"))
                await pilot.pause()
                picker = app.query_one("#model-picker", ModelPicker)
                picker.query_one("#model-picker-filter", Input).value = "model-07"
                await pilot.pause()
                assert [m.qualified_id for m in picker.visible_models] == [
                    "openrouter:acme/model-07"
                ]
                await pilot.press("enter")
                await pilot.pause()
                assert list(app.query(ModelPicker)) == []
                assert app.status_snapshot.provider == "openrouter"
                assert app.status_snapshot.model == "acme/model-07"

        asyncio.run(_run())
        assert client.requests == []

    def test_model_prefilter_direct_switch_and_invalid_target(self, tmp_path: Path) -> None:
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/model :free"))
                await pilot.pause()
                picker = app.query_one("#model-picker", ModelPicker)
                assert [m.qualified_id for m in picker.visible_models] == [
                    "openrouter:nvidia/nemotron-3.5-super-vl:free"
                ]
                await pilot.press("enter")
                await pilot.pause()
                assert app.status_snapshot.model == "nvidia/nemotron-3.5-super-vl:free"

                composer.post_message(PromptComposer.Submitted("/model gpt-4o"))
                await pilot.pause()
                assert list(app.query(ModelPicker)) == []
                assert app.status_snapshot.provider == "openai"
                assert app.status_snapshot.model == "gpt-4o"

                composer.post_message(PromptComposer.Submitted("/model openai:custom-preview"))
                await pilot.pause()
                unlisted_notice = str(list(app.query(TranscriptNotice))[-1].render())
                assert "unlisted; fallback metadata" in unlisted_notice
                assert app.status_snapshot.provider == "openai"
                assert app.status_snapshot.model == "custom-preview"
                assert app.status_snapshot.context_window is None

                composer.post_message(PromptComposer.Submitted("/model bogus:missing"))
                await pilot.pause()
                assert list(app.query(ModelPicker)) == []
                assert app.status_snapshot.model == "custom-preview"
                assert "Unknown provider" in str(list(app.query(TranscriptNotice))[-1].render())

        asyncio.run(_run())
        assert client.requests == []

    def test_model_allowlist_narrows_model_picker_options(self, tmp_path: Path) -> None:
        base = _rich_config()
        providers = dict(base.providers)
        providers["openai"] = replace(providers["openai"], models=("gpt-4o",))
        cfg = replace(
            base,
            providers=providers,
            models={
                **base.models,
                "openai:hidden-model": ModelSpec(id="hidden-model", provider="openai"),
            },
        )
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client, config=cfg)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/model"))
                await pilot.pause()
                picker = app.query_one("#model-picker", ModelPicker)
                ids = {m.qualified_id for m in picker.visible_models}
                assert "openai:gpt-4o" in ids
                assert "openai:hidden-model" not in ids

        asyncio.run(_run())
        assert client.requests == []

    def test_model_switch_rebind_preserves_history_and_reports_multimodel_cost(
        self, tmp_path: Path
    ) -> None:
        client_or = FakeStreamClient(
            [
                [
                    make_chunk(content="remembered ALPHA", finish_reason="stop"),
                    make_chunk(usage=make_usage(1_000, 100)),
                ]
            ]
        )
        client_oa = FakeStreamClient(
            [
                [
                    make_chunk(content="ALPHA", finish_reason="stop"),
                    make_chunk(usage=make_usage(500, 50)),
                ]
            ]
        )
        rebound: list[str] = []

        def _factory(next_cfg: Config) -> Any:
            rebound.append(f"{next_cfg.provider}:{next_cfg.model}")
            return client_oa

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client_or, client_factory=_factory)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("Remember ALPHA"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert app.session is not None
                usage_before = app.session.usage
                messages_before = list(app.session.messages)

                composer.post_message(
                    PromptComposer.Submitted("/model nvidia/nemotron-3.5-super-vl:free")
                )
                await pilot.pause()
                assert rebound == []
                assert app.status_snapshot.provider == "openrouter"
                assert app.status_snapshot.model == "nvidia/nemotron-3.5-super-vl:free"
                assert app.status_snapshot.context_window == 1_000_000
                assert app.session.messages == messages_before
                assert app.session.usage == usage_before

                composer.post_message(PromptComposer.Submitted("/model openai:gpt-4o"))
                await pilot.pause()
                assert rebound == ["openai:gpt-4o"]
                assert app.status_snapshot.provider == "openai"
                assert app.status_snapshot.model == "gpt-4o"
                assert app.status_snapshot.context_window == 128_000
                assert app.session.messages == messages_before
                assert app.session.usage == usage_before
                assert "openai/gpt-4o" in str(app.query_one("#status-bar", StatusBar).render())

                composer.post_message(PromptComposer.Submitted("Recall"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert len(client_oa.requests) == 1
                assert any(
                    "ALPHA" in (m.get("content") or "")
                    for m in client_oa.requests[0]["messages"]
                    if m["role"] == "user"
                )
                assert len(app.session.model_usage) == 2

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert len(client_oa.requests) == 1
                cost_body = str(app.query_one("#cost-dialog #info-dialog-body", Static).render())
                assert "Per-model breakdown:" in cost_body
                assert "openrouter/anthropic/claude-haiku-4.5" in cost_body
                assert "openai/gpt-4o" in cost_body
                await pilot.press("escape")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []

        asyncio.run(_run())

    def test_cost_zero_turns_and_invalid_args_do_not_call_api(self, tmp_path: Path) -> None:
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert client.requests == []
                assert list(app.query(TranscriptNotice)) == []
                dialog = app.query_one("#cost-dialog", CostDialog)
                header = str(dialog.query_one("#info-dialog-header", Static).render())
                body = str(dialog.query_one("#info-dialog-body", Static).render())
                assert "Session cost summary" in header
                assert "turns: 0" in body
                assert "$0.0000" in body
                assert dialog.query_one("#info-dialog-scroll").size.height > 0

                await pilot.press("enter")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert composer.query_one("#prompt-input").has_focus

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert app.query_one(CostDialog) is not None
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert app.is_running

                composer.post_message(PromptComposer.Submitted("/cost extra"))
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert "Usage: /cost" in str(list(app.query(TranscriptNotice))[-1].render())
                assert client.requests == []

        asyncio.run(_run())

    def test_cost_dialog_overlay_replacement_and_shortcuts(self, tmp_path: Path) -> None:
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/model"))
                await pilot.pause()
                assert app.query_one(ModelPicker) is not None
                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert list(app.query(ModelPicker)) == []
                assert app.query_one(CostDialog) is not None

                initial_mode = app._harness.permission_policy.mode
                initial_effort = app.status_snapshot.reasoning_effort
                await pilot.press("shift+tab", "ctrl+t")
                await pilot.pause()
                assert app._harness.permission_policy.mode is initial_mode
                assert app.status_snapshot.reasoning_effort is initial_effort

                await pilot.click("#info-dialog-hint")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert composer.query_one("#prompt-input").has_focus

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                assert app.query_one(CostDialog) is not None
                composer.post_message(PromptComposer.Submitted("/effort"))
                await pilot.pause()
                assert list(app.query(CostDialog)) == []
                assert app.query_one(ReasoningPicker) is not None

        asyncio.run(_run())
        assert client.requests == []

    def test_reasoning_command_ctrl_t_unsupported_note_and_clear_persistence(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                status_bar = app.query_one("#status-bar", StatusBar)
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.off
                assert "effort:off" in str(status_bar.render())

                composer.post_message(PromptComposer.Submitted("/effort high"))
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                assert "effort:high" in str(status_bar.render())

                composer.post_message(PromptComposer.Submitted("/effort invalid"))
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                assert "Invalid reasoning effort" in str(
                    list(app.query(TranscriptNotice))[-1].render()
                )

                # Switch to model with supports_reasoning=False warns cleanly.
                composer.post_message(PromptComposer.Submitted("/model openai:gpt-4o"))
                await pilot.pause()
                switch_notice = str(list(app.query(TranscriptNotice))[-1].render())
                assert "supports_reasoning=false" in switch_notice

                # Bare /effort opens the interactive chooser pre-highlighted on current level.
                composer.post_message(PromptComposer.Submitted("/effort"))
                await pilot.pause()
                picker = app.query_one(ReasoningPicker)
                assert picker.highlighted_effort is ReasoningEffort.high
                header = str(picker.query_one("#reasoning-picker-header").render())
                assert "supports_reasoning=false" in header

                # Esc dismisses without changing reasoning effort.
                await pilot.press("escape")
                await pilot.pause()
                assert not list(app.query(ReasoningPicker))
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high

                # Navigating and pressing Enter applies the selected effort.
                composer.post_message(PromptComposer.Submitted("/effort"))
                await pilot.pause()
                await pilot.press("up")
                await pilot.pause()
                assert app.query_one(ReasoningPicker).highlighted_effort is ReasoningEffort.medium
                await pilot.press("enter")
                await pilot.pause()
                assert not list(app.query(ReasoningPicker))
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.medium
                assert "Effort set to medium" in str(list(app.query(TranscriptNotice))[-1].render())

                # Ctrl+T still cycles cleanly and wraps around.
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                await pilot.press("ctrl+t", "ctrl+t")
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.low

        asyncio.run(_run())
        assert client.requests == []

    def test_reasoning_persists_across_clear_and_ctrl_t_ignored_during_approval(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([])

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/effort low"))
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.low

                # /clear preserves reasoning effort.
                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.low

                # Ctrl+T is ignored while an approval prompt is active.
                callback = app._harness.permission_policy.approval_callback
                assert callback is not None
                req = ApprovalRequest(
                    tool_call_id="tc-1",
                    tool_name="Write",
                    arguments='{"file_path": "a.txt"}',
                    parsed_args={"file_path": "a.txt"},
                    risk_tier="write",
                    mode=PermissionMode.ask,
                    reason="confirm",
                )
                task = asyncio.create_task(callback(req))
                await asyncio.sleep(0.05)
                await pilot.pause()
                await pilot.press("ctrl+t")
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.low
                await pilot.press("escape")
                decision = await task
                assert decision.action == "deny"

        asyncio.run(_run())
        assert client.requests == []

    def test_unpriced_cost_report_shows_unpriced_indicator(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [
                    make_chunk(content="hi", finish_reason="stop"),
                    make_chunk(usage=make_usage(100, 25)),
                ]
            ]
        )
        cfg = replace(make_config(provider="openai", model="unlisted-model", models={}))

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, config=cfg)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("hello"))
                await _wait_for_idle(app)
                await pilot.pause()

                composer.post_message(PromptComposer.Submitted("/cost"))
                await pilot.pause()
                dialog = app.query_one("#cost-dialog", CostDialog)
                body = str(dialog.query_one("#info-dialog-body", Static).render())
                assert "unpriced" in body
                assert "input=100" in body
                assert "output=25" in body
                assert "$0.00" not in body
                assert len(client.requests) == 1
                await pilot.press("escape")
                await pilot.pause()
                assert list(app.query(CostDialog)) == []

        asyncio.run(_run())

    def test_reasoning_command_on_unlisted_model_does_not_warn_unsupported(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([])
        cfg = replace(make_config(provider="openai", model="unlisted-model", models={}))

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, config=cfg)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/effort high"))
                await pilot.pause()
                notice = str(list(app.query(TranscriptNotice))[-1].render())
                assert "Effort set to high" in notice
                assert "supports_reasoning=false" not in notice

        asyncio.run(_run())
        assert client.requests == []

    def test_reasoning_picker_and_switch_respect_model_effort_constraints(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([])
        base = make_config()
        restricted = ModelSpec(
            id="gemini-3.1-pro-preview",
            provider="google",
            context_window=1_000_000,
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="high",
        )
        cfg = replace(
            base,
            models={**base.models, "google:gemini-3.1-pro-preview": restricted},
        )

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, config=cfg, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.off

                composer.post_message(
                    PromptComposer.Submitted("/model google:gemini-3.1-pro-preview")
                )
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                switch_notice = str(list(app.query(TranscriptNotice))[-1].render())
                assert "adjusted from off to high" in switch_notice

                composer.post_message(PromptComposer.Submitted("/effort off"))
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                err_notice = str(list(app.query(TranscriptNotice))[-1].render())
                assert "not supported by google/gemini-3.1-pro-preview" in err_notice

                composer.post_message(PromptComposer.Submitted("/effort"))
                await pilot.pause()
                picker = app.query_one(ReasoningPicker)
                assert picker.highlighted_effort is ReasoningEffort.high
                option_list = picker.query_one("#reasoning-picker-list")
                assert [opt.id for opt in option_list.options] == ["low", "medium", "high"]
                await pilot.press("escape")
                await pilot.pause()

                await pilot.press("ctrl+t")
                await pilot.pause()
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.low

        asyncio.run(_run())
        assert client.requests == []

    def test_tui_startup_clamps_mandatory_reasoning_in_status_bar(self, tmp_path: Path) -> None:
        client = FakeStreamClient([])
        base = make_config()
        mandatory = ModelSpec(
            id=base.model,
            provider=base.provider,
            context_window=1_000_000,
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="high",
        )
        cfg = replace(base, models={f"{base.provider}:{base.model}": mandatory})

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, config=cfg, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                status_bar = app.query_one("#status-bar", StatusBar)
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                assert "effort:high" in str(status_bar.render())

        asyncio.run(_run())
        assert client.requests == []

    def test_tui_composer_usable_while_mcp_warmup_blocks(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        client = FakeStreamClient([])
        started = threading.Event()
        release = threading.Event()

        def _slow_warm_mcp() -> None:
            started.set()
            release.wait(timeout=5.0)

        monkeypatch.setattr(Harness, "warm_mcp_tools", lambda self: _slow_warm_mcp())

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert started.wait(timeout=2.0)
                composer = app.query_one("#composer", PromptComposer)
                assert composer.is_mounted
                assert app.query_one("#status-bar", StatusBar).is_mounted
                release.set()

        try:
            asyncio.run(_run())
        finally:
            release.set()
        assert client.requests == []

    def test_tui_catalog_refresh_updates_status_bar_from_background_thread(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient([])
        base = make_config()
        cfg = replace(base, models={})

        async def _run() -> None:
            app = _make_rich_app(tmp_path, client, config=cfg, client_factory=lambda _cfg: client)
            async with app.run_test() as pilot:
                await pilot.pause()
                status_bar = app.query_one("#status-bar", StatusBar)
                assert app.status_snapshot.context_window is None
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.off

                def _refresh() -> None:
                    app._harness.update_catalog_models(
                        {
                            f"{base.provider}:{base.model}": ModelSpec(
                                id=base.model,
                                provider=base.provider,
                                context_window=256_000,
                                supports_reasoning=True,
                                reasoning_efforts=("low", "high"),
                                default_reasoning_effort="high",
                            )
                        }
                    )
                    app.notify_catalog_refreshed()

                worker = threading.Thread(target=_refresh)
                worker.start()
                worker.join(timeout=2.0)
                await pilot.pause()
                await pilot.pause()

                assert app.status_snapshot.context_window == 256_000
                assert app.status_snapshot.reasoning_effort is ReasoningEffort.high
                assert "effort:high" in str(status_bar.render())
                assert "256,000" in str(status_bar.render())

        asyncio.run(_run())
        assert client.requests == []

    def test_off_effort_descriptions_are_unambiguous(self) -> None:
        fallback = ModelSpec(id="x", provider="openai", is_fallback=True)
        assert off_effort_description(fallback) == "Provider default (omit parameter)"
        unsupported = ModelSpec(id="gpt-4o", provider="openai", supports_reasoning=False)
        assert off_effort_description(unsupported) == "Default (parameter omitted)"
        with_none = ModelSpec(
            id="gpt-5",
            provider="openai",
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "high"),
        )
        assert off_effort_description(with_none) == "Disable reasoning"
        with_toggle = ModelSpec(
            id="nova",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_toggle=True,
        )
        assert off_effort_description(with_toggle) == "Disable reasoning"
        legacy = ModelSpec(id="o3", provider="openai", supports_reasoning=True)
        assert off_effort_description(legacy) == "Provider default (omit parameter)"
