from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from textual.widgets import Static

from evals.harness import run_eval, snapshot_workspace
from the_harness.config import Config, ConfigError, list_configured_models
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy, ReasoningEffort, is_model_priced
from the_harness.tui import CostDialog, HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import AssistantMessage, TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.eval


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 60.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    step = 0.1
    while composer.is_busy or elapsed < 0.2:
        await asyncio.sleep(step)
        elapsed += step
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


def _build_app(tmp_path: Path, eval_config: Config) -> HarnessTuiApp:
    harness = Harness(
        config=eval_config,
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
    )
    return HarnessTuiApp(harness, include_user_global=False)


def _pick_alternate_credentialed_model(config: Config) -> tuple[str, str] | None:
    active_pair = (config.provider, config.model)
    active_profile = config.providers.get(config.provider)
    if active_profile is not None:
        for model_id in active_profile.models:
            if (config.provider, model_id) != active_pair:
                return (config.provider, model_id)
    for provider, profile in sorted(config.providers.items()):
        if provider in {config.provider, "ollama"}:
            continue
        if profile.transport != config.transport:
            continue
        if not _has_provider_credentials(config, provider):
            continue
        candidate_id = profile.models[0] if profile.models else profile.default_model
        return (provider, candidate_id)
    candidates = list_configured_models(config)
    for item in candidates:
        if not item.is_active and item.provider == config.provider and item.is_default:
            return (item.provider, item.model_id)
    return None


def _has_provider_credentials(config: Config, provider: str) -> bool:
    profile = config.providers.get(provider)
    if profile is None:
        return False
    if not profile.requires_api_key:
        return True
    if not profile.api_key_env:
        return False
    return bool(os.environ.get(profile.api_key_env, "").strip())


def test_tui_model_switch_preserves_recall_and_updates_status(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify conversation recall and usage persist across a live /model switch."""
    alternate = _pick_alternate_credentialed_model(eval_config)
    if alternate is None:
        pytest.skip("No second credentialed model configured for live /model switch eval")
    alt_provider, alt_model = alternate

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(
                PromptComposer.Submitted(
                    "Remember the code token QUARTZ-7391. Reply with a brief acknowledgement only."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()
            assert app.session is not None
            turns_before = len(app.session.turn_usage)
            messages_before = len(app.session.messages)

            composer.post_message(PromptComposer.Submitted(f"/model {alt_provider}:{alt_model}"))
            await pilot.pause()

            assert app.status_snapshot.provider == alt_provider
            assert app.status_snapshot.model == alt_model
            bar_text = str(app.query_one("#status-bar", StatusBar).render())
            assert f"{alt_provider}/{alt_model}" in bar_text
            assert len(app.session.turn_usage) == turns_before
            assert len(app.session.messages) == messages_before

            composer.post_message(
                PromptComposer.Submitted("What exact code token did I ask you to remember earlier?")
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            notices = [str(n.render()) for n in app.query(TranscriptNotice)]
            assert len(assistants) >= 2, f"Expected 2 assistant messages; notices={notices}"
            assert "QUARTZ-7391" in assistants[-1].text

    asyncio.run(_run())


def test_tui_cost_command_reports_usage_without_api_call(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify /cost summarizes real session usage without starting another LLM turn."""
    try:
        spec = eval_config.active_model_spec()
    except ConfigError:
        spec = None

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(PromptComposer.Submitted("Reply with the single word: READY"))
            await _wait_for_idle(app)
            await pilot.pause()
            assert app.session is not None
            turns_before = len(app.session.turn_usage)
            messages_before = len(app.session.messages)
            assert app.session.usage.input_tokens > 0
            assert app.session.usage.output_tokens > 0

            composer.post_message(PromptComposer.Submitted("/cost"))
            await pilot.pause()

            assert len(app.session.turn_usage) == turns_before
            assert len(app.session.messages) == messages_before
            dialog = app.query_one("#cost-dialog", CostDialog)
            cost_notice = str(dialog.query_one("#info-dialog-body", Static).render())
            assert f"input={app.session.usage.input_tokens:,}" in cost_notice
            assert f"output={app.session.usage.output_tokens:,}" in cost_notice
            if is_model_priced(spec):
                assert "$" in cost_notice
            else:
                assert "unpriced" in cost_notice

    asyncio.run(_run())


def test_reasoning_effort_in_harness_and_tui(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify reasoning-effort execution in run_eval and live TUI toggles."""
    numbers_file = tmp_path / "numbers.txt"
    numbers_file.write_text("17\n29\n44\n10\n", encoding="utf-8")
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt="Compute the exact sum of the integers listed in numbers.txt.",
        workspace_root=tmp_path,
        config=eval_config,
        enable_skills=False,
        reasoning_effort=ReasoningEffort.low,
    )
    assert run.error is None, run.summary()
    assert run.final_content is not None, run.summary()
    assert "100" in run.final_content, run.summary()
    assert run.tool_calls, run.summary()
    assert snapshot_workspace(tmp_path) == before

    async def _run_tui() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            status_bar = app.query_one("#status-bar", StatusBar)

            composer.post_message(PromptComposer.Submitted("/effort low"))
            await pilot.pause()
            assert app.status_snapshot.reasoning_effort is ReasoningEffort.low
            assert "effort:low" in str(status_bar.render())

            composer.post_message(PromptComposer.Submitted("Reply with the single word: LOW_OK"))
            await _wait_for_idle(app)
            await pilot.pause()

            composer.post_message(PromptComposer.Submitted("/effort off"))
            await pilot.pause()
            assert app.status_snapshot.reasoning_effort is ReasoningEffort.off
            assert "effort:off" in str(status_bar.render())

            composer.post_message(PromptComposer.Submitted("Reply with the single word: OFF_OK"))
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            assert len(assistants) >= 2
            assert "LOW_OK" in assistants[0].text
            assert "OFF_OK" in assistants[1].text

    asyncio.run(_run_tui())


def test_unlisted_model_fallback_runs_and_reports_unpriced_usage(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify an unlisted model falls back cleanly to unpriced defaults during a live run."""
    unlisted_config = replace(eval_config, models={})
    spec = unlisted_config.active_model_spec()
    assert spec.is_fallback is True
    assert spec.context_window == 0

    token_file = tmp_path / "code.txt"
    token_file.write_text("TOKEN=AMBER-5428\n", encoding="utf-8")
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt="Find and report the exact value of TOKEN in code.txt without editing any files.",
        workspace_root=tmp_path,
        config=unlisted_config,
        enable_skills=False,
    )

    assert run.error is None, run.summary()
    assert run.final_content is not None, run.summary()
    assert "AMBER-5428" in run.final_content, run.summary()
    assert run.tool_calls, run.summary()
    assert any(call.name in {"Read", "Grep", "Bash"} for call in run.tool_calls), run.summary()
    assert snapshot_workspace(tmp_path) == before
    assert run.usage.input_tokens > 0
    assert run.usage.output_tokens > 0
    assert run.usage.estimated_cost is None


def test_tui_switch_to_unlisted_model_preserves_recall_and_unpriced_usage(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify /model <provider>:<id> works when unlisted and reports unpriced usage."""
    unlisted_config = replace(eval_config, models={})
    target_provider = eval_config.provider
    target_model = eval_config.model

    async def _run() -> None:
        app = _build_app(tmp_path, unlisted_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(
                PromptComposer.Submitted(
                    "Remember the code token COBALT-9182. Reply with a brief acknowledgement only."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            composer.post_message(
                PromptComposer.Submitted(f"/model {target_provider}:{target_model}")
            )
            await pilot.pause()

            assert app.status_snapshot.provider == target_provider
            assert app.status_snapshot.model == target_model
            assert app.status_snapshot.context_window is None
            bar_text = str(app.query_one("#status-bar", StatusBar).render())
            assert "cost:—" in bar_text
            assert "%" not in bar_text

            composer.post_message(
                PromptComposer.Submitted("What exact code token did I ask you to remember earlier?")
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assert app.session is not None
            assert app.session.usage.input_tokens > 0
            assert app.session.usage.output_tokens > 0
            assert app.session.usage.estimated_cost is None
            assistants = list(app.query(AssistantMessage))
            assert len(assistants) >= 2
            assert "COBALT-9182" in assistants[-1].text

    asyncio.run(_run())
