from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from the_harness.config import Config, ConfigError
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import AssistantMessage, UserMessage

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.eval


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 45.0) -> None:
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


def test_tui_multi_turn_recall_and_status_updates(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify multi-turn recall and live status bar updates via headless TUI pilot."""
    try:
        spec = eval_config.active_model_spec()
    except ConfigError:
        spec = None

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(
                PromptComposer.Submitted(
                    "Remember the code token COBALT-4821. Reply with a brief acknowledgement only."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            composer.post_message(
                PromptComposer.Submitted("What exact code token did I ask you to remember earlier?")
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            assert len(assistants) >= 2
            assert "COBALT-4821" in assistants[-1].text

            assert app.session is not None
            assert len([m for m in app.session.messages if m.role == "user"]) == 2
            assert app.status_snapshot.context_tokens > 0

            bar_text = str(app.query_one("#status-bar", StatusBar).render())
            if spec is not None and spec.context_window > 0:
                assert "%" in bar_text
            else:
                assert "%" not in bar_text

            if (
                spec is not None
                and spec.input_cost_per_million is not None
                and spec.output_cost_per_million is not None
            ):
                assert app.status_snapshot.estimated_cost is not None
                assert "cost:$" in bar_text
            else:
                assert "cost:—" in bar_text

    asyncio.run(_run())


def test_tui_clear_resets_session_and_status(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify /clear resets transcript, session history, and status bar metrics."""

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            composer.post_message(
                PromptComposer.Submitted(
                    "Remember the code token AMBER-9173. Reply with a brief acknowledgement only."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()
            assert app.status_snapshot.context_tokens > 0

            composer.post_message(PromptComposer.Submitted("/clear"))
            await asyncio.sleep(0.2)
            await pilot.pause()

            assert len(app.query(UserMessage)) == 0
            assert len(app.query(AssistantMessage)) == 0
            assert app.session is not None
            assert app.session.messages
            assert all(m.role == "system" for m in app.session.messages)
            assert app.session.turn_usage == []
            assert app.status_snapshot.context_tokens == 0
            assert app.status_snapshot.estimated_cost is None

            composer.post_message(
                PromptComposer.Submitted(
                    "What exact code token did I ask you to remember earlier? "
                    "If you do not know, say UNKNOWN."
                )
            )
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            assert assistants
            assert "AMBER-9173" not in assistants[-1].text

    asyncio.run(_run())
