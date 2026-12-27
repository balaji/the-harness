from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from textual.widgets import Static

from the_harness.config import Config, ConfigError
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tui import HarnessTuiApp, ToolCard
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


def _build_app(
    tmp_path: Path,
    eval_config: Config,
    *,
    permission_mode: PermissionMode = PermissionMode.ask,
) -> HarnessTuiApp:
    harness = Harness(
        config=eval_config,
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(mode=permission_mode),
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


def test_tui_tool_cards_read_edit_and_colored_diff(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify tool cards and colored unified diff rendering for real file read/edit turns."""
    config_file = tmp_path / "config.txt"
    config_file.write_text("mode = debug\nretries = 3\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.auto_edit)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Inspect `config.txt` and update `retries = 3` to `retries = 7`, "
                    "keeping everything else unchanged."
                )
            )
            await _wait_for_idle(app, timeout_seconds=60.0)
            await pilot.pause()

            updated = config_file.read_text(encoding="utf-8")
            assert "retries = 7" in updated
            assert "mode = debug" in updated

            cards = list(app.query(ToolCard))
            assert cards
            assert all(card.elapsed_seconds is not None for card in cards)
            diff_cards = [card for card in cards if card.is_diff and card.state == "success"]
            assert diff_cards, f"Expected a diff card, got {[c.tool_name for c in cards]}"

            diff_card = diff_cards[0]
            body = diff_card.query_one(".tool-card-body", Static).render()
            plain = str(body)
            assert "-retries = 3" in plain
            assert "+retries = 7" in plain
            assert getattr(body, "spans", []), "Expected syntax-colored spans on unified diff"

    asyncio.run(_run())


def test_tui_denied_and_error_tool_cards(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify plan-mode denied and missing-file error outcomes render distinct tool cards."""
    (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.plan)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Use the Read tool on `missing.txt` and use the Write tool to create "
                    "`blocked.txt` containing `nope`. Report what happened."
                )
            )
            await _wait_for_idle(app, timeout_seconds=60.0)
            await pilot.pause()

            assert not (tmp_path / "blocked.txt").exists()
            cards = list(app.query(ToolCard))
            assert cards
            assert all(card.elapsed_seconds is not None for card in cards)
            states = {card.state for card in cards}
            assert "denied" in states, f"Expected denied card, got states {states}"
            assert "error" in states, f"Expected error card, got states {states}"

    asyncio.run(_run())
