from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from textual import events
from textual.widgets import Input, Static

from the_harness.config import Config, ConfigError, NotificationsConfig
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tui import (
    ApprovalPrompt,
    ContinuationPrompt,
    HarnessTuiApp,
    TerminalNotifier,
    ToolCard,
)
from the_harness.tui.activity import ACTIVITY_SPINNER_FRAMES
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import AssistantMessage, ReasoningBlock, UserMessage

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


def _expand_card(card: ToolCard) -> None:
    """Expand a collapsed ``ToolCard`` to its full output/diff body."""
    while card.expansion != "full" and card.is_expandable:
        card.toggle_collapsed()


def _build_app(
    tmp_path: Path,
    eval_config: Config,
    *,
    permission_mode: PermissionMode = PermissionMode.ask,
    max_turns: int | None = None,
    notifier: TerminalNotifier | None = None,
) -> HarnessTuiApp:
    kwargs: dict[str, object] = {}
    if max_turns is not None:
        kwargs["max_turns"] = max_turns
    harness = Harness(
        config=eval_config,
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(mode=permission_mode),
        **kwargs,  # type: ignore[arg-type]
    )
    return HarnessTuiApp(harness, include_user_global=False, notifier=notifier)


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
            _expand_card(diff_card)
            await pilot.pause()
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


async def _wait_for_prompt_or_idle(
    app: HarnessTuiApp,
    *,
    timeout_seconds: float = 45.0,
) -> bool:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    step = 0.1
    while elapsed < timeout_seconds:
        if app.query(ApprovalPrompt):
            return True
        if not composer.is_busy and elapsed >= 0.3:
            return False
        await asyncio.sleep(step)
        elapsed += step
    raise TimeoutError("Timed out waiting for approval prompt or idle turn")


async def _approve_until_idle(
    app: HarnessTuiApp,
    pilot: Any,
    *,
    timeout_seconds: float = 60.0,
) -> None:
    """Click allow-once on any approval prompt until the turn finishes."""
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    step = 0.1
    while elapsed < timeout_seconds:
        if app.query(ApprovalPrompt):
            await pilot.click("#approval-allow-once")
            await pilot.pause()
        elif not composer.is_busy and elapsed >= 0.2:
            return
        await asyncio.sleep(step)
        elapsed += step
    raise TimeoutError("Timed out waiting for TUI turn to finish")


def test_tui_deny_with_feedback_revise_and_approve(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify deny-with-feedback -> revised edit -> approve trajectory in ask mode."""
    target = tmp_path / "greeting.txt"
    target.write_text("greeting = hello\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.ask)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Update `greeting.txt` so it says `greeting = hi` instead of `greeting = hello`."
                )
            )

            assert await _wait_for_prompt_or_idle(app), "Expected first approval prompt"
            app.query_one(
                "#approval-feedback", Input
            ).value = "Actually use `greeting = welcome` instead of `greeting = hi`."
            await pilot.click("#approval-deny")
            await pilot.pause()

            assert "greeting = hello" in target.read_text(encoding="utf-8")

            assert await _wait_for_prompt_or_idle(app), "Expected revised approval prompt"
            await pilot.click("#approval-allow-once")
            await _approve_until_idle(app, pilot)
            await pilot.pause()

            updated = target.read_text(encoding="utf-8")
            assert "greeting = welcome" in updated

            # Verify Shift+Tab cycles modes reliably with prompt input focused.
            app.query_one("#prompt-input", PromptInput).focus()
            await pilot.pause()
            for expected_mode in (
                PermissionMode.auto_edit,
                PermissionMode.auto,
                PermissionMode.plan,
                PermissionMode.ask,
            ):
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app.status_snapshot.permission_mode is expected_mode

    asyncio.run(_run())


def test_tui_bash_live_streaming_output(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify running Bash tool cards stream output live before completing."""

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.auto)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Run a single shell command that prints `LINE_ONE`, waits 1 second, "
                    "prints `LINE_TWO`, waits 1 second, and prints `LINE_THREE`."
                )
            )

            live_snapshots: list[str] = []
            elapsed = 0.0
            step = 0.05
            timeout_seconds = 60.0
            while composer.is_busy or elapsed < 0.3:
                for card in app.query(ToolCard):
                    if card.tool_name == "Bash" and card.state == "running":
                        body = card.query_one(".tool-card-body", Static)
                        if not body.has_class("hidden"):
                            text = str(body.render()).strip()
                            if text:
                                live_snapshots.append(text)
                await asyncio.sleep(step)
                elapsed += step
                if elapsed >= timeout_seconds:
                    raise TimeoutError("Timed out waiting for Bash streaming turn to finish")

            await pilot.pause()
            bash_cards = [c for c in app.query(ToolCard) if c.tool_name == "Bash"]
            assert bash_cards, "Expected at least one Bash tool card"
            final_card = bash_cards[-1]
            assert final_card.state == "success"
            assert final_card.elapsed_seconds is not None
            assert live_snapshots, "Expected live streamed output while Bash card was running"
            assert "LINE_ONE" in final_card.result_text
            assert "LINE_TWO" in final_card.result_text
            assert "LINE_THREE" in final_card.result_text

    asyncio.run(_run())


def test_tui_max_turns_continuation_resumes_session(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify max_turns prompts interactively and resumes the active session on acceptance."""
    (tmp_path / "token.txt").write_text("ZINC-8421\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(
            tmp_path,
            eval_config,
            permission_mode=PermissionMode.auto,
            max_turns=1,
        )
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Read `token.txt` and reply with the exact token inside it. "
                    "Do not modify any files."
                )
            )

            elapsed = 0.0
            prompt: ContinuationPrompt | None = None
            while elapsed < 45.0:
                matches = list(app.query(ContinuationPrompt))
                if matches and matches[-1].is_mounted and app.focused is matches[-1]:
                    prompt = matches[-1]
                    break
                if not composer.is_busy and elapsed > 1.0:
                    break
                await asyncio.sleep(0.1)
                elapsed += 0.1

            assert prompt is not None, "Expected interactive ContinuationPrompt on max_turns"
            assert prompt.reason == "max_turns"
            await pilot.press("enter")
            await _wait_for_idle(app)
            await pilot.pause()

            assert not list(app.query(ContinuationPrompt))
            assistants = list(app.query(AssistantMessage))
            assert assistants, "Expected final assistant message after resuming"
            assert "ZINC-8421" in assistants[-1].text

    asyncio.run(_run())


def test_tui_tool_card_redacts_secret_output(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify ToolCard redacts secret token patterns from rendered tool output."""
    fake_secret = "sk-evalsecret1234567890"
    (tmp_path / "sample.txt").write_text(f"API_KEY={fake_secret}\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.auto)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted("Read `sample.txt` and briefly confirm that you read it.")
            )
            await _wait_for_idle(app)
            await pilot.pause()

            cards = list(app.query(ToolCard))
            assert cards, "Expected at least one ToolCard"
            for card in cards:
                _expand_card(card)
            await pilot.pause()
            rendered_bodies = [
                str(card.query_one(".tool-card-body", Static).render()) for card in cards
            ]
            assert all(fake_secret not in body for body in rendered_bodies)
            assert any("[REDACTED]" in body for body in rendered_bodies)

    asyncio.run(_run())


def test_tui_live_activity_indicator_and_thought_summary(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify the live busy indicator shows spinner/elapsed and thought blocks summarize."""
    (tmp_path / "info.txt").write_text("codename = FALCON-42\n", encoding="utf-8")

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, permission_mode=PermissionMode.auto)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            indicator = app.query_one("#busy-indicator", Static)

            composer.post_message(
                PromptComposer.Submitted(
                    "Find the codename recorded in `info.txt` and report it briefly."
                )
            )

            busy_samples: list[str] = []
            elapsed = 0.0
            step = 0.05
            timeout_seconds = 60.0
            while composer.is_busy or elapsed < 0.3:
                if indicator.has_class("visible"):
                    text = str(indicator.render()).strip()
                    if text:
                        busy_samples.append(text)
                await asyncio.sleep(step)
                elapsed += step
                if elapsed >= timeout_seconds:
                    raise TimeoutError("Timed out waiting for live activity eval turn")

            await pilot.pause()
            assert busy_samples, "Expected visible live busy indicator samples during turn"
            assert any(
                sample.startswith(ACTIVITY_SPINNER_FRAMES) and sample.endswith("s")
                for sample in busy_samples
            ), f"Unexpected busy indicator samples: {busy_samples[:5]}"
            assert not indicator.has_class("visible")

            assistants = list(app.query(AssistantMessage))
            assert assistants
            assert "FALCON-42" in assistants[-1].text

            for block in app.query(ReasoningBlock):
                assert block.title.startswith("Thought for "), block.title
                assert "chars)" not in block.title

    asyncio.run(_run())


def test_tui_end_of_turn_notification_when_unfocused(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify completed turns emit bell and OSC notifications only while unfocused."""
    bells: list[str] = []
    osc_writes: list[str] = []
    notifier = TerminalNotifier(
        NotificationsConfig(),
        bell=lambda: bells.append("\x07"),
        write=osc_writes.append,
        env={},
    )

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config, notifier=notifier)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)

            app.post_message(events.AppBlur())
            await pilot.pause()
            composer.post_message(PromptComposer.Submitted("Reply with the single word OK."))
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            assert assistants
            assert "OK" in assistants[-1].text
            assert bells == ["\x07"]
            assert len(osc_writes) == 1
            assert "\x1b]" in osc_writes[0]
            assert osc_writes[0].endswith("\x07")
            assert "Turn complete" in osc_writes[0]

            app.post_message(events.AppFocus())
            await pilot.pause()
            composer.post_message(PromptComposer.Submitted("Reply with the single word PONG."))
            await _wait_for_idle(app)
            await pilot.pause()

            assert len(bells) == 1
            assert len(osc_writes) == 1

    asyncio.run(_run())
