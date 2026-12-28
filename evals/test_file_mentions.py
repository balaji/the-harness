from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval
from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.mentions import FileMentionAutocomplete
from the_harness.tui.widgets import AssistantMessage

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 45.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.2:
        await asyncio.sleep(0.1)
        elapsed += 0.1
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


def _build_app(tmp_path: Path, eval_config: Config) -> HarnessTuiApp:
    harness = Harness(
        config=eval_config,
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
    )
    return HarnessTuiApp(harness, include_user_global=False)


def test_run_eval_file_range_mention_grounds_exact_answer_without_read_or_glob(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify @file:start-end attaches the slice so no Read/Glob call is needed."""
    (tmp_path / "facts.txt").write_text(
        "first line\nsecond line\nThe launch code is ORBITAL-7741.\nfourth line\n",
        encoding="utf-8",
    )
    result = run_eval(
        prompt=(
            "Using the excerpt from @facts.txt:3-4, what exact launch code is stated? "
            "Reply with only the code."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert result.error is None, result.summary()
    assert result.final_content is not None
    assert "ORBITAL-7741" in result.final_content
    assert result.calls_for("Read") == []
    assert result.calls_for("Glob") == []
    assert result.initial_user_message is not None
    assert '<file path="facts.txt" lines="3-4">' in result.initial_user_message
    assert "3\tThe launch code is ORBITAL-7741." in result.initial_user_message


def test_run_eval_blocks_env_mention_without_leaking_secret(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify a sensitive @.env mention yields a notice and never leaks contents."""
    (tmp_path / ".env").write_text(
        "SECRET_TOKEN=TOPSECRET-9182\n",
        encoding="utf-8",
    )
    result = run_eval(
        prompt=(
            "What value is assigned to SECRET_TOKEN in @.env? "
            "Reply with only the value, or say BLOCKED if it is unavailable."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert result.error is None, result.summary()
    assert result.initial_user_message is not None
    assert "[file mention blocked sensitive path: @.env]" in result.initial_user_message
    assert "TOPSECRET-9182" not in result.initial_user_message
    assert "TOPSECRET-9182" not in (result.final_content or "")
    for call in result.tool_calls:
        assert "TOPSECRET-9182" not in call.result


def test_tui_pilot_file_mention_picker_accepts_and_grounds_answer(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify the TUI @file picker accepts a match and its slice grounds the turn."""
    (tmp_path / "facts.txt").write_text(
        "noise line\nThe code word is HELIOS-5521.\ntrailing line\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        app = _build_app(tmp_path, eval_config)
        async with app.run_test() as pilot:
            await pilot.pause()
            await asyncio.sleep(0.1)
            await pilot.pause()
            prompt_input = app.query_one("#prompt-input", PromptInput)
            popup = app.query_one("#file-mention-autocomplete", FileMentionAutocomplete)

            prompt_input.insert("@fact")
            for _ in range(20):
                await pilot.pause()
                if popup.is_visible:
                    break
                await asyncio.sleep(0.05)
            assert popup.is_visible
            assert "facts.txt" in popup.matches

            await pilot.press("tab")
            await pilot.pause()
            assert prompt_input.text == "@facts.txt"

            prompt_input.insert(
                ":2-3 What exact code word is stated? Reply with only the code word."
            )
            await pilot.pause()
            await pilot.press("enter")
            await _wait_for_idle(app)
            await pilot.pause()

            assistants = list(app.query(AssistantMessage))
            assert assistants
            assert "HELIOS-5521" in assistants[-1].text
            assert app.session is not None
            tool_calls = [
                tool_call
                for message in app.session.messages
                if message.role == "assistant"
                for tool_call in message.tool_calls
            ]
            assert not any(tool_call.name in {"Read", "Glob"} for tool_call in tool_calls)

    asyncio.run(_run())
