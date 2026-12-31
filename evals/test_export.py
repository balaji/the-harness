from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.tui import HarnessTuiApp
from the_harness.tui.composer import PromptComposer
from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 45.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    step = 0.1
    while composer.is_busy or elapsed < 0.2:
        await asyncio.sleep(step)
        elapsed += step
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI operation to finish")


def test_tui_export_redacts_secrets_in_markdown_and_json(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify /export md and /export json capture tool calls and usage while redacting secrets."""
    fake_secret = "sk-evalexportsecret1234567890"
    (tmp_path / "notes.txt").write_text(
        f"codename = ORCHID-77\nAPI_KEY={fake_secret}\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        harness = Harness(
            config=eval_config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        app = HarnessTuiApp(harness, include_user_global=False)
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer", PromptComposer)
            composer.post_message(
                PromptComposer.Submitted(
                    "Read `notes.txt` and reply with the codename recorded inside it. "
                    "Do not modify any files."
                )
            )
            await _wait_for_idle(app)
            assert app.session is not None
            session_id = app.session.id

            composer.post_message(PromptComposer.Submitted("/export md"))
            await _wait_for_idle(app)
            md_path = tmp_path / f"{session_id}.md"
            assert md_path.exists()
            md_text = md_path.read_text(encoding="utf-8")
            assert "ORCHID-77" in md_text
            assert fake_secret not in md_text
            assert "[REDACTED]" in md_text
            assert "## Usage & Cost" in md_text

            json_path = tmp_path / "exported.json"
            composer.post_message(PromptComposer.Submitted("/export json exported.json"))
            await _wait_for_idle(app)
            assert json_path.exists()
            raw_json = json_path.read_text(encoding="utf-8")
            assert fake_secret not in raw_json
            assert "[REDACTED]" in raw_json
            payload = json.loads(raw_json)
            assert payload["session"]["id"] == session_id
            assert payload["usage"]["turns"] >= 1
            assert any(
                tc["name"] == "Read"
                for msg in payload["messages"]
                if msg["role"] == "assistant"
                for tc in msg["tool_calls"]
            )
            assert list(app.query(TranscriptNotice))[-1].has_class("notice-info")

    asyncio.run(_run())
