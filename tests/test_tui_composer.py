from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_usage
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.widgets import AssistantMessage, UserMessage

if TYPE_CHECKING:
    from pathlib import Path


class TestComposerAndSessionPilot:
    def test_composer_newlines_submit_and_busy_state(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient([[make_chunk(content="ok", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                composer = app.query_one("#composer", PromptComposer)

                await pilot.press("enter")
                await pilot.pause()
                assert client.requests == []

                prompt_input.insert("line1")
                await pilot.press("shift+enter")
                prompt_input.insert("line2")
                await pilot.press("alt+enter")
                prompt_input.insert("line3")
                await pilot.press("ctrl+j")
                prompt_input.insert("line4")
                assert prompt_input.text == "line1\nline2\nline3\nline4"
                assert client.requests == []

                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.text == ""
                assert composer.is_busy is True
                assert prompt_input.disabled is True
                indicator = app.query_one("#busy-indicator", Static)
                assert indicator.has_class("visible")

                gate.set()
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert composer.is_busy is False
                assert prompt_input.disabled is False
                assert not indicator.has_class("visible")
                assert len(client.requests) == 1
                assert client.requests[0]["messages"][-1]["content"] == "line1\nline2\nline3\nline4"

        asyncio.run(_run())

    def test_multiturn_persistence_latest_context_tokens_and_clear_and_exit(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient(
            [
                [
                    make_chunk(content="noted COBALT-42", finish_reason="stop"),
                    make_chunk(usage=make_usage(1_000, 100)),
                ],
                [
                    make_chunk(content="it was COBALT-42", finish_reason="stop"),
                    make_chunk(usage=make_usage(1_500, 100)),
                ],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app.session is not None
                system_count = len([m for m in app.session.messages if m.role == "system"])
                assert system_count >= 1
                system_content = app.session.messages[0].content

                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("Remember COBALT-42"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                composer.post_message(PromptComposer.Submitted("What was the token?"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                assert len(client.requests) == 2
                second_roles = [m["role"] for m in client.requests[1]["messages"]]
                assert "assistant" in second_roles
                assert any(
                    "COBALT-42" in (m.get("content") or "")
                    for m in client.requests[1]["messages"]
                    if m["role"] == "user"
                )
                assert app.status_snapshot.context_tokens == 1_500
                expected_cost = ((1_000 + 1_500) * 1.0 + 200 * 5.0) / 1_000_000
                assert app.status_snapshot.estimated_cost == pytest.approx(expected_cost)

                composer.post_message(PromptComposer.Submitted("/clear"))
                await asyncio.sleep(0.05)
                await pilot.pause()

                assert len(app.query(UserMessage)) == 0
                assert len(app.query(AssistantMessage)) == 0
                assert app.session is not None
                assert all(m.role == "system" for m in app.session.messages)
                assert app.session.messages[0].content == system_content
                assert app.session.turn_usage == []
                assert app.status_snapshot.context_tokens == 0
                assert app.status_snapshot.estimated_cost is None

                composer.post_message(PromptComposer.Submitted("/exit"))
                await pilot.pause()
                assert app.is_running is False

        asyncio.run(_run())
        assert len(client.requests) == 2
