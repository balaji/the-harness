from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

from textual import events
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk
from the_harness.runtime import PermissionMode, ToolCallResult, ToolCallStart
from the_harness.tools import ToolRegistry
from the_harness.tui import ApprovalPrompt
from the_harness.tui.composer import PromptComposer
from the_harness.tui.prompt_input import PromptInput
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import TranscriptView, UserMessage

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.tui.app import HarnessTuiApp

LONG_OUTPUT = "\n".join(f"line {i}" for i in range(12))


class _FakeWriteTool:
    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        """Record ``args`` and return a stub write summary."""
        self.calls.append(args)
        return "Created a.txt"


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        index=0,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


async def _mount_expandable_card(app: HarnessTuiApp, pilot: Any) -> ToolCard:
    transcript = app.query_one("#transcript", TranscriptView)
    card = ToolCard(
        ToolCallStart(turn=1, tool_call_id="tc-card", name="Read", arguments='{"file_path": "x"}')
    )
    await transcript.mount(card)
    await pilot.pause()
    card.complete(ToolCallResult(turn=1, tool_call_id="tc-card", name="Read", result=LONG_OUTPUT))
    await pilot.pause()
    return card


async def _wait_for_prompt(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    elapsed = 0.0
    while not app.query("#approval-allow-once"):
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for ApprovalPrompt")
    await asyncio.sleep(0.05)


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")


class TestComposerFocus:
    def test_clicks_keep_cursor_in_composer(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                assert prompt_input.has_focus

                await pilot.click("#transcript")
                await pilot.pause()
                assert prompt_input.has_focus

                await pilot.click("#status-bar")
                await pilot.pause()
                assert prompt_input.has_focus

                card = await _mount_expandable_card(app, pilot)
                body = card.query_one(".tool-card-body", Static)
                await pilot.click(".tool-card-header")
                await pilot.pause()
                assert card.expansion == "preview"
                assert not body.has_class("hidden")
                assert prompt_input.has_focus

        asyncio.run(_run())

    def test_app_focus_returns_cursor_to_composer(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)

                app.post_message(events.AppBlur())
                await pilot.pause()
                assert app.screen.focused is None
                app.post_message(events.AppFocus())
                await pilot.pause()
                assert prompt_input.has_focus

                card = await _mount_expandable_card(app, pilot)
                card.focus()
                await pilot.pause()
                assert card.has_focus

                app.post_message(events.AppBlur())
                await pilot.pause()
                app.post_message(events.AppFocus())
                await pilot.pause()
                assert prompt_input.has_focus

        asyncio.run(_run())

    def test_busy_turn_keeps_cursor_in_composer(self, tmp_path: Path) -> None:
        gate = asyncio.Event()
        client = FakeStreamClient([[make_chunk(content="ok", finish_reason="stop")]], gate=gate)

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test(size=(100, 25)) as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                for idx in range(40):
                    await transcript.mount(UserMessage(f"line {idx}"))
                await pilot.pause()
                transcript.scroll_end(animate=False, immediate=True)
                await pilot.pause()
                scrolled_y = transcript.scroll_y
                assert scrolled_y > 0

                prompt_input = app.query_one("#prompt-input", PromptInput)
                prompt_input.insert("hi")
                await pilot.press("enter")
                await pilot.pause()
                assert prompt_input.read_only is True
                assert prompt_input.has_focus

                await pilot.press("x")
                await pilot.pause()
                assert prompt_input.text == ""
                await pilot.click("#transcript")
                await pilot.pause()
                assert prompt_input.has_focus
                await pilot.press("tab")
                await pilot.pause()
                assert prompt_input.has_focus
                await pilot.press("pageup")
                await pilot.pause()
                assert transcript.scroll_y < scrolled_y

                app.post_message(events.AppBlur())
                await pilot.pause()
                app.post_message(events.AppFocus())
                await pilot.pause()
                assert prompt_input.has_focus

                gate.set()
                await _wait_for_idle(app)
                await pilot.pause()
                assert prompt_input.read_only is False
                assert prompt_input.has_focus

        asyncio.run(_run())

    def test_approval_prompt_owns_focus_until_resolved(self, tmp_path: Path) -> None:
        writer = _FakeWriteTool()
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Write", {"file_path": "a.txt", "content": "x"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.ask,
                registry=ToolRegistry([writer]),
            )
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("write a.txt"))
                await _wait_for_prompt(app)
                await pilot.pause()
                prompt = app.query_one(ApprovalPrompt)
                assert prompt.has_focus

                await pilot.click("#composer")
                await pilot.pause()
                assert prompt.has_focus
                await pilot.click("#transcript")
                await pilot.pause()
                assert prompt.has_focus
                app.post_message(events.AppFocus())
                await pilot.pause()
                assert prompt.has_focus

                await pilot.press("enter")
                await _wait_for_idle(app)
                await pilot.pause()
                assert len(writer.calls) == 1
                assert app.query_one("#prompt-input", PromptInput).has_focus

        asyncio.run(_run())
