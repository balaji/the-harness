from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from textual.widgets import Input
from tui_support import FakeStreamClient, make_app

from the_harness.runtime import (
    ToolCallStart,
    UserInputOption,
    UserInputQuestion,
    UserInputRequest,
    UserInputRequired,
    UserInputResponse,
)
from the_harness.tui import ToolCard, UserInputPrompt
from the_harness.tui.composer import PromptInput

if TYPE_CHECKING:
    from pathlib import Path


async def _wait_for_prompt(app: Any, timeout_seconds: float = 2.0) -> UserInputPrompt:
    elapsed = 0.0
    while elapsed < timeout_seconds:
        prompts = list(app.query(UserInputPrompt))
        if prompts and prompts[-1].is_mounted:
            return prompts[-1]
        await asyncio.sleep(0.02)
        elapsed += 0.02
    raise AssertionError("Timed out waiting for UserInputPrompt")


class TestUserInputPrompt:
    def test_single_select_keyboard_and_other_override(self, tmp_path: Path) -> None:
        request = UserInputRequest(
            request_id="1",
            tool_call_id="call-1",
            questions=(
                UserInputQuestion(
                    key="q1",
                    prompt="Favorite color?",
                    options=(
                        UserInputOption(value="1", label="Red"),
                        UserInputOption(value="2", label="Blue"),
                    ),
                    allow_other=True,
                    other_key="q1_other",
                ),
            ),
        )

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                task = asyncio.create_task(app._overlays.request_user_input(request))
                await _wait_for_prompt(app)
                await pilot.press("down", "enter")
                response = await task
                assert response == UserInputResponse.accept({"q1": "2"})
                assert app.focused is app.query_one("#prompt-input", PromptInput)

                task2 = asyncio.create_task(app._overlays.request_user_input(request))
                await _wait_for_prompt(app)
                await pilot.press("down", "down")
                await pilot.pause()
                other_input = app.query_one("#ui-other-input-0", Input)
                assert app.focused is other_input
                other_input.value = "Green"
                await pilot.press("enter")
                response2 = await task2
                assert response2 == UserInputResponse.accept({"q1_other": "Green"})

        asyncio.run(_run())

    def test_multi_select_space_toggle_and_other_text(self, tmp_path: Path) -> None:
        request = UserInputRequest(
            request_id="2",
            questions=(
                UserInputQuestion(
                    key="q1",
                    prompt="Pick colors",
                    options=(
                        UserInputOption(value="1", label="Red"),
                        UserInputOption(value="2", label="Green"),
                        UserInputOption(value="3", label="Blue"),
                    ),
                    multi_select=True,
                    allow_other=True,
                    other_key="q1_other",
                ),
            ),
        )

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                task = asyncio.create_task(app._overlays.request_user_input(request))
                await _wait_for_prompt(app)
                await pilot.press("space", "3", "down")
                await pilot.pause()
                app.query_one("#ui-other-input-0", Input).value = "Yellow"
                await pilot.press("enter")
                response = await task
                assert response == UserInputResponse.accept(
                    {"q1": ("1", "3"), "q1_other": "Yellow"}
                )

        asyncio.run(_run())

    def test_multi_question_stepping_and_esc_cancel(self, tmp_path: Path) -> None:
        request = UserInputRequest(
            request_id="3",
            questions=(
                UserInputQuestion(
                    key="q1",
                    prompt="Type?",
                    options=(
                        UserInputOption(value="1", label="feature"),
                        UserInputOption(value="2", label="bug"),
                    ),
                ),
                UserInputQuestion(
                    key="q2",
                    prompt="Notes?",
                    options=(),
                    allow_other=True,
                ),
            ),
        )

        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                task = asyncio.create_task(app._overlays.request_user_input(request))
                prompt = await _wait_for_prompt(app)
                assert prompt.question_index == 0
                await pilot.press("1")
                await pilot.pause()
                assert prompt.question_index == 1
                await pilot.press("left")
                await pilot.pause()
                assert prompt.question_index == 0
                await pilot.press("2")
                await pilot.pause()
                assert prompt.question_index == 1
                app.query_one("#ui-other-input-1", Input).value = "keep it small"
                await pilot.press("enter")
                response = await task
                assert response == UserInputResponse.accept({"q1": "2", "q2": "keep it small"})

                cancel_task = asyncio.create_task(app._overlays.request_user_input(request))
                await _wait_for_prompt(app)
                await pilot.press("escape")
                cancelled = await cancel_task
                assert cancelled == UserInputResponse.cancel()
                assert not list(app.query(UserInputPrompt))

        asyncio.run(_run())

    def test_app_wires_callback_and_updates_tool_card_state(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            assert app._harness.user_input_callback is None
            async with app.run_test() as pilot:
                await pilot.pause()
                assert app._harness.user_input_callback == app._overlays.request_user_input
                await app._event_controller.handle_event(
                    ToolCallStart(
                        turn=1, tool_call_id="call-q", name="ask_question", arguments="{}"
                    )
                )
                await app._event_controller.handle_event(
                    UserInputRequired(
                        turn=1,
                        request_id="1",
                        tool_call_id="call-q",
                        message="Pick one",
                        question_count=1,
                    )
                )
                card = app.query_one(ToolCard)
                assert card.state == "awaiting_input"
                request = UserInputRequest(
                    request_id="1",
                    tool_call_id="call-q",
                    questions=(
                        UserInputQuestion(
                            key="q1",
                            prompt="Go?",
                            options=(UserInputOption(value="1", label="Yes"),),
                        ),
                    ),
                )
                task = asyncio.create_task(app._overlays.request_user_input(request))
                await _wait_for_prompt(app)
                await pilot.press("enter")
                response = await task
                assert response == UserInputResponse.accept({"q1": "1"})
                assert card.state == "running"
            assert app._harness.user_input_callback is None

        asyncio.run(_run())
