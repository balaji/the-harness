from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from the_harness.harness import Harness
from the_harness.runtime import (
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    TurnComplete,
    TurnError,
    UserInputRequest,
    UserInputRequired,
    UserInputResponse,
)

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_openai_ask_question_roundtrip(tmp_path: Path, eval_config: Config) -> None:
    """Verify an OpenAI-compatible model uses AskQuestion and incorporates selected answers."""
    if eval_config.is_cli_backend:
        pytest.skip("AskQuestion native tool eval targets openai_compat backends")
    received: list[UserInputRequest] = []

    async def _answer(request: UserInputRequest) -> UserInputResponse:
        received.append(request)
        answers = {}
        for question in request.questions:
            if question.multi_select and len(question.options) >= 2:
                answers[question.key] = (question.options[0].value, question.options[1].value)
            elif question.options:
                answers[question.key] = question.options[0].value
            else:
                answers[question.key] = "confirmed"
        return UserInputResponse.accept(answers)

    async def _run() -> None:
        harness = Harness(
            config=eval_config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        harness.user_input_callback = _answer
        try:
            session = harness.create_session()
            session.add_user_message(
                "Before responding, ask me a structured question with selectable options "
                "(allowing multiple selections) to pick colors from Red, Green, and Blue, "
                "then repeat back the exact options I picked."
            )
            events = [e async for e in harness.stream(session)]
            errors = [e for e in events if isinstance(e, TurnError)]
            assert not errors, f"Unexpected errors: {errors}"
            assert received, "Expected an AskQuestion user-input request"
            assert any(isinstance(e, UserInputRequired) for e in events)
            assert any(
                isinstance(e, ToolCallResult) and e.name == "AskQuestion" and not e.is_error
                for e in events
            )
            done = next(e for e in events if isinstance(e, TurnComplete))
            assert done.content
            lowered = done.content.lower()
            assert "red" in lowered
            assert "green" in lowered
        finally:
            await harness.aclose()

    asyncio.run(_run())
