from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from the_harness.config import load_config
from the_harness.harness import Harness
from the_harness.runtime import (
    BackendPreflightError,
    PermissionMode,
    PermissionPolicy,
    ReasoningEffort,
    TurnComplete,
    TurnError,
    UserInputRequest,
    UserInputRequired,
    UserInputResponse,
    preflight_cli_backend_sync,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_cli_config(provider: str, workspace_root: Path):
    config = load_config(cwd=REPO_ROOT, cli_overrides={"provider": provider})
    try:
        preflight_cli_backend_sync(config.active_provider())
    except BackendPreflightError as exc:
        pytest.skip(str(exc))
    return config


@pytest.mark.eval
def test_agy_acp_roundtrip_and_resume(tmp_path: Path) -> None:
    config = _load_cli_config("agy", tmp_path)

    async def _run() -> None:
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        try:
            session = harness.create_session()
            session.add_user_message("Reply with the exact token HARNESS_OK and nothing else.")
            events = [e async for e in harness.stream(session)]
            errors = [e for e in events if isinstance(e, TurnError)]
            assert not errors, f"Unexpected errors: {errors}"
            done = next(e for e in events if isinstance(e, TurnComplete))
            assert done.content
            assert "HARNESS_OK" in done.content
            assert session.backend_session_id
        finally:
            await harness.aclose()

    asyncio.run(_run())


@pytest.mark.eval
def test_agy_acp_effort_config_options(tmp_path: Path) -> None:
    config = _load_cli_config("agy", tmp_path)

    async def _run() -> None:
        harness = Harness(
            config=config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        try:
            harness.set_reasoning_effort(ReasoningEffort.low)
            session = harness.create_session()
            session.add_user_message("Reply with the exact token EFFORT_OK and nothing else.")
            events = [e async for e in harness.stream(session)]
            errors = [e for e in events if isinstance(e, TurnError)]
            assert not errors, f"Unexpected errors: {errors}"
            done = next(e for e in events if isinstance(e, TurnComplete))
            assert done.content
            assert "EFFORT_OK" in done.content
            label, allowed, supported = harness.effort_status()
            assert supported is True
            assert ReasoningEffort.low in allowed
            assert label == "low"
        finally:
            await harness.aclose()

    asyncio.run(_run())


@pytest.mark.eval
def test_agy_acp_elicitation_roundtrip(tmp_path: Path) -> None:
    config = _load_cli_config("agy", tmp_path)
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
            config=config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        harness.user_input_callback = _answer
        try:
            session = harness.create_session()
            session.add_user_message(
                "Ask me a single interactive multiple-choice question allowing multiple "
                "selections from Red, Green, and Blue, then repeat the options I picked."
            )
            events = [e async for e in harness.stream(session)]
            errors = [e for e in events if isinstance(e, TurnError)]
            assert not errors, f"Unexpected errors: {errors}"
            assert received, "Expected an ACP elicitation/create request"
            assert any(isinstance(e, UserInputRequired) for e in events)
            done = next(e for e in events if isinstance(e, TurnComplete))
            assert done.content
            lowered = done.content.lower()
            assert "red" in lowered
            assert "green" in lowered
        finally:
            await harness.aclose()

    asyncio.run(_run())
