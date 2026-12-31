from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from the_harness.harness import Harness
from the_harness.runtime import (
    PermissionMode,
    PermissionPolicy,
    TodoUpdated,
    ToolCallResult,
    TurnComplete,
    TurnError,
)

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_todo_tracks_multistep_file_task_to_completion(tmp_path: Path, eval_config: Config) -> None:
    """Verify the model uses a structured checklist across a multi-step workspace task."""
    if eval_config.is_cli_backend:
        pytest.skip("Todo native tool eval targets openai_compat backends")

    (tmp_path / "notes.txt").write_text("alpha=1\nbeta=2\n", encoding="utf-8")

    async def _run() -> None:
        harness = Harness(
            config=eval_config,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
            max_turns=12,
        )
        try:
            session = harness.create_session()
            session.add_user_message(
                "Please track your plan with a checklist as you complete these three steps: "
                "(1) read notes.txt, (2) create summary.txt containing 'sum=3', and "
                "(3) mark every checklist item done before giving a short final answer."
            )
            events = [event async for event in harness.stream(session)]
            errors = [event for event in events if isinstance(event, TurnError)]
            assert not errors, f"Unexpected errors: {errors}"
            assert any(isinstance(event, TurnComplete) for event in events)
            assert any(
                isinstance(event, ToolCallResult) and event.name == "Todo" and not event.is_error
                for event in events
            )
            assert any(isinstance(event, TodoUpdated) for event in events)
            assert (tmp_path / "summary.txt").read_text(encoding="utf-8").strip() == "sum=3"
            assert session.todos, "Expected non-empty persisted todo list on session"
            assert all(item.status == "done" for item in session.todos)
        finally:
            await harness.aclose()

    asyncio.run(_run())
