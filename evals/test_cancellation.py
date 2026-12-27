from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from the_harness.harness import Harness
from the_harness.runtime import PermissionMode, PermissionPolicy, TurnComplete, TurnError
from the_harness.runtime.loop import CANCELLED_TOOL_RESULT
from the_harness.session import ToolCallRecord, to_openai_messages

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_followup_turn_succeeds_after_cancelled_tool_backfill(
    tmp_path: Path,
    eval_config: Config,
) -> None:
    """Verify a live provider accepts a follow-up turn after synthetic cancelled tool results."""
    harness = Harness(
        config=eval_config,
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(mode=PermissionMode.ask),
    )
    session = harness.create_session(include_user_global=False)
    session.add_user_message("Check the contents of note.txt.")
    session.add_assistant_message(
        content=None,
        tool_calls=(
            ToolCallRecord(
                id="call_cancelled_eval_1",
                name="Read",
                arguments=json.dumps({"file_path": "note.txt"}),
            ),
        ),
    )
    session.add_tool_message("call_cancelled_eval_1", CANCELLED_TOOL_RESULT)

    projected = to_openai_messages(session)
    assert projected[-1]["role"] == "tool"
    assert projected[-1]["content"] == CANCELLED_TOOL_RESULT

    session.add_user_message("Understood that it was cancelled. Reply with the single word READY.")

    async def _run() -> list[object]:
        return [event async for event in harness.stream(session)]

    events = asyncio.run(_run())
    errors = [e for e in events if isinstance(e, TurnError)]
    assert not errors, f"Unexpected turn errors after cancellation backfill: {errors}"
    completes = [e for e in events if isinstance(e, TurnComplete)]
    assert completes, "Expected TurnComplete on follow-up turn"
    assert (completes[-1].content or "").strip()
