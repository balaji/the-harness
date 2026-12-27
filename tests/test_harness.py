from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.harness import Harness
from the_harness.runtime import AgentEvent, TurnComplete
from the_harness.session import session_from_raw_messages


def _config():
    return load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


async def _stream_text(text: str):
    delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
        usage=None,
    )


class TestHarness:
    def test_lsp_initialization_is_isolated_per_instance(self) -> None:
        first = Harness(workspace_root=Path.cwd())
        second = Harness(workspace_root=Path.cwd())
        fake_lsp = object()

        with (
            patch.object(
                harness_module.LSPClient, "from_environment", return_value=SimpleNamespace()
            ) as from_env,
            patch.object(harness_module, "LSPTool", return_value=fake_lsp),
        ):
            assert first._get_lsp_tool() is fake_lsp
            assert first._get_lsp_tool() is fake_lsp
            assert from_env.call_count == 1
            assert second._get_lsp_tool() is fake_lsp
            assert from_env.call_count == 2

    def test_run_prompt_emits_events_and_calls_on_complete(self, tmp_path: Path) -> None:
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=_stream_text("done")))
            )
        )
        harness = Harness(
            config=_config(),
            workspace_root=tmp_path,
            client=client,  # type: ignore[arg-type]
        )
        seen_events: list[AgentEvent] = []
        completed_sessions = []

        result = asyncio.run(
            harness.run_prompt(
                "say done",
                on_event=seen_events.append,
                on_complete=completed_sessions.append,
                include_user_global=False,
            )
        )

        assert result == "done"
        assert any(isinstance(event, TurnComplete) for event in seen_events)
        assert len(completed_sessions) == 1
        assert completed_sessions[0].workspace_root == tmp_path.resolve()

    def test_session_from_raw_messages_preserves_tool_calls_and_extras(
        self, tmp_path: Path
    ) -> None:
        session = session_from_raw_messages(
            [
                {"role": "system", "content": "sys"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "thinking",
                    "tool_calls": [
                        {
                            "id": "tc-1",
                            "type": "function",
                            "function": {"name": "Read", "arguments": '{"file_path": "a.py"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "tc-1", "content": "ok"},
            ],
            tmp_path,
        )

        assert [m.role for m in session.messages] == ["system", "assistant", "tool"]
        assistant = session.messages[1]
        assert assistant.reasoning == "thinking"
        assert assistant.tool_calls[0].id == "tc-1"
        assert assistant.tool_calls[0].name == "Read"
        assert session.messages[2].tool_call_id == "tc-1"
