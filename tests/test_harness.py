from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from the_harness import harness as harness_module
from the_harness.config import ModelSpec, load_config
from the_harness.harness import Harness
from the_harness.runtime import AgentEvent, TurnComplete
from the_harness.session import SessionStore, session_from_raw_messages


def _config():
    base = load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        cli_overrides={"model": "anthropic/claude-haiku-4.5"},
    )
    return replace(
        base,
        models={
            "openrouter:anthropic/claude-haiku-4.5": ModelSpec(
                id="anthropic/claude-haiku-4.5",
                provider="openrouter",
                context_window=200_000,
                input_cost_per_million=1.0,
                output_cost_per_million=5.0,
                cache_read_cost_per_million=0.1,
                supports_tools=True,
                supports_vision=True,
                supports_reasoning=True,
            ),
        },
    )


async def _stream_text(text: str):
    delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
        usage=None,
    )


async def _stream_text_with_usage(text: str, prompt_tokens: int, completion_tokens: int):
    delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=None,
        ),
    )


async def _stream_tool_call(call_id: str, name: str, arguments: str):
    tc_delta = SimpleNamespace(
        index=0,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
        model_extra=None,
    )
    delta = SimpleNamespace(content=None, tool_calls=[tc_delta], refusal=None, model_extra=None)
    yield SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")],
        usage=None,
    )


class TestHarness:
    def test_lsp_initialization_is_isolated_per_instance(self) -> None:
        first = Harness(workspace_root=Path.cwd(), config=_config())
        second = Harness(workspace_root=Path.cwd(), config=_config())
        fake_first = SimpleNamespace(close=lambda: None)
        fake_second = SimpleNamespace(close=lambda: None)

        with (
            patch.object(harness_module, "LSPManager", return_value=SimpleNamespace()) as mgr,
            patch.object(harness_module, "LSPTool", side_effect=[fake_first, fake_second]),
        ):
            assert first._resources.get_lsp_tool() is fake_first
            assert first._resources.get_lsp_tool() is fake_first
            assert mgr.call_count == 1
            assert second._resources.get_lsp_tool() is fake_second
            assert mgr.call_count == 2

    def test_lsp_disabled_via_config_returns_none_and_close_resets(self) -> None:
        base = _config()
        disabled = replace(base, lsp=replace(base.lsp, enabled=False))
        harness = Harness(workspace_root=Path.cwd(), config=disabled)
        assert harness._resources.get_lsp_tool() is None

        closed: list[bool] = []
        fake_lsp = SimpleNamespace(close=lambda: closed.append(True))
        enabled_harness = Harness(workspace_root=Path.cwd(), config=base)
        with (
            patch.object(harness_module, "LSPManager", return_value=SimpleNamespace()),
            patch.object(harness_module, "LSPTool", return_value=fake_lsp),
        ):
            assert enabled_harness._resources.get_lsp_tool() is fake_lsp
        enabled_harness.close()
        assert closed == [True]
        assert enabled_harness._resources._lsp_tool is None
        assert not enabled_harness._resources._lsp_initialized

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

    def test_create_session_and_run_prompt_persist_to_store(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        store = SessionStore(tmp_path / "sessions")
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=_stream_text_with_usage("saved!", 12, 6))
                )
            )
        )
        harness = Harness(
            config=_config(),
            workspace_root=ws,
            client=client,  # type: ignore[arg-type]
            session_store=store,
        )

        created = harness.create_session(include_user_global=False)
        assert store.load_session(ws, created.id).messages == created.messages

        completed = []
        result = asyncio.run(
            harness.run_prompt(
                "persist this prompt",
                on_complete=completed.append,
                include_user_global=False,
            )
        )

        assert result == "saved!"
        ran = completed[0]
        loaded = store.load_session(ws, ran.id)
        assert loaded.messages == ran.messages
        assert loaded.turn_usage == ran.turn_usage
        assert loaded.usage == ran.usage
        assert loaded.model_usage == ran.model_usage
        assert loaded.model_turns == ran.model_turns
        assert len(loaded.model_turns) == 1
        assert len(loaded.turn_usage) == 1
        assert loaded.turn_usage[0].input_tokens == 12
        assert loaded.turn_usage[0].output_tokens == 6
        assert loaded.usage.estimated_cost is not None
        summaries = store.list_sessions(ws)
        assert {s.id for s in summaries} == {created.id, ran.id}
        ran_summary = store.get_summary(ws, ran.id)
        assert ran_summary is not None
        assert ran_summary.title == "persist this prompt"
        assert ran_summary.turn_count == 1

    def test_stream_persists_cancelled_tool_result_backfill(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        store = SessionStore(tmp_path / "sessions")
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        return_value=_stream_tool_call("tc-cancel", "Read", '{"file_path": "a.py"}')
                    )
                )
            )
        )
        harness = Harness(
            config=_config(),
            workspace_root=ws,
            client=client,  # type: ignore[arg-type]
            session_store=store,
        )
        session = harness.create_session(include_user_global=False)
        session.add_user_message("read file")

        async def _cancel_on_tool_start() -> None:
            stream = harness.stream(session)
            try:
                async for event in stream:
                    if type(event).__name__ == "ToolCallStart":
                        break
            finally:
                await stream.aclose()

        asyncio.run(_cancel_on_tool_start())
        loaded = store.load_session(ws, session.id)
        tool_messages = [m for m in loaded.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0].tool_call_id == "tc-cancel"
        assert tool_messages[0].content == "Cancelled by user"

    def test_subagent_runner_does_not_persist_to_workspace_store(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        store = SessionStore(tmp_path / "sessions")
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=_stream_text("subagent answer"))
                )
            )
        )
        harness = Harness(
            config=_config(),
            workspace_root=ws,
            client=client,  # type: ignore[arg-type]
            session_store=store,
        )

        runner = harness.make_subagent_runner(client=client)  # type: ignore[arg-type]
        result = asyncio.run(runner("run isolated subtask"))

        assert result == "subagent answer"
        assert store.list_sessions(ws) == []
