import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx2
from openai import APIError
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from the_harness.config import load_config
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.session import Session, TokenUsage
from the_harness.tools import ToolContext, ToolRegistry


class FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeAsyncClient:
    def __init__(self, responses: list[Any]) -> None:
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class EchoTool:
    name = "Echo"
    description = "Echo input text"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["text"],
        "properties": {"text": {"type": "string"}},
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return f"echo:{args['text']}"


def _collect(loop: AgentLoop, session: Session, user_prompt: str | None = None) -> list[AgentEvent]:
    async def _run() -> list[AgentEvent]:
        return [event async for event in loop.run(session, user_prompt)]

    return asyncio.run(_run())


def _config():
    return load_config(env={"OPENROUTER_API_KEY": "test-key"})


class TestAgentLoopEvents:
    def test_single_turn_with_reasoning_and_usage(self) -> None:
        msg = ChatCompletionMessage(
            role="assistant",
            content="Hello!",
            reasoning_content="thinking",  # type: ignore[call-arg]
        )
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            prompt_tokens_details=SimpleNamespace(cached_tokens=3),
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=msg)],
            usage=usage,
        )
        client = FakeAsyncClient([response])
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "hi")

        assert [type(e) for e in events] == [
            TurnStart,
            TurnUsage,
            ReasoningDelta,
            TextDelta,
            TurnComplete,
        ]
        assert events[0] == TurnStart(turn=1)
        assert events[1] == TurnUsage(
            turn=1,
            usage=TokenUsage(input_tokens=10, output_tokens=5, cached_tokens=3),
        )
        assert events[2] == ReasoningDelta(turn=1, delta="thinking")
        assert events[3] == TextDelta(turn=1, delta="Hello!")
        assert events[4] == TurnComplete(turn=1, content="Hello!", finish_reason="stop")
        assert session.usage == TokenUsage(input_tokens=10, output_tokens=5, cached_tokens=3)
        assert [m.role for m in session.messages] == ["user", "assistant"]

    def test_multi_turn_tool_call_sequence(self) -> None:
        tool_msg = ChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ChatCompletionMessageFunctionToolCall(
                    id="call_1",
                    type="function",
                    function=Function(name="Echo", arguments='{"text": "ping"}'),
                )
            ],
        )
        final_msg = ChatCompletionMessage(role="assistant", content="pong")
        client = FakeAsyncClient(
            [
                SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="tool_calls", message=tool_msg)]
                ),
                SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=final_msg)]),
            ]
        )
        session = Session()
        loop = AgentLoop(
            _config(),
            ToolRegistry([EchoTool()]),
            ToolContext(),
            client=client,
        )

        events = _collect(loop, session, "say ping")

        assert [type(e) for e in events] == [
            TurnStart,
            ToolCallStart,
            ToolCallResult,
            TurnStart,
            TextDelta,
            TurnComplete,
        ]
        assert events[1] == ToolCallStart(
            turn=1,
            tool_call_id="call_1",
            name="Echo",
            arguments='{"text": "ping"}',
        )
        assert events[2] == ToolCallResult(
            turn=1,
            tool_call_id="call_1",
            name="Echo",
            result="echo:ping",
            is_error=False,
        )
        assert events[5] == TurnComplete(turn=2, content="pong", finish_reason="stop")
        assert [m.role for m in session.messages] == ["user", "assistant", "tool", "assistant"]

    def test_api_error_emits_turn_error(self) -> None:
        request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        client = FakeAsyncClient([APIError("boom", request, body=None)])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session(), "hi")

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert isinstance(events[1], TurnError)
        assert "Error calling model" in events[1].message
        assert events[1].cause == "APIError"

    def test_no_choices_emits_turn_error(self) -> None:
        client = FakeAsyncClient([SimpleNamespace(choices=[])])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session(), "hi")

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert isinstance(events[1], TurnError)
        assert "no choices" in events[1].message

    def test_max_turns_emits_turn_error(self) -> None:
        def _tool_response(call_id: str) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=ChatCompletionMessage(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                ChatCompletionMessageFunctionToolCall(
                                    id=call_id,
                                    type="function",
                                    function=Function(name="Echo", arguments='{"text": "loop"}'),
                                )
                            ],
                        ),
                    )
                ]
            )

        client = FakeAsyncClient([_tool_response("c1"), _tool_response("c2")])
        loop = AgentLoop(
            _config(),
            ToolRegistry([EchoTool()]),
            ToolContext(),
            client=client,
            max_turns=2,
        )

        events = _collect(loop, Session(), "forever")

        assert isinstance(events[-1], TurnError)
        assert events[-1].turn == 2
        assert events[-1].cause == "max_turns"
        assert "Reached max turns (2)" in events[-1].message

    def test_loop_module_has_no_print_calls(self) -> None:
        source = (
            Path(__file__).resolve().parent.parent / "src" / "the_harness" / "runtime" / "loop.py"
        ).read_text(encoding="utf-8")
        assert "print(" not in source
