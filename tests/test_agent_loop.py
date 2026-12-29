import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx2
import pytest
from openai import APIError, BadRequestError

from the_harness.config import ModelSpec, load_config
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
from the_harness.session import Session, TokenUsage, to_openai_messages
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
        return _as_async_stream(item)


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


def _as_async_stream(chunks: list[Any]) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            yield chunk

    return _gen()


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: Any = None,
    model_extra: dict[str, Any] | None = None,
    **delta_kwargs: Any,
) -> Any:
    delta = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        refusal=delta_kwargs.pop("refusal", None),
        model_extra=model_extra,
        **delta_kwargs,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=usage,
    )


def _usage_chunk(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> Any:
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    return SimpleNamespace(choices=[], usage=usage)


def _tc_delta(
    index: int,
    *,
    call_id: str | None = None,
    call_type: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
    model_extra: dict[str, Any] | None = None,
) -> Any:
    func = (
        SimpleNamespace(name=name, arguments=arguments)
        if name is not None or arguments is not None
        else None
    )
    return SimpleNamespace(
        index=index,
        id=call_id,
        type=call_type,
        function=func,
        model_extra=model_extra,
    )


def _collect(loop: AgentLoop, session: Session, user_prompt: str | None = None) -> list[AgentEvent]:
    async def _run() -> list[AgentEvent]:
        return [event async for event in loop.run(session, user_prompt)]

    return asyncio.run(_run())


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


def _bad_request(message: str) -> BadRequestError:
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx2.Response(400, request=request, json={"error": {"message": message}})
    return BadRequestError(message, response=response, body={"error": {"message": message}})


class TestAgentLoopEvents:
    def test_streams_incremental_text_reasoning_and_usage(self) -> None:
        client = FakeAsyncClient(
            [
                [
                    _chunk(reasoning_content="step "),
                    _chunk(reasoning_content="one"),
                    _chunk(content="Hel"),
                    _chunk(content="lo!"),
                    _chunk(finish_reason="stop"),
                    _usage_chunk(10, 5, cached_tokens=3),
                ]
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "hi")

        assert client.completions.calls[0]["stream"] is True
        assert client.completions.calls[0]["stream_options"] == {"include_usage": True}
        assert [type(e) for e in events] == [
            TurnStart,
            ReasoningDelta,
            ReasoningDelta,
            TextDelta,
            TextDelta,
            TurnUsage,
            TurnComplete,
        ]
        assert events[1] == ReasoningDelta(turn=1, delta="step ")
        assert events[2] == ReasoningDelta(turn=1, delta="one")
        assert events[3] == TextDelta(turn=1, delta="Hel")
        assert events[4] == TextDelta(turn=1, delta="lo!")
        # openrouter:anthropic/claude-haiku-4.5: in=1.0, out=5.0, cache=0.1 per 1M tokens.
        expected_cost = (7 * 1.0 + 3 * 0.1 + 5 * 5.0) / 1_000_000
        expected_usage = TokenUsage(
            input_tokens=10,
            output_tokens=5,
            cached_tokens=3,
            estimated_cost=pytest.approx(expected_cost),
        )
        assert events[5] == TurnUsage(
            turn=1,
            usage=expected_usage,
            cumulative=expected_usage,
        )
        assert events[6] == TurnComplete(turn=1, content="Hello!", finish_reason="stop")
        assert session.usage == expected_usage
        assert session.turn_usage == [expected_usage]
        assert session.messages[-1].reasoning == "step one"
        projected = to_openai_messages(session)
        assert projected[-1]["reasoning_content"] == "step one"  # type: ignore[typeddict-item]

    def test_parallel_multi_chunk_tool_call_reassembly(self) -> None:
        client = FakeAsyncClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tc_delta(
                                0,
                                call_id="call_",
                                call_type="function",
                                name="Ec",
                                arguments='{"te',
                                model_extra={"extra_content": {"google": {"sig": "abc"}}},
                            )
                        ]
                    ),
                    _chunk(
                        tool_calls=[
                            _tc_delta(
                                1,
                                call_id="call_2",
                                call_type="function",
                                name="Echo",
                                arguments="{",
                            )
                        ]
                    ),
                    _chunk(
                        tool_calls=[_tc_delta(0, call_id="1", name="ho", arguments='xt": "ping"}')]
                    ),
                    _chunk(tool_calls=[_tc_delta(1, arguments='"text": "pong"}')]),
                    _chunk(finish_reason="tool_calls"),
                ],
                [
                    _chunk(content="both done"),
                    _chunk(finish_reason="stop"),
                ],
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry([EchoTool()]), ToolContext(), client=client)

        events = _collect(loop, session, "say both")

        assert [type(e) for e in events] == [
            TurnStart,
            TurnUsage,
            ToolCallStart,
            ToolCallStart,
            ToolCallResult,
            ToolCallResult,
            TurnStart,
            TextDelta,
            TurnUsage,
            TurnComplete,
        ]
        assert isinstance(events[1], TurnUsage)
        assert events[1].usage.input_tokens > 0
        assert events[1].usage.output_tokens > 0
        assert isinstance(events[8], TurnUsage)
        assert events[8].usage.input_tokens > 0
        assert events[8].usage.output_tokens > 0
        assert events[2] == ToolCallStart(
            turn=1, tool_call_id="call_1", name="Echo", arguments='{"text": "ping"}'
        )
        assert events[3] == ToolCallStart(
            turn=1, tool_call_id="call_2", name="Echo", arguments='{"text": "pong"}'
        )
        results_by_id = {e.tool_call_id: e for e in events if isinstance(e, ToolCallResult)}
        assert results_by_id["call_1"] == ToolCallResult(
            turn=1, tool_call_id="call_1", name="Echo", result="echo:ping", is_error=False
        )
        assert results_by_id["call_2"] == ToolCallResult(
            turn=1, tool_call_id="call_2", name="Echo", result="echo:pong", is_error=False
        )
        tool_messages = [m for m in session.messages if m.role == "tool"]
        assert [(m.tool_call_id, m.content) for m in tool_messages] == [
            ("call_1", "echo:ping"),
            ("call_2", "echo:pong"),
        ]
        assert session.messages[1].tool_calls[0].provider_extras == {
            "extra_content": {"google": {"sig": "abc"}}
        }
        assert events[-1] == TurnComplete(turn=2, content="both done", finish_reason="stop")

    def test_tool_calls_without_index_and_stop_finish_reason(self) -> None:
        client = FakeAsyncClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            SimpleNamespace(
                                index=None,
                                id="call_a",
                                type="function",
                                function=SimpleNamespace(name="Echo", arguments='{"text": "a"}'),
                                model_extra=None,
                            )
                        ],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                    ),
                    _chunk(
                        tool_calls=[
                            SimpleNamespace(
                                index=None,
                                id="call_b",
                                type="function",
                                function=SimpleNamespace(name="Echo", arguments='{"text": "b"}'),
                                model_extra=None,
                            )
                        ],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=9),
                    ),
                    _chunk(
                        finish_reason="stop",
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=11),
                    ),
                ],
                [
                    _chunk(content="done", finish_reason="stop"),
                ],
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry([EchoTool()]), ToolContext(), client=client)

        events = _collect(loop, session, "two calls")

        expected_cost = (10 * 1.0 + 11 * 5.0) / 1_000_000
        expected_usage = TokenUsage(
            input_tokens=10,
            output_tokens=11,
            estimated_cost=pytest.approx(expected_cost),
        )
        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 2
        assert usage_events[0] == TurnUsage(turn=1, usage=expected_usage, cumulative=expected_usage)
        assert usage_events[1].turn == 2
        assert usage_events[1].usage.input_tokens > 0
        assert usage_events[1].usage.output_tokens > 0
        tool_starts = [e for e in events if isinstance(e, ToolCallStart)]
        assert [(e.tool_call_id, e.arguments) for e in tool_starts] == [
            ("call_a", '{"text": "a"}'),
            ("call_b", '{"text": "b"}'),
        ]
        assert events[-1] == TurnComplete(turn=2, content="done", finish_reason="stop")

    def test_reasoning_normalization_from_model_extra_and_details(self) -> None:
        client = FakeAsyncClient(
            [
                [
                    _chunk(model_extra={"reasoning": "alpha "}),
                    _chunk(
                        model_extra={
                            "reasoning_details": [
                                {"type": "reasoning.text", "text": "beta ", "index": 0}
                            ]
                        }
                    ),
                    _chunk(
                        model_extra={
                            "reasoning_details": [
                                {"type": "reasoning.text", "text": "gamma", "index": 0}
                            ]
                        }
                    ),
                    _chunk(
                        model_extra={
                            "reasoning_details": [
                                {
                                    "type": "reasoning.encrypted",
                                    "data": "opaque-secret",
                                    "index": 1,
                                }
                            ]
                        }
                    ),
                    _chunk(content="ok", finish_reason="stop"),
                ]
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "think")

        reasoning_events = [e for e in events if isinstance(e, ReasoningDelta)]
        assert [e.delta for e in reasoning_events] == ["alpha ", "beta ", "gamma"]
        assistant_msg = session.messages[-1]
        assert assistant_msg.reasoning == "alpha beta gamma"
        assert assistant_msg.provider_extras["reasoning"] == "alpha "
        assert assistant_msg.provider_extras["reasoning_details"] == [
            {"type": "reasoning.text", "text": "beta gamma", "index": 0},
            {"type": "reasoning.encrypted", "data": "opaque-secret", "index": 1},
        ]
        projected = to_openai_messages(session)[-1]
        assert projected["reasoning_details"] == assistant_msg.provider_extras["reasoning_details"]  # type: ignore[typeddict-item]

    def test_reasoning_field_avoids_duplicate_delta_with_details(self) -> None:
        client = FakeAsyncClient(
            [
                [
                    _chunk(
                        model_extra={
                            "reasoning": "dup ",
                            "reasoning_details": [
                                {"type": "reasoning.text", "text": "dup ", "index": 0}
                            ],
                        }
                    ),
                    _chunk(content="done", finish_reason="stop"),
                ]
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "hi")

        reasoning_events = [e for e in events if isinstance(e, ReasoningDelta)]
        assert [e.delta for e in reasoning_events] == ["dup "]

    def test_retries_once_without_stream_options_on_http_400(self) -> None:
        client = FakeAsyncClient(
            [
                _bad_request("Unknown parameter: stream_options.include_usage"),
                [
                    _chunk(content="fallback ok", finish_reason="stop"),
                ],
                [
                    _chunk(content="second turn", finish_reason="stop"),
                ],
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events1 = _collect(loop, session, "first")
        events2 = _collect(loop, session, "second")

        assert events1[-1] == TurnComplete(turn=1, content="fallback ok", finish_reason="stop")
        assert events2[-1] == TurnComplete(turn=1, content="second turn", finish_reason="stop")
        assert "stream_options" in client.completions.calls[0]
        assert "stream_options" not in client.completions.calls[1]
        assert "stream_options" not in client.completions.calls[2]

    def test_unrelated_http_400_emits_turn_error_without_retry(self) -> None:
        client = FakeAsyncClient([_bad_request("Invalid model name")])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session(), "hi")

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert len(client.completions.calls) == 1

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
        client = FakeAsyncClient([[SimpleNamespace(choices=[], usage=None)]])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session(), "hi")

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert isinstance(events[1], TurnError)
        assert "no choices" in events[1].message

    def test_max_turns_emits_turn_error(self) -> None:
        def _tool_stream(call_id: str) -> list[Any]:
            return [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id=call_id,
                            call_type="function",
                            name="Echo",
                            arguments='{"text": "loop"}',
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ]

        client = FakeAsyncClient([_tool_stream("c1"), _tool_stream("c2")])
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
