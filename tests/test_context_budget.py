from __future__ import annotations

import argparse
import asyncio
import copy
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import patch

import httpx2
import pytest
from openai import BadRequestError

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import Config, ModelSpec, ProviderProfile
from the_harness.runtime import (
    CONTEXT_OVERFLOW_CAUSE,
    AgentEvent,
    AgentLoop,
    ContextBudget,
    ContextBudgetExceededError,
    TurnComplete,
    TurnError,
    TurnUsage,
    estimate_assistant_output_tokens,
    estimate_request_tokens,
    estimate_text_tokens,
    prepare_request_messages,
    resolve_context_budget,
)
from the_harness.runtime.context_budget import STALE_TOOL_STUB_PREFIX
from the_harness.runtime.pricing import estimate_cost
from the_harness.session import Message, Session, ToolCallRecord, to_openai_messages
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tui.composer import PromptComposer
from the_harness.tui.status import StatusBar

if TYPE_CHECKING:
    from pathlib import Path


class _RecordingCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(kwargs))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return _async_stream(item)


class _RecordingClient:
    def __init__(self, responses: list[Any]) -> None:
        self.completions = _RecordingCompletions(responses)
        self.chat = type("_Chat", (), {"completions": self.completions})()


class _PayloadTool:
    def __init__(self, name: str, payload: str) -> None:
        self.name = name
        self.description = f"Return payload for {name}"
        self.risk_tier = "read_only"
        self.parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
        self._payload = payload

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return self._payload


def _async_stream(chunks: list[Any]) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            yield chunk

    return _gen()


def _tc_delta(call_id: str, name: str, arguments: str = "{}") -> Any:
    return type(
        "_ToolCall",
        (),
        {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": type("_Fn", (), {"name": name, "arguments": arguments})(),
            "model_extra": None,
        },
    )()


def _stream_chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[Any] | None = None,
) -> Any:
    delta_attrs: dict[str, Any] = {
        "content": content,
        "tool_calls": tool_calls,
        "refusal": None,
        "model_extra": None,
    }
    if reasoning_content is not None:
        delta_attrs["reasoning_content"] = reasoning_content
    delta = type("_Delta", (), delta_attrs)()
    choice = type("_Choice", (), {"delta": delta, "finish_reason": finish_reason})()
    return type("_Chunk", (), {"choices": [choice], "usage": None})()


def _test_config(
    *,
    model: str = "test-model",
    context_window: int = 10_000,
    config_reserve: int = 1_000,
    model_reserve: int | None = None,
    priced: bool = True,
) -> Config:
    spec = ModelSpec(
        id=model,
        provider="test",
        context_window=context_window,
        input_cost_per_million=2.0 if priced else None,
        output_cost_per_million=6.0 if priced else None,
        cache_read_cost_per_million=0.5 if priced else None,
        context_safety_reserve=model_reserve,
    )
    return Config(
        provider="test",
        model=model,
        base_url="https://example.invalid/v1",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={
            "test": ProviderProfile(
                name="test",
                base_url="https://example.invalid/v1",
                default_model=model,
                api_key_env=None,
                requires_api_key=False,
            )
        },
        models={f"test:{model}": spec},
        context_safety_reserve=config_reserve,
    )


def _collect(loop: AgentLoop, session: Session, prompt: str | None = None) -> list[AgentEvent]:
    async def _run() -> list[AgentEvent]:
        return [event async for event in loop.run(session, prompt)]

    return asyncio.run(_run())


class TestTokenEstimationAndBudget:
    def test_token_estimation_is_deterministic_and_utf8_aware(self) -> None:
        assert estimate_text_tokens(None) == 0
        assert estimate_text_tokens("") == 0
        assert estimate_text_tokens("a") == 1
        assert estimate_text_tokens("abcd") == 1
        assert estimate_text_tokens("abcde") == 2
        assert estimate_text_tokens("éé") == 1  # 4 UTF-8 bytes
        assert estimate_text_tokens("ééé") == 2  # 6 UTF-8 bytes

    def test_request_and_assistant_output_estimation(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello world"},
        ]
        tools = [
            {
                "type": "function",
                "function": {"name": "Echo", "description": "Echo text", "parameters": {}},
            }
        ]
        without_tools = estimate_request_tokens(messages)
        with_tools = estimate_request_tokens(messages, tools=tools)
        assert with_tools > without_tools
        assert with_tools == estimate_request_tokens(messages, tools=tools)

        assistant = Message(
            role="assistant",
            content="final answer",
            reasoning="step by step",
            tool_calls=(ToolCallRecord(id="c1", name="Read", arguments='{"file_path":"a.py"}'),),
        )
        assert estimate_assistant_output_tokens(assistant) > estimate_text_tokens("final answer")

    def test_resolve_context_budget_precedence(self) -> None:
        config = _test_config(context_window=8_000, config_reserve=2_000, model_reserve=1_500)
        spec = config.active_model_spec()
        assert resolve_context_budget(config, spec) == ContextBudget(8_000, 1_500)
        assert resolve_context_budget(config, spec, safety_reserve_override=500) == ContextBudget(
            8_000, 500
        )
        no_model_reserve = replace(spec, context_safety_reserve=None)
        assert resolve_context_budget(config, no_model_reserve) == ContextBudget(8_000, 2_000)
        assert resolve_context_budget(config, None) is None

    @pytest.mark.parametrize("bad_reserve", [0, -100, True, False, "500"])
    def test_agent_loop_rejects_invalid_safety_reserve(self, bad_reserve: Any) -> None:
        with pytest.raises(ValueError, match="context_safety_reserve"):
            AgentLoop(
                _test_config(),
                ToolRegistry(),
                ToolContext(),
                client=_RecordingClient([]),
                context_safety_reserve=bad_reserve,
            )


class TestFallbackUsageAccounting:
    def test_omitted_usage_emits_estimated_turn_usage_and_cost(self) -> None:
        client = _RecordingClient([[_stream_chunk(content="hello world", finish_reason="stop")]])
        config = _test_config(priced=True)
        session = Session()
        loop = AgentLoop(config, ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "greet me")

        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 1
        turn_usage = usage_events[0].usage
        assert turn_usage.input_tokens > 0
        assert turn_usage.output_tokens == estimate_text_tokens("hello world")
        assert turn_usage.cached_tokens == 0
        expected_cost = estimate_cost(turn_usage, config.active_model_spec())
        assert turn_usage.estimated_cost == pytest.approx(expected_cost)
        assert session.turn_usage == [turn_usage]
        assert session.usage == turn_usage

    def test_stream_options_rejection_falls_back_to_local_usage_estimate(self) -> None:
        request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
        response = httpx2.Response(
            400,
            request=request,
            json={"error": {"message": "Unknown parameter: stream_options.include_usage"}},
        )
        rejection = BadRequestError(
            "Unknown parameter: stream_options.include_usage",
            response=response,
            body={"error": {"message": "Unknown parameter: stream_options.include_usage"}},
        )
        client = _RecordingClient([rejection, [_stream_chunk(content="ok", finish_reason="stop")]])
        session = Session()
        loop = AgentLoop(_test_config(priced=True), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "hi")

        assert "stream_options" in client.completions.calls[0]
        assert "stream_options" not in client.completions.calls[1]
        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 1
        assert usage_events[0].usage.input_tokens > 0
        assert usage_events[0].usage.estimated_cost is not None

    def test_unpriced_model_fallback_records_tokens_with_none_cost(self) -> None:
        client = _RecordingClient([[_stream_chunk(content="reply", finish_reason="stop")]])
        session = Session()
        loop = AgentLoop(_test_config(priced=False), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "hi")

        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 1
        assert usage_events[0].usage.input_tokens > 0
        assert usage_events[0].usage.estimated_cost is None

    def test_max_budget_usd_enforced_with_fallback_cost(self) -> None:
        client = _RecordingClient([[_stream_chunk(content="x" * 4_000, finish_reason="stop")]])
        session = Session()
        loop = AgentLoop(
            _test_config(priced=True),
            ToolRegistry(),
            ToolContext(),
            client=client,
            max_budget_usd=0.0001,
        )

        events = _collect(loop, session, "generate lots")

        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == "max_budget"
        assert session.usage.estimated_cost is not None
        assert session.usage.estimated_cost >= 0.0001

    def test_headless_json_reports_fallback_usage_and_cost(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        client = _RecordingClient([[_stream_chunk(content="done", finish_reason="stop")]])
        args = argparse.Namespace(
            p="say done",
            output_format="json",
            max_turns=None,
            max_budget_usd=None,
            permission_mode="full_auto",
            verbose=False,
            debug=False,
            log_file=None,
        )
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            app.the_loop(args, config=_test_config(priced=True), exit_on_nonzero=True)

        payload = json.loads(capsys.readouterr().out)
        assert payload["result"] == "done"
        assert payload["usage"]["input_tokens"] > 0
        assert payload["usage"]["output_tokens"] > 0
        assert payload["usage"]["cached_tokens"] == 0
        assert payload["cost_usd"] is not None
        assert payload["cost_usd"] > 0

    def test_tui_status_bar_updates_from_fallback_usage(self, tmp_path: Path) -> None:
        client = FakeStreamClient([[make_chunk(content="hello from tui", finish_reason="stop")]])
        config = make_config()

        async def _run() -> None:
            tui_app = make_app(
                tmp_path,
                client,
                config=config,
                git_branch_detector=lambda _root: None,
            )
            async with tui_app.run_test() as pilot:
                await pilot.pause()
                composer = tui_app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("hi"))
                await asyncio.sleep(0.1)
                await pilot.pause()

                assert tui_app.status_snapshot.context_tokens > 0
                assert tui_app.status_snapshot.estimated_cost is not None
                bar_text = str(tui_app.query_one("#status-bar", StatusBar).render())
                assert "ctx:0/" not in bar_text
                assert "cost:$" in bar_text

        asyncio.run(_run())


class TestStaleToolOutputPruningAndOverflow:
    def test_prunes_oldest_bulky_tool_outputs_and_preserves_session_integrity(self) -> None:
        session = Session()
        session.add_system_message("System instructions.")
        session.add_user_message("Inspect files.")
        session.add_assistant_message(
            tool_calls=(ToolCallRecord(id="c1", name="Read", arguments='{"file_path":"a.txt"}'),)
        )
        old_payload = "A" * 2_000
        session.add_tool_message("c1", old_payload)
        session.add_assistant_message(
            tool_calls=(ToolCallRecord(id="c2", name="Read", arguments='{"file_path":"b.txt"}'),)
        )
        tiny_payload = "ok"
        session.add_tool_message("c2", tiny_payload)
        session.add_assistant_message(
            tool_calls=(ToolCallRecord(id="c3", name="Read", arguments='{"file_path":"c.txt"}'),)
        )
        mid_payload = "B" * 2_000
        session.add_tool_message("c3", mid_payload)
        session.add_assistant_message(
            tool_calls=(ToolCallRecord(id="c4", name="Read", arguments='{"file_path":"d.txt"}'),)
        )
        fresh_payload = "C" * 1_600
        session.add_tool_message("c4", fresh_payload)

        raw_snapshot = copy.deepcopy(session.to_dict())
        projected_before = to_openai_messages(session)
        tokens_before = estimate_request_tokens(projected_before)
        # Allow enough room after pruning only c1 (saving ~475 tokens), leaving c2, c3, c4 intact.
        budget = ContextBudget(context_window=tokens_before - 200, safety_reserve=100)

        prepared = prepare_request_messages(session, budget=budget)

        assert prepared.pruned_tool_call_ids == ("c1",)
        assert prepared.estimated_input_tokens <= budget.effective_limit
        assert session.to_dict() == raw_snapshot
        assert to_openai_messages(session) == projected_before

        tool_msgs = [m for m in prepared.messages if m.get("role") == "tool"]
        assert [(m["tool_call_id"]) for m in tool_msgs] == ["c1", "c2", "c3", "c4"]
        assert str(tool_msgs[0]["content"]).startswith(STALE_TOOL_STUB_PREFIX)
        assert "tool=Read" in str(tool_msgs[0]["content"])
        assert "tool_call_id=c1" in str(tool_msgs[0]["content"])
        assert tool_msgs[1]["content"] == tiny_payload
        assert tool_msgs[2]["content"] == mid_payload
        assert tool_msgs[3]["content"] == fresh_payload

    def test_multi_turn_agent_loop_prunes_older_tool_output_before_api_call(self) -> None:
        first_payload = "OLD_TOKEN=1111\n" + ("x" * 2_400)
        second_payload = "NEW_TOKEN=2222\n" + ("y" * 800)
        registry = ToolRegistry(
            [
                _PayloadTool("First", first_payload),
                _PayloadTool("Second", second_payload),
            ]
        )
        session = Session()
        session.add_system_message("System prompt.")
        base_tokens = estimate_request_tokens(
            [*to_openai_messages(session), {"role": "user", "content": "go"}],
            tools=registry.catalog(),
        )
        # Turn 2 fits first_payload; Turn 3 overflows unless first_payload is stubbed.
        reserve = 500
        context_window = base_tokens + 750 + reserve
        config = _test_config(context_window=context_window, config_reserve=reserve)
        client = _RecordingClient(
            [
                [_stream_chunk(tool_calls=[_tc_delta("t1", "First")], finish_reason="tool_calls")],
                [_stream_chunk(tool_calls=[_tc_delta("t2", "Second")], finish_reason="tool_calls")],
                [_stream_chunk(content="all done", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(config, registry, ToolContext(), client=client)

        events = _collect(loop, session, "go")

        assert isinstance(events[-1], TurnComplete)
        assert len(client.completions.calls) == 3

        second_req_tools = [
            m for m in client.completions.calls[1]["messages"] if m.get("role") == "tool"
        ]
        assert second_req_tools[0]["content"] == first_payload

        third_req_tools = [
            m for m in client.completions.calls[2]["messages"] if m.get("role") == "tool"
        ]
        assert third_req_tools[0]["tool_call_id"] == "t1"
        assert third_req_tools[0]["content"].startswith(STALE_TOOL_STUB_PREFIX)
        assert third_req_tools[1]["tool_call_id"] == "t2"
        assert third_req_tools[1]["content"] == second_payload

        raw_tools = [m for m in session.messages if m.role == "tool"]
        assert raw_tools[0].content == first_payload

    def test_overflow_emits_turn_error_without_calling_provider(self) -> None:
        client = _RecordingClient([])
        config = _test_config(context_window=500, config_reserve=400)
        loop = AgentLoop(config, ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session(), "z" * 1_000)

        assert len(client.completions.calls) == 0
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == CONTEXT_OVERFLOW_CAUSE
        assert "Context budget exceeded" in events[-1].message

    def test_reserve_exhausting_window_raises_overflow_before_api_call(self) -> None:
        session = Session()
        session.add_user_message("hi")
        with pytest.raises(ContextBudgetExceededError, match="leaves no room"):
            prepare_request_messages(session, budget=ContextBudget(500, 500))

        client = _RecordingClient([])
        config = _test_config(context_window=500, config_reserve=500)
        loop = AgentLoop(config, ToolRegistry(), ToolContext(), client=client)
        events = _collect(loop, Session(), "hi")
        assert len(client.completions.calls) == 0
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == CONTEXT_OVERFLOW_CAUSE
