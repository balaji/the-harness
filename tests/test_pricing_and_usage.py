import argparse
import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, patch

import pytest

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import ModelSpec, load_config
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    TurnUsage,
    format_cost_report,
    format_usage_summary,
)
from the_harness.runtime.pricing import cache_hit_ratio, estimate_cost, format_cache_hit_ratio
from the_harness.session import Session, TokenUsage
from the_harness.tools import ToolContext, ToolRegistry


class _FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)

    async def create(self, **kwargs: Any) -> Any:
        item = self._responses.pop(0)
        return _async_stream(item)


class _FakeAsyncClient:
    def __init__(self, responses: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


class _PingTool:
    name = "Ping"
    description = "Return pong"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return "pong"


def _async_stream(chunks: list[Any]) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            yield chunk

    return _gen()


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[Any] | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None, model_extra=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _usage_chunk(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> Any:
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        ),
    )


def _config(model: str | None = None):
    overrides = {"model": model or "anthropic/claude-haiku-4.5"}
    base = load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        cli_overrides=overrides,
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


def _collect(loop: AgentLoop, session: Session, prompt: str = "hi") -> list[AgentEvent]:
    async def _run() -> list[AgentEvent]:
        return [event async for event in loop.run(session, prompt)]

    return asyncio.run(_run())


class TestPricingMath:
    def test_cached_token_discount_and_clamping(self) -> None:
        spec = ModelSpec(
            id="m",
            provider="p",
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
            cache_read_cost_per_million=0.5,
        )
        usage = TokenUsage(input_tokens=1_000_000, output_tokens=500_000, cached_tokens=400_000)
        assert estimate_cost(usage, spec) == pytest.approx(600_000 * 2e-6 + 400_000 * 0.5e-6 + 5.0)

        over_cached = TokenUsage(input_tokens=100, output_tokens=0, cached_tokens=500)
        assert estimate_cost(over_cached, spec) == pytest.approx(100 * 0.5 / 1_000_000)

    def test_cache_rate_fallback_free_and_unpriced(self) -> None:
        no_cache_rate = ModelSpec(
            id="m",
            provider="p",
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
            cache_read_cost_per_million=None,
        )
        usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000, cached_tokens=500_000)
        assert estimate_cost(usage, no_cache_rate) == pytest.approx(6.0)

        free_spec = ModelSpec(
            id="free",
            provider="p",
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
            cache_read_cost_per_million=0.0,
        )
        assert estimate_cost(usage, free_spec) == 0.0

        unpriced = ModelSpec(id="u", provider="p")
        assert estimate_cost(usage, unpriced) is None
        assert estimate_cost(usage, None) is None

    def test_format_usage_summary(self) -> None:
        priced = TokenUsage(
            input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.00025
        )
        assert (
            format_usage_summary(priced)
            == "[usage] input=100 output=20 cached=10 cache_hit=10.0% cost=$0.000250"
        )

        larger = TokenUsage(
            input_tokens=100, output_tokens=20, cached_tokens=0, estimated_cost=0.12345
        )
        assert (
            format_usage_summary(larger)
            == "[usage] input=100 output=20 cached=0 cache_hit=0.0% cost=$0.1235"
        )

        unpriced = TokenUsage(
            input_tokens=100, output_tokens=20, cached_tokens=0, estimated_cost=None
        )
        assert (
            format_usage_summary(unpriced) == "[usage] input=100 output=20 cached=0 cache_hit=0.0%"
        )

        zero_input = TokenUsage(input_tokens=0, output_tokens=0, cached_tokens=0)
        assert format_usage_summary(zero_input) == "[usage] input=0 output=0 cached=0"

    def test_cache_hit_ratio_edge_cases(self) -> None:
        assert cache_hit_ratio(TokenUsage(input_tokens=0, output_tokens=5, cached_tokens=0)) is None
        assert (
            format_cache_hit_ratio(TokenUsage(input_tokens=0, output_tokens=5, cached_tokens=0))
            is None
        )
        assert cache_hit_ratio(
            TokenUsage(input_tokens=200, output_tokens=10, cached_tokens=50)
        ) == pytest.approx(0.25)
        assert (
            format_cache_hit_ratio(TokenUsage(input_tokens=200, output_tokens=10, cached_tokens=50))
            == "25.0%"
        )
        assert (
            cache_hit_ratio(TokenUsage(input_tokens=100, output_tokens=0, cached_tokens=500)) == 1.0
        )
        assert (
            cache_hit_ratio(TokenUsage(input_tokens=100, output_tokens=0, cached_tokens=-10)) == 0.0
        )

    def test_format_cost_report_zero_single_and_multimodel(self) -> None:
        priced_cfg = _config()
        assert "$0.0000" in format_cost_report(None, priced_cfg)

        unpriced_cfg = _config(model="unknown/unpriced")
        empty_unpriced = format_cost_report(Session(), unpriced_cfg)
        assert "unpriced" in empty_unpriced
        assert "turns: 0" in empty_unpriced
        assert "cache hit ratio: n/a" in empty_unpriced

        single_priced = Session()
        single_priced.record_usage(
            TokenUsage(
                input_tokens=1_000, output_tokens=200, cached_tokens=100, estimated_cost=0.002
            ),
            model_key="openrouter:anthropic/claude-haiku-4.5",
        )
        report_single = format_cost_report(single_priced, priced_cfg)
        assert "turns: 1" in report_single
        assert "input=1,000" in report_single
        assert "output=200" in report_single
        assert "cached=100" in report_single
        assert "cache hit ratio: 10.0%" in report_single
        assert "$0.002000" in report_single
        assert "Per-model breakdown:" not in report_single

        single_unpriced = Session()
        single_unpriced.record_usage(
            TokenUsage(input_tokens=50, output_tokens=10, estimated_cost=None),
            model_key="openrouter:unknown/unpriced",
        )
        report_unpriced = format_cost_report(single_unpriced, unpriced_cfg)
        assert "unpriced" in report_unpriced

        mixed_cfg = _config()
        mixed_cfg.models["openai:gpt-4o"] = ModelSpec(
            id="gpt-4o",
            provider="openai",
            input_cost_per_million=2.5,
            output_cost_per_million=10.0,
        )
        multi_priced = Session()
        multi_priced.record_usage(
            TokenUsage(input_tokens=100, output_tokens=50, estimated_cost=0.001),
            model_key="openrouter:anthropic/claude-haiku-4.5",
        )
        multi_priced.record_usage(
            TokenUsage(input_tokens=200, output_tokens=100, estimated_cost=0.002),
            model_key="openai:gpt-4o",
        )
        report_multi = format_cost_report(multi_priced, mixed_cfg)
        assert "Per-model breakdown:" in report_multi
        assert "$0.003000" in report_multi
        assert "openrouter/anthropic/claude-haiku-4.5 (1 turn)" in report_multi
        assert "openai/gpt-4o (1 turn)" in report_multi

        multi_mixed = Session()
        multi_mixed.record_usage(
            TokenUsage(input_tokens=100, output_tokens=50, estimated_cost=0.001),
            model_key="openrouter:anthropic/claude-haiku-4.5",
        )
        multi_mixed.record_usage(
            TokenUsage(input_tokens=200, output_tokens=100, estimated_cost=None),
            model_key="openai:unlisted",
        )
        report_mixed = format_cost_report(multi_mixed, mixed_cfg)
        assert "partial ($0.001000 + unpriced models)" in report_mixed
        assert (
            "openai/unlisted (1 turn): input=200 output=100 cached=0 cache_hit=0.0% cost=unpriced"
            in report_mixed
        )


class TestLoopAndCliUsageAccounting:
    def test_multi_turn_per_turn_and_cumulative_usage(self) -> None:
        tc = SimpleNamespace(
            index=0,
            id="c1",
            type="function",
            function=SimpleNamespace(name="Ping", arguments="{}"),
            model_extra=None,
        )
        client = _FakeAsyncClient(
            [
                [_chunk(tool_calls=[tc], finish_reason="tool_calls"), _usage_chunk(100, 20, 40)],
                [_chunk(content="done", finish_reason="stop"), _usage_chunk(150, 30, 50)],
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry([_PingTool()]), ToolContext(), client=client)

        events = _collect(loop, session, "ping")

        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 2
        cost1 = (60 * 1.0 + 40 * 0.1 + 20 * 5.0) / 1_000_000
        cost2 = (100 * 1.0 + 50 * 0.1 + 30 * 5.0) / 1_000_000
        assert usage_events[0].usage.estimated_cost == pytest.approx(cost1)
        assert usage_events[0].cumulative == usage_events[0].usage
        assert usage_events[1].usage.estimated_cost == pytest.approx(cost2)
        assert usage_events[1].cumulative == TokenUsage(
            input_tokens=250,
            output_tokens=50,
            cached_tokens=90,
            estimated_cost=pytest.approx(cost1 + cost2),
        )
        assert session.turn_usage == [usage_events[0].usage, usage_events[1].usage]
        assert session.usage == usage_events[1].cumulative

    def test_unpriced_model_records_none_cost(self) -> None:
        client = _FakeAsyncClient(
            [[_chunk(content="hi", finish_reason="stop"), _usage_chunk(10, 5, 0)]]
        )
        session = Session()
        loop = AgentLoop(
            _config(model="unknown/unpriced"), ToolRegistry(), ToolContext(), client=client
        )

        events = _collect(loop, session, "hi")

        usage_events = [e for e in events if isinstance(e, TurnUsage)]
        assert len(usage_events) == 1
        assert usage_events[0].usage.estimated_cost is None
        assert session.usage.estimated_cost is None

    def test_cli_prints_usage_and_cost_to_stderr(
        self,
        mock_api_key: None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_async_stream(
                    [_chunk(content="hello", finish_reason="stop"), _usage_chunk(100, 20, 10)]
                )
            )
            result = app.the_loop(argparse.Namespace(p="hi", verbose=True), config=_config())

        captured = capsys.readouterr()
        assert result == "hello"
        assert "[usage] input=100 output=20 cached=10 cache_hit=10.0% cost=$" in captured.err

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_async_stream(
                    [_chunk(content="hello", finish_reason="stop"), _usage_chunk(100, 20, 0)]
                )
            )
            app.the_loop(
                argparse.Namespace(p="hi", verbose=True),
                config=_config(model="unknown/unpriced"),
            )

        captured_unpriced = capsys.readouterr()
        assert "[usage] input=100 output=20 cached=0 cache_hit=0.0%" in captured_unpriced.err
        assert "cost=$" not in captured_unpriced.err
