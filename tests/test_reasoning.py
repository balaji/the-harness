from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from the_harness.config import ModelSpec, load_config
from the_harness.runtime import (
    AgentLoop,
    ReasoningEffort,
    build_reasoning_request_kwargs,
    next_reasoning_effort,
    parse_reasoning_effort,
)
from the_harness.session import Session
from the_harness.tools import ToolContext, ToolRegistry


def _make_config(
    *,
    provider: str = "openrouter",
    model: str = "anthropic/claude-haiku-4.5",
    base_url: str | None = None,
    supports_reasoning: bool = True,
    include_spec: bool = True,
):
    overrides: dict[str, Any] = {"provider": provider, "model": model}
    if base_url is not None:
        overrides["base_url"] = base_url
    config = load_config(
        env={
            "OPENROUTER_API_KEY": "test-key",
            "OPENAI_API_KEY": "test-key",
            "GEMINI_API_KEY": "test-key",
        },
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        cli_overrides=overrides,
    )
    if not include_spec:
        return replace(config, models={})
    spec = ModelSpec(
        id=model,
        provider=provider,
        supports_reasoning=supports_reasoning,
    )
    return replace(config, models={f"{provider}:{model}": spec})


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)

        async def _gen() -> Any:
            delta = SimpleNamespace(content="ok", tool_calls=None, refusal=None, model_extra=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                usage=None,
            )

        return _gen()


class TestReasoningHelpers:
    def test_next_reasoning_effort_cycles_all_levels(self) -> None:
        assert next_reasoning_effort(ReasoningEffort.off) is ReasoningEffort.low
        assert next_reasoning_effort(ReasoningEffort.low) is ReasoningEffort.medium
        assert next_reasoning_effort(ReasoningEffort.medium) is ReasoningEffort.high
        assert next_reasoning_effort(ReasoningEffort.high) is ReasoningEffort.off

    def test_parse_reasoning_effort_accepts_case_and_whitespace(self) -> None:
        assert parse_reasoning_effort("  OFF ") is ReasoningEffort.off
        assert parse_reasoning_effort("Low") is ReasoningEffort.low
        assert parse_reasoning_effort("MEDIUM") is ReasoningEffort.medium
        assert parse_reasoning_effort("high") is ReasoningEffort.high

    def test_parse_reasoning_effort_rejects_invalid_value(self) -> None:
        with pytest.raises(ValueError, match="off, low, medium, high"):
            parse_reasoning_effort("turbo")

    def test_build_reasoning_request_kwargs_mapping(self) -> None:
        or_cfg = _make_config(provider="openrouter", model="anthropic/claude-haiku-4.5")
        or_spec = or_cfg.active_model_spec()
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.off, or_spec) == {}
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.high, or_spec) == {
            "extra_body": {"reasoning": {"effort": "high"}}
        }

        or_proxy = replace(
            or_cfg,
            provider="proxy",
            base_url="https://openrouter.ai/api/v1",
            models={},
        )
        assert build_reasoning_request_kwargs(or_proxy, ReasoningEffort.medium, None) == {
            "extra_body": {"reasoning": {"effort": "medium"}}
        }

        no_reason = _make_config(provider="openrouter", model="plain", supports_reasoning=False)
        assert (
            build_reasoning_request_kwargs(
                no_reason, ReasoningEffort.high, no_reason.active_model_spec()
            )
            == {}
        )

        for provider, model in (
            ("openai", "o3-mini"),
            ("gemini", "gemini-2.5-flash"),
            ("ollama", "qwen3"),
        ):
            cfg = _make_config(provider=provider, model=model, include_spec=False)
            assert build_reasoning_request_kwargs(cfg, ReasoningEffort.low, None) == {
                "reasoning_effort": "low"
            }


class TestAgentLoopReasoningPayload:
    def test_open_stream_applies_reasoning_kwargs(self) -> None:
        for cfg, effort, expected_key, expected_val in (
            (
                _make_config(provider="openrouter", model="anthropic/claude-haiku-4.5"),
                ReasoningEffort.medium,
                "extra_body",
                {"reasoning": {"effort": "medium"}},
            ),
            (
                _make_config(provider="openai", model="o3-mini"),
                ReasoningEffort.high,
                "reasoning_effort",
                "high",
            ),
        ):
            client = _RecordingClient()
            loop = AgentLoop(
                cfg,
                ToolRegistry(),
                ToolContext(),
                client=client,
                reasoning_effort=effort,
            )

            async def _run(active_loop: AgentLoop = loop) -> None:
                async for _event in active_loop.run(Session(), "think"):
                    pass

            asyncio.run(_run())
            assert client.calls[0][expected_key] == expected_val

    def test_open_stream_omits_reasoning_when_off_or_unsupported(self) -> None:
        for cfg, effort in (
            (_make_config(provider="openai", model="o3-mini"), ReasoningEffort.off),
            (
                _make_config(provider="openrouter", model="plain", supports_reasoning=False),
                ReasoningEffort.high,
            ),
        ):
            client = _RecordingClient()
            loop = AgentLoop(
                cfg,
                ToolRegistry(),
                ToolContext(),
                client=client,
                reasoning_effort=effort,
            )

            async def _run(active_loop: AgentLoop = loop) -> None:
                async for _event in active_loop.run(Session(), "hi"):
                    pass

            asyncio.run(_run())
            assert "reasoning_effort" not in client.calls[0]
            assert "extra_body" not in client.calls[0]

    def test_open_stream_sends_reasoning_for_unlisted_fallback_model(self) -> None:
        cfg = _make_config(provider="openai", model="o3-mini", include_spec=False)
        assert cfg.active_model_spec().is_fallback is True
        client = _RecordingClient()
        loop = AgentLoop(
            cfg,
            ToolRegistry(),
            ToolContext(),
            client=client,
            reasoning_effort=ReasoningEffort.medium,
        )

        async def _run() -> None:
            async for _event in loop.run(Session(), "think"):
                pass

        asyncio.run(_run())
        assert client.calls[0]["reasoning_effort"] == "medium"
