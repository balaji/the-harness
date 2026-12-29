from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from the_harness.config import ModelSpec, load_config
from the_harness.harness import Harness
from the_harness.runtime import (
    AgentLoop,
    ReasoningEffort,
    allowed_reasoning_efforts,
    build_reasoning_request_kwargs,
    clamp_reasoning_effort,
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

    def test_allowed_and_clamped_reasoning_efforts_from_model_spec(self) -> None:
        mandatory_low = ModelSpec(
            id="gemini-3.1-pro-preview",
            provider="google",
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="high",
        )
        assert allowed_reasoning_efforts(mandatory_low) == (
            ReasoningEffort.low,
            ReasoningEffort.medium,
            ReasoningEffort.high,
        )
        assert clamp_reasoning_effort(ReasoningEffort.off, mandatory_low) is ReasoningEffort.high
        assert next_reasoning_effort(ReasoningEffort.off, mandatory_low) is ReasoningEffort.low
        assert next_reasoning_effort(ReasoningEffort.high, mandatory_low) is ReasoningEffort.low

        mandatory_medium = ModelSpec(
            id="gpt-5.2-pro",
            provider="openai",
            supports_reasoning=True,
            reasoning_efforts=("medium", "high", "xhigh"),
        )
        assert allowed_reasoning_efforts(mandatory_medium) == (
            ReasoningEffort.medium,
            ReasoningEffort.high,
            ReasoningEffort.xhigh,
        )
        assert (
            clamp_reasoning_effort(ReasoningEffort.low, mandatory_medium) is ReasoningEffort.medium
        )

        helium = ModelSpec(
            id="gemini-helium",
            provider="google",
            supports_reasoning=True,
            reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
            default_reasoning_effort="high",
        )
        assert allowed_reasoning_efforts(helium) == (
            ReasoningEffort.minimal,
            ReasoningEffort.low,
            ReasoningEffort.medium,
            ReasoningEffort.high,
            ReasoningEffort.xhigh,
        )

        with_max = ModelSpec(
            id="anthropic/claude-fable-5",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        )
        assert allowed_reasoning_efforts(with_max) == (
            ReasoningEffort.low,
            ReasoningEffort.medium,
            ReasoningEffort.high,
            ReasoningEffort.xhigh,
            ReasoningEffort.max,
        )

        with_none = ModelSpec(
            id="gpt-5.1",
            provider="openai",
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "medium", "high"),
        )
        assert allowed_reasoning_efforts(with_none) == (
            ReasoningEffort.off,
            ReasoningEffort.low,
            ReasoningEffort.medium,
            ReasoningEffort.high,
        )

        with_toggle = ModelSpec(
            id="custom",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("low", "high"),
            reasoning_toggle=True,
        )
        assert allowed_reasoning_efforts(with_toggle) == (
            ReasoningEffort.off,
            ReasoningEffort.low,
            ReasoningEffort.high,
        )

    def test_build_reasoning_request_kwargs_clamps_mandatory_model(self) -> None:
        cfg = _make_config(provider="openrouter", model="anthropic/claude-fable-5")
        mandatory = ModelSpec(
            id="anthropic/claude-fable-5",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        )
        assert build_reasoning_request_kwargs(cfg, ReasoningEffort.off, mandatory) == {
            "extra_body": {"reasoning": {"effort": "low"}}
        }

    def test_parse_reasoning_effort_rejects_invalid_value(self) -> None:
        with pytest.raises(ValueError, match="off, minimal, low, medium, high, xhigh, max"):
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
            ("google", "gemini-2.5-flash"),
            ("ollama", "qwen3"),
        ):
            cfg = _make_config(provider=provider, model=model, include_spec=False)
            assert build_reasoning_request_kwargs(cfg, ReasoningEffort.low, None) == {
                "reasoning_effort": "low"
            }

    def test_build_reasoning_request_kwargs_off_behavior_matrix(self) -> None:
        or_cfg = _make_config(provider="openrouter", model="deepseek/deepseek-v4.1-flash-1214")
        or_none_spec = ModelSpec(
            id="deepseek/deepseek-v4.1-flash-1214",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "high", "max"),
        )
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.off, or_none_spec) == {
            "extra_body": {"reasoning": {"effort": "none"}}
        }

        oa_cfg = _make_config(provider="openai", model="gpt-5.1")
        oa_none_spec = ModelSpec(
            id="gpt-5.1",
            provider="openai",
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "medium", "high"),
        )
        assert build_reasoning_request_kwargs(oa_cfg, ReasoningEffort.off, oa_none_spec) == {
            "reasoning_effort": "none"
        }

        or_toggle_spec = ModelSpec(
            id="anthropic/claude-haiku-4.5",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_toggle=True,
        )
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.off, or_toggle_spec) == {
            "extra_body": {"reasoning": {"enabled": False}}
        }

        oa_toggle_spec = ModelSpec(
            id="custom-toggle",
            provider="openai",
            supports_reasoning=True,
            reasoning_toggle=True,
        )
        assert build_reasoning_request_kwargs(oa_cfg, ReasoningEffort.off, oa_toggle_spec) == {}

        legacy_spec = ModelSpec(
            id="legacy-reasoner",
            provider="openrouter",
            supports_reasoning=True,
        )
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.off, legacy_spec) == {}

        fallback_spec = ModelSpec(
            id="unlisted-model",
            provider="openrouter",
            supports_reasoning=False,
            is_fallback=True,
        )
        assert build_reasoning_request_kwargs(or_cfg, ReasoningEffort.off, fallback_spec) == {}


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

    def test_open_stream_explicitly_disables_reasoning_when_off_and_none_supported(self) -> None:
        base = _make_config(provider="openrouter", model="deepseek/deepseek-v4.1-flash-1214")
        spec = ModelSpec(
            id="deepseek/deepseek-v4.1-flash-1214",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("none", "low", "high", "max"),
        )
        cfg = replace(base, models={"openrouter:deepseek/deepseek-v4.1-flash-1214": spec})
        client = _RecordingClient()
        loop = AgentLoop(
            cfg,
            ToolRegistry(),
            ToolContext(),
            client=client,
            reasoning_effort=ReasoningEffort.off,
        )

        async def _run() -> None:
            async for _event in loop.run(Session(), "hi"):
                pass

        asyncio.run(_run())
        assert client.calls[0]["extra_body"] == {"reasoning": {"effort": "none"}}


class TestHarnessReasoningClamping:
    def test_harness_init_clamps_mandatory_reasoning_to_default_or_minimum(self) -> None:
        base_default = _make_config(provider="google", model="gemini-3.1-pro-preview")
        with_default = ModelSpec(
            id="gemini-3.1-pro-preview",
            provider="google",
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="high",
        )
        cfg_default = replace(
            base_default,
            models={"google:gemini-3.1-pro-preview": with_default},
        )
        assert Harness(config=cfg_default).reasoning_effort is ReasoningEffort.high

        base_min = _make_config(provider="openrouter", model="aion-labs/aion-3.5")
        without_default = ModelSpec(
            id="aion-labs/aion-3.5",
            provider="openrouter",
            supports_reasoning=True,
            reasoning_efforts=("low", "high", "max"),
            default_reasoning_effort=None,
        )
        cfg_min = replace(
            base_min,
            models={"openrouter:aion-labs/aion-3.5": without_default},
        )
        assert Harness(config=cfg_min).reasoning_effort is ReasoningEffort.low

    def test_harness_update_catalog_models_clamps_active_model(self) -> None:
        cfg = _make_config(provider="openrouter", model="aion-labs/aion-3.5", include_spec=False)
        harness = Harness(config=cfg)
        assert harness.reasoning_effort is ReasoningEffort.off

        harness.update_catalog_models(
            {
                "openrouter:aion-labs/aion-3.5": ModelSpec(
                    id="aion-labs/aion-3.5",
                    provider="openrouter",
                    context_window=200_000,
                    supports_reasoning=True,
                    reasoning_efforts=("medium", "high"),
                    default_reasoning_effort="high",
                )
            }
        )
        assert harness.reasoning_effort is ReasoningEffort.high

    def test_harness_lazy_config_resolution_clamps_mandatory_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_config(provider="google", model="gemini-3.1-pro-preview")
        spec = ModelSpec(
            id="gemini-3.1-pro-preview",
            provider="google",
            supports_reasoning=True,
            reasoning_efforts=("low", "medium", "high"),
            default_reasoning_effort="medium",
        )
        cfg = replace(base, models={"google:gemini-3.1-pro-preview": spec})
        monkeypatch.setattr("the_harness.harness.load_config", lambda: cfg)

        harness = Harness()
        assert harness.config is cfg
        assert harness.reasoning_effort is ReasoningEffort.medium
