from __future__ import annotations

import asyncio
import http.client
import io
import json
import subprocess
import sys
import urllib.error
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self
from unittest.mock import patch

import pytest

from the_harness.config import (
    DEFAULT_CATALOG_TTL_SECONDS,
    ModelCatalogCache,
    ModelSpec,
    OpenRouterCatalogSource,
    fallback_model_spec,
    list_configured_models,
    load_config,
    parse_openrouter_models,
    refresh_model_catalog,
    start_background_catalog_refresh,
)
from the_harness.runtime import AgentLoop, TurnUsage, is_model_priced
from the_harness.runtime.context_budget import resolve_context_budget
from the_harness.session import Session
from the_harness.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from pathlib import Path


class _StubSource:
    def __init__(
        self,
        name: str,
        payload: dict[str, ModelSpec] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.payload = payload or {}
        self.error = error
        self.calls = 0

    def fetch(self) -> dict[str, ModelSpec]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return dict(self.payload)


class _FakeHttpResponse(io.BytesIO):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _FakeStreamClient:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        async def _gen() -> Any:
            for chunk in self._chunks:
                yield chunk

        return _gen()


def _spec(
    model_id: str,
    *,
    provider: str = "openrouter",
    context_window: int = 200_000,
    input_cost: float | None = 3.0,
    output_cost: float | None = 15.0,
    cache_cost: float | None = 0.3,
    supports_tools: bool = True,
    supports_vision: bool = True,
    supports_reasoning: bool = True,
) -> ModelSpec:
    return ModelSpec(
        id=model_id,
        provider=provider,
        context_window=context_window,
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
        cache_read_cost_per_million=cache_cost,
        supports_tools=supports_tools,
        supports_vision=supports_vision,
        supports_reasoning=supports_reasoning,
    )


class TestOpenRouterCatalogParsing:
    def test_parses_pricing_context_and_capabilities(self) -> None:
        payload = {
            "data": [
                {
                    "id": "anthropic/claude-sonnet-4",
                    "context_length": 200_000,
                    "pricing": {
                        "prompt": "0.000003",
                        "completion": "0.000015",
                        "input_cache_read": "0.0000003",
                    },
                    "architecture": {
                        "input_modalities": ["text", "image"],
                        "modality": "text+image->text",
                    },
                    "supported_parameters": ["tools", "reasoning"],
                },
                {
                    "id": "openrouter/auto",
                    "top_provider": {"context_length": 128_000},
                    "pricing": {"prompt": "-1", "completion": "-1"},
                    "architecture": {"modality": "text->text"},
                    "supported_parameters": ["temperature"],
                },
                {
                    "id": "vendor/minimal",
                    "pricing": {"prompt": "invalid"},
                },
                "malformed-entry",
                {"id": "   "},
            ]
        }

        parsed = parse_openrouter_models(payload)

        assert set(parsed) == {
            "openrouter:anthropic/claude-sonnet-4",
            "openrouter:openrouter/auto",
            "openrouter:vendor/minimal",
        }
        sonnet = parsed["openrouter:anthropic/claude-sonnet-4"]
        assert sonnet.context_window == 200_000
        assert sonnet.input_cost_per_million == pytest.approx(3.0)
        assert sonnet.output_cost_per_million == pytest.approx(15.0)
        assert sonnet.cache_read_cost_per_million == pytest.approx(0.3)
        assert sonnet.supports_tools is True
        assert sonnet.supports_vision is True
        assert sonnet.supports_reasoning is True

        auto = parsed["openrouter:openrouter/auto"]
        assert auto.context_window == 128_000
        assert auto.input_cost_per_million is None
        assert auto.output_cost_per_million is None
        assert auto.supports_tools is False
        assert auto.supports_vision is False
        assert auto.supports_reasoning is False

        minimal = parsed["openrouter:vendor/minimal"]
        assert minimal.context_window == 0
        assert minimal.input_cost_per_million is None
        assert minimal.supports_tools is True
        assert minimal.supports_reasoning is False

    def test_openrouter_source_fetch_uses_mocked_urlopen_and_rejects_bad_scheme(self) -> None:
        raw = json.dumps(
            {
                "data": [
                    {
                        "id": "openai/gpt-5",
                        "context_length": 400_000,
                        "pricing": {"prompt": "0.000002", "completion": "0.00001"},
                        "supported_parameters": ["tools", "reasoning"],
                    }
                ]
            }
        ).encode("utf-8")
        requested: list[tuple[str, float]] = []

        def _fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            requested.append((request.full_url, timeout))
            return _FakeHttpResponse(raw)

        source = OpenRouterCatalogSource(
            base_url="https://openrouter.example/api/v1/",
            timeout_seconds=3.5,
        )
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            models = source.fetch()

        assert requested == [("https://openrouter.example/api/v1/models", 3.5)]
        assert models["openrouter:openai/gpt-5"].context_window == 400_000

        bad_source = OpenRouterCatalogSource(base_url="file:///etc/passwd")
        with pytest.raises(ValueError, match="Unsupported catalog URL scheme"):
            bad_source.fetch()

    def test_import_performs_zero_network_calls(self) -> None:
        code = (
            "import urllib.request\n"
            "def boom(*args, **kwargs): raise AssertionError('unexpected network call')\n"
            "urllib.request.urlopen = boom\n"
            "import the_harness.config\n"
            "import the_harness.config.catalog\n"
            "import the_harness.config.openrouter_catalog\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], check=False, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


class TestModelCatalogCache:
    def test_cache_miss_hit_and_ttl_expiry(self, tmp_path: Path) -> None:
        now = 1_000.0
        cache = ModelCatalogCache(tmp_path, ttl_seconds=60, clock=lambda: now)
        source_v1 = _StubSource("custom", {"openrouter:m1": _spec("m1", input_cost=1.0)})

        assert cache.load_models(source_v1, refresh=False) == {}
        assert source_v1.calls == 0

        first = cache.load_models(source_v1, refresh=True)
        assert source_v1.calls == 1
        assert first["openrouter:m1"].input_cost_per_million == 1.0
        assert cache.cache_path("custom").is_file()

        now = 1_059.0
        source_v2 = _StubSource("custom", {"openrouter:m1": _spec("m1", input_cost=2.0)})
        hit = cache.load_models(source_v2, refresh=True)
        assert source_v2.calls == 0
        assert hit["openrouter:m1"].input_cost_per_million == 1.0

        now = 1_060.0
        refreshed = cache.load_models(source_v2, refresh=True)
        assert source_v2.calls == 1
        assert refreshed["openrouter:m1"].input_cost_per_million == 2.0

    def test_offline_fallback_uses_stale_cache_or_empty(self, tmp_path: Path) -> None:
        now = 1_000.0
        cache = ModelCatalogCache(tmp_path, ttl_seconds=10, clock=lambda: now)
        cache.write("openrouter", {"openrouter:stale": _spec("stale", context_window=64_000)})

        now = 2_000.0
        failing = _StubSource("openrouter", error=urllib.error.URLError("offline"))
        fallback = cache.load_models(failing, refresh=True)
        assert failing.calls == 1
        assert fallback["openrouter:stale"].context_window == 64_000

        empty_cache = ModelCatalogCache(tmp_path / "empty", ttl_seconds=10, clock=lambda: now)
        assert empty_cache.load_models(failing, refresh=True) == {}

        incomplete = _StubSource("openrouter", error=http.client.IncompleteRead(b"partial"))
        assert cache.load_models(incomplete, refresh=True)["openrouter:stale"].context_window == (
            64_000
        )

    def test_corrupt_cache_file_returns_empty_without_raising(self, tmp_path: Path) -> None:
        cache = ModelCatalogCache(tmp_path, ttl_seconds=60)
        path = cache.cache_path("openrouter")
        path.write_text("{not valid json", encoding="utf-8")
        assert cache.read("openrouter") == ({}, False)

        path.write_text(json.dumps({"version": 99, "models": {}}), encoding="utf-8")
        assert cache.read("openrouter") == ({}, False)

    def test_pluggable_source_via_refresh_model_catalog(self, tmp_path: Path) -> None:
        source = _StubSource(
            "litellm",
            {"openai:custom-frontier": _spec("custom-frontier", provider="openai", input_cost=4.0)},
        )
        loaded = refresh_model_catalog(sources=[source], cache_dir=tmp_path, ttl_seconds=3600)
        assert loaded["openai:custom-frontier"].input_cost_per_million == 4.0
        assert (tmp_path / "litellm.json").is_file()

    def test_background_refresh_skips_when_fresh_and_runs_when_stale(self, tmp_path: Path) -> None:
        now = 5_000.0
        cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={},
            catalog_cache_dir=tmp_path,
        )
        cfg = replace(cfg, model_catalog_ttl_seconds=DEFAULT_CATALOG_TTL_SECONDS)

        source = _StubSource("openrouter", {"openrouter:bg": _spec("bg")})
        thread = start_background_catalog_refresh(
            cfg, cache_dir=tmp_path, sources=[source], clock=lambda: now
        )
        assert thread is not None
        assert thread.daemon is True
        thread.join(timeout=2.0)
        assert source.calls == 1

        fresh_thread = start_background_catalog_refresh(
            cfg, cache_dir=tmp_path, sources=[source], clock=lambda: now + 10.0
        )
        assert fresh_thread is None
        assert source.calls == 1

    def test_background_refresh_skips_non_openrouter_and_uses_active_base_url(
        self, tmp_path: Path
    ) -> None:
        ollama_cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={},
            cli_overrides={"provider": "ollama"},
            catalog_cache_dir=tmp_path,
        )
        assert start_background_catalog_refresh(ollama_cfg, cache_dir=tmp_path) is None

        custom_or_cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={},
            cli_overrides={
                "provider": "openrouter",
                "base_url": "https://proxy.openrouter.example/api/v1",
            },
            catalog_cache_dir=tmp_path,
        )
        captured_urls: list[str] = []

        def _fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            captured_urls.append(request.full_url)
            return _FakeHttpResponse(json.dumps({"data": []}).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            thread = start_background_catalog_refresh(custom_or_cfg, cache_dir=tmp_path)
            assert thread is not None
            thread.join(timeout=2.0)

        assert captured_urls == ["https://proxy.openrouter.example/api/v1/models"]


class TestMetadataPrecedenceAndFallback:
    def test_precedence_toml_over_cache_over_default_over_fallback(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        ModelCatalogCache(cache_dir).write(
            "openrouter",
            {
                "openrouter:anthropic/claude-haiku-4.5": _spec(
                    "anthropic/claude-haiku-4.5",
                    context_window=250_000,
                    input_cost=0.8,
                    output_cost=4.0,
                ),
                "openrouter:acme/cached-only": _spec(
                    "acme/cached-only",
                    context_window=300_000,
                    input_cost=2.0,
                    output_cost=8.0,
                    supports_vision=True,
                    supports_reasoning=True,
                ),
            },
        )
        user_toml = tmp_path / "user.toml"
        project_toml = tmp_path / "project.toml"
        user_toml.write_text(
            """
model_catalog_ttl_seconds = 1200

[models."openrouter:acme/cached-only"]
context_safety_reserve = 8192
input_cost_per_million = 1.5
""",
            encoding="utf-8",
        )
        project_toml.write_text(
            """
[models."openrouter:acme/cached-only"]
input_cost_per_million = 1.25
""",
            encoding="utf-8",
        )

        # Cached catalog overrides built-in DEFAULT_MODELS when no TOML override exists.
        cached_over_default = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={},
            catalog_cache_dir=cache_dir,
        )
        haiku = cached_over_default.active_model_spec()
        assert haiku.context_window == 250_000
        assert haiku.input_cost_per_million == pytest.approx(0.8)

        # Catalog-only models stay out of /model listing unless active or TOML-configured.
        listed_pairs = {
            (m.provider, m.model_id) for m in list_configured_models(cached_over_default)
        }
        assert ("openrouter", "acme/cached-only") not in listed_pairs

        # Project TOML > user TOML > cached catalog; partial override inherits cached fields.
        merged = load_config(
            cwd=tmp_path,
            user_config_path=user_toml,
            project_config_path=project_toml,
            env={},
            catalog_cache_dir=cache_dir,
            cli_overrides={"model": "acme/cached-only"},
        )
        assert merged.model_catalog_ttl_seconds == 1200
        spec = merged.active_model_spec()
        assert spec.context_window == 300_000
        assert spec.input_cost_per_million == pytest.approx(1.25)
        assert spec.output_cost_per_million == pytest.approx(8.0)
        assert spec.context_safety_reserve == 8192
        assert spec.supports_vision is True
        assert spec.supports_reasoning is True

        # Active cached model appears in listing; unlisted model falls back conservatively.
        merged_pairs = {(m.provider, m.model_id) for m in list_configured_models(merged)}
        assert ("openrouter", "acme/cached-only") in merged_pairs

        unknown_spec = merged.get_model_spec("vendor/never-heard-of-it")
        assert unknown_spec == fallback_model_spec("vendor/never-heard-of-it", "openrouter")
        assert unknown_spec.context_window == 0
        assert unknown_spec.is_fallback is True
        assert is_model_priced(unknown_spec) is False
        assert resolve_context_budget(merged, unknown_spec) is None

    def test_bare_toml_model_key_overrides_cached_catalog(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        ModelCatalogCache(cache_dir).write(
            "openrouter",
            {
                "openrouter:acme/cached-only": _spec(
                    "acme/cached-only",
                    context_window=300_000,
                    input_cost=2.0,
                    output_cost=8.0,
                    supports_vision=True,
                )
            },
        )
        project_toml = tmp_path / "project.toml"
        project_toml.write_text(
            """
[models."acme/cached-only"]
provider = "openrouter"
input_cost_per_million = 0.75
""",
            encoding="utf-8",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=project_toml,
            env={},
            catalog_cache_dir=cache_dir,
        )
        spec = cfg.get_model_spec("acme/cached-only", provider="openrouter")
        assert spec.context_window == 300_000
        assert spec.input_cost_per_million == pytest.approx(0.75)
        assert spec.output_cost_per_million == pytest.approx(8.0)
        assert spec.supports_vision is True
        assert "acme/cached-only" not in cfg.models
        assert "openrouter:acme/cached-only" not in cfg.catalog_only_keys
        listed_pairs = {(m.provider, m.model_id) for m in list_configured_models(cfg)}
        assert ("openrouter", "acme/cached-only") in listed_pairs

    def test_unlisted_model_runs_end_to_end_with_unpriced_fallback(self, tmp_path: Path) -> None:
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={"OPENROUTER_API_KEY": "test-key"},
            cli_overrides={"model": "acme/unlisted-experimental-model"},
            catalog_cache_dir=tmp_path / "empty-cache",
        )
        delta = SimpleNamespace(content="hello", tool_calls=None, refusal=None, model_extra=None)
        client = _FakeStreamClient(
            [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=120,
                        completion_tokens=15,
                        prompt_tokens_details=None,
                    ),
                ),
            ]
        )
        session = Session()
        loop = AgentLoop(cfg, ToolRegistry(), ToolContext(), client=client)

        async def _run() -> list[Any]:
            return [event async for event in loop.run(session, "hi")]

        events = asyncio.run(_run())
        usage_events = [event for event in events if isinstance(event, TurnUsage)]
        assert len(usage_events) == 1
        assert usage_events[0].usage.input_tokens == 120
        assert usage_events[0].usage.output_tokens == 15
        assert usage_events[0].usage.estimated_cost is None
