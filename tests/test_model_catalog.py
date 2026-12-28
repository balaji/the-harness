from __future__ import annotations

import asyncio
import gzip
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
    DEFAULT_MODELS_DEV_PROVIDER_URL,
    DEFAULT_PROVIDERS,
    ModelCatalogCache,
    ModelsDevCatalogSource,
    ModelSpec,
    ProviderProfile,
    build_models_dev_sources,
    catalog_source_names_for_providers,
    fallback_model_spec,
    list_configured_models,
    load_config,
    map_catalog_models_for_providers,
    parse_models_dev_provider_shard,
    refresh_model_catalog,
    resolve_catalog_provider,
    start_background_catalog_refresh,
)
from the_harness.harness import Harness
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
    def __init__(self, data: bytes, *, headers: dict[str, str] | None = None) -> None:
        super().__init__(data)
        self.headers = headers or {}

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


class TestModelsDevV2ShardParsing:
    def test_parses_v2_chat_models_and_skips_non_chat_types(self) -> None:
        shard = {
            "id": "openrouter",
            "models": {
                "anthropic/claude-haiku-4.5": {
                    "id": "anthropic/claude-haiku-4.5",
                    "type": "chat",
                    "limit": {"context": 200_000, "output": 64_000},
                    "cost": {
                        "text": {
                            "input": {"price": 1.0, "cache": {"read": 0.1}},
                            "output": {"price": 5.0},
                        }
                    },
                    "capabilities": {
                        "tools": {"supported": True},
                        "reasoning": {
                            "supported": True,
                            "effort": ["low", "medium", "high", "low"],
                            "default": {"type": "effort", "value": "high"},
                            "toggle": False,
                        },
                    },
                    "modalities": {"input": ["text", "image/png"], "output": ["text"]},
                },
                "explicit-cache-model": {
                    "type": "chat",
                    "status": "deprecated",
                    "limit": {"context": 128_000.0},
                    "cost": {
                        "text": {
                            "input": {"price": 2.5, "cache": {"explicit": {"read": 0.25}}},
                            "output": {"price": 10.0},
                        }
                    },
                    "capabilities": {
                        "tools": {"supported": False},
                        "reasoning": {"supported": False},
                    },
                    "modalities": {"input": ["text"]},
                },
                "bad-costs-and-flags": {
                    "type": "chat",
                    "limit": {"context": -10},
                    "cost": {
                        "text": {
                            "input": {"price": -1},
                            "output": {"price": "bad"},
                        }
                    },
                    "capabilities": {"tools": {"supported": "yes"}},
                    "modalities": {"input": ["text", "image"]},
                },
                "text-embedding-3": {"id": "text-embedding-3", "type": "embedding"},
                "gpt-image-1": {"id": "gpt-image-1", "type": "image"},
                "tts-1": {"id": "tts-1", "type": "speech"},
                "whisper-1": {"id": "whisper-1", "type": "transcription"},
                "bad-entry": "not-a-dict",
                "   ": {"type": "chat"},
            },
        }

        parsed = parse_models_dev_provider_shard(shard)

        assert set(parsed) == {
            "openrouter:anthropic/claude-haiku-4.5",
            "openrouter:explicit-cache-model",
            "openrouter:bad-costs-and-flags",
        }
        haiku = parsed["openrouter:anthropic/claude-haiku-4.5"]
        assert haiku.context_window == 200_000
        assert haiku.input_cost_per_million == pytest.approx(1.0)
        assert haiku.output_cost_per_million == pytest.approx(5.0)
        assert haiku.cache_read_cost_per_million == pytest.approx(0.1)
        assert haiku.supports_tools is True
        assert haiku.supports_vision is True
        assert haiku.supports_reasoning is True
        assert haiku.reasoning_efforts == ("low", "medium", "high")
        assert haiku.default_reasoning_effort == "high"
        assert haiku.reasoning_toggle is False

        # Deprecated models remain available and explicit cache.read is extracted.
        explicit = parsed["openrouter:explicit-cache-model"]
        assert explicit.id == "explicit-cache-model"
        assert explicit.context_window == 128_000
        assert explicit.cache_read_cost_per_million == pytest.approx(0.25)
        assert explicit.supports_tools is False
        assert explicit.supports_vision is False
        assert explicit.supports_reasoning is False

        bad = parsed["openrouter:bad-costs-and-flags"]
        assert bad.context_window == 0
        assert bad.input_cost_per_million is None
        assert bad.output_cost_per_million is None
        assert bad.supports_tools is True
        assert bad.supports_vision is True
        assert bad.supports_reasoning is False

        with pytest.raises(TypeError, match="JSON object"):
            parse_models_dev_provider_shard(["not", "a", "dict"])

    def test_provider_mapping_and_source_building_skips_ollama(self) -> None:
        sources = build_models_dev_sources(DEFAULT_PROVIDERS)
        assert [s.name for s in sources] == [
            "models_dev_google",
            "models_dev_openai",
            "models_dev_openrouter",
        ]
        assert catalog_source_names_for_providers(DEFAULT_PROVIDERS) == (
            "models_dev_google",
            "models_dev_openai",
            "models_dev_openrouter",
        )
        assert resolve_catalog_provider(DEFAULT_PROVIDERS["ollama"]) is None
        assert resolve_catalog_provider(DEFAULT_PROVIDERS["google"]) == "google"
        assert resolve_catalog_provider(DEFAULT_PROVIDERS["openai"]) == "openai"
        gemini_alias = ProviderProfile(
            name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            default_model="gemini-2.5-flash",
        )
        assert resolve_catalog_provider(gemini_alias) == "google"

        catalog_models = {
            "google:gemini-2.5-flash": _spec("gemini-2.5-flash", provider="google"),
            "openai:gpt-4o": _spec("gpt-4o", provider="openai"),
            "anthropic:claude-sonnet-4": _spec("claude-sonnet-4", provider="anthropic"),
            "custom-direct:private-1": _spec("private-1", provider="custom-direct"),
        }
        providers = {
            "google": DEFAULT_PROVIDERS["google"],
            "gemini": gemini_alias,
            "openai": DEFAULT_PROVIDERS["openai"],
            "corp-openai": ProviderProfile(
                name="corp-openai",
                base_url="https://corp.example/v1",
                default_model="gpt-4o",
                catalog_provider="openai",
            ),
            "custom-direct": ProviderProfile(
                name="custom-direct",
                base_url="https://direct.example/v1",
                default_model="private-1",
                catalog_provider="openai",
            ),
        }

        mapped = map_catalog_models_for_providers(catalog_models, providers)
        assert set(mapped) == {
            "google:gemini-2.5-flash",
            "gemini:gemini-2.5-flash",
            "openai:gpt-4o",
            "corp-openai:gpt-4o",
            "custom-direct:gpt-4o",
            "custom-direct:private-1",
        }
        assert mapped["google:gemini-2.5-flash"].provider == "google"
        assert mapped["gemini:gemini-2.5-flash"].provider == "gemini"
        assert mapped["corp-openai:gpt-4o"].provider == "corp-openai"
        assert not any(key.startswith("anthropic:") for key in mapped)

    def test_source_fetch_handles_headers_gzip_404_and_bad_scheme(self) -> None:
        raw = json.dumps(
            {
                "id": "openai",
                "models": {
                    "gpt-5": {
                        "id": "gpt-5",
                        "type": "chat",
                        "limit": {"context": 400_000},
                        "cost": {
                            "text": {
                                "input": {"price": 1.25},
                                "output": {"price": 10.0},
                            }
                        },
                        "capabilities": {
                            "tools": {"supported": True},
                            "reasoning": {"supported": True},
                        },
                    }
                },
            }
        ).encode("utf-8")
        requested: list[tuple[str, float, str | None, str | None]] = []

        def _fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            requested.append(
                (
                    request.full_url,
                    timeout,
                    request.get_header("User-agent"),
                    request.get_header("Accept-encoding"),
                )
            )
            return _FakeHttpResponse(raw)

        source = ModelsDevCatalogSource("openai", timeout_seconds=4.5)
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            models = source.fetch()

        assert len(requested) == 1
        assert requested[0][0] == DEFAULT_MODELS_DEV_PROVIDER_URL.format(provider="openai")
        assert requested[0][1] == 4.5
        assert requested[0][2]
        assert requested[0][3] == "gzip"
        assert models["openai:gpt-5"].context_window == 400_000
        assert models["openai:gpt-5"].input_cost_per_million == pytest.approx(1.25)

        gzipped = gzip.compress(raw)

        def _fake_gzip_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            return _FakeHttpResponse(gzipped, headers={"Content-Encoding": "gzip"})

        with patch("urllib.request.urlopen", side_effect=_fake_gzip_urlopen):
            gzip_models = source.fetch()
        assert gzip_models["openai:gpt-5"].context_window == 400_000

        not_found = urllib.error.HTTPError(
            DEFAULT_MODELS_DEV_PROVIDER_URL.format(provider="private"),
            404,
            "Not Found",
            hdrs={},  # type: ignore[arg-type]
            fp=None,
        )
        with patch("urllib.request.urlopen", side_effect=not_found):
            assert ModelsDevCatalogSource("private").fetch() == {}

        bad_source = ModelsDevCatalogSource("openai", url_template="file:///etc/{provider}")
        with pytest.raises(ValueError, match="Unsupported catalog URL scheme"):
            bad_source.fetch()

    def test_import_performs_zero_network_calls(self) -> None:
        code = (
            "import urllib.request\n"
            "def boom(*args, **kwargs): raise AssertionError('unexpected network call')\n"
            "urllib.request.urlopen = boom\n"
            "import the_harness.config\n"
            "import the_harness.config.catalog\n"
            "import the_harness.config.models_dev_catalog\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], check=False, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


class TestModelCatalogCache:
    def test_cache_miss_hit_and_ttl_expiry(self, tmp_path: Path) -> None:
        now = 1_000.0
        cache = ModelCatalogCache(tmp_path, ttl_seconds=60, clock=lambda: now)
        source_v1 = _StubSource("models_dev_openai", {"openai:m1": _spec("m1", provider="openai")})

        assert cache.load_models(source_v1, refresh=False) == {}
        assert source_v1.calls == 0

        first = cache.load_models(source_v1, refresh=True)
        assert source_v1.calls == 1
        assert first["openai:m1"].input_cost_per_million == 3.0
        assert cache.cache_path("models_dev_openai").is_file()

        now = 1_059.0
        source_v2 = _StubSource(
            "models_dev_openai", {"openai:m1": _spec("m1", provider="openai", input_cost=2.0)}
        )
        hit = cache.load_models(source_v2, refresh=True)
        assert source_v2.calls == 0
        assert hit["openai:m1"].input_cost_per_million == 3.0

        now = 1_060.0
        refreshed = cache.load_models(source_v2, refresh=True)
        assert source_v2.calls == 1
        assert refreshed["openai:m1"].input_cost_per_million == 2.0

    def test_offline_fallback_uses_stale_cache_or_empty(self, tmp_path: Path) -> None:
        now = 1_000.0
        cache = ModelCatalogCache(tmp_path, ttl_seconds=10, clock=lambda: now)
        cache.write("models_dev_openai", {"openai:stale": _spec("stale", context_window=64_000)})

        now = 2_000.0
        failing = _StubSource("models_dev_openai", error=urllib.error.URLError("offline"))
        fallback = cache.load_models(failing, refresh=True)
        assert failing.calls == 1
        assert fallback["openai:stale"].context_window == 64_000

        empty_cache = ModelCatalogCache(tmp_path / "empty", ttl_seconds=10, clock=lambda: now)
        assert empty_cache.load_models(failing, refresh=True) == {}

        incomplete = _StubSource("models_dev_openai", error=http.client.IncompleteRead(b"partial"))
        assert cache.load_models(incomplete, refresh=True)["openai:stale"].context_window == 64_000

    def test_corrupt_cache_file_returns_empty_without_raising(self, tmp_path: Path) -> None:
        cache = ModelCatalogCache(tmp_path, ttl_seconds=60)
        path = cache.cache_path("models_dev_openai")
        path.write_text("{not valid json", encoding="utf-8")
        assert cache.read("models_dev_openai") == ({}, False)

        path.write_text(json.dumps({"version": 99, "models": {}}), encoding="utf-8")
        assert cache.read("models_dev_openai") == ({}, False)

    def test_pluggable_source_via_refresh_model_catalog(self, tmp_path: Path) -> None:
        source = _StubSource(
            "litellm",
            {"openai:custom-frontier": _spec("custom-frontier", provider="openai", input_cost=4.0)},
        )
        loaded = refresh_model_catalog(sources=[source], cache_dir=tmp_path, ttl_seconds=3600)
        assert loaded["openai:custom-frontier"].input_cost_per_million == 4.0
        assert (tmp_path / "litellm.json").is_file()

    def test_background_refresh_fetches_only_stale_shards_and_updates_harness(
        self, tmp_path: Path
    ) -> None:
        now = 5_000.0
        cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={"GEMINI_API_KEY": "g-key", "OPENAI_API_KEY": "oa-key"},
            cli_overrides={"provider": "ollama"},
            catalog_cache_dir=tmp_path,
        )
        cfg = replace(cfg, model_catalog_ttl_seconds=DEFAULT_CATALOG_TTL_SECONDS)

        cache = ModelCatalogCache(
            tmp_path, ttl_seconds=DEFAULT_CATALOG_TTL_SECONDS, clock=lambda: now
        )
        cache.write("models_dev_openai", {"openai:gpt-4o": _spec("gpt-4o", provider="openai")})
        fresh_openai = _StubSource(
            "models_dev_openai", {"openai:gpt-5": _spec("gpt-5", provider="openai")}
        )
        stale_google = _StubSource(
            "models_dev_google",
            {"google:gemini-2.5-flash": _spec("gemini-2.5-flash", provider="google")},
        )
        harness = Harness(config=cfg)
        refreshed_payloads: list[dict[str, ModelSpec]] = []

        def _on_refresh(models: dict[str, ModelSpec]) -> None:
            refreshed_payloads.append(models)
            harness.update_catalog_models(models)

        thread = start_background_catalog_refresh(
            cfg,
            cache_dir=tmp_path,
            sources=[fresh_openai, stale_google],
            clock=lambda: now + 10.0,
            on_refresh=_on_refresh,
        )
        assert thread is not None
        assert thread.daemon is True
        thread.join(timeout=2.0)
        assert fresh_openai.calls == 0
        assert stale_google.calls == 1
        assert len(refreshed_payloads) == 1
        assert "google:gemini-2.5-flash" in refreshed_payloads[0]
        assert harness.config.provider == "ollama"
        assert harness.config.model == cfg.model
        assert "google:gemini-2.5-flash" in harness.config.models

        fresh_thread = start_background_catalog_refresh(
            cfg,
            cache_dir=tmp_path,
            sources=[fresh_openai, stale_google],
            clock=lambda: now + 20.0,
        )
        assert fresh_thread is None

        captured_urls: list[str] = []

        def _fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            captured_urls.append(request.full_url)
            return _FakeHttpResponse(json.dumps({"models": {}}).encode("utf-8"))

        google_cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={"OPENROUTER_API_KEY": "or-key"},
            cli_overrides={"provider": "google"},
            catalog_cache_dir=tmp_path / "fresh-dir",
        )
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            bg_thread = start_background_catalog_refresh(
                google_cfg, cache_dir=tmp_path / "fresh-dir"
            )
            assert bg_thread is not None
            bg_thread.join(timeout=2.0)

        assert sorted(captured_urls) == [
            DEFAULT_MODELS_DEV_PROVIDER_URL.format(provider="google"),
            DEFAULT_MODELS_DEV_PROVIDER_URL.format(provider="openrouter"),
        ]

        solo_urls: list[str] = []

        def _fake_solo_urlopen(request: Any, timeout: float = 0.0) -> _FakeHttpResponse:
            solo_urls.append(request.full_url)
            return _FakeHttpResponse(json.dumps({"models": {}}).encode("utf-8"))

        solo_cfg = load_config(
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=tmp_path / "missing-p.toml",
            env={},
            cli_overrides={"provider": "google"},
            catalog_cache_dir=tmp_path / "solo-dir",
        )
        with patch("urllib.request.urlopen", side_effect=_fake_solo_urlopen):
            solo_thread = start_background_catalog_refresh(
                solo_cfg, cache_dir=tmp_path / "solo-dir"
            )
            assert solo_thread is not None
            solo_thread.join(timeout=2.0)

        assert solo_urls == [DEFAULT_MODELS_DEV_PROVIDER_URL.format(provider="google")]


class TestCatalogResolutionAndFallback:
    def test_load_config_maps_cached_provider_shards_and_falls_back(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        cache = ModelCatalogCache(cache_dir)
        cache.write(
            "models_dev_google",
            {
                "google:gemini-2.5-flash": _spec(
                    "gemini-2.5-flash",
                    provider="google",
                    context_window=1_048_576,
                    input_cost=0.3,
                    output_cost=2.5,
                ),
            },
        )
        cache.write(
            "models_dev_openrouter",
            {
                "openrouter:acme/cached-only": _spec(
                    "acme/cached-only",
                    provider="openrouter",
                    context_window=300_000,
                    input_cost=2.0,
                    output_cost=8.0,
                    supports_vision=True,
                    supports_reasoning=True,
                ),
            },
        )
        cache.write(
            "models_dev_openai",
            {"openai:gpt-6-luna": _spec("gpt-6-luna", provider="openai")},
        )
        cache.write(
            "models_dev_anthropic",
            {"anthropic:claude-opus-4": _spec("claude-opus-4", provider="anthropic")},
        )
        project_toml = tmp_path / "project.toml"
        project_toml.write_text(
            """
[providers.custom]
base_url = "https://custom.example/v1"
default_model = "gemini-2.5-flash"
catalog_provider = "google"
""",
            encoding="utf-8",
        )
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing-u.toml",
            project_config_path=project_toml,
            env={"OPENROUTER_API_KEY": "or-key"},
            catalog_cache_dir=cache_dir,
            cli_overrides={"provider": "google", "model": "gemini-2.5-flash"},
        )
        google_spec = cfg.active_model_spec()
        assert google_spec.provider == "google"
        assert google_spec.context_window == 1_048_576
        assert google_spec.input_cost_per_million == pytest.approx(0.3)

        custom_spec = cfg.get_model_spec("gemini-2.5-flash", provider="custom")
        assert custom_spec.provider == "custom"
        assert custom_spec.context_window == 1_048_576

        # Unconfigured catalog provider shards (anthropic, unkeyed openai) are not loaded.
        assert not any(key.startswith("anthropic:") for key in cfg.models)
        assert not any(key.startswith("openai:") for key in cfg.models)

        listed_pairs = {(m.provider, m.model_id) for m in list_configured_models(cfg)}
        assert ("openrouter", "acme/cached-only") in listed_pairs

        unknown_spec = cfg.get_model_spec("vendor/never-heard-of-it", provider="openrouter")
        assert unknown_spec == fallback_model_spec("vendor/never-heard-of-it", "openrouter")
        assert unknown_spec.context_window == 0
        assert unknown_spec.is_fallback is True
        assert is_model_priced(unknown_spec) is False
        assert resolve_context_budget(cfg, unknown_spec) is None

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
