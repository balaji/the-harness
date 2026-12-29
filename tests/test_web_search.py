from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from the_harness.config import ConfigError, load_config
from the_harness.harness import Harness
from the_harness.runtime.tool_execution import classify_execution_result
from the_harness.tools._web_http import (
    RawHTTPResponse,
    ValidatedTarget,
    WebRequestError,
    WebTimeoutError,
)
from the_harness.tools._web_search_providers import (
    SearchResult,
    build_web_search_provider,
)
from the_harness.tools.protocol import ToolContext
from the_harness.tools.web_search import WebSearchTool

if TYPE_CHECKING:
    from pathlib import Path


def _public_resolver(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


class TestWebSearchConfig:
    def test_layered_toml_and_provider_switch_resets_inherited_fields(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        project_cfg = tmp_path / "project.toml"
        user_cfg.write_text(
            '[web_search]\nprovider = "custom"\nbase_url = "https://search.internal/api"\n'
            'api_key_env = "CUSTOM_SEARCH_KEY"\nauth_header = "X-Custom-Key"\n'
            'query_param = "term"\ntimeout_seconds = 25\nmax_results = 8\n',
            encoding="utf-8",
        )
        project_cfg.write_text(
            '[web_search]\nprovider = "tavily"\n',
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=project_cfg,
            env={},
        )
        ws = config.web_search
        assert ws.provider == "tavily"
        assert ws.base_url is None
        assert ws.effective_base_url() == "https://api.tavily.com/search"
        assert ws.effective_api_key_env() == "TAVILY_API_KEY"
        assert ws.effective_requires_api_key() is True
        assert ws.auth_header is None
        assert ws.query_param is None
        assert ws.timeout_seconds == 25.0
        assert ws.max_results == 8

    def test_env_overrides_and_provider_reset(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text(
            '[web_search]\nprovider = "tavily"\nbase_url = "https://override.example/search"\n',
            encoding="utf-8",
        )
        config = load_config(
            cwd=tmp_path,
            user_config_path=user_cfg,
            project_config_path=tmp_path / "missing.toml",
            env={
                "HARNESS_WEB_SEARCH_PROVIDER": "brave",
                "HARNESS_WEB_SEARCH_TIMEOUT_SECONDS": "12.5",
                "HARNESS_WEB_SEARCH_MAX_RESULTS": "3",
            },
        )
        ws = config.web_search
        assert ws.provider == "brave"
        assert ws.base_url is None
        assert ws.effective_base_url() == "https://api.search.brave.com/res/v1/web/search"
        assert ws.timeout_seconds == 12.5
        assert ws.max_results == 3

    def test_rejects_embedded_api_key_and_invalid_values(self, tmp_path: Path) -> None:
        bad_secret = tmp_path / "secret.toml"
        bad_secret.write_text(
            '[web_search]\nprovider = "tavily"\napi_key = "tvly-secret"\n',
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="must not define 'api_key'"):
            load_config(
                cwd=tmp_path,
                user_config_path=bad_secret,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )

        bad_key = tmp_path / "unknown_key.toml"
        bad_key.write_text('[web_search]\nprovider = "tavily"\nfoo = 1\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="Unknown key"):
            load_config(
                cwd=tmp_path,
                user_config_path=bad_key,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )

        bad_provider = tmp_path / "bad_provider.toml"
        bad_provider.write_text('[web_search]\nprovider = "bing"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="Unknown web search provider"):
            load_config(
                cwd=tmp_path,
                user_config_path=bad_provider,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )

        bad_url = tmp_path / "bad_url.toml"
        bad_url.write_text(
            '[web_search]\nprovider = "searxng"\nbase_url = "ftp://searx.local"\n',
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="http or https URL"):
            load_config(
                cwd=tmp_path,
                user_config_path=bad_url,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )

        missing_base = tmp_path / "missing_base.toml"
        missing_base.write_text('[web_search]\nprovider = "searxng"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="requires 'base_url'"):
            load_config(
                cwd=tmp_path,
                user_config_path=missing_base,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )

    @pytest.mark.parametrize("raw_val", ["nan", "inf", "-inf"])
    def test_rejects_non_finite_timeouts(self, tmp_path: Path, raw_val: str) -> None:
        bad_toml = tmp_path / f"bad_{raw_val}.toml"
        bad_toml.write_text(
            f'[web_search]\nprovider = "tavily"\ntimeout_seconds = {raw_val}\n',
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="timeout_seconds"):
            load_config(
                cwd=tmp_path,
                user_config_path=bad_toml,
                project_config_path=tmp_path / "missing.toml",
                env={},
            )
        with pytest.raises(ConfigError, match="HARNESS_WEB_SEARCH_TIMEOUT_SECONDS"):
            load_config(
                cwd=tmp_path,
                user_config_path=tmp_path / "missing.toml",
                project_config_path=tmp_path / "missing.toml",
                env={"HARNESS_WEB_SEARCH_TIMEOUT_SECONDS": raw_val},
            )


class TestWebSearchTool:
    def test_disabled_when_unconfigured(self, tmp_path: Path) -> None:
        tool = WebSearchTool()
        result = asyncio.run(
            tool.execute({"query": "python asyncio"}, ToolContext(workspace_root=tmp_path))
        )
        assert "WebSearch is disabled" in result
        assert "[web_search]" in result
        assert "HARNESS_WEB_SEARCH_PROVIDER" in result

    def test_missing_api_key_reports_actionable_message(self, tmp_path: Path) -> None:
        provider = build_web_search_provider(
            {
                "provider": "tavily",
                "base_url": "https://api.tavily.com/search",
                "api_key_env": "TAVILY_API_KEY",
                "requires_api_key": True,
                "uses_default_base_url": True,
            },
            env={},
            resolver=_public_resolver,
        )
        tool = WebSearchTool()
        result = asyncio.run(
            tool.execute(
                {"query": "python 3.14"},
                ToolContext(workspace_root=tmp_path, web_search_provider=provider),
            )
        )
        assert "WebSearch is unavailable" in result
        assert "TAVILY_API_KEY" in result

    @pytest.mark.parametrize(
        ("provider_name", "base_url", "api_key_env", "payload", "expected_method", "auth_key"),
        [
            (
                "tavily",
                "https://api.tavily.com/search",
                "TAVILY_API_KEY",
                {
                    "results": [
                        {"title": "T1", "url": "https://t.example", "content": "tavily snippet"}
                    ]
                },
                "POST",
                "Authorization",
            ),
            (
                "brave",
                "https://api.search.brave.com/res/v1/web/search",
                "BRAVE_API_KEY",
                {
                    "web": {
                        "results": [
                            {
                                "title": "B1",
                                "url": "https://b.example",
                                "description": "brave snippet",
                            }
                        ]
                    }
                },
                "GET",
                "X-Subscription-Token",
            ),
            (
                "serper",
                "https://google.serper.dev/search",
                "SERPER_API_KEY",
                {
                    "organic": [
                        {"title": "S1", "link": "https://s.example", "snippet": "serper snippet"}
                    ]
                },
                "POST",
                "X-API-KEY",
            ),
            (
                "searxng",
                "http://localhost:8080",
                None,
                {
                    "results": [
                        {"title": "X1", "url": "https://x.example", "content": "searxng snippet"}
                    ]
                },
                "GET",
                None,
            ),
            (
                "custom",
                "http://127.0.0.1:9000/query",
                "CUSTOM_KEY",
                {
                    "items": [
                        {
                            "title": "C1",
                            "link": "https://c.example",
                            "description": "custom snippet",
                        }
                    ]
                },
                "GET",
                "X-Custom-Token",
            ),
        ],
    )
    def test_all_providers_request_and_parse(
        self,
        tmp_path: Path,
        provider_name: str,
        base_url: str,
        api_key_env: str | None,
        payload: dict[str, object],
        expected_method: str,
        auth_key: str | None,
    ) -> None:
        captured: list[tuple[ValidatedTarget, str, dict[str, str], bytes | None]] = []

        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            captured.append((target, method, dict(headers), body))
            return RawHTTPResponse(
                status=200,
                reason="OK",
                headers={"content-type": "application/json"},
                body=json.dumps(payload).encode("utf-8"),
            )

        env = {api_key_env: "secret-search-key"} if api_key_env else {}
        provider = build_web_search_provider(
            {
                "provider": provider_name,
                "base_url": base_url,
                "api_key_env": api_key_env,
                "requires_api_key": bool(api_key_env),
                "uses_default_base_url": provider_name in {"tavily", "brave", "serper"},
                "auth_header": "X-Custom-Token" if provider_name == "custom" else None,
                "query_param": "term" if provider_name == "custom" else None,
            },
            env=env,
            resolver=lambda host, port: (
                ["127.0.0.1"] if host in {"localhost", "127.0.0.1"} else ["93.184.216.34"]
            ),
            transport=transport,
        )
        tool = WebSearchTool()
        result = asyncio.run(
            tool.execute(
                {"query": "hello world", "max_results": 2},
                ToolContext(workspace_root=tmp_path, web_search_provider=provider),
            )
        )
        assert captured[0][1] == expected_method
        if auth_key:
            assert auth_key in captured[0][2]
            assert "secret-search-key" in captured[0][2][auth_key]
        if provider_name == "searxng":
            assert "/search?" in captured[0][0].request_target
            assert "format=json" in captured[0][0].request_target
        if provider_name == "custom":
            assert "term=hello+world" in captured[0][0].request_target
        assert f"provider: {provider_name}" in result
        assert f"{provider_name} snippet" in result
        assert "secret-search-key" not in result

    def test_error_scrubs_api_key_and_timeout_classified(self, tmp_path: Path) -> None:
        secret = "tvly-top-secret-999"

        def failing_transport(*args: object) -> RawHTTPResponse:
            raise WebRequestError(f"upstream rejected token {secret}")

        provider = build_web_search_provider(
            {
                "provider": "tavily",
                "base_url": "https://api.tavily.com/search",
                "api_key_env": "TAVILY_API_KEY",
                "requires_api_key": True,
                "uses_default_base_url": True,
            },
            env={"TAVILY_API_KEY": secret},
            resolver=_public_resolver,
            transport=failing_transport,
        )
        tool = WebSearchTool()
        res = asyncio.run(
            tool.execute(
                {"query": "test"},
                ToolContext(workspace_root=tmp_path, web_search_provider=provider),
            )
        )
        assert secret not in res
        assert "[REDACTED]" in res

        def timeout_transport(*args: object) -> RawHTTPResponse:
            raise WebTimeoutError("timed out")

        timeout_provider = build_web_search_provider(
            {
                "provider": "tavily",
                "base_url": "https://api.tavily.com/search",
                "api_key_env": "TAVILY_API_KEY",
                "requires_api_key": True,
                "uses_default_base_url": True,
            },
            env={"TAVILY_API_KEY": secret},
            resolver=_public_resolver,
            transport=timeout_transport,
        )
        timeout_res = asyncio.run(
            tool.execute(
                {"query": "test"},
                ToolContext(workspace_root=tmp_path, web_search_provider=timeout_provider),
            )
        )
        assert timeout_res.startswith("Error: web search timed out")
        assert classify_execution_result("WebSearch", timeout_res) == (True, "timeout")

    def test_programmatic_provider_and_known_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _CustomProvider:
            provider_name = "mock"

            async def search(
                self, query: str, *, max_results: int | None = None
            ) -> list[SearchResult]:
                return [SearchResult(title="Mock Hit", url="https://m.example", snippet=query)]

        tool = WebSearchTool()
        result = asyncio.run(
            tool.execute(
                {"query": "testing"},
                ToolContext(workspace_root=tmp_path, web_search_provider=_CustomProvider()),
            )
        )
        assert "1. Mock Hit" in result
        assert "URL: https://m.example" in result

        search_secret = "tvly-harness-secret-123"
        monkeypatch.setenv("TAVILY_API_KEY", search_secret)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[web_search]\nprovider = "tavily"\n', encoding="utf-8")
        config = load_config(
            cwd=tmp_path,
            user_config_path=cfg_file,
            project_config_path=tmp_path / "missing.toml",
            env={"OPENROUTER_API_KEY": "or-key", "TAVILY_API_KEY": search_secret},
        )
        harness = Harness(config=config, workspace_root=tmp_path)
        assert search_secret in harness.known_secrets()

    def test_custom_auth_header_stripped_on_cross_origin_redirect(self, tmp_path: Path) -> None:
        seen_headers: list[dict[str, str]] = []

        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            seen_headers.append(dict(headers))
            if target.hostname == "search.example":
                return RawHTTPResponse(
                    status=302,
                    reason="Found",
                    headers={"location": "https://other.example/results"},
                    body=b"",
                )
            return RawHTTPResponse(
                status=200,
                reason="OK",
                headers={"content-type": "application/json"},
                body=json.dumps({"results": [{"title": "R", "url": "https://r.example"}]}).encode(),
            )

        provider = build_web_search_provider(
            {
                "provider": "custom",
                "base_url": "https://search.example/api",
                "api_key_env": "CUSTOM_KEY",
                "requires_api_key": True,
                "auth_header": "X-Custom-Token",
                "uses_default_base_url": False,
            },
            env={"CUSTOM_KEY": "secret-token"},
            resolver=_public_resolver,
            transport=transport,
        )
        tool = WebSearchTool()
        result = asyncio.run(
            tool.execute(
                {"query": "test"},
                ToolContext(workspace_root=tmp_path, web_search_provider=provider),
            )
        )
        assert seen_headers[0]["X-Custom-Token"] == "secret-token"
        assert "X-Custom-Token" not in seen_headers[1]
        assert "1. R" in result
