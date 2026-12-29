from __future__ import annotations

import asyncio
import json
import os
import urllib.parse
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from the_harness.tools._web_http import (
    HTTPResponseData,
    Resolver,
    Transport,
    WebRequestError,
    WebTimeoutError,
    fetch_url,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_SEARCH_TIMEOUT_SECONDS = 15.0
DEFAULT_SEARCH_MAX_RESULTS = 5


class WebSearchUnavailableError(Exception):
    """Raised when a search provider cannot run due to missing configuration or API key."""


@dataclass(frozen=True)
class SearchResult:
    """Normalized web search hit returned by any provider."""

    title: str
    url: str
    snippet: str


class WebSearchProvider(Protocol):
    """Pluggable provider interface for ``WebSearchTool``."""

    provider_name: str

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchResult]:
        """Run a web search query and return normalized results."""
        ...


class HTTPWebSearchProvider:
    """HTTP-backed search provider supporting Tavily, Brave, Serper, SearXNG, and custom APIs."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        provider: str,
        base_url: str,
        api_key_env: str | None = None,
        requires_api_key: bool = False,
        timeout_seconds: float = DEFAULT_SEARCH_TIMEOUT_SECONDS,
        max_results: int = DEFAULT_SEARCH_MAX_RESULTS,
        auth_header: str | None = None,
        query_param: str | None = None,
        allow_private: bool = False,
        env: Mapping[str, str] | None = None,
        resolver: Resolver | None = None,
        transport: Transport | None = None,
    ) -> None:
        self.provider_name = provider
        self._base_url = base_url
        self._api_key_env = api_key_env
        self._requires_api_key = requires_api_key
        self._timeout_seconds = timeout_seconds
        self._max_results = max_results
        self._auth_header = auth_header
        self._query_param = query_param or "q"
        self._allow_private = allow_private
        self._env = env
        self._resolver = resolver
        self._transport = transport

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchResult]:
        """Execute ``query`` against the configured HTTP search backend."""
        api_key = self._resolve_api_key()
        limit = max_results if max_results is not None else self._max_results
        url, method, headers, body = self._build_request(query, limit, api_key)
        sensitive_headers = (self._auth_header,) if self._auth_header else None
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    fetch_url,
                    url,
                    method=method,
                    headers=headers,
                    body=body,
                    timeout=self._timeout_seconds,
                    allow_private=self._allow_private,
                    sensitive_headers=sensitive_headers,
                    resolver=self._resolver,
                    transport=self._transport,
                ),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            raise WebTimeoutError("request timed out") from exc
        except WebRequestError as exc:
            raise type(exc)(_scrub_secret(str(exc), api_key)) from exc
        if response.status >= 400:
            reason = f" {response.reason}" if response.reason else ""
            msg = f"HTTP {response.status}{reason} from {self.provider_name}"
            raise WebRequestError(_scrub_secret(msg, api_key))
        return _parse_response(self.provider_name, response, limit)

    def _resolve_api_key(self) -> str | None:
        source = os.environ if self._env is None else self._env
        if self._api_key_env:
            value = source.get(self._api_key_env, "").strip()
            if value:
                return value
        if not self._requires_api_key:
            return None
        if not self._api_key_env:
            raise WebSearchUnavailableError(
                f"provider '{self.provider_name}' requires an API key, but 'api_key_env' is not set"
            )
        raise WebSearchUnavailableError(
            f"missing API key for provider '{self.provider_name}' "
            f"(set environment variable '{self._api_key_env}')"
        )

    def _build_request(
        self,
        query: str,
        limit: int,
        api_key: str | None,
    ) -> tuple[str, str, dict[str, str], bytes | None]:
        if self.provider_name == "tavily":
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = json.dumps({"query": query, "max_results": limit}).encode("utf-8")
            return self._base_url, "POST", headers, body

        if self.provider_name == "brave":
            url = _append_query(self._base_url, {"q": query, "count": str(limit)})
            headers = {"Accept": "application/json"}
            if api_key:
                headers["X-Subscription-Token"] = api_key
            return url, "GET", headers, None

        if self.provider_name == "serper":
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if api_key:
                headers["X-API-KEY"] = api_key
            body = json.dumps({"q": query, "num": limit}).encode("utf-8")
            return self._base_url, "POST", headers, body

        if self.provider_name == "searxng":
            endpoint = _normalize_searxng_url(self._base_url)
            url = _append_query(endpoint, {"q": query, "format": "json"})
            headers = {"Accept": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            return url, "GET", headers, None

        url = _append_query(self._base_url, {self._query_param: query, "limit": str(limit)})
        headers = {"Accept": "application/json"}
        if api_key:
            _apply_custom_auth(headers, self._auth_header, api_key)
        return url, "GET", headers, None


def build_web_search_provider(
    settings: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    resolver: Resolver | None = None,
    transport: Transport | None = None,
) -> WebSearchProvider | None:
    """Build an ``HTTPWebSearchProvider`` from a config settings mapping, or ``None``."""
    provider = settings.get("provider")
    base_url = settings.get("base_url")
    if not isinstance(provider, str) or not provider.strip():
        return None
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    normalized = provider.strip().lower()
    uses_default_url = bool(settings.get("uses_default_base_url", False))
    allow_private = normalized in {"searxng", "custom"} or not uses_default_url
    return HTTPWebSearchProvider(
        provider=normalized,
        base_url=base_url.strip(),
        api_key_env=settings.get("api_key_env"),
        requires_api_key=bool(settings.get("requires_api_key", False)),
        timeout_seconds=float(settings.get("timeout_seconds", DEFAULT_SEARCH_TIMEOUT_SECONDS)),
        max_results=int(settings.get("max_results", DEFAULT_SEARCH_MAX_RESULTS)),
        auth_header=settings.get("auth_header"),
        query_param=settings.get("query_param"),
        allow_private=allow_private,
        env=env,
        resolver=resolver,
        transport=transport,
    )


def _normalize_searxng_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.path in {"", "/"}:
        return urllib.parse.urlunsplit(parsed._replace(path="/search"))
    return base_url


def _append_query(url: str, params: Mapping[str, str]) -> str:
    parsed = urllib.parse.urlsplit(url)
    existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    merged = existing + list(params.items())
    return urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(merged)))


def _apply_custom_auth(headers: dict[str, str], auth_header: str | None, api_key: str) -> None:
    if not auth_header or auth_header.lower() == "authorization":
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        headers[auth_header] = api_key


def _parse_response(provider: str, response: HTTPResponseData, limit: int) -> list[SearchResult]:
    try:
        payload = json.loads(response.body.decode(response.charset, errors="replace"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WebRequestError(f"invalid JSON response from {provider}: {exc}") from exc

    raw_items = _extract_items(provider, payload)
    results: list[SearchResult] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = _first_str(item, ("url", "link"))
        if not url:
            continue
        title = _first_str(item, ("title",)) or url
        snippet = _first_str(item, ("snippet", "content", "description"))
        results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= limit:
            break
    return results


def _extract_items(provider: str, payload: Any) -> list[Any]:
    if provider == "brave" and isinstance(payload, dict):
        web = payload.get("web")
        items = web.get("results") if isinstance(web, dict) else None
        return items if isinstance(items, list) else []
    if provider == "serper" and isinstance(payload, dict):
        items = payload.get("organic")
        return items if isinstance(items, list) else []
    if isinstance(payload, dict):
        for key in ("results", "items"):
            items = payload.get(key)
            if isinstance(items, list):
                return items
        return []
    return payload if isinstance(payload, list) else []


def _first_str(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    return ""


def _scrub_secret(text: str, secret: str | None) -> str:
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text
