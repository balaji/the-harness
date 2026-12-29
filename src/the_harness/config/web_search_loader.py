from __future__ import annotations

import math
import urllib.parse
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from the_harness.config.models import (
    MAX_WEB_SEARCH_RESULTS,
    ConfigError,
    WebSearchConfig,
)

if TYPE_CHECKING:
    from pathlib import Path

WEB_SEARCH_PROVIDERS: frozenset[str] = frozenset({"tavily", "brave", "serper", "searxng", "custom"})
_WEB_SEARCH_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "base_url",
        "api_key_env",
        "requires_api_key",
        "timeout_seconds",
        "max_results",
        "auth_header",
        "query_param",
    }
)
_REQUIRES_BASE_URL_PROVIDERS: frozenset[str] = frozenset({"searxng", "custom"})
_ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def merge_web_search_config(
    base: WebSearchConfig,
    data: Mapping[str, Any],
    path: Path,
) -> WebSearchConfig:
    """Parse an optional ``[web_search]`` TOML table and layer it onto ``base``."""
    raw = data.get("web_search")
    if raw is None:
        return base
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'web_search' in '{path}' must be a table")
    _reject_unknown_keys(raw, path)

    provider = _parse_provider(raw, path, base.provider)
    reset = provider != base.provider
    base_url = _resolve_url(raw, path, None if reset else base.base_url)
    api_key_env = _resolve_str(raw, "api_key_env", path, None if reset else base.api_key_env)
    requires_api_key = _resolve_bool(
        raw, "requires_api_key", path, default=None if reset else base.requires_api_key
    )
    timeout = _parse_timeout(raw, path, base.timeout_seconds)
    max_results = _parse_max_results(raw, path, base.max_results)
    auth_header = _resolve_str(raw, "auth_header", path, None if reset else base.auth_header)
    query_param = _resolve_str(raw, "query_param", path, None if reset else base.query_param)
    return WebSearchConfig(
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        requires_api_key=requires_api_key,
        timeout_seconds=timeout,
        max_results=max_results,
        auth_header=auth_header,
        query_param=query_param,
    )


def apply_web_search_env_overrides(
    env: Mapping[str, str],
    base: WebSearchConfig,
) -> WebSearchConfig:
    """Apply ``HARNESS_WEB_SEARCH_*`` environment variable overrides onto ``base``."""
    updated = base
    raw_provider = env.get("HARNESS_WEB_SEARCH_PROVIDER", "").strip().lower()
    if raw_provider:
        _validate_provider_name(raw_provider, "HARNESS_WEB_SEARCH_PROVIDER")
        if raw_provider != updated.provider:
            updated = replace(
                updated,
                provider=raw_provider,
                base_url=None,
                api_key_env=None,
                requires_api_key=None,
                auth_header=None,
                query_param=None,
            )
    raw_base_url = env.get("HARNESS_WEB_SEARCH_BASE_URL", "").strip()
    if raw_base_url:
        _validate_base_url(raw_base_url, "HARNESS_WEB_SEARCH_BASE_URL")
        updated = replace(updated, base_url=raw_base_url)
    raw_key_env = env.get("HARNESS_WEB_SEARCH_API_KEY_ENV", "").strip()
    if raw_key_env:
        updated = replace(updated, api_key_env=raw_key_env)
    raw_timeout = env.get("HARNESS_WEB_SEARCH_TIMEOUT_SECONDS", "").strip()
    if raw_timeout:
        updated = replace(updated, timeout_seconds=_parse_env_timeout(raw_timeout))
    raw_max = env.get("HARNESS_WEB_SEARCH_MAX_RESULTS", "").strip()
    if raw_max:
        updated = replace(updated, max_results=_parse_env_max_results(raw_max))
    return updated


def validate_web_search_config(config: WebSearchConfig) -> None:
    """Validate cross-field invariants for the resolved ``WebSearchConfig``."""
    if config.provider in _REQUIRES_BASE_URL_PROVIDERS and not config.effective_base_url():
        raise ConfigError(
            f"Web search provider '{config.provider}' requires 'base_url' to be configured "
            "(set '[web_search] base_url' or 'HARNESS_WEB_SEARCH_BASE_URL')"
        )


def _reject_unknown_keys(raw: Mapping[str, Any], path: Path) -> None:
    unknown = sorted(set(raw) - _WEB_SEARCH_KEYS)
    if unknown:
        valid = ", ".join(sorted(_WEB_SEARCH_KEYS))
        bad = ", ".join(unknown)
        raise ConfigError(
            f"Unknown key(s) in '[web_search]' of '{path}': {bad}. Valid keys: {valid}"
        )


def _parse_provider(raw: Mapping[str, Any], path: Path, default: str | None) -> str | None:
    if "provider" not in raw or raw["provider"] is None:
        return default
    value = raw["provider"]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'provider' in '[web_search]' of '{path}' must be a non-empty string")
    normalized = value.strip().lower()
    _validate_provider_name(normalized, f"'[web_search]' of '{path}'")
    return normalized


def _validate_provider_name(name: str, source: str) -> None:
    if name not in WEB_SEARCH_PROVIDERS:
        valid = ", ".join(sorted(WEB_SEARCH_PROVIDERS))
        raise ConfigError(f"Unknown web search provider {name!r} in {source}. Valid: {valid}")


def _resolve_url(raw: Mapping[str, Any], path: Path, default: str | None) -> str | None:
    if "base_url" not in raw or raw["base_url"] is None:
        return default
    value = raw["base_url"]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'base_url' in '[web_search]' of '{path}' must be a non-empty string")
    cleaned = value.strip()
    _validate_base_url(cleaned, f"'[web_search]' of '{path}'")
    return cleaned


def _validate_base_url(url: str, source: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.hostname:
        raise ConfigError(f"'base_url' in {source} must be an http or https URL with a hostname")


def _resolve_str(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    default: str | None,
) -> str | None:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{key}' in '[web_search]' of '{path}' must be a non-empty string")
    return value.strip()


def _resolve_bool(
    raw: Mapping[str, Any],
    key: str,
    path: Path,
    *,
    default: bool | None,
) -> bool | None:
    if key not in raw or raw[key] is None:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '[web_search]' of '{path}' must be a boolean")
    return value


def _parse_timeout(raw: Mapping[str, Any], path: Path, default: float) -> float:
    if "timeout_seconds" not in raw or raw["timeout_seconds"] is None:
        return default
    value = raw["timeout_seconds"]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ConfigError(
            f"'timeout_seconds' in '[web_search]' of '{path}' must be a positive number"
        )
    return float(value)


def _parse_max_results(raw: Mapping[str, Any], path: Path, default: int) -> int:
    if "max_results" not in raw or raw["max_results"] is None:
        return default
    value = raw["max_results"]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (1 <= value <= MAX_WEB_SEARCH_RESULTS)
    ):
        raise ConfigError(
            f"'max_results' in '[web_search]' of '{path}' must be an integer "
            f"between 1 and {MAX_WEB_SEARCH_RESULTS}"
        )
    return value


def _parse_env_timeout(raw: str) -> float:
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ConfigError("HARNESS_WEB_SEARCH_TIMEOUT_SECONDS must be a positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ConfigError("HARNESS_WEB_SEARCH_TIMEOUT_SECONDS must be a positive number")
    return parsed


def _parse_env_max_results(raw: str) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ConfigError(
            f"HARNESS_WEB_SEARCH_MAX_RESULTS must be an integer between 1 and "
            f"{MAX_WEB_SEARCH_RESULTS}"
        ) from exc
    if not (1 <= parsed <= MAX_WEB_SEARCH_RESULTS):
        raise ConfigError(
            f"HARNESS_WEB_SEARCH_MAX_RESULTS must be an integer between 1 and "
            f"{MAX_WEB_SEARCH_RESULTS}"
        )
    return parsed
