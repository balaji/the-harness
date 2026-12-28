from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import urllib.error
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from the_harness.config.defaults import DEFAULT_PROVIDERS
from the_harness.config.models import DEFAULT_CATALOG_TTL_SECONDS, ModelSpec, ProviderProfile
from the_harness.config.models_dev_catalog import (
    build_models_dev_sources,
    catalog_source_names_for_providers,
    map_catalog_models_for_providers,
)

if TYPE_CHECKING:
    from the_harness.config.models import Config

DEFAULT_CATALOG_CACHE_SUBDIR = Path(".cache") / "the-harness"
DEFAULT_CATALOG_SOURCES: tuple[str, ...] = catalog_source_names_for_providers(DEFAULT_PROVIDERS)

_CACHE_SCHEMA_VERSION = 2
_SAFE_SOURCE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

logger = logging.getLogger(__name__)


class ModelCatalogSource(Protocol):
    """Protocol for pluggable dynamic model metadata catalog sources."""

    name: str

    def fetch(self) -> dict[str, ModelSpec]:
        """Fetch model metadata keyed by ``provider:model_id``."""
        ...


class ModelCatalogCache:
    """Disk-backed JSON cache with TTL expiry and offline stale-cache fallback."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        ttl_seconds: int = DEFAULT_CATALOG_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cache_dir = (
            cache_dir.expanduser() if cache_dir is not None else _resolve_default_cache_dir()
        )
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    def cache_path(self, source_name: str) -> Path:
        """Return the cache file path for ``source_name``."""
        _validate_source_name(source_name)
        return self._cache_dir / f"{source_name}.json"

    def read(self, source_name: str) -> tuple[dict[str, ModelSpec], bool]:
        """Return ``(models, is_fresh)`` from disk cache, or ``({}, False)`` if unavailable."""
        path = self.cache_path(source_name)
        if not path.is_file():
            return {}, False
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Failed to read model catalog cache %s: %s", path, exc)
            return {}, False
        if not isinstance(raw, Mapping) or raw.get("version") != _CACHE_SCHEMA_VERSION:
            logger.warning("Ignoring invalid model catalog cache schema in %s", path)
            return {}, False
        raw_models = raw.get("models")
        if not isinstance(raw_models, Mapping):
            return {}, False
        models = _deserialize_models_map(raw_models)
        return models, self._is_fresh(raw.get("fetched_at"))

    def write(self, source_name: str, models: Mapping[str, ModelSpec]) -> None:
        """Atomically persist ``models`` for ``source_name`` to disk."""
        path = self.cache_path(source_name)
        payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "source": source_name,
            "fetched_at": self._clock(),
            "models": {key: _serialize_model_spec(spec) for key, spec in sorted(models.items())},
        }
        tmp_path: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=path.parent, prefix=f".{source_name}-", suffix=".tmp"
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            tmp_path.replace(path)
        except OSError as exc:
            logger.warning("Failed to write model catalog cache %s: %s", path, exc)
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def load_models(
        self,
        source: ModelCatalogSource,
        *,
        refresh: bool = False,
    ) -> dict[str, ModelSpec]:
        """Load models from cache, optionally refreshing when missing or expired."""
        cached, is_fresh = self.read(source.name)
        if not refresh or (cached and is_fresh):
            return cached
        try:
            fetched = source.fetch()
        except (
            OSError,
            TypeError,
            ValueError,
            http.client.HTTPException,
            urllib.error.URLError,
        ) as exc:
            logger.warning(
                "Failed to fetch model catalog '%s'; using cached fallback: %s",
                source.name,
                exc,
            )
            return cached
        self.write(source.name, fetched)
        return fetched

    def _is_fresh(self, fetched_at: Any) -> bool:
        if isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float)):
            return False
        age = self._clock() - float(fetched_at)
        return 0 <= age < self._ttl_seconds


def default_catalog_cache_dir() -> Path:
    """Return the default local model catalog cache directory."""
    return Path.home() / DEFAULT_CATALOG_CACHE_SUBDIR


def load_cached_catalog_models(
    *,
    cache_dir: Path | None = None,
    source_names: Sequence[str] | None = None,
    providers: Mapping[str, ProviderProfile] | None = None,
    ttl_seconds: int = DEFAULT_CATALOG_TTL_SECONDS,
    clock: Callable[[], float] = time.time,
) -> dict[str, ModelSpec]:
    """Read locally cached catalog metadata without performing any network calls."""
    cache = ModelCatalogCache(cache_dir=cache_dir, ttl_seconds=ttl_seconds, clock=clock)
    active_names: Sequence[str] = (
        source_names
        if source_names is not None
        else (
            catalog_source_names_for_providers(providers)
            if providers is not None
            else DEFAULT_CATALOG_SOURCES
        )
    )
    merged: dict[str, ModelSpec] = {}
    for name in active_names:
        cached, _is_fresh = cache.read(name)
        merged.update(cached)
    if providers is not None:
        return map_catalog_models_for_providers(merged, providers)
    return merged


def refresh_model_catalog(
    sources: Sequence[ModelCatalogSource] | None = None,
    *,
    providers: Mapping[str, ProviderProfile] | None = None,
    cache_dir: Path | None = None,
    ttl_seconds: int = DEFAULT_CATALOG_TTL_SECONDS,
    clock: Callable[[], float] = time.time,
) -> dict[str, ModelSpec]:
    """Refresh stale or missing catalog cache entries with offline fallback."""
    cache = ModelCatalogCache(cache_dir=cache_dir, ttl_seconds=ttl_seconds, clock=clock)
    active_sources: Sequence[ModelCatalogSource] = (
        sources
        if sources is not None
        else build_models_dev_sources(providers if providers is not None else DEFAULT_PROVIDERS)
    )
    merged: dict[str, ModelSpec] = {}
    for source in active_sources:
        merged.update(cache.load_models(source, refresh=True))
    return merged


def start_background_catalog_refresh(
    config: Config,
    *,
    cache_dir: Path | None = None,
    sources: Sequence[ModelCatalogSource] | None = None,
    clock: Callable[[], float] = time.time,
    on_refresh: Callable[[dict[str, ModelSpec]], None] | None = None,
) -> threading.Thread | None:
    """Refresh stale model catalogs in a daemon thread without blocking startup."""
    cache = ModelCatalogCache(
        cache_dir=cache_dir,
        ttl_seconds=config.model_catalog_ttl_seconds,
        clock=clock,
    )
    target_providers = config.active_providers()
    active_sources: tuple[ModelCatalogSource, ...] = (
        tuple(sources) if sources is not None else build_models_dev_sources(target_providers)
    )
    stale_sources = [src for src in active_sources if not _has_fresh_cache(cache, src.name)]
    if not stale_sources:
        return None

    def _run() -> None:
        refreshed: dict[str, ModelSpec] = {}
        for src in stale_sources:
            refreshed.update(cache.load_models(src, refresh=True))
        if on_refresh is not None and refreshed:
            on_refresh(map_catalog_models_for_providers(refreshed, target_providers))

    thread = threading.Thread(target=_run, name="model-catalog-refresh", daemon=True)
    thread.start()
    return thread


def _has_fresh_cache(cache: ModelCatalogCache, source_name: str) -> bool:
    cached, is_fresh = cache.read(source_name)
    return bool(cached) and is_fresh


def _resolve_default_cache_dir() -> Path:
    return default_catalog_cache_dir()


def _validate_source_name(source_name: str) -> None:
    if not _SAFE_SOURCE_NAME_RE.match(source_name):
        raise ValueError(f"Invalid catalog source name: {source_name!r}")


def _serialize_model_spec(spec: ModelSpec) -> dict[str, Any]:
    data = asdict(spec)
    data.pop("is_fallback", None)
    data["reasoning_efforts"] = list(spec.reasoning_efforts)
    return data


def _deserialize_models_map(raw_models: Mapping[str, Any]) -> dict[str, ModelSpec]:
    models: dict[str, ModelSpec] = {}
    for key, entry in raw_models.items():
        if not isinstance(key, str):
            continue
        spec = _deserialize_model_spec(entry)
        if spec is not None:
            models[key] = spec
    return models


def _deserialize_model_spec(raw: Any) -> ModelSpec | None:
    if not isinstance(raw, Mapping):
        return None
    model_id, provider = raw.get("id"), raw.get("provider")
    if not all(isinstance(v, str) and v for v in (model_id, provider)):
        return None
    raw_window = raw.get("context_window", 0)
    is_valid_window = not isinstance(raw_window, bool) and isinstance(raw_window, int)
    context_window = raw_window if is_valid_window and raw_window >= 0 else 0
    return ModelSpec(
        id=str(model_id),
        provider=str(provider),
        context_window=context_window,
        input_cost_per_million=_optional_non_negative_float(raw.get("input_cost_per_million")),
        output_cost_per_million=_optional_non_negative_float(raw.get("output_cost_per_million")),
        cache_read_cost_per_million=_optional_non_negative_float(
            raw.get("cache_read_cost_per_million")
        ),
        supports_tools=_optional_bool(raw.get("supports_tools"), default=True),
        supports_vision=_optional_bool(raw.get("supports_vision"), default=False),
        supports_reasoning=_optional_bool(raw.get("supports_reasoning"), default=False),
        reasoning_efforts=_optional_str_tuple(raw.get("reasoning_efforts")),
        default_reasoning_effort=_optional_non_empty_str(raw.get("default_reasoning_effort")),
        reasoning_toggle=_optional_nullable_bool(raw.get("reasoning_toggle")),
        context_safety_reserve=_optional_positive_int(raw.get("context_safety_reserve")),
    )


def _optional_bool(raw: Any, *, default: bool) -> bool:
    return raw if isinstance(raw, bool) else default


def _optional_nullable_bool(raw: Any) -> bool | None:
    return raw if isinstance(raw, bool) else None


def _optional_non_empty_str(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip().lower()
    return stripped or None


def _optional_str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(s for item in raw if isinstance(item, str) and (s := item.strip().lower()))


def _optional_non_negative_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) and value >= 0 else None


def _optional_positive_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw if raw > 0 else None
