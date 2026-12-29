from __future__ import annotations

import gzip
import json
import logging
import math
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from the_harness.config.models import ModelSpec, ProviderProfile

DEFAULT_CATALOG_FETCH_TIMEOUT_SECONDS = 15.0
DEFAULT_CATALOG_USER_AGENT = "the-harness/0.1"
DEFAULT_MODELS_DEV_PROVIDER_URL = "https://models.dev/experimental/v2.0/providers/{provider}.json"
DEFAULT_CATALOG_PROVIDER_MAP: dict[str, str] = {"gemini": "google"}

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_LOCAL_PROVIDERS_WITHOUT_CATALOG = frozenset({"ollama"})

logger = logging.getLogger(__name__)


class ModelsDevCatalogSource:
    """Catalog source backed by a ``models.dev`` v2 per-provider shard endpoint."""

    name: str
    catalog_provider: str

    def __init__(
        self,
        catalog_provider: str,
        *,
        url_template: str = DEFAULT_MODELS_DEV_PROVIDER_URL,
        timeout_seconds: float = DEFAULT_CATALOG_FETCH_TIMEOUT_SECONDS,
        name: str | None = None,
    ) -> None:
        self.catalog_provider = catalog_provider
        self.name = name or catalog_source_name(catalog_provider)
        self._url_template = url_template
        self._timeout_seconds = timeout_seconds

    def fetch(self) -> dict[str, ModelSpec]:
        """Fetch and parse chat model metadata for this provider shard."""
        encoded = urllib.parse.quote(self.catalog_provider, safe="")
        url = self._url_template.format(provider=encoded)
        try:
            payload = _fetch_json(url, self._timeout_seconds)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                logger.debug(
                    "models.dev provider shard '%s' returned 404; treating as empty",
                    self.catalog_provider,
                )
                return {}
            raise
        return parse_models_dev_provider_shard(payload, provider=self.catalog_provider)


def catalog_source_name(catalog_provider: str) -> str:
    """Return the disk cache source name for a ``models.dev`` provider shard."""
    return f"models_dev_{catalog_provider}"


def resolve_catalog_provider(profile: ProviderProfile) -> str | None:
    """Return the ``models.dev`` provider ID for ``profile``, or ``None`` if local/unmapped."""
    if profile.catalog_provider:
        return profile.catalog_provider
    if profile.transport != "openai_compat":
        return None
    if profile.name in DEFAULT_CATALOG_PROVIDER_MAP:
        return DEFAULT_CATALOG_PROVIDER_MAP[profile.name]
    if profile.name in _LOCAL_PROVIDERS_WITHOUT_CATALOG:
        return None
    return profile.name


def catalog_source_names_for_providers(
    providers: Mapping[str, ProviderProfile],
) -> tuple[str, ...]:
    """Return sorted unique shard cache source names for configured providers."""
    catalog_ids = {
        catalog_id
        for profile in providers.values()
        if (catalog_id := resolve_catalog_provider(profile)) is not None
    }
    return tuple(catalog_source_name(cid) for cid in sorted(catalog_ids))


def build_models_dev_sources(
    providers: Mapping[str, ProviderProfile],
    *,
    url_template: str = DEFAULT_MODELS_DEV_PROVIDER_URL,
    timeout_seconds: float = DEFAULT_CATALOG_FETCH_TIMEOUT_SECONDS,
) -> tuple[ModelsDevCatalogSource, ...]:
    """Build one ``ModelsDevCatalogSource`` per unique catalog provider in ``providers``."""
    catalog_ids = {
        catalog_id
        for profile in providers.values()
        if (catalog_id := resolve_catalog_provider(profile)) is not None
    }
    return tuple(
        ModelsDevCatalogSource(
            cid,
            url_template=url_template,
            timeout_seconds=timeout_seconds,
        )
        for cid in sorted(catalog_ids)
    )


def parse_models_dev_provider_shard(
    payload: Any,
    *,
    provider: str | None = None,
) -> dict[str, ModelSpec]:
    """Parse a ``models.dev`` v2 provider shard JSON object into chat ``ModelSpec`` entries."""
    if not isinstance(payload, Mapping):
        raise TypeError("models.dev provider shard payload must be a JSON object")
    raw_id = payload.get("id")
    target_provider = provider or (
        raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else ""
    )
    if not target_provider:
        return {}
    raw_models = payload.get("models")
    if not isinstance(raw_models, Mapping):
        return {}
    models: dict[str, ModelSpec] = {}
    for model_key, entry in raw_models.items():
        if not isinstance(model_key, str):
            continue
        spec = _parse_model_entry(model_key, entry, target_provider)
        if spec is not None:
            models[f"{target_provider}:{spec.id}"] = spec
    return models


def map_catalog_models_for_providers(
    catalog_models: Mapping[str, ModelSpec],
    providers: Mapping[str, ProviderProfile],
) -> dict[str, ModelSpec]:
    """Project catalog entries onto configured harness providers using alias mapping."""
    by_provider: dict[str, list[ModelSpec]] = defaultdict(list)
    for spec in catalog_models.values():
        by_provider[spec.provider].append(spec)
    mapped: dict[str, ModelSpec] = {}
    for harness_name, profile in providers.items():
        catalog_id = resolve_catalog_provider(profile)
        if catalog_id is not None:
            for spec in by_provider.get(catalog_id, ()):
                mapped[f"{harness_name}:{spec.id}"] = replace(spec, provider=harness_name)
        if catalog_id != harness_name:
            for spec in by_provider.get(harness_name, ()):
                mapped.setdefault(f"{harness_name}:{spec.id}", replace(spec, provider=harness_name))
    return mapped


def _fetch_json(url: str, timeout_seconds: float) -> Any:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_URL_SCHEMES:
        raise ValueError(f"Unsupported catalog URL scheme: {parsed.scheme!r}")
    request = urllib.request.Request(  # noqa: S310
        url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "User-Agent": DEFAULT_CATALOG_USER_AGENT,
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
        raw = response.read()
        headers = getattr(response, "headers", None)
        encoding = headers.get("Content-Encoding", "") if headers is not None else ""
    if encoding.strip().lower() == "gzip" or raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _parse_model_entry(model_key: str, entry: Any, provider: str) -> ModelSpec | None:
    if not isinstance(entry, Mapping):
        return None
    model_type = entry.get("type")
    if model_type is not None and model_type != "chat":
        return None
    raw_id = entry.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        model_id = raw_id.strip()
    elif model_key.strip():
        model_id = model_key.strip()
    else:
        return None
    input_cost, output_cost, cache_read_cost = _parse_costs(entry.get("cost"))
    supports_tools = _parse_tools_capability(entry)
    (
        supports_reasoning,
        reasoning_efforts,
        default_reasoning_effort,
        reasoning_toggle,
    ) = _parse_reasoning_capability(entry)
    return ModelSpec(
        id=model_id,
        provider=provider,
        context_window=_parse_context_window(entry),
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
        cache_read_cost_per_million=cache_read_cost,
        supports_tools=supports_tools,
        supports_vision=_parse_vision_support(entry),
        supports_reasoning=supports_reasoning,
        reasoning_efforts=reasoning_efforts,
        default_reasoning_effort=default_reasoning_effort,
        reasoning_toggle=reasoning_toggle,
    )


def _parse_costs(raw_cost: Any) -> tuple[float | None, float | None, float | None]:
    if not isinstance(raw_cost, Mapping):
        return (None, None, None)
    text_cost = raw_cost.get("text")
    if isinstance(text_cost, Mapping):
        inp = text_cost.get("input")
        out = text_cost.get("output")
        inp_price = (
            _parse_non_negative_float(inp.get("price")) if isinstance(inp, Mapping) else None
        )
        out_price = (
            _parse_non_negative_float(out.get("price")) if isinstance(out, Mapping) else None
        )
        cache_read = _parse_cache_read_cost(inp.get("cache")) if isinstance(inp, Mapping) else None
        return (inp_price, out_price, cache_read)
    return (
        _parse_non_negative_float(raw_cost.get("input")),
        _parse_non_negative_float(raw_cost.get("output")),
        _parse_non_negative_float(raw_cost.get("cache_read")),
    )


def _parse_cache_read_cost(raw_cache: Any) -> float | None:
    if not isinstance(raw_cache, Mapping):
        return None
    direct = _parse_non_negative_float(raw_cache.get("read"))
    if direct is not None:
        return direct
    explicit = raw_cache.get("explicit")
    if isinstance(explicit, Mapping):
        return _parse_non_negative_float(explicit.get("read"))
    return None


def _parse_tools_capability(entry: Mapping[str, Any]) -> bool:
    caps = entry.get("capabilities")
    caps_map = caps if isinstance(caps, Mapping) else {}
    tools_flag = _nested_supported(caps_map.get("tools"))
    if tools_flag is not None:
        return tools_flag
    raw_tools = entry.get("tool_call")
    return raw_tools if isinstance(raw_tools, bool) else True


def _parse_reasoning_capability(
    entry: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...], str | None, bool | None]:
    caps = entry.get("capabilities")
    caps_map = caps if isinstance(caps, Mapping) else {}
    raw_reasoning = caps_map.get("reasoning")
    reasoning_map = raw_reasoning if isinstance(raw_reasoning, Mapping) else None
    supported = _nested_supported(reasoning_map)
    if supported is None:
        legacy = entry.get("reasoning")
        supported = legacy if isinstance(legacy, bool) else False
    if not supported or reasoning_map is None:
        return (supported, (), None, None)
    efforts = _parse_reasoning_efforts(reasoning_map.get("effort"))
    default_effort = _parse_default_reasoning_effort(reasoning_map.get("default"))
    raw_toggle = reasoning_map.get("toggle")
    toggle = raw_toggle if isinstance(raw_toggle, bool) else None
    return (True, efforts, default_effort, toggle)


def _parse_reasoning_efforts(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    seen: set[str] = set()
    parsed: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        level = item.strip().lower()
        if level and level not in seen:
            seen.add(level)
            parsed.append(level)
    return tuple(parsed)


def _parse_default_reasoning_effort(raw: Any) -> str | None:
    if not isinstance(raw, Mapping) or raw.get("type") != "effort":
        return None
    value = raw.get("value")
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized or None


def _nested_supported(raw: Any) -> bool | None:
    if isinstance(raw, Mapping):
        value = raw.get("supported")
        if isinstance(value, bool):
            return value
    return None


def _parse_non_negative_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) and value >= 0 else None


def _parse_context_window(entry: Mapping[str, Any]) -> int:
    limit = entry.get("limit")
    if not isinstance(limit, Mapping):
        return 0
    raw = limit.get("context")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    if not math.isfinite(raw) or raw <= 0:
        return 0
    return int(raw)


def _parse_vision_support(entry: Mapping[str, Any]) -> bool:
    modalities = entry.get("modalities")
    if not isinstance(modalities, Mapping):
        return False
    inputs = modalities.get("input")
    if not isinstance(inputs, list):
        return False
    return any(
        isinstance(item, str) and (item == "image" or item.startswith("image/")) for item in inputs
    )
