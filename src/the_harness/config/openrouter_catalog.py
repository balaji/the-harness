from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from the_harness.config.models import ModelSpec

DEFAULT_CATALOG_FETCH_TIMEOUT_SECONDS = 5.0
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_TOKENS_PER_MILLION = 1_000_000.0
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})


class OpenRouterCatalogSource:
    """Catalog source backed by OpenRouter's ``GET /api/v1/models`` endpoint."""

    name: str

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_seconds: float = DEFAULT_CATALOG_FETCH_TIMEOUT_SECONDS,
        provider: str = "openrouter",
        name: str = "openrouter",
    ) -> None:
        self.name = name
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds
        self._provider = provider

    def fetch(self) -> dict[str, ModelSpec]:
        """Fetch and parse model metadata from the configured OpenRouter models endpoint."""
        url = f"{self._base_url.rstrip('/')}/models"
        payload = _fetch_json(url, self._timeout_seconds)
        return parse_openrouter_models(payload, provider=self._provider)


def parse_openrouter_models(
    payload: Any,
    *,
    provider: str = "openrouter",
) -> dict[str, ModelSpec]:
    """Parse an OpenRouter ``/api/v1/models`` JSON payload into ``ModelSpec`` entries."""
    if not isinstance(payload, Mapping):
        raise TypeError("OpenRouter models payload must be a JSON object")
    items = payload.get("data")
    if not isinstance(items, list):
        raise TypeError("OpenRouter models payload is missing 'data' list")
    models: dict[str, ModelSpec] = {}
    for entry in items:
        spec = _parse_openrouter_entry(entry, provider)
        if spec is not None:
            models[f"{provider}:{spec.id}"] = spec
    return models


def _fetch_json(url: str, timeout_seconds: float) -> Any:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_URL_SCHEMES:
        raise ValueError(f"Unsupported catalog URL scheme: {parsed.scheme!r}")
    request = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def _parse_openrouter_entry(entry: Any, provider: str) -> ModelSpec | None:
    if not isinstance(entry, Mapping):
        return None
    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    pricing = entry.get("pricing")
    pricing_map = pricing if isinstance(pricing, Mapping) else {}
    supported_params = entry.get("supported_parameters")
    if isinstance(supported_params, list):
        supports_tools = "tools" in supported_params
        supports_reasoning = (
            "reasoning" in supported_params or "include_reasoning" in supported_params
        )
    else:
        supports_tools = True
        supports_reasoning = False
    return ModelSpec(
        id=raw_id.strip(),
        provider=provider,
        context_window=_parse_context_window(entry),
        input_cost_per_million=_parse_per_million(pricing_map.get("prompt")),
        output_cost_per_million=_parse_per_million(pricing_map.get("completion")),
        cache_read_cost_per_million=_parse_per_million(pricing_map.get("input_cache_read")),
        supports_tools=supports_tools,
        supports_vision=_parse_vision_support(entry),
        supports_reasoning=supports_reasoning,
    )


def _parse_per_million(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        per_token = float(raw)
    except TypeError, ValueError:
        return None
    if not math.isfinite(per_token) or per_token < 0:
        return None
    return per_token * _TOKENS_PER_MILLION


def _parse_context_window(entry: Mapping[str, Any]) -> int:
    raw_direct = entry.get("context_length")
    if not isinstance(raw_direct, bool) and isinstance(raw_direct, int) and raw_direct > 0:
        return raw_direct
    top_provider = entry.get("top_provider")
    if isinstance(top_provider, Mapping):
        raw_nested = top_provider.get("context_length")
        if not isinstance(raw_nested, bool) and isinstance(raw_nested, int) and raw_nested > 0:
            return raw_nested
    return 0


def _parse_vision_support(entry: Mapping[str, Any]) -> bool:
    architecture = entry.get("architecture")
    if not isinstance(architecture, Mapping):
        return False
    modalities = architecture.get("input_modalities")
    if isinstance(modalities, list):
        return "image" in modalities
    modality = architecture.get("modality")
    if isinstance(modality, str):
        return "image" in modality.split("->", 1)[0]
    return False
