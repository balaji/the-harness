import tomllib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.config.models import ConfigError, ModelSpec, ProviderProfile

if TYPE_CHECKING:
    from pathlib import Path

_FORBIDDEN_SECRET_KEYS = frozenset({"api_key"})


def read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file and return its root table, or an empty dict if missing."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid TOML config '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid TOML config '{path}': root must be a table")
    return data


def reject_embedded_secrets(data: Mapping[str, Any], path: Path) -> None:
    """Reject TOML configs that embed raw API keys instead of env var names."""
    if any(key in data for key in _FORBIDDEN_SECRET_KEYS):
        raise ConfigError(
            f"Config '{path}' must not define 'api_key'; specify 'api_key_env' instead"
        )
    raw_providers = data.get("providers")
    if not isinstance(raw_providers, Mapping):
        return
    for name, raw in raw_providers.items():
        if isinstance(raw, Mapping) and any(key in raw for key in _FORBIDDEN_SECRET_KEYS):
            raise ConfigError(
                f"Provider '{name}' in '{path}' must not define 'api_key'; "
                "specify 'api_key_env' instead"
            )


def merge_providers(providers: dict[str, ProviderProfile], raw_providers: Any, path: Path) -> None:
    """Merge provider profile definitions from a TOML table into ``providers``."""
    if raw_providers is None:
        return
    if not isinstance(raw_providers, Mapping):
        raise ConfigError(f"'providers' in '{path}' must be a table")
    for name, raw in raw_providers.items():
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Provider '{name}' in '{path}' must be a table")
        providers[name] = _build_provider(name, raw, providers.get(name), path)


def merge_models(models: dict[str, ModelSpec], raw_models: Any, path: Path) -> set[str]:
    """Merge model metadata definitions from a TOML table into ``models``."""
    updated_keys: set[str] = set()
    if raw_models is None:
        return updated_keys
    if not isinstance(raw_models, Mapping):
        raise ConfigError(f"'models' in '{path}' must be a table")
    for key, raw in raw_models.items():
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Model '{key}' in '{path}' must be a table")
        existing = _find_existing_model(models, key, raw, path)
        spec = _build_model(key, raw, existing, path)
        canonical_key = f"{spec.provider}:{spec.id}"
        models[canonical_key] = spec
        if key != canonical_key:
            models.pop(key, None)
        updated_keys.add(canonical_key)
    return updated_keys


def optional_str(data: Mapping[str, Any], key: str, path: Path) -> str | None:
    """Read an optional non-empty string field from a TOML mapping."""
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not isinstance(value, str):
        raise ConfigError(f"'{key}' in '{path}' must be a string")
    return value.strip() or None


def optional_positive_int(data: Mapping[str, Any], key: str, path: Path, default: int) -> int:
    """Read an optional positive integer field from a TOML mapping."""
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{key}' in '{path}' must be a positive integer")
    return value


def optional_positive_int_or_none(
    data: Mapping[str, Any], key: str, path: Path, default: int | None
) -> int | None:
    """Read an optional positive integer field from a TOML mapping, allowing ``None``."""
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{key}' in '{path}' must be a positive integer")
    return value


def _build_provider(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> ProviderProfile:
    base_url = optional_str(raw, "base_url", path) or (existing.base_url if existing else None)
    default_model = optional_str(raw, "default_model", path) or (
        existing.default_model if existing else None
    )
    if not base_url:
        raise ConfigError(f"Provider '{name}' in '{path}' is missing required 'base_url'")
    if not default_model:
        raise ConfigError(f"Provider '{name}' in '{path}' is missing required 'default_model'")
    api_key_env = (
        optional_str(raw, "api_key_env", path)
        if "api_key_env" in raw
        else (existing.api_key_env if existing else None)
    )
    requires_api_key = _optional_bool(
        raw, "requires_api_key", path, default=existing.requires_api_key if existing else True
    )
    return ProviderProfile(
        name=name,
        base_url=base_url,
        default_model=default_model,
        api_key_env=api_key_env,
        requires_api_key=requires_api_key,
    )


def _build_model(
    key: str, raw: Mapping[str, Any], existing: ModelSpec | None, path: Path
) -> ModelSpec:
    provider, model_id = _split_model_key(key, raw, existing, path)
    context_window = optional_positive_int(
        raw, "context_window", path, existing.context_window if existing else 128_000
    )
    context_safety_reserve = optional_positive_int_or_none(
        raw,
        "context_safety_reserve",
        path,
        existing.context_safety_reserve if existing else None,
    )
    if context_safety_reserve is not None and context_safety_reserve >= context_window:
        raise ConfigError(
            f"Model '{key}' in '{path}': 'context_safety_reserve' ({context_safety_reserve}) "
            f"must be less than 'context_window' ({context_window})"
        )
    return ModelSpec(
        id=model_id,
        provider=provider,
        context_window=context_window,
        input_cost_per_million=_optional_float(
            raw,
            "input_cost_per_million",
            path,
            existing.input_cost_per_million if existing else None,
        ),
        output_cost_per_million=_optional_float(
            raw,
            "output_cost_per_million",
            path,
            existing.output_cost_per_million if existing else None,
        ),
        cache_read_cost_per_million=_optional_float(
            raw,
            "cache_read_cost_per_million",
            path,
            existing.cache_read_cost_per_million if existing else None,
        ),
        supports_tools=_optional_bool(
            raw, "supports_tools", path, default=existing.supports_tools if existing else True
        ),
        supports_vision=_optional_bool(
            raw, "supports_vision", path, default=existing.supports_vision if existing else False
        ),
        supports_reasoning=_optional_bool(
            raw,
            "supports_reasoning",
            path,
            default=existing.supports_reasoning if existing else False,
        ),
        context_safety_reserve=context_safety_reserve,
    )


def _find_existing_model(
    models: Mapping[str, ModelSpec],
    key: str,
    raw: Mapping[str, Any],
    path: Path,
) -> ModelSpec | None:
    if key in models:
        return models[key]
    provider, model_id = _split_model_key(key, raw, None, path)
    return models.get(f"{provider}:{model_id}")


def _split_model_key(
    key: str, raw: Mapping[str, Any], existing: ModelSpec | None, path: Path
) -> tuple[str, str]:
    default_provider = existing.provider if existing else ""
    default_id = existing.id if existing else key
    if ":" in key:
        key_provider, key_id = key.split(":", 1)
        default_provider = default_provider or key_provider
        default_id = existing.id if existing else key_id
    provider = optional_str(raw, "provider", path) or default_provider
    model_id = optional_str(raw, "id", path) or default_id
    if not provider:
        raise ConfigError(
            f"Model '{key}' in '{path}' must specify 'provider' or use 'provider:model_id' key"
        )
    return provider, model_id


def _optional_bool(data: Mapping[str, Any], key: str, path: Path, *, default: bool) -> bool:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '{path}' must be a boolean")
    return value


def _optional_float(
    data: Mapping[str, Any], key: str, path: Path, default: float | None
) -> float | None:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"'{key}' in '{path}' must be a non-negative number")
    return float(value)
