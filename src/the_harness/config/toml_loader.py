import shlex
import tomllib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.config.models import ConfigError, PermissionRules, ProviderProfile

if TYPE_CHECKING:
    from pathlib import Path

_FORBIDDEN_SECRET_KEYS = frozenset({"api_key"})
_PERMISSION_RULE_KEYS = frozenset({"allow_commands", "deny_commands", "allow_paths", "deny_paths"})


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
    raw_web_search = data.get("web_search")
    if isinstance(raw_web_search, Mapping) and any(
        key in raw_web_search for key in _FORBIDDEN_SECRET_KEYS
    ):
        raise ConfigError(
            f"'[web_search]' in '{path}' must not define 'api_key'; specify 'api_key_env' instead"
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


def reject_models_table(data: Mapping[str, Any], path: Path) -> None:
    """Reject deprecated ``[models]`` TOML tables in favor of ``models.dev`` metadata."""
    if "models" in data:
        raise ConfigError(
            f"Config '{path}' must not define '[models]' tables; model metadata is loaded "
            "from the models.dev catalog (use 'models = [...]' under '[providers.<name>]' "
            "to narrow /model listings)"
        )


def merge_providers(
    providers: dict[str, ProviderProfile], raw_providers: Any, path: Path
) -> set[str]:
    """Merge provider profile definitions from a TOML table and return declared names."""
    declared: set[str] = set()
    if raw_providers is None:
        return declared
    if not isinstance(raw_providers, Mapping):
        raise ConfigError(f"'providers' in '{path}' must be a table")
    for name, raw in raw_providers.items():
        if not isinstance(raw, Mapping):
            raise ConfigError(f"Provider '{name}' in '{path}' must be a table")
        providers[name] = _build_provider(name, raw, providers.get(name), path)
        declared.add(name)
    return declared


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


def parse_permission_rules(data: Mapping[str, Any], path: Path) -> PermissionRules:
    """Parse the optional ``[permissions]`` table into validated rules."""
    raw = data.get("permissions")
    if raw is None:
        return PermissionRules()
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'permissions' in '{path}' must be a table")
    unknown = sorted(set(raw) - _PERMISSION_RULE_KEYS)
    if unknown:
        valid = ", ".join(sorted(_PERMISSION_RULE_KEYS))
        bad = ", ".join(unknown)
        raise ConfigError(
            f"Unknown key(s) in '[permissions]' of '{path}': {bad}. Valid keys: {valid}"
        )
    return PermissionRules(
        allow_commands=_command_rule_list(raw, "allow_commands", path),
        deny_commands=_command_rule_list(raw, "deny_commands", path),
        allow_paths=_rule_list(raw, "allow_paths", path),
        deny_paths=_rule_list(raw, "deny_paths", path),
    )


def _command_rule_list(raw: Mapping[str, Any], key: str, path: Path) -> tuple[str, ...]:
    items = _rule_list(raw, key, path)
    for item in items:
        try:
            tokens = shlex.split(item)
        except ValueError as exc:
            raise ConfigError(
                f"Invalid command rule {item!r} in '{key}' of '[permissions]' in '{path}': {exc}"
            ) from exc
        if not tokens:
            raise ConfigError(
                f"'{key}' in '[permissions]' of '{path}' must be a list of non-empty strings"
            )
    return items


def _rule_list(raw: Mapping[str, Any], key: str, path: Path) -> tuple[str, ...]:
    if key not in raw or raw[key] is None:
        return ()
    value = raw[key]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigError(
            f"'{key}' in '[permissions]' of '{path}' must be a list of non-empty strings"
        )
    return tuple(item.strip() for item in value)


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
    catalog_provider = _parse_catalog_provider(name, raw, existing, path)
    models = _parse_provider_models(name, raw, existing, path)
    return ProviderProfile(
        name=name,
        base_url=base_url,
        default_model=default_model,
        api_key_env=api_key_env,
        requires_api_key=requires_api_key,
        catalog_provider=catalog_provider,
        models=models,
    )


def _parse_catalog_provider(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> str | None:
    if "catalog_provider" not in raw:
        return existing.catalog_provider if existing else None
    value = raw["catalog_provider"]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"Provider '{name}' in '{path}': 'catalog_provider' must be a non-empty string"
        )
    return value.strip()


def _parse_provider_models(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> tuple[str, ...]:
    if "models" not in raw:
        return existing.models if existing else ()
    value = raw["models"]
    if not isinstance(value, list):
        raise ConfigError(
            f"Provider '{name}' in '{path}': 'models' must be a list of non-empty strings"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"Provider '{name}' in '{path}': 'models' must be a list of non-empty strings"
            )
        cleaned.append(item.strip())
    return tuple(dict.fromkeys(cleaned))


def _optional_bool(data: Mapping[str, Any], key: str, path: Path, *, default: bool) -> bool:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' in '{path}' must be a boolean")
    return value
