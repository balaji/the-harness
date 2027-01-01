import shlex
import tomllib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from the_harness.config.models import (
    VALID_TRANSPORTS,
    ConfigError,
    PermissionRules,
    ProviderProfile,
    TransportKind,
)

if TYPE_CHECKING:
    from pathlib import Path

_FORBIDDEN_SECRET_KEYS = frozenset({"api_key"})
_PERMISSION_RULE_KEYS = frozenset(
    {"allow_commands", "deny_commands", "allow_paths", "deny_paths", "allow_tools", "deny_tools"}
)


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


def reject_removed_tables(data: Mapping[str, Any], path: Path) -> None:
    """Reject removed ``[hooks]`` and ``[mcp]`` TOML tables in favor of JSON config files."""
    if "hooks" in data:
        raise ConfigError(
            f"Config '{path}' must not define '[hooks]'; configure hooks in "
            "~/.config/the-harness/hooks.json (user) or .agents/hooks.json (project). "
            "Manage project trust via the startup prompt, "
            "~/.config/the-harness/trusted_workspaces.json, or HARNESS_ALLOW_PROJECT_HOOKS=1 "
            "(toggle hooks with HARNESS_HOOKS_ENABLED)."
        )
    if "mcp" in data:
        raise ConfigError(
            f"Config '{path}' must not define '[mcp]'; configure MCP servers in "
            "~/.config/the-harness/mcp_config.json (user), .agents/mcp_config.json (project), "
            "or .agents/plugins/<name>/mcp_config.json (toggle MCP with HARNESS_MCP_ENABLED)."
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
        allow_tools=_rule_list(raw, "allow_tools", path),
        deny_tools=_rule_list(raw, "deny_tools", path),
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
    transport = _parse_transport(name, raw, existing, path)
    is_cli = transport != "openai_compat"
    base_url = optional_str(raw, "base_url", path) or (existing.base_url if existing else "")
    default_model = optional_str(raw, "default_model", path) or (
        existing.default_model if existing else ("default" if is_cli else "")
    )
    if not is_cli:
        if not base_url:
            raise ConfigError(f"Provider '{name}' in '{path}' is missing required 'base_url'")
        if not default_model:
            raise ConfigError(f"Provider '{name}' in '{path}' is missing required 'default_model'")
    api_key_env = (
        optional_str(raw, "api_key_env", path)
        if "api_key_env" in raw
        else (existing.api_key_env if existing else None)
    )
    default_requires_key = existing.requires_api_key if existing else (not is_cli)
    requires_api_key = _optional_bool(raw, "requires_api_key", path, default=default_requires_key)
    catalog_provider = _parse_catalog_provider(name, raw, existing, path)
    models = _parse_provider_models(name, raw, existing, path)
    command = _parse_command(name, raw, existing, path)
    args = _parse_args(name, raw, existing, path)
    inherit_api_key_env = _optional_bool(
        raw,
        "inherit_api_key_env",
        path,
        default=existing.inherit_api_key_env if existing else False,
    )
    return ProviderProfile(
        name=name,
        base_url=base_url,
        default_model=default_model,
        api_key_env=api_key_env,
        requires_api_key=requires_api_key,
        catalog_provider=catalog_provider,
        models=models,
        transport=transport,
        command=command,
        args=args,
        inherit_api_key_env=inherit_api_key_env,
    )


def _parse_transport(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> TransportKind:
    if "transport" not in raw or raw["transport"] is None:
        return existing.transport if existing else "openai_compat"
    value = raw["transport"]
    if not isinstance(value, str) or value.strip() not in VALID_TRANSPORTS:
        valid = ", ".join(sorted(VALID_TRANSPORTS))
        raise ConfigError(
            f"Provider '{name}' in '{path}': 'transport' must be one of {valid}, got {value!r}"
        )
    return cast("TransportKind", value.strip())


def _parse_command(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> tuple[str, ...] | None:
    if "command" not in raw or raw["command"] is None:
        return existing.command if existing else None
    value = raw["command"]
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ConfigError(
                f"Provider '{name}' in '{path}': 'command' must be a non-empty string or list"
            )
        return (cleaned,)
    if not isinstance(value, list) or not value:
        raise ConfigError(
            f"Provider '{name}' in '{path}': 'command' must be a non-empty string or list"
        )
    cleaned_items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                f"Provider '{name}' in '{path}': 'command' entries must be non-empty strings"
            )
        cleaned_items.append(item.strip())
    return tuple(cleaned_items)


def _parse_args(
    name: str, raw: Mapping[str, Any], existing: ProviderProfile | None, path: Path
) -> tuple[str, ...]:
    if "args" not in raw or raw["args"] is None:
        return existing.args if existing else ()
    value = raw["args"]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"Provider '{name}' in '{path}': 'args' must be a list of strings")
    return tuple(value)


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
