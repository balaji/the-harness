import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

from the_harness.config.defaults import (
    DEFAULT_CONTEXT_SAFETY_RESERVE,
    DEFAULT_MODELS,
    DEFAULT_PROVIDER,
    DEFAULT_PROVIDERS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    PROJECT_CONFIG_RELATIVE_PATH,
    USER_CONFIG_PATH,
)
from the_harness.config.models import Config, ConfigError, ProviderProfile
from the_harness.config.toml_loader import (
    merge_models,
    merge_providers,
    optional_positive_int,
    optional_str,
    read_toml,
    reject_embedded_secrets,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class _ConfigState:
    provider: str
    model: str | None
    base_url: str | None
    timeout: int
    context_safety_reserve: int


def load_config(  # noqa: PLR0913
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    project_config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    dotenv: bool = False,
) -> Config:
    """Load layered configuration with precedence CLI > env > project > user > defaults."""
    if dotenv:
        load_dotenv()

    source_env = os.environ if env is None else env
    base_cwd = Path.cwd() if cwd is None else cwd
    paths = (
        USER_CONFIG_PATH if user_config_path is None else user_config_path,
        base_cwd / PROJECT_CONFIG_RELATIVE_PATH
        if project_config_path is None
        else project_config_path,
    )
    providers = dict(DEFAULT_PROVIDERS)
    models = dict(DEFAULT_MODELS)
    state = _ConfigState(
        DEFAULT_PROVIDER,
        None,
        None,
        DEFAULT_REQUEST_TIMEOUT_SECONDS,
        DEFAULT_CONTEXT_SAFETY_RESERVE,
    )

    for path in paths:
        state = _apply_toml_layer(path, providers, models, state)
    state = _apply_env_overrides(source_env, providers, state)
    state = _apply_cli_overrides(cli_overrides, state)
    return _build_config(providers, models, state)


def _apply_toml_layer(
    path: Path,
    providers: dict[str, ProviderProfile],
    models: dict[str, Any],
    state: _ConfigState,
) -> _ConfigState:
    data = read_toml(path)
    if not data:
        return state
    reject_embedded_secrets(data, path)
    merge_providers(providers, data.get("providers"), path)
    merge_models(models, data.get("models"), path)
    return _ConfigState(
        provider=optional_str(data, "provider", path) or state.provider,
        model=optional_str(data, "model", path) or state.model,
        base_url=optional_str(data, "base_url", path) or state.base_url,
        timeout=optional_positive_int(data, "request_timeout_seconds", path, state.timeout),
        context_safety_reserve=optional_positive_int(
            data, "context_safety_reserve", path, state.context_safety_reserve
        ),
    )


def _apply_env_overrides(
    env: Mapping[str, str],
    providers: dict[str, ProviderProfile],
    state: _ConfigState,
) -> _ConfigState:
    provider = env.get("HARNESS_PROVIDER", "").strip() or state.provider
    model = state.model
    base_url = state.base_url
    timeout = state.timeout

    openrouter_base = env.get("OPENROUTER_BASE_URL", "").strip()
    if openrouter_base and "openrouter" in providers:
        old = providers["openrouter"]
        providers["openrouter"] = ProviderProfile(
            name=old.name,
            base_url=openrouter_base,
            default_model=old.default_model,
            api_key_env=old.api_key_env,
            requires_api_key=old.requires_api_key,
        )
        if provider == "openrouter":
            base_url = openrouter_base

    openrouter_model = env.get("OPENROUTER_MODEL", "").strip()
    if openrouter_model and provider == "openrouter":
        model = openrouter_model

    model = env.get("HARNESS_MODEL", "").strip() or model
    base_url = env.get("HARNESS_BASE_URL", "").strip() or base_url

    raw_timeout = env.get("HARNESS_REQUEST_TIMEOUT_SECONDS", "").strip()
    if raw_timeout:
        timeout = _parse_positive_int(raw_timeout, "HARNESS_REQUEST_TIMEOUT_SECONDS")
    context_safety_reserve = state.context_safety_reserve
    raw_reserve = env.get("HARNESS_CONTEXT_SAFETY_RESERVE", "").strip()
    if raw_reserve:
        context_safety_reserve = _parse_positive_int(raw_reserve, "HARNESS_CONTEXT_SAFETY_RESERVE")
    return _ConfigState(
        provider=provider,
        model=model,
        base_url=base_url,
        timeout=timeout,
        context_safety_reserve=context_safety_reserve,
    )


def _apply_cli_overrides(
    cli_overrides: Mapping[str, Any] | None,
    state: _ConfigState,
) -> _ConfigState:
    if not cli_overrides:
        return state
    provider = (
        str(cli_overrides["provider"]).strip() if cli_overrides.get("provider") else state.provider
    )
    model = str(cli_overrides["model"]).strip() if cli_overrides.get("model") else state.model
    base_url = (
        str(cli_overrides["base_url"]).strip() if cli_overrides.get("base_url") else state.base_url
    )
    timeout = _cli_positive_int(cli_overrides, "request_timeout_seconds", state.timeout)
    context_safety_reserve = _cli_positive_int(
        cli_overrides, "context_safety_reserve", state.context_safety_reserve
    )
    return _ConfigState(
        provider=provider,
        model=model,
        base_url=base_url,
        timeout=timeout,
        context_safety_reserve=context_safety_reserve,
    )


def _cli_positive_int(cli_overrides: Mapping[str, Any], key: str, default: int) -> int:
    if cli_overrides.get(key) is None:
        return default
    raw = cli_overrides[key]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ConfigError(f"CLI '{key}' must be a positive integer")
    return raw


def _parse_positive_int(raw: str, name: str) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ConfigError(f"{name} must be a positive integer")
    return parsed


def _build_config(
    providers: dict[str, ProviderProfile],
    models: dict[str, Any],
    state: _ConfigState,
) -> Config:
    if state.provider not in providers:
        available = ", ".join(sorted(providers))
        raise ConfigError(f"Unknown provider '{state.provider}'. Available providers: {available}")
    profile = providers[state.provider]
    return Config(
        provider=state.provider,
        model=state.model or profile.default_model,
        base_url=state.base_url or profile.base_url,
        api_key_env=profile.api_key_env,
        requires_api_key=profile.requires_api_key,
        request_timeout_seconds=state.timeout,
        providers=providers,
        models=models,
        context_safety_reserve=state.context_safety_reserve,
    )
