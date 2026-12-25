import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from the_harness.config.defaults import (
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


def load_config(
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
    state = (DEFAULT_PROVIDER, None, None, DEFAULT_REQUEST_TIMEOUT_SECONDS)

    for path in paths:
        state = _apply_toml_layer(path, providers, models, state)
    state = _apply_env_overrides(source_env, providers, state)
    active_provider, model_override, base_url_override, timeout = _apply_cli_overrides(
        cli_overrides, state
    )
    return _build_config(
        providers, models, active_provider, model_override, base_url_override, timeout
    )


def _apply_toml_layer(
    path: Path,
    providers: dict[str, ProviderProfile],
    models: dict[str, Any],
    state: tuple[str, str | None, str | None, int],
) -> tuple[str, str | None, str | None, int]:
    data = read_toml(path)
    if not data:
        return state
    reject_embedded_secrets(data, path)
    merge_providers(providers, data.get("providers"), path)
    merge_models(models, data.get("models"), path)
    provider, model, base_url, timeout = state
    return (
        optional_str(data, "provider", path) or provider,
        optional_str(data, "model", path) or model,
        optional_str(data, "base_url", path) or base_url,
        optional_positive_int(data, "request_timeout_seconds", path, timeout),
    )


def _apply_env_overrides(
    env: Mapping[str, str],
    providers: dict[str, ProviderProfile],
    state: tuple[str, str | None, str | None, int],
) -> tuple[str, str | None, str | None, int]:
    provider, model, base_url, timeout = state
    provider = env.get("HARNESS_PROVIDER", "").strip() or provider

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
    return provider, model, base_url, timeout


def _apply_cli_overrides(
    cli_overrides: Mapping[str, Any] | None,
    state: tuple[str, str | None, str | None, int],
) -> tuple[str, str | None, str | None, int]:
    if not cli_overrides:
        return state
    provider, model, base_url, timeout = state
    if cli_overrides.get("provider"):
        provider = str(cli_overrides["provider"]).strip()
    if cli_overrides.get("model"):
        model = str(cli_overrides["model"]).strip()
    if cli_overrides.get("base_url"):
        base_url = str(cli_overrides["base_url"]).strip()
    if cli_overrides.get("request_timeout_seconds") is not None:
        raw = cli_overrides["request_timeout_seconds"]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ConfigError("CLI 'request_timeout_seconds' must be a positive integer")
        timeout = raw
    return provider, model, base_url, timeout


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
    provider: str,
    model_override: str | None,
    base_url_override: str | None,
    timeout: int,
) -> Config:
    if provider not in providers:
        available = ", ".join(sorted(providers))
        raise ConfigError(f"Unknown provider '{provider}'. Available providers: {available}")
    profile = providers[provider]
    return Config(
        provider=provider,
        model=model_override or profile.default_model,
        base_url=base_url_override or profile.base_url,
        api_key_env=profile.api_key_env,
        requires_api_key=profile.requires_api_key,
        request_timeout_seconds=timeout,
        providers=providers,
        models=models,
    )
