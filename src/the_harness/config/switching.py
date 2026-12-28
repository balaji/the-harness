from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from the_harness.config.models import Config, ConfigError, ModelSpec

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class ConfiguredModel:
    """Summary of a configured provider/model pair available for in-session switching."""

    provider: str
    model_id: str
    spec: ModelSpec | None
    is_active: bool
    is_default: bool

    @property
    def qualified_id(self) -> str:
        """Return the ``provider:model_id`` identifier."""
        return f"{self.provider}:{self.model_id}"

    @property
    def display_name(self) -> str:
        """Return the human-readable ``provider/model_id`` label."""
        return f"{self.provider}/{self.model_id}"


def list_configured_models(
    config: Config,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
) -> list[ConfiguredModel]:
    """Return sorted unique configured models across providers, specs, and active/extra entries."""
    entries: dict[tuple[str, str], ModelSpec | None] = {}
    for key, spec in config.models.items():
        if key in config.catalog_only_keys:
            continue
        if spec.provider in config.providers:
            entries[(spec.provider, spec.id)] = spec
    for name, profile in config.providers.items():
        pair = (name, profile.default_model)
        if pair not in entries:
            entries[pair] = _lookup_spec(config, pair[0], pair[1])
    for pair in ((config.provider, config.model), *extra_models):
        if pair[0] in config.providers and pair not in entries:
            entries[pair] = _lookup_spec(config, pair[0], pair[1])
    return [
        ConfiguredModel(
            provider=provider,
            model_id=model_id,
            spec=spec,
            is_active=(provider == config.provider and model_id == config.model),
            is_default=(config.providers[provider].default_model == model_id),
        )
        for (provider, model_id), spec in sorted(entries.items())
    ]


def resolve_model_target(
    config: Config,
    target: str,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
) -> tuple[str, str]:
    """Resolve a ``/model`` target string to a configured ``(provider, model_id)`` pair."""
    cleaned = target.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ConfigError(
            "Invalid model target. Use /model <id>, /model <provider>:<id>, or /model <#>."
        )
    configured = list_configured_models(config, extra_models=extra_models)
    pairs = {(item.provider, item.model_id) for item in configured}
    if (config.provider, cleaned) in pairs:
        return (config.provider, cleaned)
    if ":" in cleaned:
        return _resolve_colon_target(config, cleaned, configured, pairs)
    return _resolve_bare_target(cleaned, configured)


def switch_config_model(
    config: Config,
    target: str,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
) -> Config:
    """Return a new ``Config`` targeting ``target`` without mutating ``config``."""
    target_provider, target_model = resolve_model_target(
        config,
        target,
        extra_models=extra_models,
    )
    if target_provider == config.provider:
        return replace(config, model=target_model)
    profile = config.providers[target_provider]
    return replace(
        config,
        provider=target_provider,
        model=target_model,
        base_url=profile.base_url,
        api_key_env=profile.api_key_env,
        requires_api_key=profile.requires_api_key,
    )


def _lookup_spec(config: Config, provider: str, model_id: str) -> ModelSpec | None:
    return config.get_model_spec(model_id, provider=provider)


def _resolve_colon_target(
    config: Config,
    target: str,
    configured: list[ConfiguredModel],
    pairs: set[tuple[str, str]],
) -> tuple[str, str]:
    prefix, model_id = target.split(":", 1)
    if prefix in config.providers:
        if not model_id:
            raise ConfigError(f"Missing model id after provider '{prefix}:'")
        if (prefix, model_id) in pairs:
            return (prefix, model_id)
        raise ConfigError(
            f"Unknown model '{model_id}' for provider '{prefix}'. "
            "Run /model to list configured models."
        )
    matched = _match_by_model_id(target, configured)
    if matched is not None:
        return matched
    if "/" in prefix:
        raise ConfigError(f"Unknown model '{target}'. Run /model to list configured models.")
    available = ", ".join(sorted(config.providers))
    raise ConfigError(f"Unknown provider '{prefix}'. Available providers: {available}")


def _resolve_bare_target(target: str, configured: list[ConfiguredModel]) -> tuple[str, str]:
    matched = _match_by_model_id(target, configured)
    if matched is not None:
        return matched
    if target.isdigit():
        index = int(target)
        if 1 <= index <= len(configured):
            chosen = configured[index - 1]
            return (chosen.provider, chosen.model_id)
    raise ConfigError(f"Unknown model '{target}'. Run /model to list configured models.")


def _match_by_model_id(
    model_id: str,
    configured: list[ConfiguredModel],
) -> tuple[str, str] | None:
    matches = [item for item in configured if item.model_id == model_id]
    if len(matches) == 1:
        return (matches[0].provider, matches[0].model_id)
    if len(matches) > 1:
        options = ", ".join(item.qualified_id for item in matches)
        raise ConfigError(f"Ambiguous model '{model_id}'. Specify provider explicitly: {options}")
    return None
