from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from the_harness.config.models import Config, ConfigError, ModelSpec

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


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
    """Return sorted unique models across configured providers, catalog entries, and extras."""
    entries = _collect_listed_entries(config, extra_models=extra_models)
    items = [
        ConfiguredModel(
            provider=provider,
            model_id=model_id,
            spec=spec,
            is_active=(provider == config.provider and model_id == config.model),
            is_default=(config.providers[provider].default_model == model_id),
        )
        for (provider, model_id), spec in entries.items()
    ]
    items.sort(
        key=lambda item: (
            not item.is_active,
            not item.is_default,
            item.provider != config.provider,
            item.provider,
            item.model_id,
        )
    )
    return items


def filter_configured_models(
    models: Sequence[ConfiguredModel],
    query: str,
) -> list[ConfiguredModel]:
    """Filter ``models`` to entries containing every whitespace-separated query token."""
    tokens = query.strip().lower().split()
    if not tokens:
        return list(models)
    results: list[ConfiguredModel] = []
    for item in models:
        haystack = f"{item.provider} {item.qualified_id} {item.display_name}".lower()
        if all(token in haystack for token in tokens):
            results.append(item)
    return results


def resolve_model_target(
    config: Config,
    target: str,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
    listed_models: Sequence[ConfiguredModel] | None = None,
) -> tuple[str, str]:
    """Resolve a ``/model`` target string to a ``(provider, model_id)`` pair."""
    cleaned = target.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ConfigError(
            "Invalid model target. Use /model <id>, /model <provider>:<id>, or /model <#>."
        )
    listed = (
        list(listed_models)
        if listed_models is not None
        else list_configured_models(config, extra_models=extra_models)
    )
    known_pairs = _collect_known_pairs(config, listed)
    if (config.provider, cleaned) in known_pairs:
        return (config.provider, cleaned)
    if ":" in cleaned:
        return _resolve_colon_target(config, cleaned, known_pairs)
    return _resolve_bare_target(cleaned, listed, known_pairs)


def is_known_model(
    config: Config,
    provider: str,
    model_id: str,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
) -> bool:
    """Return ``True`` when ``(provider, model_id)`` is on an active provider and known."""
    if provider not in config.active_providers():
        return False
    listed = list_configured_models(config, extra_models=extra_models)
    known_pairs = _collect_known_pairs(config, listed)
    return (provider, model_id) in known_pairs


def switch_config_model(
    config: Config,
    target: str,
    *,
    extra_models: Iterable[tuple[str, str]] = (),
    listed_models: Sequence[ConfiguredModel] | None = None,
) -> Config:
    """Return a new ``Config`` targeting ``target`` without mutating ``config``."""
    target_provider, target_model = resolve_model_target(
        config,
        target,
        extra_models=extra_models,
        listed_models=listed_models,
    )
    return resolve_model_config(config, f"{target_provider}:{target_model}")


def resolve_model_config(config: Config, target: str) -> Config:
    """Return a new ``Config`` for an already-validated ``<provider>:<model>`` pair.

    Unlike :func:`switch_config_model`, the target is trusted: an unlisted model id on a
    known provider is allowed so explicitly selected (or persisted) models stay reachable.
    """
    target_provider, target_model = target.split(":", 1)
    if target_provider not in config.providers:
        available = ", ".join(sorted(config.providers))
        raise ConfigError(f"Unknown provider '{target_provider}'. Available providers: {available}")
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


def _collect_listed_entries(
    config: Config,
    *,
    extra_models: Iterable[tuple[str, str]],
) -> dict[tuple[str, str], ModelSpec | None]:
    entries: dict[tuple[str, str], ModelSpec | None] = {}
    for name, profile in config.active_providers().items():
        if profile.models:
            for model_id in profile.models:
                pair = (name, model_id)
                entries.setdefault(pair, _lookup_spec(config, name, model_id))
            continue
        for spec in config.models.values():
            if spec.provider == name:
                entries[(name, spec.id)] = spec
        default_pair = (name, profile.default_model)
        entries.setdefault(default_pair, _lookup_spec(config, name, profile.default_model))
    for pair in ((config.provider, config.model), *extra_models):
        if pair[0] in config.providers and pair not in entries:
            entries[pair] = _lookup_spec(config, pair[0], pair[1])
    return entries


def _collect_known_pairs(
    config: Config,
    listed: Sequence[ConfiguredModel],
) -> set[tuple[str, str]]:
    pairs = {
        (spec.provider, spec.id)
        for spec in config.models.values()
        if spec.provider in config.providers
    }
    pairs.update((item.provider, item.model_id) for item in listed)
    return pairs


def _lookup_spec(config: Config, provider: str, model_id: str) -> ModelSpec | None:
    return config.get_model_spec(model_id, provider=provider)


def _resolve_colon_target(
    config: Config,
    target: str,
    known_pairs: set[tuple[str, str]],
) -> tuple[str, str]:
    prefix, model_id = target.split(":", 1)
    if prefix in config.providers:
        if not model_id:
            raise ConfigError(f"Missing model id after provider '{prefix}:'")
        return (prefix, model_id)
    matched = _match_by_model_id(target, known_pairs)
    if matched is not None:
        return matched
    if "/" in prefix or not prefix:
        raise ConfigError(
            f"Unknown model '{target}'. Run /model to list models or use /model <provider>:<id>."
        )
    available = ", ".join(sorted(config.providers))
    raise ConfigError(f"Unknown provider '{prefix}'. Available providers: {available}")


def _resolve_bare_target(
    target: str,
    listed: Sequence[ConfiguredModel],
    known_pairs: set[tuple[str, str]],
) -> tuple[str, str]:
    matched = _match_by_model_id(target, known_pairs)
    if matched is not None:
        return matched
    if target.isdigit():
        index = int(target)
        if 1 <= index <= len(listed):
            chosen = listed[index - 1]
            return (chosen.provider, chosen.model_id)
    raise ConfigError(
        f"Unknown model '{target}'. Run /model to list models or use /model <provider>:<id>."
    )


def _match_by_model_id(
    model_id: str,
    known_pairs: set[tuple[str, str]],
) -> tuple[str, str] | None:
    matches = sorted(pair for pair in known_pairs if pair[1] == model_id)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        options = ", ".join(f"{provider}:{mid}" for provider, mid in matches)
        raise ConfigError(f"Ambiguous model '{model_id}'. Specify provider explicitly: {options}")
    return None
