import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_CONTEXT_SAFETY_RESERVE = 4_096


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and capability flags for a provider model."""

    id: str
    provider: str
    context_window: int = 128_000
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    cache_read_cost_per_million: float | None = None
    supports_tools: bool = True
    supports_vision: bool = False
    supports_reasoning: bool = False
    context_safety_reserve: int | None = None


@dataclass(frozen=True)
class ProviderProfile:
    """Connection settings for an OpenAI-compatible provider."""

    name: str
    base_url: str
    default_model: str
    api_key_env: str | None = None
    requires_api_key: bool = True


@dataclass(frozen=True)
class Config:
    """Resolved runtime configuration without embedded secret values."""

    provider: str
    model: str
    base_url: str
    api_key_env: str | None
    requires_api_key: bool
    request_timeout_seconds: int
    providers: dict[str, ProviderProfile] = field(default_factory=dict)
    models: dict[str, ModelSpec] = field(default_factory=dict)
    context_safety_reserve: int = DEFAULT_CONTEXT_SAFETY_RESERVE

    def active_provider(self) -> ProviderProfile:
        """Return the active provider profile or raise ConfigError."""
        profile = self.providers.get(self.provider)
        if profile is None:
            available = ", ".join(sorted(self.providers))
            raise ConfigError(
                f"Unknown provider '{self.provider}'. Available providers: {available}"
            )
        return profile

    def active_model_spec(self) -> ModelSpec:
        """Return metadata for the active model or raise ConfigError."""
        return self.get_model_spec(self.model, provider=self.provider)

    def get_model_spec(self, model_id: str, provider: str | None = None) -> ModelSpec:
        """Look up metadata for a model by provider-qualified or bare identifier."""
        target_provider = provider or self.provider
        qualified_key = f"{target_provider}:{model_id}"
        if qualified_key in self.models:
            return self.models[qualified_key]
        if model_id in self.models:
            return self.models[model_id]
        raise ConfigError(f"Unknown model '{model_id}' for provider '{target_provider}'")

    def resolve_api_key(self, env: Mapping[str, str] | None = None) -> str:
        """Resolve the active provider API key strictly from environment variables."""
        source = os.environ if env is None else env
        if self.api_key_env:
            value = source.get(self.api_key_env, "").strip()
            if value:
                return value
        if not self.requires_api_key:
            return "not-required"
        if not self.api_key_env:
            raise ConfigError(
                f"Provider '{self.provider}' requires an API key, but 'api_key_env' is not set"
            )
        raise ConfigError(
            f"Missing API key for provider '{self.provider}': "
            f"environment variable '{self.api_key_env}' is not set"
        )
