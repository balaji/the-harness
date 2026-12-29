import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_CONTEXT_SAFETY_RESERVE = 4_096
DEFAULT_CATALOG_TTL_SECONDS = 86_400
DEFAULT_LSP_REQUEST_TIMEOUT_SECONDS = 15.0
DEFAULT_LSP_DIAGNOSTICS_WAIT_SECONDS = 1.5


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
    reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    reasoning_toggle: bool | None = None
    context_safety_reserve: int | None = None
    is_fallback: bool = False


@dataclass(frozen=True)
class ProviderProfile:
    """Connection settings for an OpenAI-compatible provider."""

    name: str
    base_url: str
    default_model: str
    api_key_env: str | None = None
    requires_api_key: bool = True
    catalog_provider: str | None = None
    models: tuple[str, ...] = ()


@dataclass(frozen=True)
class PermissionRules:
    """Declarative allow/deny rules for command prefixes and path globs."""

    allow_commands: tuple[str, ...] = ()
    deny_commands: tuple[str, ...] = ()
    allow_paths: tuple[str, ...] = ()
    deny_paths: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """Return ``True`` when any rule list is non-empty."""
        return bool(
            self.allow_commands or self.deny_commands or self.allow_paths or self.deny_paths
        )

    def merged_with(self, other: PermissionRules) -> PermissionRules:
        """Return rules with ``other``'s lists appended additively."""
        return PermissionRules(
            allow_commands=self.allow_commands + other.allow_commands,
            deny_commands=self.deny_commands + other.deny_commands,
            allow_paths=self.allow_paths + other.allow_paths,
            deny_paths=self.deny_paths + other.deny_paths,
        )


@dataclass(frozen=True)
class LSPServerOverride:
    """User or project override for a built-in or custom stdio LSP server."""

    enabled: bool | None = None
    command: tuple[str, ...] | None = None
    extensions: tuple[str, ...] | None = None
    language_id: str | None = None
    extension_to_language: dict[str, str] | None = None
    initialization_options: dict[str, Any] | None = None

    def merged_with(self, other: LSPServerOverride) -> LSPServerOverride:
        """Return a new override with fields from ``other`` taking precedence."""
        ext_map = dict(self.extension_to_language) if self.extension_to_language else None
        if other.extension_to_language is not None:
            ext_map = {**(ext_map or {}), **other.extension_to_language}
        init_opts = dict(self.initialization_options) if self.initialization_options else None
        if other.initialization_options is not None:
            init_opts = {**(init_opts or {}), **other.initialization_options}
        return LSPServerOverride(
            enabled=other.enabled if other.enabled is not None else self.enabled,
            command=other.command if other.command is not None else self.command,
            extensions=other.extensions if other.extensions is not None else self.extensions,
            language_id=other.language_id if other.language_id is not None else self.language_id,
            extension_to_language=ext_map,
            initialization_options=init_opts,
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return a plain dict representation suitable for ``build_server_specs``."""
        return {
            "enabled": self.enabled,
            "command": self.command,
            "extensions": self.extensions,
            "language_id": self.language_id,
            "extension_to_language": self.extension_to_language,
            "initialization_options": self.initialization_options,
        }


@dataclass(frozen=True)
class LSPConfig:
    """Layered configuration for stdio JSON-RPC LSP servers."""

    enabled: bool = True
    request_timeout_seconds: float = DEFAULT_LSP_REQUEST_TIMEOUT_SECONDS
    diagnostics_wait_seconds: float = DEFAULT_LSP_DIAGNOSTICS_WAIT_SECONDS
    servers: dict[str, LSPServerOverride] = field(default_factory=dict)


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
    model_catalog_ttl_seconds: int = DEFAULT_CATALOG_TTL_SECONDS
    enabled_providers: frozenset[str] = field(default_factory=frozenset)
    permission_rules: PermissionRules = field(default_factory=PermissionRules)
    lsp: LSPConfig = field(default_factory=LSPConfig)

    def active_providers(self) -> dict[str, ProviderProfile]:
        """Return enabled providers (or all configured presets when unrestricted)."""
        if not self.enabled_providers:
            return dict(self.providers)
        allowed = self.enabled_providers | {self.provider}
        return {name: profile for name, profile in self.providers.items() if name in allowed}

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
        """Return metadata for the active model, falling back to conservative defaults."""
        return self.get_model_spec(self.model, provider=self.provider)

    def get_model_spec(self, model_id: str, provider: str | None = None) -> ModelSpec:
        """Look up metadata for a model, falling back to conservative unpriced defaults."""
        target_provider = provider or self.provider
        qualified_key = f"{target_provider}:{model_id}"
        if qualified_key in self.models:
            return self.models[qualified_key]
        if model_id in self.models:
            return self.models[model_id]
        return fallback_model_spec(model_id, target_provider)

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


def fallback_model_spec(model_id: str, provider: str) -> ModelSpec:
    """Return conservative unpriced fallback metadata for an unlisted model."""
    return ModelSpec(
        id=model_id,
        provider=provider,
        context_window=0,
        input_cost_per_million=None,
        output_cost_per_million=None,
        cache_read_cost_per_million=None,
        supports_tools=True,
        supports_vision=False,
        supports_reasoning=False,
        context_safety_reserve=None,
        is_fallback=True,
    )
