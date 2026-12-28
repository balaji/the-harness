from pathlib import Path

from the_harness.config.models import (
    DEFAULT_CATALOG_TTL_SECONDS,
    DEFAULT_CONTEXT_SAFETY_RESERVE,
    ModelSpec,
    ProviderProfile,
)

__all__ = [
    "DEFAULT_CATALOG_TTL_SECONDS",
    "DEFAULT_CONTEXT_SAFETY_RESERVE",
    "DEFAULT_MODELS",
    "DEFAULT_PROVIDER",
    "DEFAULT_PROVIDERS",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "PROJECT_CONFIG_RELATIVE_PATH",
    "USER_CONFIG_PATH",
]

DEFAULT_PROVIDER = "openrouter"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
USER_CONFIG_PATH = Path.home() / ".config" / "the-harness" / "config.toml"
PROJECT_CONFIG_RELATIVE_PATH = Path(".harness") / "config.toml"

DEFAULT_PROVIDERS: dict[str, ProviderProfile] = {
    "openrouter": ProviderProfile(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="anthropic/claude-haiku-4.5",
        api_key_env="OPENROUTER_API_KEY",
        requires_api_key=True,
    ),
    "openai": ProviderProfile(
        name="openai",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o",
        api_key_env="OPENAI_API_KEY",
        requires_api_key=True,
    ),
    "gemini": ProviderProfile(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-2.5-flash",
        api_key_env="GEMINI_API_KEY",
        requires_api_key=True,
    ),
    "ollama": ProviderProfile(
        name="ollama",
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
        api_key_env="OLLAMA_API_KEY",
        requires_api_key=False,
    ),
}

DEFAULT_MODELS: dict[str, ModelSpec] = {
    "openrouter:anthropic/claude-haiku-4.5": ModelSpec(
        id="anthropic/claude-haiku-4.5",
        provider="openrouter",
        context_window=200_000,
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
        cache_read_cost_per_million=0.1,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
}
