from pathlib import Path

from the_harness.config.models import (
    DEFAULT_CATALOG_TTL_SECONDS,
    DEFAULT_CONTEXT_SAFETY_RESERVE,
    DEFAULT_MAX_IMAGE_BYTES,
    ProviderProfile,
)

__all__ = [
    "AGENTS_HOOKS_RELATIVE_PATH",
    "AGENTS_MCP_RELATIVE_PATH",
    "AGENTS_PLUGINS_RELATIVE_PATH",
    "DEFAULT_CATALOG_TTL_SECONDS",
    "DEFAULT_CONTEXT_SAFETY_RESERVE",
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_PROVIDER",
    "DEFAULT_PROVIDERS",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "PROJECT_CONFIG_RELATIVE_PATH",
    "USER_CONFIG_PATH",
    "USER_HISTORY_PATH",
    "USER_HOOKS_PATH",
    "USER_MCP_PATH",
    "USER_SELECTION_PATH",
    "USER_TRUSTED_WORKSPACES_PATH",
]

DEFAULT_PROVIDER = "openrouter"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
USER_CONFIG_PATH = Path.home() / ".config" / "the-harness" / "config.toml"
USER_HISTORY_PATH = USER_CONFIG_PATH.parent / "history.jsonl"
USER_HOOKS_PATH = USER_CONFIG_PATH.parent / "hooks.json"
USER_MCP_PATH = USER_CONFIG_PATH.parent / "mcp_config.json"
USER_TRUSTED_WORKSPACES_PATH = USER_CONFIG_PATH.parent / "trusted_workspaces.json"
USER_SELECTION_PATH = USER_CONFIG_PATH.parent / "selection.json"
PROJECT_CONFIG_RELATIVE_PATH = Path(".harness") / "config.toml"
AGENTS_HOOKS_RELATIVE_PATH = Path(".agents") / "hooks.json"
AGENTS_MCP_RELATIVE_PATH = Path(".agents") / "mcp_config.json"
AGENTS_PLUGINS_RELATIVE_PATH = Path(".agents") / "plugins"

DEFAULT_PROVIDERS: dict[str, ProviderProfile] = {
    "openrouter": ProviderProfile(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="deepseek/deepseek-v4.1-flash-1214",
        api_key_env="OPENROUTER_API_KEY",
        requires_api_key=True,
        catalog_provider="openrouter",
    ),
    "openai": ProviderProfile(
        name="openai",
        base_url="https://api.openai.com/v1",
        default_model="gpt-6-luna",
        api_key_env="OPENAI_API_KEY",
        requires_api_key=True,
        catalog_provider="openai",
    ),
    "google": ProviderProfile(
        name="google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-helium",
        api_key_env="GEMINI_API_KEY",
        requires_api_key=True,
        catalog_provider="google",
    ),
    "ollama": ProviderProfile(
        name="ollama",
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
        api_key_env="OLLAMA_API_KEY",
        requires_api_key=False,
        catalog_provider=None,
    ),
    "agy": ProviderProfile(
        name="agy",
        base_url="",
        default_model="default",
        api_key_env=None,
        requires_api_key=False,
        catalog_provider=None,
        transport="agy_acp",
        command=("agy",),
    ),
}
