import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

from the_harness.config.agents_hooks_loader import (
    apply_hooks_env_overrides,
    load_agents_hooks_file,
    merge_hooks_definitions,
)
from the_harness.config.agents_mcp_loader import (
    apply_mcp_env_overrides,
    load_agents_mcp_file,
    merge_mcp_servers_first_wins,
)
from the_harness.config.catalog import load_cached_catalog_models
from the_harness.config.defaults import (
    AGENTS_HOOKS_RELATIVE_PATH,
    AGENTS_MCP_RELATIVE_PATH,
    DEFAULT_CATALOG_TTL_SECONDS,
    DEFAULT_CONTEXT_SAFETY_RESERVE,
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_PROVIDER,
    DEFAULT_PROVIDERS,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    PROJECT_CONFIG_RELATIVE_PATH,
    USER_CONFIG_PATH,
    USER_HOOKS_PATH,
    USER_MCP_PATH,
    USER_TRUSTED_WORKSPACES_PATH,
)
from the_harness.config.hooks_models import HooksConfig, HookSource
from the_harness.config.lsp_loader import merge_lsp_config
from the_harness.config.models import (
    Config,
    ConfigError,
    LSPConfig,
    MCPConfig,
    ModelSpec,
    NotificationsConfig,
    PermissionRules,
    ProviderProfile,
    SandboxConfig,
    WebSearchConfig,
)
from the_harness.config.notifications_loader import merge_notifications_config
from the_harness.config.plugins_loader import discover_agents_plugins, merge_plugins_config
from the_harness.config.plugins_models import PluginsConfig
from the_harness.config.sandbox_loader import (
    apply_sandbox_env_overrides,
    merge_sandbox_config,
)
from the_harness.config.toml_loader import (
    merge_providers,
    optional_positive_int,
    optional_str,
    parse_permission_rules,
    read_toml,
    reject_embedded_secrets,
    reject_models_table,
    reject_removed_tables,
)
from the_harness.config.trust import load_trusted_workspaces
from the_harness.config.web_search_loader import (
    apply_web_search_env_overrides,
    merge_web_search_config,
    validate_web_search_config,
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
    model_catalog_ttl_seconds: int
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    permission_rules: PermissionRules = field(default_factory=PermissionRules)
    lsp: LSPConfig = field(default_factory=LSPConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    notifications: NotificationsConfig = field(default_factory=NotificationsConfig)
    plugins: PluginsConfig = field(default_factory=PluginsConfig)
    explicit_selection: bool = False


def load_config(  # noqa: PLR0913
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    project_config_path: Path | None = None,
    user_hooks_path: Path | None = None,
    user_mcp_path: Path | None = None,
    trusted_workspaces_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    dotenv: bool = False,
    catalog_cache_dir: Path | None = None,
) -> Config:
    """Load layered configuration with precedence CLI > env > project > user > defaults."""
    if dotenv:
        load_dotenv()

    source_env = os.environ if env is None else env
    base_cwd = Path.cwd() if cwd is None else cwd
    resolved_trust_path = (
        USER_TRUSTED_WORKSPACES_PATH if trusted_workspaces_path is None else trusted_workspaces_path
    )
    resolved_user_hooks = USER_HOOKS_PATH if user_hooks_path is None else user_hooks_path
    resolved_user_mcp = USER_MCP_PATH if user_mcp_path is None else user_mcp_path
    layer_paths: tuple[tuple[Path, HookSource], ...] = (
        (USER_CONFIG_PATH if user_config_path is None else user_config_path, "user"),
        (
            base_cwd / PROJECT_CONFIG_RELATIVE_PATH
            if project_config_path is None
            else project_config_path,
            "project",
        ),
    )
    providers = dict(DEFAULT_PROVIDERS)
    declared_providers: set[str] = set()
    state = _ConfigState(
        DEFAULT_PROVIDER,
        None,
        None,
        DEFAULT_REQUEST_TIMEOUT_SECONDS,
        DEFAULT_CONTEXT_SAFETY_RESERVE,
        DEFAULT_CATALOG_TTL_SECONDS,
        DEFAULT_MAX_IMAGE_BYTES,
        PermissionRules(),
        LSPConfig(),
        MCPConfig(),
        WebSearchConfig(),
        HooksConfig(),
        SandboxConfig(),
        NotificationsConfig(),
        PluginsConfig(),
    )

    for path, source in layer_paths:
        state = _apply_toml_layer(
            path, providers, declared_providers, state, source=source, workspace_root=base_cwd
        )
    state = _apply_json_layers(
        state,
        workspace_root=base_cwd,
        user_hooks_path=resolved_user_hooks,
        user_mcp_path=resolved_user_mcp,
        trusted_workspaces_path=resolved_trust_path,
    )
    state = _apply_env_overrides(source_env, providers, state)
    state = _apply_cli_overrides(cli_overrides, state)
    enabled_providers = _resolve_enabled_providers(
        providers, declared_providers, source_env, state.provider
    )
    enabled_map = {
        name: profile for name, profile in providers.items() if name in enabled_providers
    }
    models = load_cached_catalog_models(cache_dir=catalog_cache_dir, providers=enabled_map)
    return _build_config(
        providers,
        models,
        enabled_providers,
        state,
        trusted_workspaces_path=resolved_trust_path,
    )


def _resolve_enabled_providers(
    providers: Mapping[str, ProviderProfile],
    declared_providers: set[str],
    env: Mapping[str, str],
    active_provider: str,
) -> frozenset[str]:
    enabled = {name for name in declared_providers if name in providers}
    if active_provider in providers:
        enabled.add(active_provider)
    for name, profile in providers.items():
        if profile.api_key_env and env.get(profile.api_key_env, "").strip():
            enabled.add(name)
    return frozenset(enabled)


def _apply_toml_layer(  # noqa: PLR0913
    path: Path,
    providers: dict[str, ProviderProfile],
    declared_providers: set[str],
    state: _ConfigState,
    *,
    source: HookSource = "user",
    workspace_root: Path | None = None,
) -> _ConfigState:
    data = read_toml(path)
    if not data:
        return state
    reject_embedded_secrets(data, path)
    reject_models_table(data, path)
    reject_removed_tables(data, path)
    declared_providers.update(merge_providers(providers, data.get("providers"), path))
    toml_provider = optional_str(data, "provider", path)
    toml_model = optional_str(data, "model", path)
    return _ConfigState(
        provider=toml_provider or state.provider,
        model=toml_model or state.model,
        base_url=optional_str(data, "base_url", path) or state.base_url,
        timeout=optional_positive_int(data, "request_timeout_seconds", path, state.timeout),
        context_safety_reserve=optional_positive_int(
            data, "context_safety_reserve", path, state.context_safety_reserve
        ),
        model_catalog_ttl_seconds=optional_positive_int(
            data, "model_catalog_ttl_seconds", path, state.model_catalog_ttl_seconds
        ),
        max_image_bytes=optional_positive_int(data, "max_image_bytes", path, state.max_image_bytes),
        permission_rules=state.permission_rules.merged_with(parse_permission_rules(data, path)),
        lsp=merge_lsp_config(state.lsp, data, path),
        mcp=state.mcp,
        web_search=merge_web_search_config(state.web_search, data, path),
        hooks=state.hooks,
        sandbox=merge_sandbox_config(
            state.sandbox, data, path, source=source, workspace_root=workspace_root
        ),
        notifications=merge_notifications_config(state.notifications, data, path),
        plugins=merge_plugins_config(state.plugins, data, path),
        explicit_selection=state.explicit_selection or bool(toml_provider or toml_model),
    )


def _apply_json_layers(
    state: _ConfigState,
    *,
    workspace_root: Path,
    user_hooks_path: Path,
    user_mcp_path: Path,
    trusted_workspaces_path: Path,
) -> _ConfigState:
    trusted_roots = load_trusted_workspaces(trusted_workspaces_path)
    hooks = replace(state.hooks, trusted_project_roots=trusted_roots)
    hooks = merge_hooks_definitions(
        hooks,
        load_agents_hooks_file(user_hooks_path, source="user", cwd=user_hooks_path.parent),
    )
    mcp = merge_mcp_servers_first_wins(
        state.mcp,
        load_agents_mcp_file(user_mcp_path, source="user"),
    )
    plugins = discover_agents_plugins(workspace_root, state.plugins)
    agents_dir = workspace_root / ".agents"
    hooks = merge_hooks_definitions(
        hooks,
        load_agents_hooks_file(
            workspace_root / AGENTS_HOOKS_RELATIVE_PATH,
            source="project",
            cwd=agents_dir,
        ),
    )
    mcp = merge_mcp_servers_first_wins(
        mcp,
        load_agents_mcp_file(
            workspace_root / AGENTS_MCP_RELATIVE_PATH,
            source="project",
            default_cwd=workspace_root,
        ),
    )
    for plugin in plugins.active_plugins():
        if plugin.hooks_path is not None:
            hooks = merge_hooks_definitions(
                hooks,
                load_agents_hooks_file(
                    plugin.hooks_path,
                    source="project",
                    cwd=plugin.root,
                    plugin_root=plugin.root,
                ),
            )
        if plugin.mcp_config_path is not None:
            mcp = merge_mcp_servers_first_wins(
                mcp,
                load_agents_mcp_file(
                    plugin.mcp_config_path,
                    source="plugin",
                    default_cwd=plugin.root,
                ),
            )
    return replace(state, hooks=hooks, mcp=mcp, plugins=plugins)


def _apply_env_overrides(
    env: Mapping[str, str],
    providers: dict[str, ProviderProfile],
    state: _ConfigState,
) -> _ConfigState:
    env_provider = env.get("HARNESS_PROVIDER", "").strip()
    provider = env_provider or state.provider
    model, base_url = _apply_openrouter_env_overrides(
        env, providers, provider, state.model, state.base_url
    )
    env_model = env.get("HARNESS_MODEL", "").strip()
    model = env_model or model
    openrouter_model = env.get("OPENROUTER_MODEL", "").strip() if provider == "openrouter" else ""
    base_url = env.get("HARNESS_BASE_URL", "").strip() or base_url
    timeout = _env_positive_int(env, "HARNESS_REQUEST_TIMEOUT_SECONDS", state.timeout)
    context_safety_reserve = _env_positive_int(
        env, "HARNESS_CONTEXT_SAFETY_RESERVE", state.context_safety_reserve
    )
    catalog_ttl = _env_positive_int(
        env, "HARNESS_MODEL_CATALOG_TTL_SECONDS", state.model_catalog_ttl_seconds
    )
    max_image_bytes = _env_positive_int(env, "HARNESS_MAX_IMAGE_BYTES", state.max_image_bytes)
    lsp = _apply_lsp_env_overrides(env, state.lsp)
    mcp = apply_mcp_env_overrides(env, state.mcp)
    web_search = apply_web_search_env_overrides(env, state.web_search)
    hooks = apply_hooks_env_overrides(env, state.hooks)
    sandbox = apply_sandbox_env_overrides(env, state.sandbox)
    return _ConfigState(
        provider=provider,
        model=model,
        base_url=base_url,
        timeout=timeout,
        context_safety_reserve=context_safety_reserve,
        model_catalog_ttl_seconds=catalog_ttl,
        max_image_bytes=max_image_bytes,
        permission_rules=state.permission_rules,
        lsp=lsp,
        mcp=mcp,
        web_search=web_search,
        hooks=hooks,
        sandbox=sandbox,
        notifications=state.notifications,
        plugins=state.plugins,
        explicit_selection=(
            state.explicit_selection or bool(env_provider or env_model or openrouter_model)
        ),
    )


def _apply_lsp_env_overrides(env: Mapping[str, str], lsp: LSPConfig) -> LSPConfig:
    raw = env.get("HARNESS_LSP_ENABLED", "").strip().lower()
    if not raw:
        return lsp
    if raw in {"1", "true", "yes"}:
        return replace(lsp, enabled=True)
    if raw in {"0", "false", "no"}:
        return replace(lsp, enabled=False)
    raise ConfigError(f"HARNESS_LSP_ENABLED must be a boolean (true/false/1/0/yes/no), got {raw!r}")


def _apply_openrouter_env_overrides(
    env: Mapping[str, str],
    providers: dict[str, ProviderProfile],
    provider: str,
    model: str | None,
    base_url: str | None,
) -> tuple[str | None, str | None]:
    openrouter_base = env.get("OPENROUTER_BASE_URL", "").strip()
    if openrouter_base and "openrouter" in providers:
        providers["openrouter"] = replace(providers["openrouter"], base_url=openrouter_base)
        if provider == "openrouter":
            base_url = openrouter_base
    openrouter_model = env.get("OPENROUTER_MODEL", "").strip()
    if openrouter_model and provider == "openrouter":
        model = openrouter_model
    return model, base_url


def _env_positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    return _parse_positive_int(raw, name) if raw else default


def _apply_cli_overrides(
    cli_overrides: Mapping[str, Any] | None,
    state: _ConfigState,
) -> _ConfigState:
    if not cli_overrides:
        return state
    cli_provider = str(cli_overrides["provider"]).strip() if cli_overrides.get("provider") else ""
    provider = cli_provider or state.provider
    cli_model = str(cli_overrides["model"]).strip() if cli_overrides.get("model") else ""
    model = cli_model or state.model
    base_url = (
        str(cli_overrides["base_url"]).strip() if cli_overrides.get("base_url") else state.base_url
    )
    timeout = _cli_positive_int(cli_overrides, "request_timeout_seconds", state.timeout)
    context_safety_reserve = _cli_positive_int(
        cli_overrides, "context_safety_reserve", state.context_safety_reserve
    )
    catalog_ttl = _cli_positive_int(
        cli_overrides, "model_catalog_ttl_seconds", state.model_catalog_ttl_seconds
    )
    max_image_bytes = _cli_positive_int(cli_overrides, "max_image_bytes", state.max_image_bytes)
    sandbox = _apply_sandbox_cli_override(cli_overrides, state.sandbox)
    return _ConfigState(
        provider=provider,
        model=model,
        base_url=base_url,
        timeout=timeout,
        context_safety_reserve=context_safety_reserve,
        model_catalog_ttl_seconds=catalog_ttl,
        max_image_bytes=max_image_bytes,
        permission_rules=state.permission_rules,
        lsp=state.lsp,
        mcp=state.mcp,
        web_search=state.web_search,
        hooks=state.hooks,
        sandbox=sandbox,
        notifications=state.notifications,
        plugins=state.plugins,
        explicit_selection=state.explicit_selection or bool(cli_provider or cli_model),
    )


def _apply_sandbox_cli_override(
    cli_overrides: Mapping[str, Any],
    sandbox: SandboxConfig,
) -> SandboxConfig:
    raw = cli_overrides.get("sandbox")
    if raw is None:
        return sandbox
    if not isinstance(raw, bool):
        raise ConfigError("CLI 'sandbox' must be a boolean")
    return replace(sandbox, enabled=raw)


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
    models: dict[str, ModelSpec],
    enabled_providers: frozenset[str],
    state: _ConfigState,
    *,
    trusted_workspaces_path: Path | None = None,
) -> Config:
    if state.provider not in providers:
        available = ", ".join(sorted(providers))
        raise ConfigError(f"Unknown provider '{state.provider}'. Available providers: {available}")
    validate_web_search_config(state.web_search)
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
        max_image_bytes=state.max_image_bytes,
        model_catalog_ttl_seconds=state.model_catalog_ttl_seconds,
        enabled_providers=enabled_providers,
        permission_rules=state.permission_rules,
        lsp=state.lsp,
        mcp=state.mcp,
        web_search=state.web_search,
        hooks=state.hooks,
        sandbox=state.sandbox,
        notifications=state.notifications,
        plugins=state.plugins,
        trusted_workspaces_path=trusted_workspaces_path,
        explicit_selection=state.explicit_selection,
    )
