from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from the_harness.config import Config, ConfigError
from the_harness.lsp import build_server_specs
from the_harness.mcp import MCPManager
from the_harness.mcp import build_server_specs as build_mcp_server_specs
from the_harness.runtime import (
    HookRunner,
    PermissionPolicy,
    collect_untrusted_source_paths,
    format_untrusted_project_hooks_warning,
    format_untrusted_project_mcp_warning,
)
from the_harness.tools import (
    BackgroundTaskManager,
    SandboxSpec,
    ToolRegistry,
    WebSearchProvider,
    build_mcp_tools,
    build_web_search_provider,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from the_harness.lsp import LSPManager
    from the_harness.tools.lsp import LSPTool

logger = logging.getLogger(__name__)


def sandbox_spec_from_config(config: Config) -> SandboxSpec:
    """Convert ``config.sandbox`` into a runtime ``SandboxSpec`` for ``ToolContext``."""
    sandbox = config.sandbox
    return SandboxSpec(
        enabled=sandbox.enabled,
        allow_network=sandbox.allow_network,
        writable_paths=tuple(Path(p).expanduser() for p in sandbox.writable_paths),
        on_missing_binary=sandbox.on_missing_binary,
    )


def collect_known_secrets(config: object, client: object) -> tuple[str, ...]:
    """Return resolved provider, web search, and MCP secrets for display redaction."""
    secrets: list[str] = []
    client_key = getattr(client, "api_key", None)
    if isinstance(client_key, str) and client_key.strip():
        secrets.append(client_key.strip())
    if isinstance(config, Config):
        secrets.extend(_collect_config_secrets(config))
    return tuple(dict.fromkeys(secrets))


def _collect_config_secrets(config: Config) -> list[str]:
    secrets: list[str] = []
    try:
        resolved = config.resolve_api_key()
    except ConfigError:
        resolved = ""
    if resolved:
        secrets.append(resolved)
    for profile in config.providers.values():
        if profile.api_key_env:
            env_secret = os.environ.get(profile.api_key_env, "").strip()
            if env_secret:
                secrets.append(env_secret)
    if config.web_search.is_configured():
        try:
            search_key = config.web_search.resolve_api_key()
        except ConfigError:
            search_key = None
        if search_key:
            secrets.append(search_key)
    secrets.extend(config.mcp.resolve_secret_values())
    return secrets


class HarnessResources:
    """Owns lazy LSP, MCP, WebSearch, and hook runner resources for a ``Harness``."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        workspace_root: Path,
        default_registry: ToolRegistry,
        permission_policy: PermissionPolicy,
        resolve_config: Callable[[], Config],
        get_secrets: Callable[[], tuple[str, ...]],
        lsp_manager_factory: Callable[[], type[LSPManager]],
        lsp_tool_factory: Callable[[], type[LSPTool]],
        lsp_tool: LSPTool | None = None,
        mcp_manager: MCPManager | None = None,
        web_search_provider: WebSearchProvider | None = None,
        background_tasks: BackgroundTaskManager | None = None,
    ) -> None:
        self._workspace_root = workspace_root
        self._default_registry = default_registry
        self._permission_policy = permission_policy
        self._resolve_config = resolve_config
        self._get_secrets = get_secrets
        self._lsp_manager_factory = lsp_manager_factory
        self._lsp_tool_factory = lsp_tool_factory
        self._lsp_tool = lsp_tool
        self._lsp_initialized = lsp_tool is not None
        self._owns_lsp_tool = lsp_tool is None
        self._mcp_manager = mcp_manager
        self._mcp_initialized = False
        self._mcp_lock = threading.Lock()
        self._owns_mcp_manager = mcp_manager is None
        self._registered_mcp_tools: list[str] = []
        self._web_search_provider = web_search_provider
        self._web_search_initialized = web_search_provider is not None
        self._background_tasks = (
            background_tasks
            if background_tasks is not None
            else BackgroundTaskManager(get_secrets=get_secrets)
        )
        self._owns_background_tasks = background_tasks is None
        self._hook_runner: HookRunner | None = None

    @property
    def background_tasks(self) -> BackgroundTaskManager:
        """Return the harness-scoped ``BackgroundTaskManager``."""
        return self._background_tasks

    @property
    def lsp_tool_if_initialized(self) -> LSPTool | None:
        """Return the active ``LSPTool`` only if it has already been initialized."""
        return self._lsp_tool if self._lsp_initialized else None

    def get_hook_runner(self) -> HookRunner:
        """Return or lazily construct the ``HookRunner`` for this workspace."""
        if self._hook_runner is None:
            config = self._resolve_config()
            self._hook_runner = HookRunner(
                config.hooks,
                self._workspace_root,
                get_provider_model=lambda: (
                    self._resolve_config().provider,
                    self._resolve_config().model,
                ),
                get_permission_mode=lambda: self._permission_policy.mode.value,
                get_secrets=self._get_secrets,
            )
        return self._hook_runner

    def get_web_search_provider(self) -> WebSearchProvider | None:
        """Return or lazily initialize the configured ``WebSearchProvider``."""
        if self._web_search_initialized:
            return self._web_search_provider
        self._web_search_initialized = True
        try:
            config = self._resolve_config()
            if not config.web_search.is_configured():
                return None
            self._web_search_provider = build_web_search_provider(
                config.web_search.to_provider_settings()
            )
            if self._web_search_provider is not None:
                logger.info(
                    "WebSearch provider initialized: %s",
                    self._web_search_provider.provider_name,
                )
        except (ConfigError, ValueError, TypeError) as exc:
            logger.warning("Error initializing WebSearch provider: %s", exc)
        return self._web_search_provider

    def get_lsp_tool(self) -> LSPTool | None:
        """Return or lazily initialize the workspace ``LSPTool``."""
        if self._lsp_initialized:
            return self._lsp_tool
        self._lsp_initialized = True
        try:
            config = self._resolve_config()
            if not config.lsp.enabled:
                return None
            overrides = {
                name: override.to_mapping() for name, override in config.lsp.servers.items()
            }
            specs = build_server_specs(overrides)
            manager_cls = self._lsp_manager_factory()
            tool_cls = self._lsp_tool_factory()
            manager = manager_cls(
                self._workspace_root,
                servers=specs,
                request_timeout=config.lsp.request_timeout_seconds,
                diagnostics_wait_seconds=config.lsp.diagnostics_wait_seconds,
            )
            self._lsp_tool = tool_cls(manager, workspace_root=self._workspace_root)
            logger.info("LSP manager initialized for %s", self._workspace_root)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Error initializing LSP manager: %s", exc)
        return self._lsp_tool

    def ensure_mcp_initialized(self, registry: ToolRegistry) -> ToolRegistry:
        """Lazily initialize MCP servers and register discovered tools onto ``registry``.

        Safe to call concurrently: the warm-up worker and a first turn can race, so
        the check-and-connect is serialized and late callers see already-registered tools.
        """
        with self._mcp_lock:
            if self._mcp_initialized:
                return registry
            config = self._resolve_config()
            if isinstance(config, Config) and config.is_cli_backend:
                return registry
            self._mcp_initialized = True
            try:
                manager = self._get_or_create_mcp_manager(config)
                if manager is None:
                    return registry
                return self._register_discovered_mcp_tools(manager, registry)
            except (ConfigError, OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Error initializing MCP manager: %s", exc)
                return registry

    def close(self, registry: ToolRegistry) -> None:
        """Synchronously unregister MCP tools and close owned MCP, background, and LSP resources."""
        try:
            self._unregister_mcp_tools(registry)
            if self._owns_mcp_manager and self._mcp_manager is not None:
                self._mcp_manager.close()
            self._reset_mcp_state()
        finally:
            try:
                if self._owns_background_tasks:
                    self._background_tasks.close()
            finally:
                self._close_lsp_if_owned()

    async def aclose(self, registry: ToolRegistry) -> None:
        """Asynchronously unregister MCP tools and close owned MCP, background, and LSP resources."""
        try:
            self._unregister_mcp_tools(registry)
            if self._owns_mcp_manager and self._mcp_manager is not None:
                await asyncio.to_thread(self._mcp_manager.close)
            self._reset_mcp_state()
        finally:
            try:
                if self._owns_background_tasks:
                    await self._background_tasks.aclose()
            finally:
                self._close_lsp_if_owned()

    def untrusted_project_sources(self) -> tuple[str, ...]:
        """Return sorted relative paths of untrusted project hooks and stdio MCP configs."""
        config = self._resolve_config()
        if not isinstance(config, Config):
            return ()
        return collect_untrusted_source_paths(config.hooks, config.mcp, self._workspace_root)

    def untrusted_project_warning(self) -> str | None:
        """Return combined warning text for skipped untrusted hooks and stdio MCP servers."""
        config = self._resolve_config()
        if not isinstance(config, Config):
            return None
        trusted = config.hooks.is_project_trusted(self._workspace_root)
        parts = [
            msg
            for msg in (
                format_untrusted_project_hooks_warning(config.hooks, self._workspace_root),
                format_untrusted_project_mcp_warning(
                    config.mcp, self._workspace_root, trusted=trusted
                ),
            )
            if msg is not None
        ]
        return "\n".join(parts) if parts else None

    def reset_trust_dependent_resources(self) -> None:
        """Reset cached hook runner and MCP initialization after workspace trust changes."""
        self._hook_runner = None
        if not self._mcp_initialized or not self._registered_mcp_tools:
            self._mcp_initialized = False

    def _get_or_create_mcp_manager(self, config: Config) -> MCPManager | None:
        if self._mcp_manager is not None:
            return self._mcp_manager
        if not isinstance(config, Config) or not config.mcp.enabled:
            return None
        trust_project_stdio = config.hooks.is_project_trusted(self._workspace_root)
        mcp_warning = format_untrusted_project_mcp_warning(
            config.mcp, self._workspace_root, trusted=trust_project_stdio
        )
        if mcp_warning is not None:
            logger.warning("%s", mcp_warning)
        mappings = config.mcp.to_spec_mappings(trust_project_stdio=trust_project_stdio)
        if not mappings:
            return None
        specs = build_mcp_server_specs(mappings, self._workspace_root)
        self._mcp_manager = MCPManager(self._workspace_root, specs)
        return self._mcp_manager

    def _register_discovered_mcp_tools(
        self,
        manager: MCPManager,
        registry: ToolRegistry,
    ) -> ToolRegistry:
        discovered = manager.connect_all()
        if not discovered:
            return registry
        target = ToolRegistry(registry) if registry is self._default_registry else registry
        for tool in build_mcp_tools(manager, discovered):
            if tool.name in target:
                logger.warning("Skipping duplicate MCP tool name '%s'", tool.name)
                continue
            target.register(tool)
            self._registered_mcp_tools.append(tool.name)
        return target

    def _unregister_mcp_tools(self, registry: ToolRegistry) -> None:
        for name in self._registered_mcp_tools:
            registry.unregister(name)
        self._registered_mcp_tools.clear()

    def _reset_mcp_state(self) -> None:
        self._mcp_manager = None
        self._mcp_initialized = False

    def _close_lsp_if_owned(self) -> None:
        if self._owns_lsp_tool and self._lsp_tool is not None:
            self._lsp_tool.close()
            self._lsp_tool = None
            self._lsp_initialized = False
