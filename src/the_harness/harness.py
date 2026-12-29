from __future__ import annotations

import asyncio
import inspect
import logging
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from openai import AsyncOpenAI

from the_harness.config import Config, ConfigError, ModelSpec, load_config, switch_config_model
from the_harness.lsp import LSPManager, build_server_specs
from the_harness.mcp import MCPManager
from the_harness.mcp import build_server_specs as build_mcp_server_specs
from the_harness.prompt import (
    build_system_prompt,
    format_skills_section,
    resolve_prompt_mentions,
)
from the_harness.prompt.parser import slash_commands_in_prompt
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    DEFAULT_PERMISSION_MODE,
    AgentBackend,
    AgentEvent,
    AgentLoop,
    BackendPreflightError,
    CheckpointStore,
    CompactionError,
    CompactionResult,
    Compactor,
    HookRunner,
    HookRunResult,
    PermissionPolicy,
    ReasoningEffort,
    SessionStartSource,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnUsage,
    UndoResult,
    allowed_reasoning_efforts,
    clamp_reasoning_effort,
    create_cli_backend,
    next_reasoning_effort,
    preflight_cli_backend_sync,
)
from the_harness.session import (
    ImageBlock,
    Message,
    Session,
    SessionStore,
    session_from_raw_messages,
)
from the_harness.skills.loader import identified_claude_skills
from the_harness.tools import (
    FileSnapshot,
    ToolContext,
    ToolRegistry,
    WebSearchProvider,
    build_default_registry,
    build_mcp_tools,
    build_web_search_provider,
)
from the_harness.tools.lsp import LSPTool

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from contextlib import AbstractContextManager

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.runtime import RetryPolicy
    from the_harness.skills.skill import AsyncSubagentRunner, Skill, SubagentOptions

SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent running a task on behalf of a parent agent. Complete the task "
    "using the available tools. Your final message is returned verbatim to the parent "
    "agent as the result, so end with a concise, self-contained answer."
)

logger = logging.getLogger(__name__)
_DEFAULT_REGISTRY = build_default_registry()
_PERSIST_EVENTS = (TurnUsage, ToolCallStart, ToolCallResult, TurnComplete, TurnError)


def build_async_client(config: Config) -> AsyncOpenAI:
    """Create an ``AsyncOpenAI`` client configured from ``config``."""
    api_key = config.resolve_api_key()
    return AsyncOpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.request_timeout_seconds,
        max_retries=0,
    )


class Harness:
    """Orchestrates sessions, tools, LSP state, subagents, and ``AgentLoop`` execution."""

    def __init__(  # noqa: PLR0913
        self,
        config: Config | None = None,
        *,
        workspace_root: Path | None = None,
        registry: ToolRegistry | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_budget_usd: float | None = None,
        permission_policy: PermissionPolicy | None = None,
        lsp_tool: LSPTool | None = None,
        mcp_manager: MCPManager | None = None,
        web_search_provider: WebSearchProvider | None = None,
        client: AsyncOpenAI | None = None,
        client_factory: Callable[[Config], AsyncOpenAI] | None = None,
        backend_factory: Callable[..., AgentBackend] | None = None,
        reasoning_effort: ReasoningEffort = ReasoningEffort.off,
        context_safety_reserve: int | None = None,
        session_store: SessionStore | None = None,
        checkpoint_store: CheckpointStore | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._config = config
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.registry = registry if registry is not None else build_default_registry()
        self.max_turns = max_turns
        self.max_budget_usd = max_budget_usd
        default_rules = config.permission_rules if isinstance(config, Config) else None
        self.permission_policy = (
            permission_policy
            if permission_policy is not None
            else PermissionPolicy(mode=DEFAULT_PERMISSION_MODE, rules=default_rules)
        )
        self._explicit_workspace_root = workspace_root
        self._lsp_tool = lsp_tool
        self._lsp_initialized = lsp_tool is not None
        self._owns_lsp_tool = lsp_tool is None
        self._mcp_manager = mcp_manager
        self._mcp_initialized = False
        self._owns_mcp_manager = mcp_manager is None
        self._registered_mcp_tools: list[str] = []
        self._web_search_provider = web_search_provider
        self._web_search_initialized = web_search_provider is not None
        self._client = client
        self._client_factory = client_factory
        self._backend_factory = backend_factory
        self._cli_backend: AgentBackend | None = None
        self._preflight_verified_provider: str | None = None
        self._reasoning_effort = reasoning_effort
        if isinstance(config, Config):
            self._clamp_reasoning_for_spec(config.active_model_spec())
        self._known_models: set[tuple[str, str]] = set()
        self._context_safety_reserve = context_safety_reserve
        self._session_store = session_store if session_store is not None else SessionStore()
        self._checkpoint_store = (
            checkpoint_store if checkpoint_store is not None else CheckpointStore()
        )
        self._retry_policy = retry_policy
        self._file_snapshots: dict[Path, FileSnapshot] = {}
        self._hook_runner: HookRunner | None = None

    @property
    def config(self) -> Config:
        """Return the resolved runtime configuration for this harness."""
        return self._resolve_config()

    @property
    def session_store(self) -> SessionStore:
        """Return the session store used to persist workspace sessions."""
        return self._session_store

    @property
    def checkpoint_depth(self) -> int:
        """Return the number of checkpointed turns available for ``/undo``."""
        return self._checkpoint_store.depth

    def turn_checkpoint(self) -> AbstractContextManager[None]:
        """Return a context manager grouping mutations within a single user turn."""
        return self._checkpoint_store.turn()

    def undo_last_turn(self) -> UndoResult | None:
        """Roll back the most recent checkpointed turn and sync snapshots/LSP state."""
        return self._checkpoint_store.undo(
            file_snapshots=self._file_snapshots,
            lsp_tool=self._lsp_tool if self._lsp_initialized else None,
        )

    def reset_turn_state(self) -> None:
        """Clear file checkpoints, read snapshots, and idle CLI backend subprocesses."""
        self._checkpoint_store.clear()
        self._file_snapshots.clear()
        self._close_cli_backend_sync()

    def close(self) -> None:
        """Shut down harness-owned resources such as LSP, MCP, and CLI backend subprocesses."""
        try:
            self._close_cli_backend_sync()
        finally:
            try:
                self._unregister_mcp_tools()
                if self._owns_mcp_manager and self._mcp_manager is not None:
                    self._mcp_manager.close()
                self._mcp_manager = None
                self._mcp_initialized = False
            finally:
                if self._owns_lsp_tool and self._lsp_tool is not None:
                    self._lsp_tool.close()
                    self._lsp_tool = None
                    self._lsp_initialized = False

    async def aclose(self) -> None:
        """Asynchronously shut down harness-owned CLI backend, MCP, and LSP subprocesses."""
        try:
            await self._aclose_cli_backend()
        finally:
            try:
                self._unregister_mcp_tools()
                if self._owns_mcp_manager and self._mcp_manager is not None:
                    await asyncio.to_thread(self._mcp_manager.close)
                self._mcp_manager = None
                self._mcp_initialized = False
            finally:
                if self._owns_lsp_tool and self._lsp_tool is not None:
                    self._lsp_tool.close()
                    self._lsp_tool = None
                    self._lsp_initialized = False

    def untrusted_project_hooks_warning(self) -> str | None:
        """Return an actionable warning when project hooks are skipped for this workspace."""
        return self._get_hook_runner().untrusted_project_hooks_warning()

    async def run_session_start_hooks(
        self,
        session: Session,
        *,
        resumed: bool = False,
        source: SessionStartSource = "new",
        force: bool = False,
    ) -> tuple[HookRunResult, ...]:
        """Run configured ``SessionStart`` hooks for ``session``."""
        return await self._get_hook_runner().run_session_start(
            session,
            resumed=resumed,
            source=source,
            force=force,
        )

    def preflight_sync(self) -> None:
        """Verify binary and auth requirements for the active backend synchronously."""
        config = self._resolve_config()
        if not isinstance(config, Config) or not config.is_cli_backend:
            return
        preflight_cli_backend_sync(config.active_provider())
        self._preflight_verified_provider = config.provider

    def bind_resumed_session(self, session: Session) -> bool:
        """Bind a resumed session, rejecting incompatible backends with ``ConfigError``."""
        config = self._resolve_config()
        if not isinstance(config, Config):
            self._close_cli_backend_sync()
            return False
        session_transport = session.backend_transport or "openai_compat"
        session_provider = session.backend_provider
        if session_transport != "openai_compat":
            profile = config.providers.get(session_provider) if session_provider else None
            if profile is None or profile.transport != session_transport:
                raise ConfigError(
                    f"Cannot resume session '{session.id}': backend "
                    f"'{session_provider or session_transport}' ({session_transport}) is not "
                    "configured in this workspace. Configure that provider or run /clear or "
                    f"/fork to start a fresh session on '{config.provider}'."
                )
            self._close_cli_backend_sync()
            if session_provider != config.provider:
                self._preflight_verified_provider = None
                self._config = replace(
                    config,
                    provider=session_provider,
                    model=profile.default_model,
                    base_url=profile.base_url,
                    api_key_env=profile.api_key_env,
                    requires_api_key=profile.requires_api_key,
                )
                self._known_models.add((self._config.provider, self._config.model))
                self._clamp_reasoning_for_spec(self._config.active_model_spec())
                return True
            return False
        if config.is_cli_backend:
            raise ConfigError(
                f"Cannot resume OpenAI-compatible session '{session.id}' while CLI backend "
                f"'{config.provider}' ({config.transport}) is active. Switch to an "
                "OpenAI-compatible provider or run /clear or /fork to start a fresh session."
            )
        self._close_cli_backend_sync()
        return False

    @property
    def reasoning_effort(self) -> ReasoningEffort:
        """Return the active reasoning-effort setting."""
        return self._reasoning_effort

    @property
    def known_models(self) -> frozenset[tuple[str, str]]:
        """Return provider/model pairs seen during this harness lifecycle."""
        config = self._resolve_config()
        self._known_models.add((config.provider, config.model))
        return frozenset(self._known_models)

    def known_secrets(self) -> tuple[str, ...]:
        """Return resolved provider API keys for defense-in-depth display redaction."""
        secrets: list[str] = []
        client_key = getattr(self._client, "api_key", None)
        if isinstance(client_key, str) and client_key.strip():
            secrets.append(client_key.strip())
        if isinstance(self._config, Config):
            try:
                resolved = self._config.resolve_api_key()
            except ConfigError:
                resolved = ""
            if resolved:
                secrets.append(resolved)
            if self._config.web_search.is_configured():
                try:
                    search_key = self._config.web_search.resolve_api_key()
                except ConfigError:
                    search_key = None
                if search_key:
                    secrets.append(search_key)
            secrets.extend(self._config.mcp.resolve_secret_values())
        return tuple(dict.fromkeys(secrets))

    def update_catalog_models(self, catalog_models: Mapping[str, ModelSpec]) -> None:
        """Merge refreshed catalog model metadata into the active config snapshot."""
        if not catalog_models or not isinstance(self._config, Config):
            return
        self._config = replace(self._config, models={**self._config.models, **catalog_models})
        self._clamp_reasoning_for_spec(self._config.active_model_spec())

    def switch_model(self, target: str, *, session: Session | None = None) -> Config:
        """Switch the active model, enforcing backend-switch guards for active sessions."""
        old_config = self._resolve_config()
        new_config = switch_config_model(old_config, target, extra_models=self._known_models)
        backend_changed = old_config.transport != new_config.transport or (
            old_config.is_cli_backend and old_config.provider != new_config.provider
        )
        if backend_changed and session is not None and _session_has_history(session):
            raise ConfigError(
                f"Cannot switch backends mid-conversation "
                f"({old_config.provider} [{old_config.transport}] -> "
                f"{new_config.provider} [{new_config.transport}]). "
                "Run /clear or /fork to start a fresh session on the new backend."
            )
        connection_changed = (
            new_config.provider != old_config.provider
            or new_config.base_url != old_config.base_url
            or new_config.api_key_env != old_config.api_key_env
        )
        if new_config.provider != old_config.provider:
            self._preflight_verified_provider = None
        if new_config.is_cli_backend:
            self._close_cli_backend_sync()
            if session is not None and not _session_has_history(session):
                session.backend_transport = new_config.transport
                session.backend_provider = new_config.provider
        elif connection_changed:
            self._close_cli_backend_sync()
            if session is not None and not _session_has_history(session):
                session.backend_transport = None
                session.backend_provider = None
                session.backend_session_id = None
            if self._client is not None:
                builder = self._client_factory or build_async_client
                self._client = builder(new_config)
            elif self._client_factory is None:
                new_config.resolve_api_key()
        self._config = new_config
        self._known_models.add((new_config.provider, new_config.model))
        self._clamp_reasoning_for_spec(new_config.active_model_spec())
        logger.info("Switched model to %s:%s", new_config.provider, new_config.model)
        return new_config

    def set_reasoning_effort(self, effort: ReasoningEffort) -> ReasoningEffort:
        """Update the active reasoning-effort level for subsequent turns."""
        self._reasoning_effort = effort
        logger.info("Set reasoning effort to %s", effort.value)
        return effort

    def cycle_reasoning_effort(self) -> ReasoningEffort:
        """Advance reasoning effort to the next allowed value for the active model."""
        spec = self._resolve_config().active_model_spec()
        return self.set_reasoning_effort(next_reasoning_effort(self._reasoning_effort, spec))

    def create_session(
        self,
        *,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> Session:
        """Create a session initialized with the assembled system prompt and skills."""
        config = self._resolve_config()
        if config.is_cli_backend:
            session = Session(
                workspace_root=self.workspace_root,
                backend_transport=config.transport,
                backend_provider=config.provider,
            )
            self._persist_session(session)
            return session
        self._ensure_mcp_initialized()
        skills = self._load_skills(
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        system_messages = self._build_system_messages(
            skills=skills,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        session = session_from_raw_messages(system_messages, self.workspace_root)
        self._persist_session(session)
        return session

    def subagent_messages(
        self,
        body: str,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> list[ChatCompletionMessageParam]:
        """Build the initial, isolated conversation for a forked skill subagent."""
        skills = self._load_skills(
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT}
        ]
        messages.extend(_skills_system_messages(skills))
        messages.append({"role": "user", "content": body})
        return messages

    async def initialize_messages(
        self,
        content: str,
        *,
        subagent_runner: AsyncSubagentRunner | None = None,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> list[ChatCompletionMessageParam]:
        """Build initial system and user messages, expanding slash-command skills."""
        await asyncio.to_thread(self._ensure_mcp_initialized)
        skills = self._load_skills(
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        return await self._build_initial_messages(
            content,
            skills=skills,
            subagent_runner=subagent_runner,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    async def _build_initial_messages(  # noqa: PLR0913
        self,
        content: str,
        *,
        skills: dict[str, Skill],
        subagent_runner: AsyncSubagentRunner | None = None,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> list[ChatCompletionMessageParam]:
        system_messages = self._build_system_messages(
            skills=skills,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        config = self._resolve_config()
        resolution = await asyncio.to_thread(
            resolve_prompt_mentions,
            content,
            self.workspace_root,
            max_image_bytes=config.max_image_bytes,
        )
        user_text = resolution.content
        if skills:
            slash_commands = slash_commands_in_prompt(content, skills)
            if slash_commands:
                skill_details = [
                    await skills[cmd].resolve(args, subagent_runner=subagent_runner)
                    for cmd, args in slash_commands.items()
                ]
                user_text = resolution.apply_to("\n".join(skill_details))

        user_message = _build_user_message_param(user_text, resolution.images)
        return [*system_messages, user_message]

    async def stream(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> AsyncIterator[AgentEvent]:
        """Yield typed runtime events while running ``AgentLoop`` or a CLI backend."""
        config = self._resolve_config()
        if config.is_cli_backend:
            try:
                backend = self._get_or_create_cli_backend(config)
            except BackendPreflightError as exc:
                yield TurnError(turn=1, message=str(exc), cause=exc.cause)
                return
            await self.run_session_start_hooks(session, resumed=False, source="new")
            async with aclosing(self._stream_and_persist(backend, session)) as events:
                async for event in events:
                    yield event
            return
        await asyncio.to_thread(self._ensure_mcp_initialized)
        client = self._resolve_client()
        owns_client = self._client is None
        allowed_read_paths: set[Path] = set()
        runner = self.make_subagent_runner(
            client=client,
            allowed_read_paths=allowed_read_paths,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        model_spec = config.active_model_spec()
        ctx = ToolContext(
            workspace_root=self.workspace_root,
            lsp_tool=self._get_lsp_tool(),
            web_search_provider=self._get_web_search_provider(),
            subagent_runner=runner,
            file_snapshots=self._file_snapshots,
            allowed_read_paths=allowed_read_paths,
            supports_vision=model_spec.supports_vision,
            max_image_bytes=config.max_image_bytes,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        loop = self._build_loop(ctx, client)
        try:
            async with aclosing(self._stream_and_persist(loop, session)) as events:
                async for event in events:
                    yield event
        finally:
            if owns_client:
                await _close_if_async(client)

    async def run(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> str | None:
        """Run ``AgentLoop`` over ``session`` and return the final assistant content."""
        final_content: str | None = None
        async for event in self.stream(
            session,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        ):
            if on_event is not None:
                on_event(event)
            if isinstance(event, TurnComplete):
                final_content = event.content
        return final_content

    async def compact_session(
        self,
        session: Session,
        *,
        focus: str | None = None,
    ) -> CompactionResult:
        """Summarize ``session`` history, persisting the raw transcript before replacing it.

        Raises ``CompactionError`` (leaving ``session`` unchanged) when compaction fails.
        """
        config = self._resolve_config()
        if config.is_cli_backend:
            raise CompactionError(
                f"Conversation compaction is managed natively by the '{config.provider}' CLI backend."
            )
        client = self._resolve_client()
        owns_client = self._client is None
        compactor = Compactor(
            config,
            client,
            applier=self._record_compaction,
            safety_reserve_override=self._context_safety_reserve,
            retry_policy=self._retry_policy,
            secrets=self.known_secrets(),
        )
        try:
            return await compactor.compact(session, focus=focus, tools=self.registry.catalog())
        finally:
            if owns_client:
                await _close_if_async(client)

    async def run_prompt(  # noqa: PLR0913
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        on_event: Callable[[AgentEvent], None] | None = None,
        on_complete: Callable[[Session], None] | None = None,
    ) -> str | None:
        """Initialize messages for ``prompt`` and run the active backend to completion."""
        config = self._resolve_config()
        if config.is_cli_backend:
            return await self._run_cli_prompt(
                prompt,
                config=config,
                on_event=on_event,
                on_complete=on_complete,
            )
        client = self._resolve_client()
        owns_client = self._client is None
        allowed_read_paths: set[Path] = set()
        try:
            await asyncio.to_thread(self._ensure_mcp_initialized)
            skills = self._load_skills(
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            prompt_registry = _prompt_skill_registry(prompt, skills, self.registry)
            runner = self.make_subagent_runner(
                client=client,
                allowed_read_paths=allowed_read_paths,
                registry=prompt_registry,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            raw_messages = await self._build_initial_messages(
                prompt,
                skills=skills,
                subagent_runner=runner,
                system_prompt=system_prompt,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            session = session_from_raw_messages(raw_messages, self.workspace_root)
            await self.run_session_start_hooks(session, resumed=False, source="new")
            result = await self._run_with_client(
                session,
                client=client,
                runner=runner,
                allowed_read_paths=allowed_read_paths,
                registry=prompt_registry,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
                on_event=on_event,
            )
        finally:
            if owns_client:
                await _close_if_async(client)
        if on_complete is not None:
            on_complete(session)
        return result

    def run_sync(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> str | None:
        """Run ``session`` synchronously via ``asyncio.run``."""
        return asyncio.run(
            self.run(
                session,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
                on_event=on_event,
            )
        )

    def make_subagent_runner(  # noqa: PLR0913
        self,
        *,
        client: AsyncOpenAI,
        allowed_read_paths: set[Path] | None = None,
        registry: ToolRegistry | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> AsyncSubagentRunner:
        """Build an async subagent runner sharing this harness's policy and tools."""
        shared_read_paths = allowed_read_paths if allowed_read_paths is not None else set()
        return self._build_subagent_runner(
            parent_registry=registry if registry is not None else self.registry,
            base_client=client,
            base_config=None,
            shared_read_paths=shared_read_paths,
            lsp_tool=self._get_lsp_tool(),
            on_event=on_event,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    def _build_subagent_runner(  # noqa: PLR0913
        self,
        *,
        parent_registry: ToolRegistry,
        base_client: AsyncOpenAI,
        base_config: Config | None,
        shared_read_paths: set[Path],
        lsp_tool: LSPTool | None,
        on_event: Callable[[AgentEvent], None] | None,
        user_config_dir: Path | None,
        include_user_global: bool,
    ) -> AsyncSubagentRunner:
        async def _runner(body: str, *, options: SubagentOptions | None = None) -> str | None:
            active_base_config = base_config if base_config is not None else self._resolve_config()
            model_override = options.model if options is not None else None
            allowed_tools = options.allowed_tools if options is not None else None
            try:
                sub_config, sub_client, owns_client = self._resolve_subagent_target(
                    active_base_config, base_client, model_override
                )
            except ConfigError as exc:
                logger.warning("Invalid skill model override %r: %s", model_override, exc)
                return f"Error: invalid skill model override '{model_override}': {exc}"

            sub_registry = _filter_tool_registry(parent_registry, allowed_tools)
            child_runner = self._build_subagent_runner(
                parent_registry=sub_registry,
                base_client=sub_client,
                base_config=sub_config,
                shared_read_paths=shared_read_paths,
                lsp_tool=lsp_tool,
                on_event=on_event,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            sub_session = session_from_raw_messages(
                self.subagent_messages(
                    body,
                    user_config_dir=user_config_dir,
                    include_user_global=include_user_global,
                ),
                self.workspace_root,
            )
            model_spec = sub_config.active_model_spec()
            sub_ctx = ToolContext(
                workspace_root=self.workspace_root,
                lsp_tool=lsp_tool,
                web_search_provider=self._get_web_search_provider(),
                subagent_runner=child_runner,
                file_snapshots=self._file_snapshots,
                allowed_read_paths=shared_read_paths,
                supports_vision=model_spec.supports_vision,
                max_image_bytes=sub_config.max_image_bytes,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            sub_loop = self._build_loop(
                sub_ctx,
                sub_client,
                config=sub_config,
                registry=sub_registry,
                persist_compaction=False,
                enable_session_hooks=False,
            )
            try:
                return await _drain_loop(sub_loop, sub_session, on_event=on_event)
            finally:
                if owns_client:
                    await _close_if_async(sub_client)

        return _runner

    def _resolve_subagent_target(
        self,
        base_config: Config,
        base_client: AsyncOpenAI,
        model_override: str | None,
    ) -> tuple[Config, AsyncOpenAI, bool]:
        if model_override is None:
            return base_config, base_client, False
        target_config = switch_config_model(
            base_config, model_override, extra_models=self._known_models
        )
        if target_config.is_cli_backend:
            raise ConfigError(
                f"CLI backend '{target_config.provider}' ({target_config.transport}) "
                "is not supported for forked skill subagents"
            )
        connection_changed = (
            target_config.provider != base_config.provider
            or target_config.base_url != base_config.base_url
            or target_config.api_key_env != base_config.api_key_env
        )
        if not connection_changed:
            return target_config, base_client, False
        builder = self._client_factory or build_async_client
        return target_config, builder(target_config), True

    async def _run_with_client(  # noqa: PLR0913
        self,
        session: Session,
        *,
        client: AsyncOpenAI,
        runner: AsyncSubagentRunner,
        allowed_read_paths: set[Path],
        registry: ToolRegistry | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> str | None:
        config = self._resolve_config()
        model_spec = config.active_model_spec()
        ctx = ToolContext(
            workspace_root=self.workspace_root,
            lsp_tool=self._get_lsp_tool(),
            web_search_provider=self._get_web_search_provider(),
            subagent_runner=runner,
            file_snapshots=self._file_snapshots,
            allowed_read_paths=allowed_read_paths,
            supports_vision=model_spec.supports_vision,
            max_image_bytes=config.max_image_bytes,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        loop = self._build_loop(ctx, client, registry=registry)
        final_content: str | None = None
        async with aclosing(self._stream_and_persist(loop, session)) as events:
            async for event in events:
                if on_event is not None:
                    on_event(event)
                if isinstance(event, TurnComplete):
                    final_content = event.content
        return final_content

    def _build_loop(  # noqa: PLR0913
        self,
        ctx: ToolContext,
        client: AsyncOpenAI,
        *,
        config: Config | None = None,
        registry: ToolRegistry | None = None,
        persist_compaction: bool = True,
        enable_session_hooks: bool = True,
    ) -> AgentLoop:
        active_config = config if config is not None else self._resolve_config()
        effort = clamp_reasoning_effort(self._reasoning_effort, active_config.active_model_spec())
        return AgentLoop(
            config=active_config,
            registry=registry if registry is not None else self.registry,
            ctx=ctx,
            client=client,
            max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd,
            permission_policy=self.permission_policy,
            retry_policy=self._retry_policy,
            reasoning_effort=effort,
            context_safety_reserve=self._context_safety_reserve,
            checkpoint_store=self._checkpoint_store,
            compaction_applier=self._record_compaction if persist_compaction else None,
            hook_runner=self._get_hook_runner(),
            enable_session_hooks=enable_session_hooks,
        )

    async def _run_cli_prompt(
        self,
        prompt: str,
        *,
        config: Config,
        on_event: Callable[[AgentEvent], None] | None = None,
        on_complete: Callable[[Session], None] | None = None,
    ) -> str | None:
        resolution = await asyncio.to_thread(
            resolve_prompt_mentions,
            prompt,
            self.workspace_root,
            max_image_bytes=config.max_image_bytes,
        )
        session = Session(
            workspace_root=self.workspace_root,
            backend_transport=config.transport,
            backend_provider=config.provider,
        )
        image_blocks = tuple(ImageBlock.from_payload(img) for img in resolution.images)
        session.add_user_message(resolution.content, content_blocks=image_blocks)
        final_content: str | None = None
        try:
            backend = self._get_or_create_cli_backend(config)
            await self.run_session_start_hooks(session, resumed=False, source="new")
            async with aclosing(self._stream_and_persist(backend, session)) as events:
                async for event in events:
                    if on_event is not None:
                        on_event(event)
                    if isinstance(event, TurnComplete):
                        final_content = event.content
        finally:
            await self._aclose_cli_backend()
        if on_complete is not None:
            on_complete(session)
        return final_content

    def _get_or_create_cli_backend(self, config: Config) -> AgentBackend:
        if self._cli_backend is not None and self._cli_backend.transport == config.transport:
            return self._cli_backend
        self._close_cli_backend_sync()
        if self._backend_factory is not None:
            self._cli_backend = self._backend_factory(
                config,
                workspace_root=self.workspace_root,
                permission_policy=self.permission_policy,
                max_turns=self.max_turns,
            )
            return self._cli_backend
        skip_preflight = self._preflight_verified_provider == config.provider
        self._cli_backend = create_cli_backend(
            config,
            workspace_root=self.workspace_root,
            permission_policy=self.permission_policy,
            max_turns=self.max_turns,
            skip_preflight=skip_preflight,
        )
        return self._cli_backend

    def _close_cli_backend_sync(self) -> None:
        backend = self._cli_backend
        self._cli_backend = None
        if backend is not None:
            backend.close()

    async def _aclose_cli_backend(self) -> None:
        backend = self._cli_backend
        self._cli_backend = None
        if backend is not None:
            await backend.aclose()

    def _record_compaction(self, session: Session, messages: list[Message], summary: str) -> None:
        self._session_store.record_compaction(session, messages, summary=summary)

    async def _stream_and_persist(
        self,
        loop: AgentBackend,
        session: Session,
    ) -> AsyncIterator[AgentEvent]:
        self._persist_session(session)
        try:
            with self._checkpoint_store.turn():
                async with aclosing(loop.run(session)) as events:
                    async for event in events:
                        if isinstance(event, _PERSIST_EVENTS):
                            self._persist_session(session)
                        if loop.is_delegated and isinstance(event, TurnComplete):
                            await self._get_hook_runner().run_turn_complete(session, event)
                        yield event
        finally:
            self._persist_session(session)

    def _persist_session(self, session: Session) -> None:
        try:
            self._session_store.save_session(session)
        except OSError as exc:
            logger.warning("Failed to persist session %s: %s", session.id, exc)

    def _resolve_config(self) -> Config:
        if self._config is None:
            self._config = load_config()
            if isinstance(self._config, Config):
                self._clamp_reasoning_for_spec(self._config.active_model_spec())
        if isinstance(self._config, Config):
            self._known_models.add((self._config.provider, self._config.model))
        return self._config

    def _clamp_reasoning_for_spec(self, spec: ModelSpec) -> bool:
        if not spec.supports_reasoning:
            return False
        if self._reasoning_effort in allowed_reasoning_efforts(spec):
            return False
        self._reasoning_effort = clamp_reasoning_effort(self._reasoning_effort, spec)
        return True

    def _resolve_client(self) -> AsyncOpenAI:
        if self._client is not None:
            return self._client
        builder = self._client_factory or build_async_client
        return builder(self._resolve_config())

    def _get_hook_runner(self) -> HookRunner:
        if self._hook_runner is None:
            config = self._resolve_config()
            self._hook_runner = HookRunner(
                config.hooks,
                self.workspace_root,
                get_provider_model=lambda: (
                    self._resolve_config().provider,
                    self._resolve_config().model,
                ),
                get_permission_mode=lambda: self.permission_policy.mode.value,
                get_secrets=self.known_secrets,
            )
        return self._hook_runner

    def _get_web_search_provider(self) -> WebSearchProvider | None:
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

    def _get_lsp_tool(self) -> LSPTool | None:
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
            manager = LSPManager(
                self.workspace_root,
                servers=specs,
                request_timeout=config.lsp.request_timeout_seconds,
                diagnostics_wait_seconds=config.lsp.diagnostics_wait_seconds,
            )
            self._lsp_tool = LSPTool(manager, workspace_root=self.workspace_root)
            logger.info("LSP manager initialized for %s", self.workspace_root)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Error initializing LSP manager: %s", exc)
        return self._lsp_tool

    def _ensure_mcp_initialized(self) -> None:
        if self._mcp_initialized:
            return
        config = self._resolve_config()
        if isinstance(config, Config) and config.is_cli_backend:
            return
        self._mcp_initialized = True
        try:
            manager = self._get_or_create_mcp_manager(config)
            if manager is None:
                return
            self._register_discovered_mcp_tools(manager)
        except (ConfigError, OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Error initializing MCP manager: %s", exc)

    def _get_or_create_mcp_manager(self, config: Config) -> MCPManager | None:
        if self._mcp_manager is not None:
            return self._mcp_manager
        if not isinstance(config, Config) or not config.mcp.enabled:
            return None
        mappings = config.mcp.to_spec_mappings()
        if not mappings:
            return None
        specs = build_mcp_server_specs(mappings, self.workspace_root)
        self._mcp_manager = MCPManager(self.workspace_root, specs)
        return self._mcp_manager

    def _register_discovered_mcp_tools(self, manager: MCPManager) -> None:
        discovered = manager.connect_all()
        if not discovered:
            return
        if self.registry is _DEFAULT_REGISTRY:
            self.registry = ToolRegistry(self.registry)
        for tool in build_mcp_tools(manager, discovered):
            if tool.name in self.registry:
                logger.warning("Skipping duplicate MCP tool name '%s'", tool.name)
                continue
            self.registry.register(tool)
            self._registered_mcp_tools.append(tool.name)

    def _unregister_mcp_tools(self) -> None:
        for name in self._registered_mcp_tools:
            self.registry.unregister(name)
        self._registered_mcp_tools.clear()

    def _load_skills(
        self,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> dict[str, Skill]:
        if (
            self._explicit_workspace_root is None
            and user_config_dir is None
            and include_user_global
        ):
            return identified_claude_skills()
        return identified_claude_skills(
            workspace_root=self._explicit_workspace_root,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    def _build_system_messages(
        self,
        *,
        skills: dict[str, Skill],
        system_prompt: str | None,
        user_config_dir: Path | None,
        include_user_global: bool,
    ) -> list[ChatCompletionMessageParam]:
        if system_prompt is not None:
            return [{"role": "system", "content": system_prompt}, *_skills_system_messages(skills)]
        assembled = build_system_prompt(
            workspace_root=self.workspace_root,
            registry=self.registry,
            skills=skills,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        return [{"role": "system", "content": assembled.render()}]


async def _drain_loop(
    loop: AgentLoop,
    session: Session,
    *,
    on_event: Callable[[AgentEvent], None] | None = None,
) -> str | None:
    final_content: str | None = None
    async for event in loop.run(session):
        if on_event is not None:
            on_event(event)
        if isinstance(event, TurnComplete):
            final_content = event.content
    return final_content


def _build_user_message_param(
    text: str,
    images: tuple[Any, ...],
) -> ChatCompletionMessageParam:
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for image in images:
        image_url: dict[str, Any] = {"url": image.data_uri}
        if image.detail != "auto":
            image_url["detail"] = image.detail
        parts.append({"type": "image_url", "image_url": image_url})
    return cast("ChatCompletionMessageParam", {"role": "user", "content": parts})


def _filter_tool_registry(
    registry: ToolRegistry,
    allowed_tools: tuple[str, ...] | None,
) -> ToolRegistry:
    if allowed_tools is None:
        return registry
    unknown = [name for name in allowed_tools if name not in registry]
    if unknown:
        logger.warning("Ignoring unknown allowed-tools entries for skill: %s", ", ".join(unknown))
    return registry.filter(allowed_tools)


def _prompt_skill_registry(
    prompt: str,
    skills: Mapping[str, Skill],
    base_registry: ToolRegistry,
) -> ToolRegistry:
    if not skills:
        return base_registry
    slash_commands = slash_commands_in_prompt(prompt, skills)
    if not slash_commands:
        return base_registry
    restricted: tuple[str, ...] | None = None
    for cmd in slash_commands:
        skill = skills[cmd]
        if skill.is_forked() or skill.allowed_tools is None:
            continue
        if restricted is None:
            restricted = skill.allowed_tools
        else:
            allowed_set = set(skill.allowed_tools)
            restricted = tuple(name for name in restricted if name in allowed_set)
    return _filter_tool_registry(base_registry, restricted)


def _skills_system_messages(skills: dict[str, Skill]) -> list[ChatCompletionMessageParam]:
    section = format_skills_section(skills)
    if not section:
        return []
    return [{"role": "system", "content": section}]


def _session_has_history(session: Session) -> bool:
    if session.backend_session_id is not None:
        return True
    return any(msg.role in {"user", "assistant"} for msg in session.messages)


async def _close_if_async(client: object) -> None:
    close = getattr(client, "close", None)
    if inspect.iscoroutinefunction(close):
        await close()
