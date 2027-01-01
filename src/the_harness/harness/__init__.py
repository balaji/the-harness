from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from openai import AsyncOpenAI

from the_harness.config import (
    USER_TRUSTED_WORKSPACES_PATH,
    Config,
    ConfigError,
    ModelSpec,
    SelectionStore,
    load_config,
    resolve_model_config,
    save_trusted_workspace,
)
from the_harness.logging import add_logging_secrets
from the_harness.lsp import LSPManager
from the_harness.prompt import build_system_prompt
from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    DEFAULT_PERMISSION_MODE,
    AgentBackend,
    AgentEvent,
    CheckpointStore,
    CompactionResult,
    HookRunResult,
    PermissionPolicy,
    ReasoningEffort,
    RewindOutcome,
    SessionStartSource,
    UndoResult,
    allowed_reasoning_efforts,
    clamp_reasoning_effort,
    next_reasoning_effort,
    preflight_cli_backend_sync,
)
from the_harness.runtime import fork_session as _fork_session
from the_harness.runtime import rewind_session as _rewind_session
from the_harness.session import Message, Session, SessionStore
from the_harness.skills.loader import identified_claude_skills
from the_harness.tools import (
    BackgroundTaskManager,
    FileSnapshot,
    ToolRegistry,
    WebSearchProvider,
    build_default_registry,
)
from the_harness.tools.lsp import LSPTool

from .backends import (
    CliBackendManager,
    compute_model_switch,
    resolve_resumed_backend,
    update_session_backend_metadata,
)
from .execution import PERSIST_EVENTS as _PERSIST_EVENTS
from .execution import HarnessExecutor
from .messages import (
    build_initial_messages,
    build_subagent_messages,
    build_system_messages,
    create_harness_session,
    load_skills,
)
from .messages import filter_tool_registry as _filter_tool_registry
from .messages import prompt_skill_registry as _prompt_skill_registry
from .resources import HarnessResources, collect_known_secrets
from .subagents import drain_events

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from contextlib import AbstractContextManager

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.mcp import MCPManager
    from the_harness.runtime import RetryPolicy, SteeringCallback, UserInputCallback
    from the_harness.skills.skill import AsyncSubagentRunner, Skill

SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent running a task on behalf of a parent agent. Complete the task "
    "using the available tools. Your final message is returned verbatim to the parent "
    "agent as the result, so end with a concise, self-contained answer."
)

logger = logging.getLogger(__name__)
_DEFAULT_REGISTRY = build_default_registry()

__all__ = [
    "DEFAULT_MAX_TURNS",
    "SUBAGENT_SYSTEM_PROMPT",
    "_DEFAULT_REGISTRY",
    "_PERSIST_EVENTS",
    "AsyncOpenAI",
    "Harness",
    "LSPManager",
    "LSPTool",
    "_filter_tool_registry",
    "_prompt_skill_registry",
    "build_async_client",
    "build_system_prompt",
    "identified_claude_skills",
    "load_config",
    "preflight_cli_backend_sync",
]


def build_async_client(config: Config) -> AsyncOpenAI:
    """Create an ``AsyncOpenAI`` client configured from ``config``."""
    return AsyncOpenAI(
        api_key=config.resolve_api_key(),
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
        background_tasks: BackgroundTaskManager | None = None,
        client: AsyncOpenAI | None = None,
        client_factory: Callable[[Config], AsyncOpenAI] | None = None,
        backend_factory: Callable[..., AgentBackend] | None = None,
        reasoning_effort: ReasoningEffort = ReasoningEffort.off,
        context_safety_reserve: int | None = None,
        session_store: SessionStore | None = None,
        checkpoint_store: CheckpointStore | None = None,
        retry_policy: RetryPolicy | None = None,
        selection_store: SelectionStore | None = None,
    ) -> None:
        self._config = config
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self._selection_store = selection_store
        # One-shot: a persisted selection is applied at startup at most once, and never
        # overrides an explicit switch made later in the same process.
        self._selection_restored = False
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
        self._client = client
        self._client_factory = client_factory
        self._backends = CliBackendManager(backend_factory=backend_factory)
        self._reasoning_effort = reasoning_effort
        self._reasoning_effort_explicit = reasoning_effort is not ReasoningEffort.off
        if self._reasoning_effort_explicit and isinstance(config, Config) and config.is_cli_backend:
            self._backends.set_reasoning_effort(reasoning_effort)
        if isinstance(config, Config):
            self._clamp_reasoning_for_spec(config.active_model_spec())
        self._known_models: set[tuple[str, str]] = set()
        self._session_store = session_store if session_store is not None else SessionStore()
        self._checkpoint_store = (
            checkpoint_store if checkpoint_store is not None else CheckpointStore()
        )
        self._file_snapshots: dict[Path, FileSnapshot] = {}
        self._resources = HarnessResources(
            workspace_root=self.workspace_root,
            default_registry=_DEFAULT_REGISTRY,
            permission_policy=self.permission_policy,
            resolve_config=self._resolve_config,
            get_secrets=self.known_secrets,
            lsp_manager_factory=lambda: LSPManager,
            lsp_tool_factory=lambda: LSPTool,
            lsp_tool=lsp_tool,
            mcp_manager=mcp_manager,
            web_search_provider=web_search_provider,
            background_tasks=background_tasks,
        )
        self._executor = HarnessExecutor(
            workspace_root=self.workspace_root,
            file_snapshots=self._file_snapshots,
            known_models=self._known_models,
            checkpoint_store=self._checkpoint_store,
            permission_policy=self.permission_policy,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            context_safety_reserve=context_safety_reserve,
            retry_policy=retry_policy,
            resources=self._resources,
            backends=self._backends,
            resolve_config=self._resolve_config,
            get_registry=lambda: self.registry,
            get_client=lambda: (self._client, self._client_factory or build_async_client),
            get_reasoning_effort=lambda: self._reasoning_effort,
            get_secrets=self.known_secrets,
            ensure_mcp=self._ensure_mcp_initialized,
            load_skills=self._load_skills,
            system_messages=self._system_messages,
            subagent_messages=self.subagent_messages,
            start_hooks=lambda s: self.run_session_start_hooks(s, resumed=False, source="new"),
            persist_session=self._persist_session,
            record_compaction=self._record_compaction,
        )

    @property
    def config(self) -> Config:
        """Return the resolved runtime configuration for this harness."""
        return self._resolve_config()

    @property
    def session_store(self) -> SessionStore:
        """Return the session store used to persist workspace sessions."""
        return self._session_store

    @property
    def background_tasks(self) -> BackgroundTaskManager:
        """Return the harness-scoped background shell task manager."""
        return self._resources.background_tasks

    @property
    def checkpoint_depth(self) -> int:
        """Return the number of checkpointed turns available for ``/undo``."""
        return self._checkpoint_store.depth

    @property
    def reasoning_effort(self) -> ReasoningEffort:
        """Return the active reasoning-effort setting."""
        return self._reasoning_effort

    @property
    def user_input_callback(self) -> UserInputCallback | None:
        """Return the configured async callback for interactive user-input prompts."""
        return self._backends.user_input_callback

    @user_input_callback.setter
    def user_input_callback(self, callback: UserInputCallback | None) -> None:
        """Attach or clear the async callback for interactive user-input prompts."""
        self._backends.set_user_input_callback(callback)

    @property
    def known_models(self) -> frozenset[tuple[str, str]]:
        """Return provider/model pairs seen during this harness lifecycle."""
        config = self._resolve_config()
        self._known_models.add((config.provider, config.model))
        return frozenset(self._known_models)

    def turn_checkpoint(self, *, user_turn: int | None = None) -> AbstractContextManager[None]:
        """Return a context manager grouping mutations within a single user turn."""
        return self._checkpoint_store.turn(user_turn=user_turn)

    def checkpoints_after_turn(self, user_turn: int) -> int:
        """Return how many recorded checkpoints belong to turns strictly after ``user_turn``."""
        return self._checkpoint_store.count_after_turn(user_turn)

    def undo_last_turn(self) -> UndoResult | None:
        """Roll back the most recent checkpointed turn and sync snapshots/LSP state."""
        return self._checkpoint_store.undo(
            file_snapshots=self._file_snapshots,
            lsp_tool=self._resources.lsp_tool_if_initialized,
        )

    def rollback_to_turn(self, user_turn: int) -> UndoResult:
        """Roll back all checkpoints strictly after ``user_turn`` and sync snapshots/LSP state."""
        return self._checkpoint_store.rollback_after_turn(
            user_turn,
            file_snapshots=self._file_snapshots,
            lsp_tool=self._resources.lsp_tool_if_initialized,
        )

    def fork_session(self, session: Session, *, up_to_turn: int | None = None) -> Session:
        """Clone ``session`` into a new persisted session without mutating the original."""
        forked = _fork_session(session, up_to_turn=up_to_turn)
        self._session_store.save_session(forked)
        return forked

    def rewind_session(
        self,
        session: Session,
        *,
        to_turn: int,
        rollback_files: bool = False,
    ) -> tuple[RewindOutcome, UndoResult | None]:
        """Rewind ``session`` through ``to_turn``, persist it, and optionally roll back files."""
        previous_messages = list(session.messages)
        previous_updated_at = session.updated_at
        outcome = _rewind_session(session, to_turn=to_turn)
        try:
            self._session_store.save_session(session)
        except Exception:
            session.messages = previous_messages
            session.updated_at = previous_updated_at
            raise
        undo_result = self.rollback_to_turn(to_turn) if rollback_files else None
        return outcome, undo_result

    def reset_turn_state(self) -> None:
        """Clear file checkpoints, read snapshots, and idle CLI backend subprocesses."""
        self._checkpoint_store.clear()
        self._file_snapshots.clear()
        self._backends.close_sync()

    def warm_mcp_tools(self) -> None:
        """Connect MCP servers and register discovered tools ahead of the first turn.

        Blocking network round-trips make this unsuitable for startup paths; callers
        that need an interactive UI should run it on a background thread. It is
        idempotent, so a later ``stream``/``run_prompt`` only waits on whatever
        work has not finished yet.
        """
        self._ensure_mcp_initialized()

    def close(self) -> None:
        """Shut down harness-owned resources such as LSP, MCP, and CLI backend subprocesses."""
        try:
            self._backends.close_sync()
        finally:
            self._resources.close(self.registry)

    async def aclose(self) -> None:
        """Asynchronously shut down harness-owned CLI backend, MCP, and LSP subprocesses."""
        try:
            await self._backends.aclose()
        finally:
            await self._resources.aclose(self.registry)

    def untrusted_project_sources(self) -> tuple[str, ...]:
        """Return sorted relative source paths of untrusted project hooks and stdio MCP configs."""
        return self._resources.untrusted_project_sources()

    def untrusted_project_hooks_warning(self) -> str | None:
        """Return an actionable warning when project hooks or stdio MCP servers are skipped."""
        return self._resources.untrusted_project_warning()

    def trust_workspace(self, *, persist: bool = True) -> None:
        """Trust this workspace for project hooks and stdio MCP servers."""
        config = self._resolve_config()
        resolved = str(self.workspace_root.resolve())
        if persist:
            trust_path = (
                config.trusted_workspaces_path
                if config.trusted_workspaces_path is not None
                else USER_TRUSTED_WORKSPACES_PATH
            )
            roots = save_trusted_workspace(trust_path, self.workspace_root)
        else:
            roots = tuple(sorted(set(config.hooks.trusted_project_roots) | {resolved}))
        self._config = replace(
            config,
            hooks=replace(config.hooks, trusted_project_roots=roots),
        )
        self._resources.reset_trust_dependent_resources()

    async def run_session_start_hooks(
        self,
        session: Session,
        *,
        resumed: bool = False,
        source: SessionStartSource = "new",
        force: bool = False,
    ) -> tuple[HookRunResult, ...]:
        """Run configured ``SessionStart`` hooks for ``session``."""
        return await self._resources.get_hook_runner().run_session_start(
            session, resumed=resumed, source=source, force=force
        )

    def preflight_sync(self) -> None:
        """Verify binary and auth requirements for the active backend synchronously."""
        self._backends.preflight_sync(
            self._resolve_config(), preflight_fn=preflight_cli_backend_sync
        )

    def bind_resumed_session(self, session: Session) -> bool:
        """Bind a resumed session, rejecting incompatible backends with ``ConfigError``."""
        config = self._resolve_config()
        if not isinstance(config, Config):
            self._backends.close_sync()
            return False
        updated = resolve_resumed_backend(config, session)
        self._backends.close_sync()
        if updated is None:
            return False
        self._backends.preflight_verified_provider = None
        self._config = updated
        self._known_models.add((updated.provider, updated.model))
        self._clamp_reasoning_for_spec(updated.active_model_spec())
        return True

    def known_secrets(self) -> tuple[str, ...]:
        """Return resolved provider API keys for defense-in-depth display redaction."""
        return collect_known_secrets(self._config, self._client)

    def update_catalog_models(self, catalog_models: Mapping[str, ModelSpec]) -> None:
        """Merge refreshed catalog model metadata into the active config snapshot."""
        if not catalog_models or not isinstance(self._config, Config):
            return
        self._config = replace(self._config, models={**self._config.models, **catalog_models})
        self._clamp_reasoning_for_spec(self._config.active_model_spec())

    def switch_model(self, target: str, *, session: Session | None = None) -> Config:
        """Switch the active model, enforcing backend-switch guards for active sessions."""
        old_config = self._resolve_config()
        new_config, connection_changed = compute_model_switch(
            old_config, target, session=session, known_models=self._known_models
        )
        if new_config.provider != old_config.provider:
            self._backends.preflight_verified_provider = None
        if new_config.is_cli_backend or connection_changed:
            self._backends.close_sync()
            if new_config.is_cli_backend and new_config.model != old_config.model:
                self._reasoning_effort_explicit = False
                self._backends.set_reasoning_effort(None)
            update_session_backend_metadata(
                session, new_config, connection_changed=connection_changed
            )
        if not new_config.is_cli_backend and connection_changed:
            self._rebuild_client(new_config)
        self._config = new_config
        self._known_models.add((new_config.provider, new_config.model))
        self._clamp_reasoning_for_spec(new_config.active_model_spec())
        add_logging_secrets(self.known_secrets())
        self._selection_restored = True
        if self._selection_store is not None:
            self._selection_store.save_model(new_config)
        logger.info("Switched model to %s:%s", new_config.provider, new_config.model)
        return new_config

    def restore_persisted_selection(self) -> bool:
        """Apply the last persisted ``/model`` and ``/effort`` choices to the active config.

        Returns ``True`` when the active provider or model changed. A persisted effort is
        applied only when this harness has no explicit effort yet and is ordered with the
        model change so the restored model's allowed levels clamp it.
        """
        store = self._selection_store
        old_config = self._resolve_config()
        if store is None or not isinstance(old_config, Config):
            return False
        if self._selection_restored:
            return False
        self._selection_restored = True
        persisted = store.read(old_config)
        restore_effort = persisted.effort if not self._reasoning_effort_explicit else None
        changed_model = self._apply_persisted_model(old_config, persisted.provider, persisted.model)
        if restore_effort is not None:
            self._apply_persisted_effort(restore_effort)
        self._clamp_reasoning_for_spec(self.config.active_model_spec())
        if self.config.is_cli_backend and self._reasoning_effort_explicit:
            self._backends.set_reasoning_effort(self._reasoning_effort)
        add_logging_secrets(self.known_secrets())
        return changed_model

    def effort_options_loaded(self) -> bool:
        """Return ``True`` when effort options for the active model are already known."""
        if not self._resolve_config().is_cli_backend:
            return True
        return self._backends.has_config_options

    def effort_default(self) -> ReasoningEffort | None:
        """Return the active model's reported default effort level, if known."""
        config = self._resolve_config()
        if config.is_cli_backend:
            state = self._backends.effort_state()
            return state.default_enum if state is not None else None
        spec = config.active_model_spec()
        if spec.is_fallback or not spec.default_reasoning_effort:
            return None
        try:
            return ReasoningEffort(spec.default_reasoning_effort.strip().lower())
        except ValueError:
            return None

    async def ensure_cli_effort_options(self, session: Session) -> bool:
        """Connect the persistent CLI backend session so live effort options are loaded."""
        config = self._resolve_config()
        if not config.is_cli_backend:
            return True
        loaded = await self._backends.ensure_connected(
            config,
            session,
            workspace_root=self.workspace_root,
            permission_policy=self.permission_policy,
            max_turns=self.max_turns,
        )
        if session.backend_session_id:
            self._persist_session(session)
        return loaded

    def effort_status(self) -> tuple[str | None, tuple[ReasoningEffort, ...], bool]:
        """Return ``(display_label, allowed_options, supported)`` for the active backend.

        For CLI backends:
        - ``label=None`` means not yet reported (status bar displays ``effort:default``).
        - ``supported=False`` means the backend reported ``configOptions`` without ``thought_level``
          (status bar omits the ``effort:`` segment).
        """
        config = self._resolve_config()
        if not config.is_cli_backend:
            spec = config.active_model_spec()
            return self._reasoning_effort.value, allowed_reasoning_efforts(spec), True
        if not self._backends.has_config_options:
            desired = self._backends.desired_effort
            label = desired.value if desired is not None else None
            return label, allowed_reasoning_efforts(None), True
        state = self._backends.effort_state()
        if state is None:
            return None, (), False
        desired = self._backends.desired_effort
        options = state.enum_options
        if self._backends.has_pending_effort and desired is not None and desired in options:
            return desired.value, options, True
        current_enum = state.current_enum
        label = current_enum.value if current_enum is not None else state.current
        return label, options, True

    def set_reasoning_effort(self, effort: ReasoningEffort) -> ReasoningEffort:
        """Update the active reasoning-effort level for subsequent turns."""
        config = self._resolve_config()
        self._reasoning_effort = effort
        self._reasoning_effort_explicit = True
        if config.is_cli_backend:
            self._backends.set_reasoning_effort(effort)
        self._selection_restored = True
        if self._selection_store is not None:
            self._selection_store.save_effort(config, effort.value)
        logger.info("Set reasoning effort to %s", effort.value)
        return effort

    def cycle_reasoning_effort(self) -> ReasoningEffort | None:
        """Advance effort to the next allowed value for the active model, or ``None`` if N/A."""
        config = self._resolve_config()
        if config.is_cli_backend:
            label, options, supported = self.effort_status()
            if not supported or not options:
                return None
            current = next((lvl for lvl in options if lvl.value == label), None)
            if current is None:
                return self.set_reasoning_effort(options[0])
            idx = options.index(current)
            return self.set_reasoning_effort(options[(idx + 1) % len(options)])
        spec = config.active_model_spec()
        return self.set_reasoning_effort(next_reasoning_effort(self._reasoning_effort, spec))

    def create_session(
        self,
        *,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> Session:
        """Create a session initialized with the assembled system prompt and skills."""
        return create_harness_session(
            self._resolve_config(),
            workspace_root=self.workspace_root,
            load_skills_fn=self._load_skills,
            system_messages_fn=self._system_messages,
            persist_session=self._persist_session,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    def subagent_messages(
        self,
        body: str,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> list[ChatCompletionMessageParam]:
        """Build the initial, isolated conversation for a forked skill subagent."""
        skills = self._load_skills(user_config_dir, include_user_global=include_user_global)
        return build_subagent_messages(
            body, subagent_system_prompt=SUBAGENT_SYSTEM_PROMPT, skills=skills
        )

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
        skills = self._load_skills(user_config_dir, include_user_global=include_user_global)
        return await self.build_initial_messages(
            content,
            skills=skills,
            subagent_runner=subagent_runner,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    async def build_initial_messages(  # noqa: PLR0913
        self,
        content: str,
        *,
        skills: dict[str, Skill],
        subagent_runner: AsyncSubagentRunner | None = None,
        system_prompt: str | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
    ) -> list[ChatCompletionMessageParam]:
        """Build initial messages for ``content`` using already-loaded ``skills``."""
        return await build_initial_messages(
            content,
            workspace_root=self.workspace_root,
            max_image_bytes=self._resolve_config().max_image_bytes,
            system_messages=self._system_messages(
                skills, system_prompt, user_config_dir, include_user_global=include_user_global
            ),
            skills=skills,
            subagent_runner=subagent_runner,
        )

    def stream(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        inject_steering: SteeringCallback | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Yield typed runtime events while running ``AgentLoop`` or a CLI backend.

        ``inject_steering`` is invoked only for ``AgentLoop``; delegated CLI backends ignore it.
        """
        return self._executor.stream(
            session,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            inject_steering=inject_steering,
        )

    async def run(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> str | None:
        """Run ``AgentLoop`` over ``session`` and return the final assistant content."""
        return await drain_events(
            self.stream(
                session,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            ),
            on_event=on_event,
        )

    async def compact_session(
        self,
        session: Session,
        *,
        focus: str | None = None,
    ) -> CompactionResult:
        """Summarize ``session`` history, persisting the raw transcript before replacing it."""
        return await self._executor.compact_session(session, focus=focus)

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
        return await self._executor.run_prompt(
            prompt,
            system_prompt=system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            on_event=on_event,
            on_complete=on_complete,
        )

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
        return self._executor.make_subagent_runner(
            client=client,
            allowed_read_paths=allowed_read_paths,
            registry=registry,
            on_event=on_event,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )

    def _record_compaction(self, session: Session, messages: list[Message], summary: str) -> None:
        self._session_store.record_compaction(session, messages, summary=summary)

    def _persist_session(self, session: Session) -> None:
        try:
            self._session_store.save_session(session)
        except OSError as exc:
            logger.warning("Failed to persist session %s: %s", session.id, exc)

    def _resolve_config(self) -> Config:
        if self._config is None:
            self._config = (
                load_config(cwd=self.workspace_root)
                if self._explicit_workspace_root is not None
                else load_config()
            )
            if isinstance(self._config, Config):
                self._clamp_reasoning_for_spec(self._config.active_model_spec())
        if isinstance(self._config, Config):
            self._known_models.add((self._config.provider, self._config.model))
        return self._config

    def _apply_persisted_model(
        self, old_config: Config, provider: str | None, model: str | None
    ) -> bool:
        if provider is None or model is None:
            return False
        if (provider, model) == (old_config.provider, old_config.model):
            return False
        try:
            updated = resolve_model_config(old_config, f"{provider}:{model}")
            connection_changed = updated.provider != old_config.provider
            if connection_changed and not updated.is_cli_backend:
                self._rebuild_client(updated)
        except ConfigError as exc:
            logger.info("Ignoring persisted model selection %s:%s: %s", provider, model, exc)
            return False
        if connection_changed:
            self._backends.preflight_verified_provider = None
            self._backends.close_sync()
        self._config = updated
        self._known_models.add((updated.provider, updated.model))
        if updated.is_cli_backend and updated.model != old_config.model:
            self._reasoning_effort_explicit = False
            self._backends.set_reasoning_effort(None)
        logger.info("Restored persisted model %s:%s", updated.provider, updated.model)
        return True

    def _rebuild_client(self, config: Config) -> None:
        if self._client is not None:
            builder = self._client_factory or build_async_client
            self._client = builder(config)
        elif self._client_factory is None:
            config.resolve_api_key()

    def _apply_persisted_effort(self, raw: str) -> None:
        try:
            effort = ReasoningEffort(raw.strip().lower())
        except ValueError:
            logger.info("Ignoring persisted reasoning effort %r", raw)
            return
        self._reasoning_effort = effort
        self._reasoning_effort_explicit = True

    def _clamp_reasoning_for_spec(self, spec: ModelSpec) -> bool:
        if not spec.supports_reasoning:
            return False
        if self._reasoning_effort in allowed_reasoning_efforts(spec):
            return False
        self._reasoning_effort = clamp_reasoning_effort(self._reasoning_effort, spec)
        return True

    def _ensure_mcp_initialized(self) -> None:
        self.registry = self._resources.ensure_mcp_initialized(self.registry)

    def _load_skills(
        self,
        user_config_dir: Path | None,
        *,
        include_user_global: bool,
    ) -> dict[str, Skill]:
        config = self._resolve_config()
        extra_dirs = config.plugins.skill_dirs() if isinstance(config, Config) else ()
        return load_skills(
            self._explicit_workspace_root,
            skills_loader=identified_claude_skills,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            extra_dirs=extra_dirs,
        )

    def _system_messages(
        self,
        skills: dict[str, Skill],
        system_prompt: str | None,
        user_config_dir: Path | None,
        *,
        include_user_global: bool,
    ) -> list[ChatCompletionMessageParam]:
        config = self._resolve_config()
        extra_files = config.plugins.rule_files() if isinstance(config, Config) else ()
        return build_system_messages(
            workspace_root=self.workspace_root,
            registry=self.registry,
            skills=skills,
            system_prompt=system_prompt,
            system_prompt_builder=build_system_prompt,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            extra_files=extra_files,
        )
