from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import TYPE_CHECKING

from the_harness.runtime import (
    AgentBackend,
    AgentEvent,
    AgentLoop,
    BackendPreflightError,
    CheckpointStore,
    CompactionError,
    CompactionResult,
    Compactor,
    PermissionPolicy,
    ReasoningEffort,
    TodoUpdated,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnUsage,
    clamp_reasoning_effort,
)
from the_harness.session import Message, Session, session_from_raw_messages
from the_harness.tools import FileSnapshot, ToolContext, ToolRegistry

from .backends import CliBackendManager, run_cli_prompt
from .messages import build_initial_messages, prompt_skill_registry
from .resources import sandbox_spec_from_config
from .subagents import build_subagent_runner, close_if_async, drain_events

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.config import Config
    from the_harness.runtime import RetryPolicy, SteeringCallback
    from the_harness.skills.skill import AsyncSubagentRunner, Skill

    from .resources import HarnessResources

PERSIST_EVENTS = (TurnUsage, ToolCallStart, ToolCallResult, TodoUpdated, TurnComplete, TurnError)


class HarnessExecutor:
    """Executes OpenAI, CLI backend, compaction, and subagent runs for a ``Harness``."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        workspace_root: Path,
        file_snapshots: dict[Path, FileSnapshot],
        known_models: set[tuple[str, str]],
        checkpoint_store: CheckpointStore,
        permission_policy: PermissionPolicy,
        max_turns: int,
        max_budget_usd: float | None,
        context_safety_reserve: int | None,
        retry_policy: RetryPolicy | None,
        resources: HarnessResources,
        backends: CliBackendManager,
        resolve_config: Callable[[], Config],
        get_registry: Callable[[], ToolRegistry],
        get_client: Callable[[], tuple[AsyncOpenAI | None, Callable[[Config], AsyncOpenAI]]],
        get_reasoning_effort: Callable[[], ReasoningEffort],
        get_secrets: Callable[[], tuple[str, ...]],
        ensure_mcp: Callable[[], None],
        load_skills: Callable[..., dict[str, Skill]],
        system_messages: Callable[..., list[ChatCompletionMessageParam]],
        subagent_messages: Callable[..., list[ChatCompletionMessageParam]],
        start_hooks: Callable[[Session], Awaitable[object]],
        persist_session: Callable[[Session], None],
        record_compaction: Callable[[Session, list[Message], str], None],
    ) -> None:
        self._workspace_root = workspace_root
        self._file_snapshots = file_snapshots
        self._known_models = known_models
        self._checkpoint_store = checkpoint_store
        self._permission_policy = permission_policy
        self._max_turns = max_turns
        self._max_budget_usd = max_budget_usd
        self._context_safety_reserve = context_safety_reserve
        self._retry_policy = retry_policy
        self._resources = resources
        self._backends = backends
        self._resolve_config = resolve_config
        self._get_registry = get_registry
        self._get_client = get_client
        self._get_reasoning_effort = get_reasoning_effort
        self._get_secrets = get_secrets
        self._ensure_mcp = ensure_mcp
        self._load_skills = load_skills
        self._system_messages = system_messages
        self._subagent_messages = subagent_messages
        self._start_hooks = start_hooks
        self._persist_session = persist_session
        self._record_compaction = record_compaction

    def stream(
        self,
        session: Session,
        *,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        inject_steering: SteeringCallback | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Yield typed runtime events for either the active CLI backend or ``AgentLoop``.

        ``inject_steering`` is invoked only for ``AgentLoop``; delegated CLI backends ignore it.
        """
        config = self._resolve_config()
        if config.is_cli_backend:
            return self._stream_cli(session, config)
        return self._stream_openai(
            session,
            config,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            inject_steering=inject_steering,
        )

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
            return await run_cli_prompt(
                prompt,
                config=config,
                workspace_root=self._workspace_root,
                backend_manager=self._backends,
                permission_policy=self._permission_policy,
                max_turns=self._max_turns,
                start_hooks=self._start_hooks,
                stream_and_persist=self.stream_and_persist,
                on_event=on_event,
                on_complete=on_complete,
            )
        client, owns_client = self._resolve_client(config)
        allowed_read_paths: set[Path] = set()
        try:
            await asyncio.to_thread(self._ensure_mcp)
            skills = self._load_skills(user_config_dir, include_user_global=include_user_global)
            prompt_registry = prompt_skill_registry(prompt, skills, self._get_registry())
            runner = self.make_subagent_runner(
                client=client,
                allowed_read_paths=allowed_read_paths,
                registry=prompt_registry,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            raw_messages = await build_initial_messages(
                prompt,
                workspace_root=self._workspace_root,
                max_image_bytes=config.max_image_bytes,
                system_messages=self._system_messages(
                    skills,
                    system_prompt,
                    user_config_dir,
                    include_user_global=include_user_global,
                ),
                skills=skills,
                subagent_runner=runner,
            )
            session = session_from_raw_messages(raw_messages, self._workspace_root)
            await self._start_hooks(session)
            ctx = self.build_tool_context(
                config,
                runner=runner,
                allowed_read_paths=allowed_read_paths,
                user_config_dir=user_config_dir,
                include_user_global=include_user_global,
            )
            loop = self.build_loop(ctx, client, registry=prompt_registry)
            async with aclosing(self.stream_and_persist(loop, session)) as events:
                result = await drain_events(events, on_event=on_event)
        finally:
            if owns_client:
                await close_if_async(client)
        if on_complete is not None:
            on_complete(session)
        return result

    async def compact_session(
        self,
        session: Session,
        *,
        focus: str | None = None,
    ) -> CompactionResult:
        """Summarize ``session`` history for non-CLI backends."""
        config = self._resolve_config()
        if config.is_cli_backend:
            raise CompactionError(
                f"Conversation compaction is managed natively by the '{config.provider}' CLI backend."
            )
        await asyncio.to_thread(self._ensure_mcp)
        client, owns_client = self._resolve_client(config)
        compactor = Compactor(
            config,
            client,
            applier=self._record_compaction,
            safety_reserve_override=self._context_safety_reserve,
            retry_policy=self._retry_policy,
            secrets=self._get_secrets(),
        )
        try:
            return await compactor.compact(
                session, focus=focus, tools=self._get_registry().catalog()
            )
        finally:
            if owns_client:
                await close_if_async(client)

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
        _, builder = self._get_client()
        return build_subagent_runner(
            workspace_root=self._workspace_root,
            file_snapshots=self._file_snapshots,
            known_models=self._known_models,
            resolve_config=self._resolve_config,
            client_builder=builder,
            get_web_search_provider=self._resources.get_web_search_provider,
            background_tasks=self._resources.background_tasks,
            build_messages=self._subagent_messages,
            build_loop=self.build_loop,
            parent_registry=registry if registry is not None else self._get_registry(),
            base_client=client,
            base_config=None,
            shared_read_paths=allowed_read_paths if allowed_read_paths is not None else set(),
            lsp_tool=self._resources.get_lsp_tool(),
            on_event=on_event,
            get_secrets=self._get_secrets,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            parent_max_turns=self._max_turns,
        )

    def build_tool_context(
        self,
        config: Config,
        *,
        runner: AsyncSubagentRunner,
        allowed_read_paths: set[Path],
        user_config_dir: Path | None,
        include_user_global: bool,
    ) -> ToolContext:
        """Build a ``ToolContext`` for ``AgentLoop`` execution."""
        return ToolContext(
            workspace_root=self._workspace_root,
            lsp_tool=self._resources.get_lsp_tool(),
            web_search_provider=self._resources.get_web_search_provider(),
            background_tasks=self._resources.background_tasks,
            subagent_runner=runner,
            user_input_callback=self._backends.user_input_callback,
            file_snapshots=self._file_snapshots,
            allowed_read_paths=allowed_read_paths,
            supports_vision=config.active_model_spec().supports_vision,
            max_image_bytes=config.max_image_bytes,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
            extra_skill_dirs=config.plugins.skill_dirs(),
            sandbox=sandbox_spec_from_config(config),
        )

    def build_loop(  # noqa: PLR0913
        self,
        ctx: ToolContext,
        client: AsyncOpenAI,
        *,
        config: Config | None = None,
        registry: ToolRegistry | None = None,
        max_turns: int | None = None,
        persist_compaction: bool = True,
        enable_session_hooks: bool = True,
        steering_callback: SteeringCallback | None = None,
    ) -> AgentLoop:
        """Construct an ``AgentLoop`` with reasoning effort clamped to the active model."""
        active_config = config if config is not None else self._resolve_config()
        effort = clamp_reasoning_effort(
            self._get_reasoning_effort(), active_config.active_model_spec()
        )
        return AgentLoop(
            config=active_config,
            registry=registry if registry is not None else self._get_registry(),
            ctx=ctx,
            client=client,
            max_turns=self._max_turns if max_turns is None else max_turns,
            max_budget_usd=self._max_budget_usd,
            permission_policy=self._permission_policy,
            retry_policy=self._retry_policy,
            reasoning_effort=effort,
            context_safety_reserve=self._context_safety_reserve,
            checkpoint_store=self._checkpoint_store,
            compaction_applier=self._record_compaction if persist_compaction else None,
            hook_runner=self._resources.get_hook_runner(),
            enable_session_hooks=enable_session_hooks,
            steering_callback=steering_callback,
        )

    async def stream_and_persist(
        self,
        loop: AgentBackend,
        session: Session,
    ) -> AsyncIterator[AgentEvent]:
        """Run ``loop`` inside a checkpoint turn while incrementally persisting ``session``."""
        self._persist_session(session)
        try:
            with self._checkpoint_store.turn():
                async with aclosing(loop.run(session)) as events:
                    async for event in events:
                        if isinstance(event, PERSIST_EVENTS):
                            self._persist_session(session)
                        if loop.is_delegated and isinstance(event, TurnComplete):
                            await self._resources.get_hook_runner().run_turn_complete(
                                session, event
                            )
                        yield event
        finally:
            self._persist_session(session)

    async def _stream_cli(self, session: Session, config: Config) -> AsyncIterator[AgentEvent]:
        try:
            backend = self._backends.get_or_create(
                config,
                workspace_root=self._workspace_root,
                permission_policy=self._permission_policy,
                max_turns=self._max_turns,
            )
        except BackendPreflightError as exc:
            yield TurnError(turn=1, message=str(exc), cause=exc.cause)
            return
        await self._start_hooks(session)
        async with aclosing(self.stream_and_persist(backend, session)) as events:
            async for event in events:
                yield event

    async def _stream_openai(
        self,
        session: Session,
        config: Config,
        *,
        user_config_dir: Path | None,
        include_user_global: bool,
        inject_steering: SteeringCallback | None = None,
    ) -> AsyncIterator[AgentEvent]:
        await asyncio.to_thread(self._ensure_mcp)
        client, owns_client = self._resolve_client(config)
        allowed_read_paths: set[Path] = set()
        runner = self.make_subagent_runner(
            client=client,
            allowed_read_paths=allowed_read_paths,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        ctx = self.build_tool_context(
            config,
            runner=runner,
            allowed_read_paths=allowed_read_paths,
            user_config_dir=user_config_dir,
            include_user_global=include_user_global,
        )
        wrapped_steering = (
            self._wrap_steering_callback(inject_steering) if inject_steering is not None else None
        )
        loop = self.build_loop(ctx, client, steering_callback=wrapped_steering)
        try:
            async with aclosing(self.stream_and_persist(loop, session)) as events:
                async for event in events:
                    yield event
        finally:
            if owns_client:
                await close_if_async(client)

    def _wrap_steering_callback(self, callback: SteeringCallback) -> SteeringCallback:
        async def _inject_and_persist(turn: int, session: Session) -> bool:
            injected = await callback(turn, session)
            if injected:
                self._persist_session(session)
            return injected

        return _inject_and_persist

    def _resolve_client(self, config: Config) -> tuple[AsyncOpenAI, bool]:
        client, builder = self._get_client()
        if client is not None:
            return client, False
        return builder(config), True
