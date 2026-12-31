from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING

from the_harness.config import Config, ConfigError, switch_config_model
from the_harness.prompt import resolve_prompt_mentions
from the_harness.runtime import (
    AcpEffortState,
    AgentBackend,
    AgentEvent,
    PermissionPolicy,
    ReasoningEffort,
    UserInputCallback,
    create_cli_backend,
)
from the_harness.session import ImageBlock, Session

from .subagents import drain_events

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path


def session_has_history(session: Session) -> bool:
    """Return True if ``session`` has a backend session ID or user/assistant messages."""
    if session.backend_session_id is not None:
        return True
    return any(msg.role in {"user", "assistant"} for msg in session.messages)


def resolve_resumed_backend(config: Config, session: Session) -> Config | None:
    """Validate backend compatibility for a resumed session and return updated config if switched."""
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
        if session_provider != config.provider:
            return replace(
                config,
                provider=session_provider,
                model=profile.default_model,
                base_url=profile.base_url,
                api_key_env=profile.api_key_env,
                requires_api_key=profile.requires_api_key,
            )
        return None
    if config.is_cli_backend:
        raise ConfigError(
            f"Cannot resume OpenAI-compatible session '{session.id}' while CLI backend "
            f"'{config.provider}' ({config.transport}) is active. Switch to an "
            "OpenAI-compatible provider or run /clear or /fork to start a fresh session."
        )
    return None


def compute_model_switch(
    old_config: Config,
    target: str,
    *,
    session: Session | None,
    known_models: set[tuple[str, str]],
) -> tuple[Config, bool]:
    """Resolve ``target`` model switch, enforcing mid-conversation backend guards."""
    new_config = switch_config_model(old_config, target, extra_models=known_models)
    backend_changed = old_config.transport != new_config.transport or (
        old_config.is_cli_backend and old_config.provider != new_config.provider
    )
    if backend_changed and session is not None and session_has_history(session):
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
    return new_config, connection_changed


def update_session_backend_metadata(
    session: Session | None,
    new_config: Config,
    *,
    connection_changed: bool,
) -> None:
    """Sync backend metadata on an empty session when switching models/providers."""
    if session is None or session_has_history(session):
        return
    if new_config.is_cli_backend:
        session.backend_transport = new_config.transport
        session.backend_provider = new_config.provider
    elif connection_changed:
        session.backend_transport = None
        session.backend_provider = None
        session.backend_session_id = None


class CliBackendManager:
    """Manages lifecycle and preflight state for a delegated CLI ``AgentBackend``."""

    def __init__(self, *, backend_factory: Callable[..., AgentBackend] | None = None) -> None:
        self._backend_factory = backend_factory
        self._backend: AgentBackend | None = None
        self._desired_effort: ReasoningEffort | None = None
        self._user_input_callback: UserInputCallback | None = None
        self.preflight_verified_provider: str | None = None

    @property
    def user_input_callback(self) -> UserInputCallback | None:
        """Return the async callback used for delegated CLI user-input prompts."""
        return self._user_input_callback

    def set_user_input_callback(self, callback: UserInputCallback | None) -> None:
        """Store ``callback`` and forward it to the active CLI backend if supported."""
        self._user_input_callback = callback
        setter = getattr(self._backend, "set_user_input_callback", None)
        if callable(setter):
            setter(callback)

    @property
    def desired_effort(self) -> ReasoningEffort | None:
        """Return the pending or active user-selected effort override for CLI backends."""
        return self._desired_effort

    @property
    def has_config_options(self) -> bool:
        """Return ``True`` when the active CLI backend has reported ACP ``configOptions``."""
        return bool(getattr(self._backend, "has_config_options", False))

    @property
    def has_pending_effort(self) -> bool:
        """Return ``True`` when the active CLI backend has an unsynced user effort override."""
        return bool(getattr(self._backend, "has_pending_effort", False))

    def effort_state(self) -> AcpEffortState | None:
        """Return the active CLI backend's reported effort state, if any."""
        state = getattr(self._backend, "effort_state", None)
        return state if isinstance(state, AcpEffortState) else None

    async def ensure_connected(
        self,
        config: Config,
        session: Session,
        *,
        workspace_root: Path,
        permission_policy: PermissionPolicy,
        max_turns: int,
    ) -> bool:
        """Start or reuse the active CLI backend session so ``configOptions`` are loaded."""
        backend = self.get_or_create(
            config,
            workspace_root=workspace_root,
            permission_policy=permission_policy,
            max_turns=max_turns,
        )
        connector = getattr(backend, "ensure_connected", None)
        if not callable(connector):
            return self.has_config_options
        await connector(session)
        return self.has_config_options

    def set_reasoning_effort(self, effort: ReasoningEffort | None) -> None:
        """Store ``effort`` and forward it to the active CLI backend if supported."""
        self._desired_effort = effort
        setter = getattr(self._backend, "set_reasoning_effort", None)
        if callable(setter):
            setter(effort)

    def preflight_sync(
        self,
        config: Config,
        *,
        preflight_fn: Callable[[object], None],
    ) -> None:
        """Verify binary and auth requirements for a CLI backend synchronously."""
        if not isinstance(config, Config) or not config.is_cli_backend:
            return
        preflight_fn(config.active_provider())
        self.preflight_verified_provider = config.provider

    def get_or_create(
        self,
        config: Config,
        *,
        workspace_root: Path,
        permission_policy: PermissionPolicy,
        max_turns: int,
    ) -> AgentBackend:
        """Return an active backend matching ``config.transport`` or spawn a new one."""
        if self._backend is not None and self._backend.transport == config.transport:
            return self._backend
        self.close_sync()
        if self._backend_factory is not None:
            self._backend = self._backend_factory(
                config,
                workspace_root=workspace_root,
                permission_policy=permission_policy,
                max_turns=max_turns,
            )
            self._apply_desired_effort()
            self._apply_user_input_callback()
            return self._backend
        skip_preflight = self.preflight_verified_provider == config.provider
        self._backend = create_cli_backend(
            config,
            workspace_root=workspace_root,
            permission_policy=permission_policy,
            user_input_callback=self._user_input_callback,
            max_turns=max_turns,
            skip_preflight=skip_preflight,
        )
        self._apply_desired_effort()
        return self._backend

    def _apply_user_input_callback(self) -> None:
        if self._user_input_callback is None:
            return
        setter = getattr(self._backend, "set_user_input_callback", None)
        if callable(setter):
            setter(self._user_input_callback)

    def _apply_desired_effort(self) -> None:
        if self._desired_effort is None:
            return
        setter = getattr(self._backend, "set_reasoning_effort", None)
        if callable(setter):
            setter(self._desired_effort)

    def close_sync(self) -> None:
        """Synchronously close and clear the active CLI backend if one is running."""
        backend = self._backend
        self._backend = None
        if backend is not None:
            backend.close()

    async def aclose(self) -> None:
        """Asynchronously close and clear the active CLI backend if one is running."""
        backend = self._backend
        self._backend = None
        if backend is not None:
            await backend.aclose()


async def run_cli_prompt(  # noqa: PLR0913
    prompt: str,
    *,
    config: Config,
    workspace_root: Path,
    backend_manager: CliBackendManager,
    permission_policy: PermissionPolicy,
    max_turns: int,
    start_hooks: Callable[[Session], Awaitable[object]],
    stream_and_persist: Callable[[AgentBackend, Session], AsyncIterator[AgentEvent]],
    on_event: Callable[[AgentEvent], None] | None = None,
    on_complete: Callable[[Session], None] | None = None,
) -> str | None:
    """Resolve mentions for ``prompt`` and run it through a delegated CLI backend."""
    resolution = await asyncio.to_thread(
        resolve_prompt_mentions,
        prompt,
        workspace_root,
        max_image_bytes=config.max_image_bytes,
    )
    session = Session(
        workspace_root=workspace_root,
        backend_transport=config.transport,
        backend_provider=config.provider,
    )
    image_blocks = tuple(ImageBlock.from_payload(img) for img in resolution.images)
    session.add_user_message(resolution.content, content_blocks=image_blocks)
    try:
        backend = backend_manager.get_or_create(
            config,
            workspace_root=workspace_root,
            permission_policy=permission_policy,
            max_turns=max_turns,
        )
        await start_hooks(session)
        async with aclosing(stream_and_persist(backend, session)) as events:
            final_content = await drain_events(events, on_event=on_event)
    finally:
        await backend_manager.aclose()
    if on_complete is not None:
        on_complete(session)
    return final_content
