from __future__ import annotations

import asyncio
from contextlib import ExitStack
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.app import App, ComposeResult

from the_harness.config import ConfigError
from the_harness.logging import suppress_stderr_logging
from the_harness.runtime import (
    AgentEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.status import StatusBar, StatusSnapshot, resolve_context_window
from the_harness.tui.widgets import (
    TRUNCATED_NOTICE,
    AssistantMessage,
    TranscriptNotice,
    TranscriptView,
    UserMessage,
    format_tool_result,
    format_tool_start,
    format_turn_error,
)
from the_harness.utils.git import detect_git_branch

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from the_harness.harness import Harness
    from the_harness.session import Session

CLEAR_COMMAND = "/clear"
EXIT_COMMAND = "/exit"

APP_CSS = """
Screen {
    layout: vertical;
}

#transcript {
    height: 1fr;
    padding: 0 1;
}

#composer {
    height: auto;
    border-top: solid $accent;
    padding: 0 1;
}

#busy-indicator {
    height: 1;
    color: $warning;
    display: none;
}

#busy-indicator.visible {
    display: block;
}

#prompt-input {
    height: 4;
    border: tall $primary;
}

#status-bar {
    height: auto;
    padding: 0 1;
    background: $panel;
    color: $text-muted;
}

.message-user {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $accent;
}

.message-assistant {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $success;
}

.message-role {
    text-style: bold;
    color: $text-muted;
}

.reasoning-block {
    margin: 0 0 1 0;
}

.reasoning-body {
    color: $text-muted;
    padding: 0 1;
}

.transcript-notice {
    margin: 0 1;
    padding: 0 1;
}

.notice-tool {
    color: $text-muted;
}

.notice-warning {
    color: $warning;
}

.notice-error {
    color: $error;
}
"""


class HarnessTuiApp(App[None]):
    """Interactive multi-turn Textual UI backed by ``Harness`` and ``Session``."""

    CSS: ClassVar[str] = APP_CSS
    TITLE = "the-harness"

    def __init__(
        self,
        harness: Harness,
        *,
        session: Session | None = None,
        include_user_global: bool = True,
        git_branch_detector: Callable[[Path], str | None] = detect_git_branch,
    ) -> None:
        super().__init__()
        self._harness = harness
        self._session = session
        self._include_user_global = include_user_global
        self._git_branch_detector = git_branch_detector
        self._active_assistant: AssistantMessage | None = None
        self._logging_stack = ExitStack()
        self._initial_snapshot = self._build_initial_snapshot()

    def compose(self) -> ComposeResult:
        """Compose the transcript, sticky prompt composer, and live status bar."""
        yield TranscriptView(id="transcript")
        yield PromptComposer(id="composer")
        yield StatusBar(self._initial_snapshot, id="status-bar")

    async def on_mount(self) -> None:
        """Suppress stderr logs, initialize the session, and detect git branch off-thread."""
        self._logging_stack.enter_context(suppress_stderr_logging())
        self.query_one("#composer", PromptComposer).focus_input()
        if self._session is None:
            self._session = await asyncio.to_thread(self._create_session)
        self._refresh_git_branch()

    def on_unmount(self) -> None:
        """Restore stderr logging when the TUI exits."""
        self._logging_stack.close()

    def on_prompt_input_scroll_requested(self, message: PromptInput.ScrollRequested) -> None:
        """Forward PageUp/PageDown from an unscrollable composer to the transcript."""
        transcript = self.query_one("#transcript", TranscriptView)
        if message.direction == "up":
            transcript.action_page_up()
        else:
            transcript.action_page_down()

    def on_prompt_composer_submitted(self, message: PromptComposer.Submitted) -> None:
        """Route submitted input to built-in commands or a streaming agent turn."""
        text = message.text.strip()
        if not text:
            return
        if text == EXIT_COMMAND:
            self.exit()
            return
        composer = self.query_one("#composer", PromptComposer)
        if composer.is_busy:
            return
        if text == CLEAR_COMMAND:
            self._run_clear()
            return
        self._run_turn(text)

    @property
    def session(self) -> Session | None:
        """Return the active conversation session, once initialized."""
        return self._session

    @property
    def status_snapshot(self) -> StatusSnapshot:
        """Return the current snapshot displayed in the status bar."""
        return self.query_one("#status-bar", StatusBar).snapshot

    def _build_initial_snapshot(self) -> StatusSnapshot:
        config = self._harness.config
        return StatusSnapshot(
            model=config.model,
            provider=config.provider,
            workspace_root=self._harness.workspace_root,
            permission_mode=self._harness.permission_policy.mode,
            context_window=resolve_context_window(config),
        )

    def _create_session(self) -> Session:
        return self._harness.create_session(include_user_global=self._include_user_global)

    @work(exclusive=True, group="git")
    async def _refresh_git_branch(self) -> None:
        branch = await asyncio.to_thread(self._git_branch_detector, self._harness.workspace_root)
        self.query_one("#status-bar", StatusBar).update_fields(git_branch=branch)

    @work(exclusive=True, group="turn")
    async def _run_clear(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        status_bar = self.query_one("#status-bar", StatusBar)
        await self._finalize_active_assistant()
        await transcript.clear_entries()
        self._session = await asyncio.to_thread(self._create_session)
        status_bar.update_fields(context_tokens=0, estimated_cost=None)
        self._refresh_git_branch()
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_turn(self, prompt: str) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        transcript.focus()
        try:
            if self._session is None:
                self._session = await asyncio.to_thread(self._create_session)
            await transcript.mount(UserMessage(prompt))
            transcript.follow_if_enabled(force=True)
            self._session.add_user_message(prompt)
            async for event in self._harness.stream(self._session):
                await self._handle_event(event)
        except ConfigError as exc:
            await self._finalize_active_assistant()
            await transcript.mount(TranscriptNotice(f"[error] {exc}", classes="notice-error"))
            transcript.follow_if_enabled()
        finally:
            await self._finalize_active_assistant()
            composer.set_busy(busy=False)
            self._refresh_git_branch()

    async def _handle_event(self, event: AgentEvent) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        if isinstance(event, TurnStart):
            await self._finalize_active_assistant()
        elif isinstance(event, ReasoningDelta):
            assistant = await self._ensure_active_assistant(transcript)
            await assistant.append_reasoning(event.delta)
            transcript.follow_if_enabled()
        elif isinstance(event, TextDelta):
            assistant = await self._ensure_active_assistant(transcript)
            await assistant.append_text(event.delta)
            transcript.follow_if_enabled()
        elif isinstance(event, (ToolCallStart, ToolCallResult, TurnError)):
            await self._mount_notice(transcript, event)
        elif isinstance(event, TurnUsage):
            self._update_usage(event)
        elif isinstance(event, TurnComplete):
            await self._finalize_active_assistant()
            if event.truncated:
                await transcript.mount(TranscriptNotice(TRUNCATED_NOTICE, classes="notice-warning"))
                transcript.follow_if_enabled()

    async def _mount_notice(
        self,
        transcript: TranscriptView,
        event: ToolCallStart | ToolCallResult | TurnError,
    ) -> None:
        await self._finalize_active_assistant()
        if isinstance(event, ToolCallStart):
            text, classes = format_tool_start(event), "notice-tool"
        elif isinstance(event, ToolCallResult):
            text = format_tool_result(event)
            classes = "notice-error" if event.is_error else "notice-tool"
        else:
            text, classes = format_turn_error(event), "notice-error"
        await transcript.mount(TranscriptNotice(text, classes=classes))
        transcript.follow_if_enabled()

    def _update_usage(self, event: TurnUsage) -> None:
        cumulative_cost = (
            event.cumulative.estimated_cost
            if event.cumulative is not None
            else (self._session.usage.estimated_cost if self._session is not None else None)
        )
        self.query_one("#status-bar", StatusBar).update_fields(
            context_tokens=event.usage.input_tokens,
            estimated_cost=cumulative_cost,
        )

    async def _ensure_active_assistant(self, transcript: TranscriptView) -> AssistantMessage:
        if self._active_assistant is None:
            self._active_assistant = AssistantMessage()
            await transcript.mount(self._active_assistant)
        return self._active_assistant

    async def _finalize_active_assistant(self) -> None:
        if self._active_assistant is None:
            return
        assistant = self._active_assistant
        self._active_assistant = None
        await assistant.finalize()
        self.query_one("#transcript", TranscriptView).follow_if_enabled()
