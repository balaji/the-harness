from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack, aclosing, suppress
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.message import Message

from the_harness.config import ConfigError
from the_harness.logging import suppress_stderr_logging
from the_harness.prompt import resolve_prompt_mentions
from the_harness.runtime import (
    BackendError,
    TurnComplete,
    TurnError,
    UserInputOption,
    UserInputQuestion,
    UserInputRequest,
    allowed_reasoning_efforts,
    count_user_turns,
    estimate_session_tokens,
    format_unsupported_vision_error,
    next_permission_mode,
)
from the_harness.session import ImageBlock
from the_harness.skills.loader import identified_claude_skills
from the_harness.tui.activity import (
    AWAITING_CONTINUATION_ACTIVITY_LABEL,
    DEFAULT_ACTIVITY_LABEL,
)
from the_harness.tui.autocomplete import build_slash_commands
from the_harness.tui.commands import execute_slash_command, parse_builtin_command
from the_harness.tui.compaction import run_compaction_command
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.continuation import CONTINUATION_PROMPT_TEXT
from the_harness.tui.event_controller import TranscriptEventController
from the_harness.tui.exit_guard import ExitConfirmGuard
from the_harness.tui.export import run_export_command
from the_harness.tui.fork_rewind import (
    NO_TURNS_TO_REWIND_NOTICE,
    build_rewind_picker_data,
    format_fork_notice,
    format_rewind_notice,
    parse_rewind_args,
    run_fork_command,
    run_rewind_to_turn,
)
from the_harness.tui.help import render_help_content
from the_harness.tui.hydration import hydrate_transcript, status_updates_for_session
from the_harness.tui.notices import mount_notice
from the_harness.tui.notifications import NotificationKind, TerminalNotifier
from the_harness.tui.overlays import OverlayController
from the_harness.tui.reasoning_picker import off_effort_description
from the_harness.tui.resume import list_saved_sessions, load_picked_session
from the_harness.tui.scrollbar import use_slim_scrollbars
from the_harness.tui.session_diff import collect_session_diff
from the_harness.tui.shell import (
    EMPTY_SHELL_WARNING,
    parse_shell_command,
    run_shell_command,
)
from the_harness.tui.status import StatusBar, StatusSnapshot, resolve_context_window
from the_harness.tui.styles import APP_CSS
from the_harness.tui.subagent_panel import SubagentPanel
from the_harness.tui.theme import apply_terminal_theme, detect_terminal_theme
from the_harness.tui.todo_panel import TodoPanel
from the_harness.tui.undo import run_undo_command
from the_harness.tui.widgets import TranscriptView, UserMessage
from the_harness.utils.git import detect_git_branch
from the_harness.utils.images import DEFAULT_MAX_IMAGES_PER_MESSAGE, ImagePayload
from the_harness.utils.shell import DEFAULT_SHELL_TIMEOUT

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual import events
    from textual.binding import BindingType
    from textual.widget import Widget
    from textual.worker import Worker

    from the_harness.config import ConfiguredModel
    from the_harness.harness import Harness
    from the_harness.runtime import ApprovalCallback, SubagentStatus, UserInputCallback
    from the_harness.session import Session
    from the_harness.tui.clipboard import ClipboardImageReader
    from the_harness.tui.info_dialog import InfoDialog
    from the_harness.tui.model_picker import ModelPicker
    from the_harness.tui.queue import QueuedPrompt
    from the_harness.tui.reasoning_picker import ReasoningPicker
    from the_harness.tui.rewind_picker import RewindPicker
    from the_harness.tui.session_picker import SessionPicker
    from the_harness.tui.theme import TerminalThemeMode
    from the_harness.utils.todos import TodoItem


class CatalogRefreshed(Message):
    """Posted when background catalog refresh updates active model metadata."""


class DispatchQueuedPrompt(Message):
    """Posted after a turn completes to dispatch the next queued follow-up prompt."""

    def __init__(
        self,
        prompt: QueuedPrompt,
        *,
        notification: tuple[NotificationKind, str] | None = None,
    ) -> None:
        self.prompt = prompt
        self.notification = notification
        super().__init__()


class HarnessTuiApp(App[None]):
    """Interactive multi-turn Textual UI backed by ``Harness`` and ``Session``."""

    CSS: ClassVar[str] = APP_CSS
    TITLE = "the-harness"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("shift+tab", "cycle_permission_mode", "Cycle mode", priority=True),
        Binding("ctrl+t", "cycle_reasoning_effort", "Cycle effort", priority=True),
        Binding("escape", "cancel_active", "Cancel", show=False, priority=True),
        Binding("ctrl+c", "handle_ctrl_c", "Interrupt / Exit", show=False, priority=True),
    ]

    def __init__(  # noqa: PLR0913
        self,
        harness: Harness,
        *,
        session: Session | None = None,
        user_config_dir: Path | None = None,
        include_user_global: bool = True,
        history_path: Path | None = None,
        shell_timeout_seconds: int = DEFAULT_SHELL_TIMEOUT,
        git_branch_detector: Callable[[Path], str | None] = detect_git_branch,
        clock: Callable[[], float] = time.monotonic,
        theme_detector: Callable[[], TerminalThemeMode] = detect_terminal_theme,
        clipboard_reader: ClipboardImageReader | None = None,
        notifier: TerminalNotifier | None = None,
    ) -> None:
        super().__init__()
        apply_terminal_theme(self, theme_detector=theme_detector)
        self._harness = harness
        self._session = session
        self._user_config_dir = user_config_dir
        self._include_user_global = include_user_global
        self._history_path = history_path
        self._shell_timeout_seconds = shell_timeout_seconds
        self._git_branch_detector = git_branch_detector
        self._clipboard_reader = clipboard_reader
        self._clock = clock
        self._previous_approval_callback: ApprovalCallback | None = None
        self._previous_user_input_callback: UserInputCallback | None = None
        self._turn_worker: Worker[None] | None = None
        self._pending_queued_dispatch: QueuedPrompt | None = None
        self._terminal_focused = True
        self._active_turn_started_at: float | None = None
        self._last_listed_models: tuple[ConfiguredModel, ...] | None = None
        self._logging_stack = ExitStack()
        self._notifier = (
            notifier
            if notifier is not None
            else TerminalNotifier(
                harness.config.notifications,
                bell=self._emit_bell,
                write=self._write_terminal_sequence,
            )
        )
        self._initial_snapshot = self._build_initial_snapshot()
        self._exit_guard = ExitConfirmGuard(
            clock=clock,
            set_timer=self.set_timer,
            show_hint=lambda msg: self.query_one("#composer", PromptComposer).show_hint(msg),
            clear_hint=self._clear_exit_hint,
        )
        self._event_controller = TranscriptEventController(
            workspace_root=harness.workspace_root,
            get_session=lambda: self._session,
            get_transcript=lambda: self.query_one("#transcript", TranscriptView),
            get_status_bar=lambda: self.query_one("#status-bar", StatusBar),
            get_secrets=harness.known_secrets,
            set_activity=self._set_busy_activity,
            on_effort_sync=self._sync_effort_status,
            on_todos_updated=self._update_todo_panel,
            on_subagent_status=self._update_subagent_panel,
            clock=clock,
        )
        self._overlays = OverlayController(
            workspace_root=harness.workspace_root,
            get_transcript=lambda: self.query_one("#transcript", TranscriptView),
            mount_before_composer=self._mount_before_composer,
            mount_full_screen=self._mount_full_screen,
            on_tool_approved=self._event_controller.mark_tool_running,
            refocus_composer=self._refocus_composer,
            on_overlay_change=self._sync_overlay_focus,
        )

    def compose(self) -> ComposeResult:
        """Compose the transcript, todo/subagent panels, sticky composer, and live status bar."""
        yield TranscriptView(id="transcript")
        yield TodoPanel(id="todo-panel")
        yield SubagentPanel(id="subagent-panel", clock=self._clock)
        yield PromptComposer(
            id="composer",
            history_path=self._history_path,
            workspace_root=self._harness.workspace_root,
            max_image_bytes=self._harness.config.max_image_bytes,
            clipboard_reader=self._clipboard_reader,
            clock=self._clock,
        )
        yield StatusBar(self._initial_snapshot, id="status-bar")

    async def on_mount(self) -> None:
        """Suppress stderr logs, wire approvals, initialize session, and detect git branch."""
        self._logging_stack.enter_context(suppress_stderr_logging())
        self._logging_stack.enter_context(use_slim_scrollbars())
        policy = self._harness.permission_policy
        self._previous_approval_callback = policy.approval_callback
        policy.approval_callback = self._overlays.request_approval
        self._previous_user_input_callback = self._harness.user_input_callback
        self._harness.user_input_callback = self._overlays.request_user_input
        self.query_one("#composer", PromptComposer).focus_input()
        was_resumed = self._session is not None
        if self._session is None:
            self._session = await asyncio.to_thread(self._create_session)
        else:
            await self._hydrate_current_session()
        skills = await asyncio.to_thread(
            identified_claude_skills,
            workspace_root=self._harness.workspace_root,
            user_config_dir=self._user_config_dir,
            include_user_global=self._include_user_global,
            extra_dirs=self._harness.config.plugins.skill_dirs(),
        )
        self.query_one("#composer", PromptComposer).set_slash_commands(build_slash_commands(skills))
        self._sync_model_status()
        self._refresh_git_branch()
        self._warm_mcp_tools()
        untrusted_sources = self._harness.untrusted_project_sources()
        if untrusted_sources:
            self._start_workspace_trust_flow(untrusted_sources, was_resumed=was_resumed)
        else:
            await self._harness.run_session_start_hooks(
                self._session,
                resumed=was_resumed,
                source="resume" if was_resumed else "new",
            )

    @work(exclusive=True, group="workspace-trust")
    async def _start_workspace_trust_flow(
        self, sources: tuple[str, ...], *, was_resumed: bool
    ) -> None:
        await self._prompt_workspace_trust(sources)
        if self._session is not None:
            await self._harness.run_session_start_hooks(
                self._session,
                resumed=was_resumed,
                source="resume" if was_resumed else "new",
            )

    async def _prompt_workspace_trust(self, sources: tuple[str, ...]) -> None:
        source_list = ", ".join(sources)
        request = UserInputRequest(
            request_id="workspace-trust",
            message=(
                f"Workspace '{self._harness.workspace_root}' contains project-level "
                f"executable config(s): {source_list}."
            ),
            questions=(
                UserInputQuestion(
                    key="trust",
                    prompt="Do you trust this workspace to run project hooks and stdio MCP servers?",
                    options=(
                        UserInputOption(
                            value="trust",
                            label="Trust and enable",
                            description="Save to ~/.config/the-harness/trusted_workspaces.json",
                        ),
                        UserInputOption(
                            value="restrict",
                            label="Stay restricted",
                            description="Skip project hooks and stdio MCP servers for this session",
                        ),
                    ),
                    required=True,
                ),
            ),
        )
        response = await self._overlays.request_user_input(request)
        transcript = self.query_one("#transcript", TranscriptView)
        if response.action == "accept" and response.answers.get("trust") == "trust":
            await asyncio.to_thread(self._harness.trust_workspace)
            await mount_notice(
                transcript,
                f"Trusted workspace '{self._harness.workspace_root}' ({source_list}).",
                "notice-info",
            )
            return
        untrusted_warning = self._harness.untrusted_project_hooks_warning()
        if untrusted_warning is not None:
            await mount_notice(transcript, f"[warning] {untrusted_warning}", "notice-warning")

    async def on_unmount(self) -> None:
        """Close harness resources asynchronously, restore logging, and restore approvals."""
        self._active_turn_started_at = None
        self._pending_queued_dispatch = None
        self._exit_guard.stop_timer()
        self._overlays.cancel_approval()
        try:
            await self._harness.aclose()
        finally:
            self._harness.reset_turn_state()
            self._harness.permission_policy.approval_callback = self._previous_approval_callback
            self._harness.user_input_callback = self._previous_user_input_callback
            self._logging_stack.close()

    def action_cancel_active(self) -> None:
        """Dismiss overlays/autocomplete, clear queued prompts, cancel turn, or clear images."""
        if self._overlays.cancel_active():
            self._exit_guard.reset()
            return
        composer = self.query_one("#composer", PromptComposer)
        if composer.is_autocomplete_visible:
            composer.hide_autocomplete()
            return
        if composer.has_queued_prompts:
            composer.clear_queue()
            self._exit_guard.reset()
            return
        if self._cancel_active_turn():
            self._exit_guard.reset()
            return
        if composer.has_attachments:
            composer.clear_attachments()
            self._exit_guard.reset()

    def action_handle_ctrl_c(self) -> None:
        """Deny approval, dismiss model picker, cancel turn, or confirm exit on double Ctrl+C."""
        if self._overlays.cancel_active() or self._cancel_active_turn():
            self._exit_guard.reset()
            return
        if self._exit_guard.register_ctrl_c():
            self.exit()

    def action_cycle_permission_mode(self) -> None:
        """Cycle ``PermissionPolicy.mode`` across all four modes unless approving."""
        if self._overlays.has_active:
            return
        policy = self._harness.permission_policy
        new_mode = next_permission_mode(policy.mode)
        policy.mode = new_mode
        self.query_one("#status-bar", StatusBar).update_fields(permission_mode=new_mode)

    def action_cycle_reasoning_effort(self) -> None:
        """Cycle effort across allowed levels for the active model."""
        if self._overlays.has_active:
            return
        effort = self._harness.cycle_reasoning_effort()
        if effort is None:
            return
        self.query_one("#status-bar", StatusBar).update_fields(
            reasoning_effort=effort,
            effort_label=effort.value,
        )

    def action_focus_next(self) -> None:
        """Block Tab focus traversal while an interactive overlay owns focus."""
        if self._overlays.has_active:
            return
        super().action_focus_next()

    def action_focus_previous(self) -> None:
        """Block reverse focus traversal while an interactive overlay owns focus."""
        if self._overlays.has_active:
            return
        super().action_focus_previous()

    def notify_catalog_refreshed(self) -> None:
        """Schedule a thread-safe status bar sync after catalog metadata updates."""
        if self.is_running:
            with suppress(RuntimeError):
                self.post_message(CatalogRefreshed())

    def on_catalog_refreshed(self, _event: CatalogRefreshed) -> None:
        """Sync status bar context window and reasoning effort after catalog refresh."""
        self._sync_model_status()

    def on_dispatch_queued_prompt(self, event: DispatchQueuedPrompt) -> None:
        """Start the next queued follow-up turn if it has not been cancelled."""
        if self._pending_queued_dispatch is not event.prompt:
            return
        self._pending_queued_dispatch = None
        if not self.is_running:
            return
        self._turn_worker = self._run_turn(
            event.prompt.text,
            images=event.prompt.images,
            from_queue=True,
            carried_notification=event.notification,
        )

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Track focus state and return the cursor to the composer on window focus."""
        self._terminal_focused = True
        self._refocus_composer()

    def on_app_blur(self, _event: events.AppBlur) -> None:
        """Record that the terminal window has lost focus."""
        self._terminal_focused = False

    def on_mouse_down(self, _event: events.MouseDown) -> None:
        """Keep the cursor in the composer after clicks outside an interactive overlay."""
        self._refocus_composer()

    def on_prompt_input_scroll_requested(self, message: PromptInput.ScrollRequested) -> None:
        """Forward PageUp/PageDown from an unscrollable composer to the transcript."""
        transcript = self.query_one("#transcript", TranscriptView)
        if message.direction == "up":
            transcript.action_page_up()
        else:
            transcript.action_page_down()

    async def on_prompt_composer_submitted(self, message: PromptComposer.Submitted) -> None:
        """Route submitted input to commands, inline shell, queuing, or a streaming turn."""
        text = message.text.strip()
        images = message.images
        if not text and not images:
            return
        parsed = parse_builtin_command(text)
        if parsed is not None and parsed[0] == "exit":
            self.exit()
            return
        composer = self.query_one("#composer", PromptComposer)
        self._exit_guard.reset()
        if composer.is_busy:
            await self._enqueue_while_busy(composer, text, images, parsed)
            return
        if parsed is not None:
            await self._dispatch_builtin_command(*parsed)
            return
        if await self._dispatch_shell_command(text):
            return
        composer.clear_attachments()
        composer.clear_hint()
        self._turn_worker = self._run_turn(text, images=images)

    async def _enqueue_while_busy(
        self,
        composer: PromptComposer,
        text: str,
        images: tuple[ImagePayload, ...],
        parsed: tuple[str, str] | None,
    ) -> None:
        if parsed is not None:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(
                transcript,
                f"[warning] Wait for the current turn to finish before running /{parsed[0]}.",
                "notice-warning",
                force=True,
            )
            composer.restore_draft(text, images)
            return
        if parse_shell_command(text) is not None:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(
                transcript,
                "[warning] Wait for the current turn to finish before running inline shell commands.",
                "notice-warning",
                force=True,
            )
            composer.restore_draft(text, images)
            return
        config = self._harness.config
        if images and not config.is_cli_backend and not config.active_model_spec().supports_vision:
            transcript = self.query_one("#transcript", TranscriptView)
            warning = format_unsupported_vision_error(config)
            await mount_notice(transcript, f"[warning] {warning}", "notice-warning", force=True)
            composer.restore_draft(text, images)
            return
        composer.enqueue_prompt(text, images=images)
        composer.clear_attachments()

    async def _dispatch_builtin_command(self, command: str, args: str) -> None:
        if command == "clear":
            self._run_clear()
        elif command == "compact":
            self._turn_worker = self._run_compact(args)
        elif command == "diff":
            self._run_diff()
        elif command == "export":
            self._run_export(args)
        elif command == "fork":
            self._run_fork(args)
        elif command == "help":
            await self._run_help()
        elif command == "resume":
            self._run_resume()
        elif command == "rewind":
            self._run_rewind(args)
        elif command == "undo":
            self._run_undo()
        else:
            await self._apply_builtin_command(command, args)

    async def _dispatch_shell_command(self, text: str) -> bool:
        shell_command = parse_shell_command(text)
        if shell_command is None:
            return False
        if not shell_command:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(transcript, EMPTY_SHELL_WARNING, "notice-warning")
            self.query_one("#composer", PromptComposer).focus_input()
            return True
        self._turn_worker = self._run_shell_command(shell_command)
        return True

    @property
    def session(self) -> Session | None:
        """Return the active conversation session, once initialized."""
        return self._session

    @property
    def session_created_files(self) -> tuple[Path, ...]:
        """Return paths created by successful ``Write`` calls in the current session."""
        return self._event_controller.created_files

    @property
    def status_snapshot(self) -> StatusSnapshot:
        """Return the current snapshot displayed in the status bar."""
        return self.query_one("#status-bar", StatusBar).snapshot

    async def on_model_picker_selected(self, event: ModelPicker.Selected) -> None:
        """Apply the model selected from the interactive picker and refocus composer."""
        event.stop()
        await self._overlays.close_model_picker()
        await self._apply_builtin_command("model", event.target)

    async def on_model_picker_cancelled(self, event: ModelPicker.Cancelled) -> None:
        """Dismiss the interactive model picker and return focus to the composer."""
        event.stop()
        await self._overlays.close_model_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    async def on_reasoning_picker_selected(self, event: ReasoningPicker.Selected) -> None:
        """Apply the effort selected from the interactive picker and refocus composer."""
        event.stop()
        await self._overlays.close_reasoning_picker()
        await self._apply_builtin_command("effort", event.effort.value)

    async def on_reasoning_picker_cancelled(self, event: ReasoningPicker.Cancelled) -> None:
        """Dismiss the interactive reasoning picker and return focus to the composer."""
        event.stop()
        await self._overlays.close_reasoning_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    async def on_session_picker_selected(self, event: SessionPicker.Selected) -> None:
        """Load the selected session, re-hydrate transcript and status bar, and refocus."""
        event.stop()
        await self._overlays.close_session_picker()
        composer = self.query_one("#composer", PromptComposer)
        loaded = await load_picked_session(
            self._harness,
            event.session_id,
            transcript=self.query_one("#transcript", TranscriptView),
            composer=composer,
            is_mounted=lambda: self.is_running,
        )
        if loaded is None or not self.is_running:
            return
        try:
            self._harness.bind_resumed_session(loaded)
        except ConfigError as exc:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(transcript, f"[error] {exc}", "notice-error")
            composer.focus_input()
            return
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._harness.reset_turn_state()
        self._pending_queued_dispatch = None
        self._active_turn_started_at = None
        composer.clear_queue()
        self._session = loaded
        await self._hydrate_current_session()
        self._sync_model_status()
        await self._harness.run_session_start_hooks(
            self._session,
            resumed=True,
            source="resume",
            force=True,
        )
        composer.focus_input()

    async def on_session_picker_cancelled(self, event: SessionPicker.Cancelled) -> None:
        """Dismiss the session picker and return focus to the composer."""
        event.stop()
        await self._overlays.close_session_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    async def on_rewind_picker_selected(self, event: RewindPicker.Selected) -> None:
        """Rewind the active session to the selected turn and re-hydrate UI state."""
        event.stop()
        await self._overlays.close_rewind_picker()
        await self._apply_rewind(event.turn, rollback_files=event.rollback_files)

    async def on_rewind_picker_cancelled(self, event: RewindPicker.Cancelled) -> None:
        """Dismiss the rewind picker and return focus to the composer."""
        event.stop()
        await self._overlays.close_rewind_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    async def on_info_dialog_dismissed(self, event: InfoDialog.Dismissed) -> None:
        """Dismiss the active info dialog (cost, diff, or help) and return focus to the composer."""
        event.stop()
        await self._overlays.close_info_dialog()
        self.query_one("#composer", PromptComposer).focus_input()

    def _build_initial_snapshot(self) -> StatusSnapshot:
        config = self._harness.config
        effort_label, _, effort_supported = self._harness.effort_status()
        return StatusSnapshot(
            model=config.model,
            provider=config.provider,
            workspace_root=self._harness.workspace_root,
            permission_mode=self._harness.permission_policy.mode,
            context_window=resolve_context_window(config),
            reasoning_effort=self._harness.reasoning_effort,
            is_cli_backend=config.is_cli_backend,
            billing_label=config.billing_label,
            effort_label=effort_label,
            effort_supported=effort_supported,
        )

    def _sync_effort_status(self) -> None:
        if not self.is_mounted:
            return
        effort_label, _, effort_supported = self._harness.effort_status()
        with suppress(NoMatches):
            self.query_one("#status-bar", StatusBar).update_fields(
                effort_label=effort_label,
                effort_supported=effort_supported,
            )

    def _sync_model_status(self) -> None:
        if not self.is_mounted:
            return
        config = self._harness.config
        effort_label, _, effort_supported = self._harness.effort_status()
        with suppress(NoMatches):
            self.query_one("#status-bar", StatusBar).update_fields(
                model=config.model,
                provider=config.provider,
                context_window=resolve_context_window(config),
                reasoning_effort=self._harness.reasoning_effort,
                is_cli_backend=config.is_cli_backend,
                billing_label=config.billing_label,
                effort_label=effort_label,
                effort_supported=effort_supported,
            )

    def _create_session(self) -> Session:
        return self._harness.create_session(
            user_config_dir=self._user_config_dir,
            include_user_global=self._include_user_global,
        )

    async def _ensure_session(self) -> Session:
        if self._session is None:
            self._session = await asyncio.to_thread(self._create_session)
        return self._session

    async def _hydrate_current_session(self) -> None:
        if self._session is None:
            return
        transcript = self.query_one("#transcript", TranscriptView)
        status_bar = self.query_one("#status-bar", StatusBar)
        await hydrate_transcript(
            transcript,
            self._session,
            secrets=self._harness.known_secrets(),
        )
        self._update_todo_panel(self._session.todos, reset_expanded=True)
        status_bar.update_fields(**status_updates_for_session(self._session))

    async def _mount_before_composer(self, widget: Widget) -> None:
        composer = self.query_one("#composer", PromptComposer)
        await self.mount(widget, before=composer)

    async def _mount_full_screen(self, widget: Widget) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        await self.mount(widget, before=transcript)

    async def _apply_builtin_command(self, command: str, args: str) -> None:
        config = self._harness.config
        if (
            command == "effort"
            and args.strip()
            and config.is_cli_backend
            and not self._harness.effort_options_loaded()
        ):
            model_label = f"{config.provider}/{config.model}"
            if not await self._ensure_cli_effort_loaded(model_label):
                return
        result = execute_slash_command(
            command,
            args,
            harness=self._harness,
            session=self._session,
            listed_models=self._last_listed_models,
        )
        if command == "model":
            self._last_listed_models = result.displayed_models
        if result.open_model_picker and result.displayed_models is not None:
            await self._overlays.open_model_picker(result.displayed_models, result.picker_query)
            return
        if result.open_reasoning_picker:
            await self._open_effort_picker()
            return
        if result.open_cost_dialog and result.cost_report is not None:
            await self._overlays.open_cost_dialog(result.cost_report)
            return
        if result.status_updates:
            self.query_one("#status-bar", StatusBar).update_fields(**result.status_updates)
        if result.notice is not None:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(transcript, result.notice, result.notice_class)
        self.query_one("#composer", PromptComposer).focus_input()

    async def _ensure_cli_effort_loaded(self, model_label: str) -> bool:
        if self._harness.effort_options_loaded() or self._session is None:
            return True
        try:
            await self._harness.ensure_cli_effort_options(self._session)
        except (BackendError, TimeoutError, OSError) as exc:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(
                transcript,
                f"[error] Failed to load effort options for {model_label}: {exc}",
                "notice-error",
            )
            self.query_one("#composer", PromptComposer).focus_input()
            return False
        self._sync_effort_status()
        return True

    async def _open_cli_effort_picker(self, model_label: str) -> None:
        if not await self._ensure_cli_effort_loaded(model_label):
            return
        label, allowed, supported = self._harness.effort_status()
        if not supported:
            transcript = self.query_one("#transcript", TranscriptView)
            await mount_notice(
                transcript,
                f"{model_label} does not expose a configurable effort setting.",
                "notice-info",
            )
            self.query_one("#composer", PromptComposer).focus_input()
            return
        current = next((lvl for lvl in allowed if lvl.value == label), None)
        off_desc = (
            "Disable reasoning"
            if self._harness.effort_options_loaded()
            else "Provider default (omit parameter)"
        )
        await self._overlays.open_reasoning_picker(
            current,
            options=allowed,
            default_effort=self._harness.effort_default(),
            model_label=model_label,
            off_description=off_desc,
        )

    async def _open_effort_picker(self) -> None:
        config = self._harness.config
        model_label = f"{config.provider}/{config.model}"
        if config.is_cli_backend:
            await self._open_cli_effort_picker(model_label)
            return
        spec = config.active_model_spec()
        supports_reasoning = None if spec.is_fallback else spec.supports_reasoning
        await self._overlays.open_reasoning_picker(
            self._harness.reasoning_effort,
            options=allowed_reasoning_efforts(spec),
            supports_reasoning=supports_reasoning,
            default_effort=self._harness.effort_default(),
            off_description=off_effort_description(spec),
            model_label=model_label,
        )

    @work(exclusive=True, group="git")
    async def _refresh_git_branch(self) -> None:
        branch = await asyncio.to_thread(self._git_branch_detector, self._harness.workspace_root)
        self.query_one("#status-bar", StatusBar).update_fields(git_branch=branch)

    @work(exclusive=True, group="mcp-warmup")
    async def _warm_mcp_tools(self) -> None:
        await asyncio.to_thread(self._harness.warm_mcp_tools)

    @work(exclusive=True, group="turn")
    async def _run_clear(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        status_bar = self.query_one("#status-bar", StatusBar)
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._harness.reset_turn_state()
        self._pending_queued_dispatch = None
        self._active_turn_started_at = None
        composer.clear_queue()
        composer.clear_attachments()
        composer.clear_hint()
        await transcript.clear_entries()
        self._update_todo_panel((), reset_expanded=True)
        self._clear_subagent_panel()
        self._session = await asyncio.to_thread(self._create_session)
        effort_label, _, effort_supported = self._harness.effort_status()
        status_bar.update_fields(
            context_tokens=0,
            estimated_cost=None,
            effort_label=effort_label,
            effort_supported=effort_supported,
        )
        self._refresh_git_branch()
        await self._harness.run_session_start_hooks(
            self._session,
            resumed=False,
            source="clear",
        )
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_compact(self, focus: str) -> None:
        composer = self.query_one("#composer", PromptComposer)
        auto_dispatch = False
        try:
            await run_compaction_command(
                self._harness,
                focus,
                ensure_session=self._ensure_session,
                transcript=self.query_one("#transcript", TranscriptView),
                composer=composer,
                status_bar=self.query_one("#status-bar", StatusBar),
                is_mounted=lambda: self.is_running,
                clear_busy=False,
            )
            auto_dispatch = True
        except asyncio.CancelledError:
            if self.is_running:
                composer.clear_queue()
            raise
        finally:
            if self.is_running:
                with suppress(NoMatches):
                    self._finish_turn_worker(composer, auto_dispatch=auto_dispatch)
            else:
                self._turn_worker = None

    @work(exclusive=True, group="turn")
    async def _run_diff(self) -> None:
        report = await asyncio.to_thread(
            collect_session_diff,
            self._harness.workspace_root,
            self._event_controller.created_files,
        )
        if not self.is_running:
            return
        await self._overlays.open_diff_dialog(report)

    @work(exclusive=True, group="turn")
    async def _run_export(self, args: str) -> None:
        await run_export_command(
            self._harness,
            args,
            ensure_session=self._ensure_session,
            turn_errors=self._event_controller.turn_errors,
            transcript=self.query_one("#transcript", TranscriptView),
            composer=self.query_one("#composer", PromptComposer),
            is_mounted=lambda: self.is_running,
        )

    @work(exclusive=True, group="turn")
    async def _run_fork(self, args: str) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        original_id = self._session.id if self._session is not None else ""
        result = await run_fork_command(
            self._harness,
            self._session,
            args,
            transcript=transcript,
            composer=composer,
            is_mounted=lambda: self.is_running,
        )
        if result is None or not self.is_running:
            return
        forked, up_to_turn = result
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._harness.reset_turn_state()
        self._pending_queued_dispatch = None
        self._active_turn_started_at = None
        composer.clear_queue()
        self._clear_subagent_panel()
        self._session = forked
        await self._hydrate_current_session()
        self._sync_model_status()
        await mount_notice(
            transcript,
            format_fork_notice(original_id, forked.id, up_to_turn=up_to_turn),
            "notice-info",
        )
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_rewind(self, args: str) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        try:
            target_turn, rollback_files = parse_rewind_args(args)
        except ValueError as exc:
            await mount_notice(transcript, f"[error] {exc}", "notice-error")
            composer.focus_input()
            return
        if target_turn is not None:
            await self._apply_rewind(target_turn, rollback_files=rollback_files)
            return
        turns, checkpoints_map = build_rewind_picker_data(self._harness, self._session)
        if not turns:
            await mount_notice(transcript, NO_TURNS_TO_REWIND_NOTICE, "notice-info")
            composer.focus_input()
            return
        await self._overlays.open_rewind_picker(
            turns,
            checkpoints_after_map=checkpoints_map,
            rollback_files=rollback_files,
        )

    async def _apply_rewind(self, target_turn: int, *, rollback_files: bool) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        if self._session is None:
            await mount_notice(transcript, NO_TURNS_TO_REWIND_NOTICE, "notice-info")
            composer.focus_input()
            return
        result = await run_rewind_to_turn(
            self._harness,
            self._session,
            target_turn,
            rollback_files=rollback_files,
            transcript=transcript,
            composer=composer,
            forget_created_files=self._event_controller.forget_created_files,
            refresh_git_branch=self._refresh_git_branch,
            is_mounted=lambda: self.is_running,
        )
        if result is None or not self.is_running:
            return
        outcome, undo_result = result
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._pending_queued_dispatch = None
        self._active_turn_started_at = None
        composer.clear_queue()
        self._clear_subagent_panel()
        await self._hydrate_current_session()
        self.query_one("#status-bar", StatusBar).update_fields(
            context_tokens=estimate_session_tokens(self._session)
        )
        self._sync_model_status()
        notice, css_class = format_rewind_notice(outcome, undo_result, self._harness.workspace_root)
        await mount_notice(transcript, notice, css_class)
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_resume(self) -> None:
        summaries = await list_saved_sessions(
            self._harness,
            transcript=self.query_one("#transcript", TranscriptView),
            composer=self.query_one("#composer", PromptComposer),
            is_mounted=lambda: self.is_running,
        )
        if not summaries:
            return
        current_id = self._session.id if self._session is not None else None
        await self._overlays.open_session_picker(summaries, current_session_id=current_id)

    @work(exclusive=True, group="turn")
    async def _run_undo(self) -> None:
        await run_undo_command(
            self._harness,
            transcript=self.query_one("#transcript", TranscriptView),
            composer=self.query_one("#composer", PromptComposer),
            forget_created_files=self._event_controller.forget_created_files,
            refresh_git_branch=self._refresh_git_branch,
            is_mounted=lambda: self.is_running,
        )

    async def _run_help(self) -> None:
        composer = self.query_one("#composer", PromptComposer)
        secondary = self.current_theme.secondary
        section_style = f"bold {secondary}" if secondary else "bold cyan"
        content = render_help_content(
            composer.slash_commands,
            self.BINDINGS,
            section_style=section_style,
        )
        await self._overlays.open_help_dialog(content)

    @work(exclusive=True, group="turn")
    async def _run_shell_command(self, command: str) -> None:
        composer = self.query_one("#composer", PromptComposer)
        auto_dispatch = False
        try:
            await run_shell_command(
                command,
                workspace_root=self._harness.workspace_root,
                transcript=self.query_one("#transcript", TranscriptView),
                composer=composer,
                timeout_seconds=self._shell_timeout_seconds,
                refresh_git_branch=self._refresh_git_branch,
                is_mounted=lambda: self.is_running,
                clear_busy=False,
            )
            auto_dispatch = True
        except asyncio.CancelledError:
            if self.is_running:
                composer.clear_queue()
            raise
        finally:
            if self.is_running:
                with suppress(NoMatches):
                    self._finish_turn_worker(composer, auto_dispatch=auto_dispatch)
            else:
                self._turn_worker = None

    @work(exclusive=True, group="turn")
    async def _run_turn(
        self,
        prompt: str,
        *,
        images: tuple[ImagePayload, ...] = (),
        from_queue: bool = False,
        carried_notification: tuple[NotificationKind, str] | None = None,
    ) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        self._event_controller.reset_activity()
        composer.set_busy(busy=True)
        if not from_queue or self._active_turn_started_at is None:
            self._active_turn_started_at = self._clock()
        auto_dispatch = False
        notification: tuple[NotificationKind, str] | None = carried_notification
        try:
            session = await self._ensure_session()
            appended = await self._append_user_prompt(
                session,
                transcript,
                composer,
                prompt,
                images=images,
                restore_on_reject=not from_queue,
            )
            if not appended:
                if from_queue:
                    self._restore_rejected_draft_if_empty(composer, prompt, images)
                return
            with self._harness.turn_checkpoint(user_turn=count_user_turns(session.messages)):
                auto_dispatch, notification = await self._stream_with_continuation(transcript)
        except asyncio.CancelledError:
            notification = None
            if self.is_running:
                composer.clear_queue()
                await self._event_controller.handle_turn_cancelled(transcript)
            raise
        except ConfigError as exc:
            notification = ("error", str(exc))
            await self._event_controller.finalize_assistant()
            await mount_notice(transcript, f"[error] {exc}", "notice-error", force=False)
        finally:
            if self.is_running:
                with suppress(NoMatches):
                    await self._event_controller.finalize_assistant()
                    self._event_controller.reset_activity()
                    self._clear_subagent_panel()
                    self._finish_turn_worker(
                        composer,
                        auto_dispatch=auto_dispatch,
                        notification=notification,
                    )
            else:
                self._active_turn_started_at = None
                self._turn_worker = None

    async def _append_user_prompt(  # noqa: PLR0913
        self,
        session: Session,
        transcript: TranscriptView,
        composer: PromptComposer,
        prompt: str,
        *,
        images: tuple[ImagePayload, ...] = (),
        restore_on_reject: bool = True,
    ) -> bool:
        config = self._harness.config
        resolution = await asyncio.to_thread(
            resolve_prompt_mentions,
            prompt,
            self._harness.workspace_root,
            max_image_bytes=config.max_image_bytes,
        )
        combined_images = _merge_images(images, resolution.images)
        spec = config.active_model_spec()
        if combined_images and not config.is_cli_backend and not spec.supports_vision:
            warning = format_unsupported_vision_error(config)
            if not restore_on_reject:
                preview = prompt if len(prompt) <= 60 else f"{prompt[:59]}…"
                warning = f"{warning} (Skipped queued prompt: {preview!r}.)"
            await mount_notice(transcript, f"[warning] {warning}", "notice-warning", force=True)
            if restore_on_reject:
                composer.restore_draft(prompt, images)
            return False
        image_blocks = tuple(ImageBlock.from_payload(img) for img in combined_images)
        image_summaries = tuple(img.format_summary() for img in combined_images)
        await transcript.mount(UserMessage(prompt, images=image_summaries))
        transcript.follow_if_enabled(force=True)
        session.add_user_message(resolution.content, content_blocks=image_blocks)
        return True

    async def _inject_queued_steering(self, _turn: int, session: Session) -> bool:
        if not self.is_running:
            return False
        composer = self.query_one("#composer", PromptComposer)
        queued = composer.drain_queued_prompts()
        if not queued:
            return False
        transcript = self.query_one("#transcript", TranscriptView)
        injected = False
        rejected: list[QueuedPrompt] = []
        for item in queued:
            if await self._append_user_prompt(
                session,
                transcript,
                composer,
                item.text,
                images=item.images,
                restore_on_reject=False,
            ):
                injected = True
            else:
                rejected.append(item)
        if len(rejected) == 1:
            self._restore_rejected_draft_if_empty(composer, rejected[0].text, rejected[0].images)
        return injected

    def _restore_rejected_draft_if_empty(
        self,
        composer: PromptComposer,
        text: str,
        images: tuple[ImagePayload, ...],
    ) -> None:
        if not self.is_running or composer.has_attachments:
            return
        with suppress(NoMatches):
            if self.query_one("#prompt-input", PromptInput).text:
                return
        composer.restore_draft(text, images)

    async def _stream_with_continuation(
        self,
        transcript: TranscriptView,
    ) -> tuple[bool, tuple[NotificationKind, str] | None]:
        assert self._session is not None
        while True:
            saw_complete = False
            saw_error = False
            last_error_message = ""
            async with aclosing(
                self._harness.stream(
                    self._session,
                    user_config_dir=self._user_config_dir,
                    include_user_global=self._include_user_global,
                    inject_steering=self._inject_queued_steering,
                )
            ) as events:
                async for event in events:
                    if isinstance(event, TurnComplete):
                        saw_complete = True
                    elif isinstance(event, TurnError):
                        saw_error = True
                        last_error_message = event.message or event.cause
                    await self._event_controller.handle_event(event)
            reason = self._event_controller.consume_pending_continuation()
            if reason is None or not self.is_running:
                return _resolve_stream_outcome(
                    is_running=self.is_running,
                    saw_complete=saw_complete,
                    saw_error=saw_error,
                    error_message=last_error_message,
                )
            self._set_busy_activity(AWAITING_CONTINUATION_ACTIVITY_LABEL)
            should_continue = await self._overlays.request_continuation(
                reason,
                max_turns=self._harness.max_turns,
            )
            if not should_continue or not self.is_running:
                return False, None
            self._set_busy_activity(DEFAULT_ACTIVITY_LABEL)
            if reason == "truncated":
                await transcript.mount(UserMessage(CONTINUATION_PROMPT_TEXT))
                transcript.follow_if_enabled(force=True)
                self._session.add_user_message(CONTINUATION_PROMPT_TEXT)

    def _finish_turn_worker(
        self,
        composer: PromptComposer,
        *,
        auto_dispatch: bool,
        notification: tuple[NotificationKind, str] | None = None,
    ) -> None:
        self._turn_worker = None
        if not self.is_running:
            self._active_turn_started_at = None
            return
        next_prompt = composer.pop_next_queued() if auto_dispatch else None
        if next_prompt is not None:
            self._pending_queued_dispatch = next_prompt
            self.post_message(DispatchQueuedPrompt(next_prompt, notification=notification))
            return
        started_at = self._active_turn_started_at
        self._active_turn_started_at = None
        composer.set_busy(busy=False)
        self._refresh_git_branch()
        if notification is not None and started_at is not None:
            kind, message = notification
            self._notifier.notify(
                kind,
                elapsed_seconds=max(0.0, self._clock() - started_at),
                focused=self._terminal_focused,
                message=message,
                secrets=self._harness.known_secrets(),
            )

    def _cancel_active_turn(self) -> bool:
        if self._pending_queued_dispatch is not None:
            self._pending_queued_dispatch = None
            self._active_turn_started_at = None
            with suppress(NoMatches):
                composer = self.query_one("#composer", PromptComposer)
                composer.clear_queue()
                composer.set_busy(busy=False)
            return True
        if self._turn_worker is None or self._turn_worker.is_finished:
            return False
        self._turn_worker.cancel()
        return True

    def _emit_bell(self) -> None:
        if self.is_running:
            self.bell()

    def _write_terminal_sequence(self, sequence: str) -> None:
        if not self.is_running or self.is_headless or self._driver is None:
            return
        self._driver.write(sequence)
        flush = getattr(self._driver, "flush", None)
        if callable(flush):
            flush()

    def _clear_exit_hint(self) -> None:
        if self.is_running:
            self.query_one("#composer", PromptComposer).clear_hint()

    def _update_todo_panel(
        self,
        items: tuple[TodoItem, ...] | list[TodoItem],
        *,
        reset_expanded: bool = False,
    ) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self.query_one("#todo-panel", TodoPanel).set_todos(
                items,
                secrets=self._harness.known_secrets(),
                reset_expanded=reset_expanded,
            )

    def _update_subagent_panel(self, event: SubagentStatus) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self.query_one("#subagent-panel", SubagentPanel).update_status(
                event,
                secrets=self._harness.known_secrets(),
            )

    def _clear_subagent_panel(self) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self.query_one("#subagent-panel", SubagentPanel).clear()

    def _set_busy_activity(self, label: str) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self.query_one("#composer", PromptComposer).set_busy_label(label)

    def _refocus_composer(self) -> None:
        if not self.is_running or self._overlays.has_active:
            return
        with suppress(NoMatches):
            self.query_one("#composer", PromptComposer).focus_input()

    def _sync_overlay_focus(self) -> None:
        if not self.is_running:
            return
        with suppress(NoMatches):
            self.query_one("#composer", PromptComposer).set_overlay_active(
                active=self._overlays.has_active
            )


def _resolve_stream_outcome(
    *,
    is_running: bool,
    saw_complete: bool,
    saw_error: bool,
    error_message: str,
) -> tuple[bool, tuple[NotificationKind, str] | None]:
    if not is_running:
        return False, None
    if saw_error:
        return False, ("error", error_message)
    if saw_complete:
        return True, ("complete", "")
    return False, None


def _merge_images(
    composer_images: tuple[ImagePayload, ...],
    mention_images: tuple[ImagePayload, ...],
) -> tuple[ImagePayload, ...]:
    merged: list[ImagePayload] = []
    seen: set[tuple[str, str]] = set()
    for image in (*composer_images, *mention_images):
        key = (image.mime_type, image.data_base64)
        if key in seen:
            continue
        seen.add(key)
        merged.append(image)
        if len(merged) >= DEFAULT_MAX_IMAGES_PER_MESSAGE:
            break
    return tuple(merged)
