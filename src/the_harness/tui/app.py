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
from the_harness.runtime import UndoResult, allowed_reasoning_efforts, next_permission_mode
from the_harness.session import SessionStorageError
from the_harness.skills.loader import identified_claude_skills
from the_harness.tui.autocomplete import build_slash_commands
from the_harness.tui.commands import execute_slash_command, parse_builtin_command
from the_harness.tui.compaction import run_manual_compaction
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.continuation import CONTINUATION_PROMPT_TEXT
from the_harness.tui.event_controller import TranscriptEventController
from the_harness.tui.exit_guard import ExitConfirmGuard
from the_harness.tui.help import render_help_content
from the_harness.tui.hydration import hydrate_transcript, status_updates_for_session
from the_harness.tui.overlays import OverlayController
from the_harness.tui.scrollbar import use_slim_scrollbars
from the_harness.tui.session_diff import (
    SessionDiffView,
    collect_session_diff,
    format_session_diff_notice,
)
from the_harness.tui.shell import (
    EMPTY_SHELL_WARNING,
    ShellCommandView,
    parse_shell_command,
)
from the_harness.tui.status import StatusBar, StatusSnapshot, resolve_context_window
from the_harness.tui.styles import APP_CSS
from the_harness.tui.theme import apply_terminal_theme, detect_terminal_theme
from the_harness.tui.widgets import TranscriptNotice, TranscriptView, UserMessage
from the_harness.utils.files import display_path
from the_harness.utils.git import detect_git_branch
from the_harness.utils.shell import DEFAULT_SHELL_TIMEOUT, run_shell_process

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual.binding import BindingType
    from textual.widget import Widget
    from textual.worker import Worker

    from the_harness.config import ConfiguredModel
    from the_harness.harness import Harness
    from the_harness.runtime import ApprovalCallback
    from the_harness.session import Session
    from the_harness.tui.info_dialog import InfoDialog
    from the_harness.tui.model_picker import ModelPicker
    from the_harness.tui.reasoning_picker import ReasoningPicker
    from the_harness.tui.session_picker import SessionPicker
    from the_harness.tui.theme import TerminalThemeMode


class CatalogRefreshed(Message):
    """Posted when background catalog refresh updates active model metadata."""


class HarnessTuiApp(App[None]):
    """Interactive multi-turn Textual UI backed by ``Harness`` and ``Session``."""

    CSS: ClassVar[str] = APP_CSS
    TITLE = "the-harness"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("shift+tab", "cycle_permission_mode", "Cycle mode", priority=True),
        Binding("ctrl+t", "cycle_reasoning_effort", "Cycle reasoning", priority=True),
        Binding("escape", "cancel_active", "Cancel", show=False, priority=True),
        Binding("ctrl+c", "handle_ctrl_c", "Interrupt / Exit", show=False, priority=True),
    ]

    def __init__(  # noqa: PLR0913
        self,
        harness: Harness,
        *,
        session: Session | None = None,
        include_user_global: bool = True,
        history_path: Path | None = None,
        shell_timeout_seconds: int = DEFAULT_SHELL_TIMEOUT,
        git_branch_detector: Callable[[Path], str | None] = detect_git_branch,
        clock: Callable[[], float] = time.monotonic,
        theme_detector: Callable[[], TerminalThemeMode] = detect_terminal_theme,
    ) -> None:
        super().__init__()
        apply_terminal_theme(self, theme_detector=theme_detector)
        self._harness = harness
        self._session = session
        self._include_user_global = include_user_global
        self._history_path = history_path
        self._shell_timeout_seconds = shell_timeout_seconds
        self._git_branch_detector = git_branch_detector
        self._previous_approval_callback: ApprovalCallback | None = None
        self._turn_worker: Worker[None] | None = None
        self._last_listed_models: tuple[ConfiguredModel, ...] | None = None
        self._logging_stack = ExitStack()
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
        )
        self._overlays = OverlayController(
            workspace_root=harness.workspace_root,
            get_transcript=lambda: self.query_one("#transcript", TranscriptView),
            mount_before_composer=self._mount_before_composer,
            on_tool_approved=self._event_controller.mark_tool_running,
        )

    def compose(self) -> ComposeResult:
        """Compose the transcript, sticky prompt composer, and live status bar."""
        yield TranscriptView(id="transcript")
        yield PromptComposer(
            id="composer",
            history_path=self._history_path,
            workspace_root=self._harness.workspace_root,
        )
        yield StatusBar(self._initial_snapshot, id="status-bar")

    async def on_mount(self) -> None:
        """Suppress stderr logs, wire approvals, initialize session, and detect git branch."""
        self._logging_stack.enter_context(suppress_stderr_logging())
        self._logging_stack.enter_context(use_slim_scrollbars())
        policy = self._harness.permission_policy
        self._previous_approval_callback = policy.approval_callback
        policy.approval_callback = self._overlays.request_approval
        self.query_one("#composer", PromptComposer).focus_input()
        if self._session is None:
            self._session = await asyncio.to_thread(self._create_session)
        else:
            await self._hydrate_current_session()
        skills = await asyncio.to_thread(
            identified_claude_skills,
            workspace_root=self._harness.workspace_root,
        )
        self.query_one("#composer", PromptComposer).set_slash_commands(build_slash_commands(skills))
        self._sync_model_status()
        self._refresh_git_branch()

    def on_unmount(self) -> None:
        """Restore stderr logging and any previous approval callback on exit."""
        self._exit_guard.stop_timer()
        self._overlays.cancel_approval()
        self._harness.reset_turn_state()
        self._harness.close()
        self._harness.permission_policy.approval_callback = self._previous_approval_callback
        self._logging_stack.close()

    def action_cancel_active(self) -> None:
        """Deny an open approval prompt, dismiss model picker/autocomplete, or cancel turn."""
        if self._overlays.cancel_active():
            self._exit_guard.reset()
            return
        composer = self.query_one("#composer", PromptComposer)
        if composer.is_autocomplete_visible:
            composer.hide_autocomplete()
            return
        if self._cancel_active_turn():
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
        """Cycle reasoning effort across ``off``, ``low``, ``medium``, and ``high``."""
        if self._overlays.has_active:
            return
        effort = self._harness.cycle_reasoning_effort()
        self.query_one("#status-bar", StatusBar).update_fields(reasoning_effort=effort)

    def notify_catalog_refreshed(self) -> None:
        """Schedule a thread-safe status bar sync after catalog metadata updates."""
        if self.is_running:
            with suppress(RuntimeError):
                self.post_message(CatalogRefreshed())

    def on_catalog_refreshed(self, _event: CatalogRefreshed) -> None:
        """Sync status bar context window and reasoning effort after catalog refresh."""
        self._sync_model_status()

    def on_prompt_input_scroll_requested(self, message: PromptInput.ScrollRequested) -> None:
        """Forward PageUp/PageDown from an unscrollable composer to the transcript."""
        transcript = self.query_one("#transcript", TranscriptView)
        if message.direction == "up":
            transcript.action_page_up()
        else:
            transcript.action_page_down()

    async def on_prompt_composer_submitted(self, message: PromptComposer.Submitted) -> None:
        """Route submitted input to built-in commands, inline shell, or a streaming agent turn."""
        text = message.text.strip()
        if not text:
            return
        parsed = parse_builtin_command(text)
        if parsed is not None and parsed[0] == "exit":
            self.exit()
            return
        if self.query_one("#composer", PromptComposer).is_busy:
            return
        self._exit_guard.reset()
        if parsed is not None:
            await self._dispatch_builtin_command(*parsed)
            return
        if await self._dispatch_shell_command(text):
            return
        self._turn_worker = self._run_turn(text)

    async def _dispatch_builtin_command(self, command: str, args: str) -> None:
        if command == "clear":
            self._run_clear()
        elif command == "compact":
            self._turn_worker = self._run_compact(args)
        elif command == "diff":
            self._run_diff()
        elif command == "help":
            await self._run_help()
        elif command == "resume":
            self._run_resume()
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
            await transcript.mount(TranscriptNotice(EMPTY_SHELL_WARNING, classes="notice-warning"))
            transcript.follow_if_enabled(force=True)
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
        """Apply the reasoning effort selected from the interactive picker and refocus composer."""
        event.stop()
        await self._overlays.close_reasoning_picker()
        await self._apply_builtin_command("reasoning", event.effort.value)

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
        try:
            loaded = await asyncio.to_thread(
                self._harness.session_store.load_session,
                self._harness.workspace_root,
                event.session_id,
            )
        except (OSError, SessionStorageError) as exc:
            if not self.is_mounted:
                return
            transcript = self.query_one("#transcript", TranscriptView)
            await transcript.mount(
                TranscriptNotice(
                    f"[error] Failed to load session '{event.session_id}': {exc}",
                    classes="notice-error",
                )
            )
            transcript.follow_if_enabled(force=True)
            composer.focus_input()
            return
        if not self.is_mounted:
            return
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._harness.reset_turn_state()
        self._session = loaded
        await self._hydrate_current_session()
        composer.focus_input()

    async def on_session_picker_cancelled(self, event: SessionPicker.Cancelled) -> None:
        """Dismiss the session picker and return focus to the composer."""
        event.stop()
        await self._overlays.close_session_picker()
        self.query_one("#composer", PromptComposer).focus_input()

    async def on_info_dialog_dismissed(self, event: InfoDialog.Dismissed) -> None:
        """Dismiss the active info dialog (cost or help) and return focus to the composer."""
        event.stop()
        await self._overlays.close_info_dialog()
        self.query_one("#composer", PromptComposer).focus_input()

    def _build_initial_snapshot(self) -> StatusSnapshot:
        config = self._harness.config
        return StatusSnapshot(
            model=config.model,
            provider=config.provider,
            workspace_root=self._harness.workspace_root,
            permission_mode=self._harness.permission_policy.mode,
            context_window=resolve_context_window(config),
            reasoning_effort=self._harness.reasoning_effort,
        )

    def _sync_model_status(self) -> None:
        if not self.is_mounted:
            return
        with suppress(NoMatches):
            self.query_one("#status-bar", StatusBar).update_fields(
                context_window=resolve_context_window(self._harness.config),
                reasoning_effort=self._harness.reasoning_effort,
            )

    def _create_session(self) -> Session:
        return self._harness.create_session(include_user_global=self._include_user_global)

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
        status_bar.update_fields(**status_updates_for_session(self._session))

    async def _mount_before_composer(self, widget: Widget) -> None:
        composer = self.query_one("#composer", PromptComposer)
        await self.mount(widget, before=composer)

    async def _apply_builtin_command(self, command: str, args: str) -> None:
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
            spec = self._harness.config.active_model_spec()
            supports_reasoning = None if spec.is_fallback else spec.supports_reasoning
            await self._overlays.open_reasoning_picker(
                self._harness.reasoning_effort,
                options=allowed_reasoning_efforts(spec),
                supports_reasoning=supports_reasoning,
            )
            return
        if result.open_cost_dialog and result.cost_report is not None:
            await self._overlays.open_cost_dialog(result.cost_report)
            return
        if result.status_updates:
            self.query_one("#status-bar", StatusBar).update_fields(**result.status_updates)
        if result.notice is not None:
            transcript = self.query_one("#transcript", TranscriptView)
            await transcript.mount(TranscriptNotice(result.notice, classes=result.notice_class))
            transcript.follow_if_enabled(force=True)
        self.query_one("#composer", PromptComposer).focus_input()

    @work(exclusive=True, group="git")
    async def _refresh_git_branch(self) -> None:
        branch = await asyncio.to_thread(self._git_branch_detector, self._harness.workspace_root)
        self.query_one("#status-bar", StatusBar).update_fields(git_branch=branch)

    @work(exclusive=True, group="turn")
    async def _run_clear(self) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        status_bar = self.query_one("#status-bar", StatusBar)
        await self._event_controller.finalize_assistant()
        self._event_controller.reset()
        self._harness.reset_turn_state()
        await transcript.clear_entries()
        self._session = await asyncio.to_thread(self._create_session)
        status_bar.update_fields(context_tokens=0, estimated_cost=None)
        self._refresh_git_branch()
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_compact(self, focus: str) -> None:
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        try:
            if self._session is None:
                self._session = await asyncio.to_thread(self._create_session)
            if not self.is_mounted:
                return
            await run_manual_compaction(
                self._harness,
                self._session,
                focus or None,
                transcript=self.query_one("#transcript", TranscriptView),
                status_bar=self.query_one("#status-bar", StatusBar),
                is_mounted=lambda: self.is_mounted,
            )
        except asyncio.CancelledError:
            if self.is_mounted:
                with suppress(NoMatches):
                    transcript = self.query_one("#transcript", TranscriptView)
                    await transcript.mount(
                        TranscriptNotice(
                            "Compaction cancelled. Conversation left unchanged.",
                            classes="notice-warning",
                        )
                    )
                    transcript.follow_if_enabled(force=True)
            raise
        finally:
            self._turn_worker = None
            if self.is_mounted:
                with suppress(NoMatches):
                    composer.set_busy(busy=False)
                    composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_diff(self) -> None:
        created_files = self._event_controller.created_files
        report = await asyncio.to_thread(
            collect_session_diff,
            self._harness.workspace_root,
            created_files,
        )
        if not self.is_mounted:
            return
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        notice = format_session_diff_notice(report)
        if notice is not None:
            await transcript.mount(TranscriptNotice(notice[0], classes=notice[1]))
        if report.has_changes:
            await transcript.mount(SessionDiffView(report))
        transcript.follow_if_enabled(force=True)
        composer.focus_input()

    @work(exclusive=True, group="turn")
    async def _run_resume(self) -> None:
        try:
            summaries = await asyncio.to_thread(
                self._harness.session_store.list_sessions,
                self._harness.workspace_root,
            )
        except (OSError, SessionStorageError) as exc:
            if not self.is_mounted:
                return
            transcript = self.query_one("#transcript", TranscriptView)
            await transcript.mount(
                TranscriptNotice(
                    f"[error] Failed to list saved sessions: {exc}",
                    classes="notice-error",
                )
            )
            transcript.follow_if_enabled(force=True)
            self.query_one("#composer", PromptComposer).focus_input()
            return
        if not self.is_mounted:
            return
        if not summaries:
            transcript = self.query_one("#transcript", TranscriptView)
            await transcript.mount(
                TranscriptNotice(
                    "No saved sessions found for this workspace.",
                    classes="notice-info",
                )
            )
            transcript.follow_if_enabled(force=True)
            self.query_one("#composer", PromptComposer).focus_input()
            return
        current_id = self._session.id if self._session is not None else None
        await self._overlays.open_session_picker(summaries, current_session_id=current_id)

    @work(exclusive=True, group="turn")
    async def _run_undo(self) -> None:
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        try:
            result = await asyncio.to_thread(self._harness.undo_last_turn)
            if not self.is_mounted:
                return
            if result is not None and result.deleted:
                self._event_controller.forget_created_files(result.deleted)
            transcript = self.query_one("#transcript", TranscriptView)
            message, css_class = _format_undo_notice(
                result,
                self._harness.workspace_root,
                self._harness.checkpoint_depth,
            )
            await transcript.mount(TranscriptNotice(message, classes=css_class))
            transcript.follow_if_enabled(force=True)
            self._refresh_git_branch()
        finally:
            if self.is_mounted:
                with suppress(NoMatches):
                    composer.set_busy(busy=False)
                    composer.focus_input()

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
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        view = ShellCommandView(command)
        await transcript.mount(view)
        transcript.follow_if_enabled(force=True)
        try:

            def _on_output(stream: str, chunk: str) -> None:
                if self.is_mounted:
                    view.append_output(chunk, stream=stream)
                    transcript.follow_if_enabled()

            result = await run_shell_process(
                command,
                self._harness.workspace_root,
                timeout_seconds=self._shell_timeout_seconds,
                on_output=_on_output,
            )
            if self.is_mounted:
                view.finish(result)
                transcript.follow_if_enabled()
        except asyncio.CancelledError:
            if self.is_mounted:
                view.mark_cancelled()
                transcript.follow_if_enabled()
            raise
        finally:
            self._turn_worker = None
            if self.is_mounted:
                with suppress(NoMatches):
                    composer.set_busy(busy=False)
                    self._refresh_git_branch()

    @work(exclusive=True, group="turn")
    async def _run_turn(self, prompt: str) -> None:
        transcript = self.query_one("#transcript", TranscriptView)
        composer = self.query_one("#composer", PromptComposer)
        composer.set_busy(busy=True)
        transcript.focus()
        try:
            if self._session is None:
                self._session = await asyncio.to_thread(self._create_session)
            resolution = await asyncio.to_thread(
                resolve_prompt_mentions,
                prompt,
                self._harness.workspace_root,
            )
            await transcript.mount(UserMessage(prompt))
            transcript.follow_if_enabled(force=True)
            self._session.add_user_message(resolution.content)
            with self._harness.turn_checkpoint():
                await self._stream_with_continuation(transcript)
        except asyncio.CancelledError:
            if self.is_mounted:
                await self._event_controller.handle_turn_cancelled(transcript)
            raise
        except ConfigError as exc:
            await self._event_controller.finalize_assistant()
            await transcript.mount(TranscriptNotice(f"[error] {exc}", classes="notice-error"))
            transcript.follow_if_enabled()
        finally:
            self._turn_worker = None
            if self.is_mounted:
                with suppress(NoMatches):
                    await self._event_controller.finalize_assistant()
                    composer.set_busy(busy=False)
                    self._refresh_git_branch()

    async def _stream_with_continuation(self, transcript: TranscriptView) -> None:
        assert self._session is not None
        while True:
            async with aclosing(self._harness.stream(self._session)) as events:
                async for event in events:
                    await self._event_controller.handle_event(event)
            reason = self._event_controller.consume_pending_continuation()
            if reason is None or not self.is_mounted:
                return
            should_continue = await self._overlays.request_continuation(
                reason,
                max_turns=self._harness.max_turns,
            )
            if not should_continue or not self.is_mounted:
                return
            if reason == "truncated":
                await transcript.mount(UserMessage(CONTINUATION_PROMPT_TEXT))
                transcript.follow_if_enabled(force=True)
                self._session.add_user_message(CONTINUATION_PROMPT_TEXT)

    def _cancel_active_turn(self) -> bool:
        if self._turn_worker is None or self._turn_worker.is_finished:
            return False
        self._turn_worker.cancel()
        return True

    def _clear_exit_hint(self) -> None:
        if self.is_mounted:
            self.query_one("#composer", PromptComposer).clear_hint()


def _format_undo_notice(
    result: UndoResult | None,
    workspace_root: Path,
    remaining: int,
) -> tuple[str, str]:
    if result is None:
        return ("Nothing to undo.", "notice-info")
    lines: list[str] = []
    if result.restored:
        paths = ", ".join(display_path(p, workspace_root) for p in result.restored)
        lines.append(f"Restored: {paths}")
    if result.deleted:
        paths = ", ".join(display_path(p, workspace_root) for p in result.deleted)
        lines.append(f"Deleted: {paths}")
    if result.errors:
        lines.append(f"[error] Failed to undo: {'; '.join(result.errors)}")
    if not lines:
        return ("Nothing changed.", "notice-info")
    suffix = f" ({remaining} checkpoint{'s' if remaining != 1 else ''} remaining)"
    lines[0] = f"Undid last turn{suffix}.\n{lines[0]}"
    notice_class = "notice-error" if result.errors else "notice-info"
    return ("\n".join(lines), notice_class)
