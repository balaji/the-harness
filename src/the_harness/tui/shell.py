from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from textual.containers import VerticalGroup
from textual.css.query import NoMatches
from textual.widgets import Static

from the_harness.tui.styles import SHELL_COMMAND_CSS
from the_harness.utils.shell import run_shell_process
from the_harness.utils.text import MAX_OUTPUT_CHARS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual.app import ComposeResult

    from the_harness.tui.composer import PromptComposer
    from the_harness.tui.widgets import TranscriptView
    from the_harness.utils.shell import ShellExecutionResult

EMPTY_SHELL_WARNING = "Usage: !<command> (no command provided)"
_NO_OUTPUT_PLACEHOLDER = "(no output)"


def parse_shell_command(text: str) -> str | None:
    """Return the shell command after leading ``!``, or ``None`` if not a shell entry."""
    if not text.startswith("!"):
        return None
    return text[1:].strip()


def format_shell_status(result: ShellExecutionResult) -> tuple[str, str]:
    """Return ``(label, css_class)`` describing a finished inline shell command."""
    if result.timed_out:
        return (result.error or "timed out", "status-error")
    if result.error is not None:
        return (f"error: {result.error}", "status-error")
    code = result.returncode
    if code == 0:
        return ("exit 0", "status-ok")
    return (f"exit {code}", "status-error")


async def run_shell_command(  # noqa: PLR0913
    command: str,
    *,
    workspace_root: Path,
    transcript: TranscriptView,
    composer: PromptComposer,
    timeout_seconds: int,
    refresh_git_branch: Callable[[], None] = lambda: None,
    is_mounted: Callable[[], bool] = lambda: True,
    clear_busy: bool = True,
) -> None:
    """Run an inline ``!command``, streaming its output and exit status into the transcript."""
    composer.set_busy(busy=True, label=f"Running !{command}")
    view = ShellCommandView(command)
    await transcript.mount(view)
    transcript.follow_if_enabled(force=True)
    try:

        def _on_output(stream: str, chunk: str) -> None:
            if is_mounted():
                view.append_output(chunk, stream=stream)
                transcript.follow_if_enabled()

        result = await run_shell_process(
            command,
            workspace_root,
            timeout_seconds=timeout_seconds,
            on_output=_on_output,
        )
        if is_mounted():
            view.finish(result)
            transcript.follow_if_enabled()
    except asyncio.CancelledError:
        if is_mounted():
            view.mark_cancelled()
            transcript.follow_if_enabled()
        raise
    finally:
        if is_mounted():
            with suppress(NoMatches):
                if clear_busy:
                    composer.set_busy(busy=False)
                refresh_git_branch()


class ShellCommandView(VerticalGroup):
    """Transcript entry that streams stdout/stderr and status for an inline ``!command``."""

    DEFAULT_CSS = SHELL_COMMAND_CSS

    def __init__(self, command: str, *, max_output_chars: int = MAX_OUTPUT_CHARS) -> None:
        super().__init__(classes="shell-command-view")
        self._command = command
        self._max_chars = max(2, max_output_chars)
        self._half = self._max_chars // 2
        self._head = ""
        self._tail = ""
        self._omitted = 0
        self._last_stream: str | None = None
        self._ends_with_newline = True
        self._has_output = False
        self._output = Static("", classes="shell-output", markup=False)
        self._status = Static("running...", classes="shell-status", markup=False)

    def compose(self) -> ComposeResult:
        """Render the shell command header, streaming output body, and status line."""
        yield Static(f"$ {self._command}", classes="shell-header", markup=False)
        yield self._output
        yield self._status

    @property
    def command(self) -> str:
        """Return the executed shell command string."""
        return self._command

    @property
    def output_text(self) -> str:
        """Return the bounded accumulated output text."""
        if self._omitted == 0:
            return self._head
        return f"{self._head}\n\n... [{self._omitted} more chars] ...\n\n{self._tail}"

    @property
    def status_text(self) -> str:
        """Return the displayed status line text."""
        return str(self._status.render())

    def append_output(self, chunk: str, *, stream: str | None = None) -> None:
        """Append a streamed chunk into the bounded buffer and refresh the display."""
        if not chunk:
            return
        if (
            stream is not None
            and self._last_stream is not None
            and stream != self._last_stream
            and not self._ends_with_newline
        ):
            self._append_bounded("\n")
        self._append_bounded(chunk)
        self._last_stream = stream
        self._ends_with_newline = chunk.endswith("\n")
        self._has_output = True
        self._output.update(self.output_text.rstrip("\n"))

    def finish(self, result: ShellExecutionResult) -> None:
        """Render the final output placeholder (when empty) and exit status."""
        if not self._has_output:
            self._output.update(_NO_OUTPUT_PLACEHOLDER)
        label, css_class = format_shell_status(result)
        self._status.update(label)
        self.add_class(css_class)

    def mark_cancelled(self) -> None:
        """Render a cancelled status when the user interrupts the command."""
        self._status.update("[cancelled]")
        self.add_class("status-cancelled")

    def _append_bounded(self, text: str) -> None:
        if self._omitted == 0:
            combined = self._head + text
            if len(combined) <= self._max_chars:
                self._head = combined
                return
            self._head = combined[: self._half]
            remainder = combined[self._half :]
            overflow = max(0, len(remainder) - self._half)
            self._omitted = overflow
            self._tail = remainder[overflow:]
            return
        combined_tail = self._tail + text
        overflow = max(0, len(combined_tail) - self._half)
        self._omitted += overflow
        self._tail = combined_tail[overflow:]
