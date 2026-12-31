from __future__ import annotations

import time
from typing import TYPE_CHECKING, ClassVar, Literal

from textual.containers import VerticalGroup
from textual.widgets import Static

from the_harness.runtime import redact_secrets
from the_harness.tui.diff import (
    ParsedUnifiedDiff,
    is_created_write_result,
    is_noop_write_result,
    parse_unified_diff,
    render_unified_diff,
)
from the_harness.tui.styles import TOOL_CARD_CSS
from the_harness.tui.tool_format import (
    DIFF_COLLAPSE_LINE_THRESHOLD,
    DIFF_PREVIEW_LINES,
    MAX_DISPLAY_CHARS,
    LiveOutputBuffer,
    build_preview,
    count_lines,
    extract_tool_target,
    extract_write_content,
    format_elapsed,
    is_long_output,
)
from the_harness.utils.text import truncate_output

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from rich.text import Text
    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.events import Click
    from textual.timer import Timer

    from the_harness.runtime import ToolCallResult, ToolCallStart

ToolCardState = Literal[
    "running", "awaiting_approval", "awaiting_input", "success", "error", "timeout", "denied"
]
ToolCardExpansion = Literal["collapsed", "preview", "full"]

SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_INTERVAL_SECONDS = 0.1
LIVE_OUTPUT_FLUSH_INTERVAL_SECONDS = 0.05

_STATUS_CLASSES: dict[ToolCardState, str] = {
    "running": "status-running",
    "awaiting_approval": "status-awaiting-approval",
    "awaiting_input": "status-awaiting-input",
    "success": "status-success",
    "error": "status-error",
    "timeout": "status-timeout",
    "denied": "status-denied",
}
_STATUS_ICONS: dict[ToolCardState, str] = {
    "awaiting_approval": "?",
    "awaiting_input": "?",
    "success": "✓",
    "error": "✗",
    "timeout": "⏱",
    "denied": "⊘",
}
_STATUS_LABELS: dict[ToolCardState, str] = {
    "awaiting_approval": "awaiting approval",
    "awaiting_input": "awaiting input",
    "success": "",
    "error": "error",
    "timeout": "timed out",
    "denied": "denied",
}


class ToolCard(VerticalGroup):
    """Structured tool-execution card with spinner, status, collapsible output, and diffs."""

    DEFAULT_CSS = TOOL_CARD_CSS

    BINDINGS: ClassVar[list[BindingType]] = [
        ("enter", "toggle_output", "Toggle output"),
        ("space", "toggle_output", "Toggle output"),
    ]

    def __init__(
        self,
        event: ToolCallStart,
        *,
        clock: Callable[[], float] = time.monotonic,
        secrets: Iterable[str] = (),
    ) -> None:
        self._tool_call_id = event.tool_call_id
        self._tool_name = event.name
        self._raw_arguments = event.arguments
        self._secrets: tuple[str, ...] = tuple(secrets)
        self._target = extract_tool_target(
            event.name,
            event.arguments,
            secrets=self._secrets,
        )
        self._clock = clock
        self._started_at = clock()
        self._elapsed_seconds: float | None = None
        self._state: ToolCardState = "running"
        self._spinner_index = 0
        self._spinner_timer: Timer | None = None
        self._live_output = LiveOutputBuffer()
        self._flush_timer: Timer | None = None
        self._flush_pending = False
        self._result_text = ""
        self._approval_reason: str | None = None
        self._parsed_diff: ParsedUnifiedDiff | None = None
        self._created_content: str | None = None
        self._has_body = False
        self._has_second_level = False
        self._expansion: ToolCardExpansion = "collapsed"
        self._mounted = False
        super().__init__(classes="tool-card status-running")
        self.can_focus = False

    def compose(self) -> ComposeResult:
        """Render header, body, and toggle control slots."""
        yield Static(self._format_header(), classes="tool-card-header", markup=False)
        yield Static("", classes="tool-card-body hidden", markup=False)
        yield Static("", classes="tool-card-toggle hidden", markup=False)

    def on_mount(self) -> None:
        """Sync initial card contents and start the running spinner timer."""
        self._mounted = True
        self._sync_consecutive_class()
        self._sync_view()
        if self._state == "running":
            self._start_spinner()

    def focus_on_click(self) -> bool:
        """Toggle on click without pulling focus away from the composer."""
        return False

    def on_unmount(self) -> None:
        """Stop any active spinner and live-output flush timers when the card is removed."""
        self._mounted = False
        self._stop_spinner()
        self._stop_flush_timer()

    def on_click(self, event: Click) -> None:
        """Toggle collapsed header or second-level full output when clicked."""
        if not self._has_body or self._state in {"running", "awaiting_approval", "awaiting_input"}:
            return
        target = event.widget
        if target is not None and target.has_class("tool-card-toggle"):
            self.toggle_full_output()
            event.stop()
            return
        if self._expansion == "collapsed" or (
            target is not None and target.has_class("tool-card-header")
        ):
            self.toggle_collapsed()
            event.stop()

    @property
    def tool_call_id(self) -> str:
        """Return the tool call identifier associated with this card."""
        return self._tool_call_id

    @property
    def tool_name(self) -> str:
        """Return the tool name displayed on this card."""
        return self._tool_name

    @property
    def target(self) -> str:
        """Return the extracted target summary shown in the card header."""
        return self._target

    @property
    def state(self) -> ToolCardState:
        """Return the current lifecycle state of this card."""
        return self._state

    @property
    def elapsed_seconds(self) -> float | None:
        """Return elapsed execution time in seconds once completed."""
        return self._elapsed_seconds

    @property
    def expansion(self) -> ToolCardExpansion:
        """Return the current expansion level of the card output."""
        return self._expansion

    @property
    def is_expandable(self) -> bool:
        """Return whether the completed card has a body that can be expanded."""
        return self._has_body

    @property
    def has_full_output_toggle(self) -> bool:
        """Return whether the card exposes a second-level full-output toggle."""
        return self._has_second_level

    @property
    def expanded(self) -> bool:
        """Return whether the card body is currently expanded beyond one line."""
        return self._expansion != "collapsed"

    @property
    def is_diff(self) -> bool:
        """Return whether this card renders a parsed unified diff."""
        return self._parsed_diff is not None

    @property
    def result_text(self) -> str:
        """Return the raw tool result string recorded upon completion."""
        return self._result_text

    def set_awaiting_approval(self, reason: str | None = None) -> None:
        """Transition the card into the awaiting-approval state."""
        self._stop_spinner()
        self._stop_flush_timer()
        self._approval_reason = reason
        self._set_state("awaiting_approval")
        self._sync_view()

    def set_awaiting_input(self, message: str | None = None) -> None:
        """Transition the card into the awaiting-input state."""
        self._stop_spinner()
        self._stop_flush_timer()
        self._approval_reason = message
        self._set_state("awaiting_input")
        self._sync_view()

    def set_running(self) -> None:
        """Transition the card back into the active running state."""
        self._approval_reason = None
        self._set_state("running")
        if self._mounted:
            self._start_spinner()
        self._sync_view()

    def append_output(self, chunk: str) -> None:
        """Append streamed output while running and render a bounded live tail preview."""
        if not chunk or self._state != "running":
            return
        self._live_output.append(chunk)
        if not self._mounted:
            return
        if self._flush_timer is None:
            self._flush_live_output()
            self._flush_timer = self.set_timer(
                LIVE_OUTPUT_FLUSH_INTERVAL_SECONDS,
                self._on_flush_timer,
            )
        else:
            self._flush_pending = True

    def complete(self, event: ToolCallResult, *, show_elapsed: bool = True) -> None:
        """Finalize the card with the outcome, elapsed duration, and formatted body."""
        self._stop_spinner()
        self._stop_flush_timer()
        self._live_output.clear()
        self._elapsed_seconds = max(0.0, self._clock() - self._started_at) if show_elapsed else None
        self._result_text = event.result
        self._approval_reason = None
        self._set_state(event.status)
        self._configure_output(event)
        self.can_focus = self._has_body
        self.set_class(self._has_body, "expandable")
        self._sync_view()

    def toggle_collapsed(self) -> None:
        """Toggle between the single-line header and first-level expansion."""
        if not self._has_body or self._state in {"running", "awaiting_approval", "awaiting_input"}:
            return
        if self._expansion == "collapsed":
            self._expansion = "preview" if self._has_second_level else "full"
        else:
            self._expansion = "collapsed"
        self._sync_view()

    def toggle_full_output(self) -> None:
        """Toggle between first-level preview and full output when supported."""
        if (
            not self._has_second_level
            or self._expansion == "collapsed"
            or self._state in {"running", "awaiting_approval", "awaiting_input"}
        ):
            return
        self._expansion = "preview" if self._expansion == "full" else "full"
        self._sync_view()

    def toggle_output(self) -> None:
        """Cycle through collapsed, preview (if available), and full expansion levels."""
        if not self._has_body or self._state in {"running", "awaiting_approval", "awaiting_input"}:
            return
        if self._expansion == "collapsed":
            self._expansion = "preview" if self._has_second_level else "full"
        elif self._expansion == "preview":
            self._expansion = "full"
        else:
            self._expansion = "collapsed"
        self._sync_view()

    def action_toggle_output(self) -> None:
        """Toggle collapsible output in response to keyboard activation."""
        self.toggle_output()

    def _set_state(self, state: ToolCardState) -> None:
        self._state = state
        for css_class in _STATUS_CLASSES.values():
            self.remove_class(css_class)
        self.add_class(_STATUS_CLASSES[state])

    def _configure_output(self, event: ToolCallResult) -> None:
        self._parsed_diff = None
        self._created_content = None
        self._expansion = "collapsed"
        if event.status == "success" and event.name in {"Edit", "Write"}:
            diff = parse_unified_diff(event.result)
            if diff is not None:
                self._parsed_diff = diff
                self._has_body = True
                self._has_second_level = len(diff.diff_lines) > DIFF_COLLAPSE_LINE_THRESHOLD
                return
        if event.status == "success" and is_created_write_result(event.name, event.result):
            self._created_content = extract_write_content(self._raw_arguments)
            self._has_body = bool(event.result or self._created_content)
            self._has_second_level = bool(self._created_content)
            return
        if event.status == "success" and is_noop_write_result(event.name, event.result):
            self._has_body = bool(event.result)
            self._has_second_level = False
            return
        self._has_body = bool(event.result)
        self._has_second_level = is_long_output(event.result)

    def _start_spinner(self) -> None:
        if self._spinner_timer is not None:
            return
        self._spinner_timer = self.set_interval(SPINNER_INTERVAL_SECONDS, self._advance_spinner)

    def _stop_spinner(self) -> None:
        if self._spinner_timer is None:
            return
        self._spinner_timer.stop()
        self._spinner_timer = None

    def _stop_flush_timer(self) -> None:
        self._flush_pending = False
        if self._flush_timer is None:
            return
        self._flush_timer.stop()
        self._flush_timer = None

    def _flush_live_output(self) -> None:
        self._flush_pending = False
        if not self._mounted or self._state != "running":
            return
        body_widget = self.query_one(".tool-card-body", Static)
        body = self._live_output.tail_preview(secrets=self._secrets)
        body_widget.update(body)
        body_widget.set_class(not body, "hidden")

    def _on_flush_timer(self) -> None:
        self._flush_timer = None
        if self._flush_pending:
            self._flush_live_output()

    def _advance_spinner(self) -> None:
        if self._state != "running":
            self._stop_spinner()
            return
        self._spinner_index = (self._spinner_index + 1) % len(SPINNER_FRAMES)
        if self._mounted:
            self.query_one(".tool-card-header", Static).update(self._format_header())

    def _sync_view(self) -> None:
        if not self._mounted:
            return
        self.query_one(".tool-card-header", Static).update(self._format_header())
        body_widget = self.query_one(".tool-card-body", Static)
        body = self._build_body()
        body_widget.update("" if body is None else body)
        body_widget.set_class(body is None, "hidden")

        toggle_widget = self.query_one(".tool-card-toggle", Static)
        toggle_label = self._build_toggle_label()
        toggle_widget.update("" if toggle_label is None else toggle_label)
        toggle_widget.set_class(toggle_label is None, "hidden")

    def _format_header(self) -> str:
        icon = (
            SPINNER_FRAMES[self._spinner_index]
            if self._state == "running"
            else _STATUS_ICONS[self._state]
        )
        main = (
            f"{icon} {self._tool_name} {self._target}"
            if self._target
            else f"{icon} {self._tool_name}"
        )
        meta: list[str] = []
        if self._parsed_diff is not None:
            meta.append(f"(+{self._parsed_diff.additions} -{self._parsed_diff.deletions})")
        if self._state == "running":
            meta.append("running")
        elif self._state == "awaiting_approval":
            meta.append("awaiting approval")
        elif self._state == "awaiting_input":
            meta.append("awaiting input")
        else:
            status_parts = [p for p in (_STATUS_LABELS[self._state], self._elapsed_label()) if p]
            if status_parts:
                meta.append(" · ".join(status_parts))
            if self._has_body:
                meta.append("▾" if self._expansion != "collapsed" else "▸")
        return f"{main}  {' '.join(meta)}" if meta else main

    def _elapsed_label(self) -> str:
        return format_elapsed(self._elapsed_seconds) if self._elapsed_seconds is not None else ""

    def _build_body(self) -> str | Text | None:
        if self._state == "running":
            return self._live_output.tail_preview(secrets=self._secrets) or None
        if self._state in {"awaiting_approval", "awaiting_input"}:
            return self._approval_reason or None
        if self._expansion == "collapsed":
            return None
        if self._parsed_diff is not None:
            max_lines = None if self._expansion == "full" else DIFF_PREVIEW_LINES
            return render_unified_diff(
                self._parsed_diff,
                max_lines=max_lines,
                secrets=self._secrets,
            )
        if self._state == "success" and is_created_write_result(self._tool_name, self._result_text):
            return self._format_created_body()
        return self._format_text_body()

    def _format_text_body(self) -> str | None:
        if not self._result_text:
            return None
        redacted = redact_secrets(self._result_text, self._secrets)
        if self._has_second_level and self._expansion == "preview":
            return build_preview(redacted)
        return truncate_output(redacted, max_chars=MAX_DISPLAY_CHARS)

    def _format_created_body(self) -> str:
        header = redact_secrets(self._result_text, self._secrets)
        if self._expansion == "full" and self._created_content:
            redacted = redact_secrets(self._created_content, self._secrets)
            preview = truncate_output(redacted, max_chars=MAX_DISPLAY_CHARS)
            return f"{header}\n\n{preview}"
        return header

    def _build_toggle_label(self) -> str | None:
        if (
            self._state in {"running", "awaiting_approval"}
            or self._expansion == "collapsed"
            or not self._has_second_level
        ):
            return None
        is_full = self._expansion == "full"
        if self._parsed_diff is not None:
            lines = len(self._parsed_diff.diff_lines)
            return (
                f"▾ Hide full diff ({lines} lines)"
                if is_full
                else f"▸ Show full diff ({lines} lines)"
            )
        if self._created_content:
            lines = count_lines(self._created_content)
            return (
                f"▾ Hide content ({lines} lines)"
                if is_full
                else f"▸ Preview content ({lines} lines)"
            )
        lines = count_lines(self._result_text)
        return (
            f"▾ Hide full output ({lines} lines)"
            if is_full
            else f"▸ Show full output ({lines} lines)"
        )

    def _sync_consecutive_class(self) -> None:
        parent = self.parent
        if parent is None:
            return
        siblings = parent.children
        try:
            index = siblings.index(self)
        except ValueError:
            return
        self.set_class(index > 0 and isinstance(siblings[index - 1], ToolCard), "consecutive")
