from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, TextIO

from the_harness.runtime import (
    DEFAULT_MAX_TURNS,
    DOOM_LOOP_CAUSE,
    AgentEvent,
    CompactionComplete,
    CompactionFailed,
    PermissionMode,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    cache_hit_ratio,
    format_usage_summary,
)
from the_harness.session.models import Session, TokenUsage
from the_harness.utils.text import truncate_output
from the_harness.utils.todos import TodoItem

if TYPE_CHECKING:
    from collections.abc import Callable

OutputFormat = Literal["text", "json", "stream-json"]
StopReason = Literal[
    "end_turn",
    "length",
    "max_turns",
    "max_budget",
    "permission_denied",
    "doom_loop",
    "error",
    "interrupted",
]

OUTPUT_FORMATS: tuple[OutputFormat, ...] = ("text", "json", "stream-json")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_ARGS = 2
EXIT_MAX_TURNS = 3
EXIT_MAX_BUDGET = 4
EXIT_PERMISSION_DENIED = 5
EXIT_DOOM_LOOP = 6
EXIT_INTERRUPTED = 130

_ERROR_OUTCOMES: dict[str | None, tuple[StopReason, int]] = {
    "max_turns": ("max_turns", EXIT_MAX_TURNS),
    "max_budget": ("max_budget", EXIT_MAX_BUDGET),
    DOOM_LOOP_CAUSE: ("doom_loop", EXIT_DOOM_LOOP),
}


class HeadlessUsageError(ValueError):
    """Raised when headless CLI arguments or stdin input are invalid."""


@dataclass(frozen=True)
class HeadlessResult:
    """Structured outcome returned by a single headless CLI execution."""

    content: str | None
    exit_code: int
    stop_reason: StopReason
    turns: int
    session: Session | None = None


class HeadlessEventTracker:
    """Tracks runtime events to derive deterministic stop reasons and exit codes."""

    def __init__(self) -> None:
        self.turns: int = 0
        self.content: str | None = None
        self.finish_reason: str | None = None
        self.truncated: bool = False
        self.error: TurnError | None = None
        self.permission_denied: bool = False
        self.interrupted: bool = False

    def handle(self, event: AgentEvent) -> None:
        """Record state transitions from a single ``AgentEvent``."""
        if isinstance(event, TurnStart):
            self.turns = max(self.turns, event.turn)
        elif isinstance(event, ToolCallResult) and event.status == "denied":
            self.permission_denied = True
        elif isinstance(event, TurnComplete):
            self.content = event.content
            self.finish_reason = event.finish_reason
            self.truncated = event.truncated
        elif isinstance(event, TurnError):
            self.error = event

    def mark_interrupted(self) -> None:
        """Record that execution was interrupted by ``SIGINT``."""
        self.interrupted = True

    def outcome(self) -> tuple[StopReason, int]:
        """Return the ``(stop_reason, exit_code)`` pair with documented precedence."""
        if self.interrupted:
            return "interrupted", EXIT_INTERRUPTED
        if self.error is not None:
            return _ERROR_OUTCOMES.get(self.error.cause, ("error", EXIT_ERROR))
        if self.permission_denied:
            return "permission_denied", EXIT_PERMISSION_DENIED
        if self.finish_reason == "length" or self.truncated:
            return "length", EXIT_OK
        if self.finish_reason is not None or self.content is not None or self.turns > 0:
            return "end_turn", EXIT_OK
        return "error", EXIT_ERROR

    def to_summary_dict(self, *, session: Session | None, model: str) -> dict[str, Any]:
        """Build the ``--output-format json`` summary payload."""
        stop_reason, _ = self.outcome()
        usage = session.usage if session is not None else TokenUsage()
        return {
            "result": self.content,
            "session_id": session.id if session is not None else "",
            "model": model,
            "turns": self.turns,
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cached_tokens": usage.cached_tokens,
                "cache_hit_ratio": cache_hit_ratio(usage),
            },
            "cost_usd": usage.estimated_cost,
            "stop_reason": stop_reason,
        }


class CliEventRenderer:
    """Renders headless ``text`` mode events to stdout and diagnostics to stderr."""

    def __init__(self, *, stream_text: bool = False, verbose: bool = False) -> None:
        self._stream_text = stream_text
        self._verbose = verbose
        self._last_text_char: str | None = None

    def handle(self, event: AgentEvent) -> None:
        """Render a single ``AgentEvent`` for text mode output."""
        if self._stream_text and isinstance(event, TextDelta):
            _write_stdout(event.delta, flush=True)
            self._last_text_char = event.delta[-1] if event.delta else self._last_text_char
        elif (
            self._stream_text
            and self._last_text_char is not None
            and isinstance(event, (ToolCallStart, TurnComplete, TurnError))
        ):
            if self._last_text_char != "\n":
                _write_stdout("\n", flush=True)
            self._last_text_char = None
        _render_cli_event(event, verbose=self._verbose)

    def finish(self, session: Session | None = None) -> None:
        """Emit the final token usage summary to stderr when verbose mode is enabled."""
        if self._stream_text and self._verbose and session is not None and session.turn_usage:
            write_stderr_line(format_usage_summary(session.usage))


class StreamJsonRenderer:
    """Renders each ``AgentEvent`` as one newline-delimited JSON object on stdout."""

    def handle(self, event: AgentEvent) -> None:
        """Serialize and write ``event`` as a single JSONL line to stdout."""
        _write_stdout(f"{json.dumps(serialize_event(event))}\n", flush=True)

    def finish(self, session: Session | None = None) -> None:
        """No-op finalize hook for interface compatibility."""
        _ = session


def resolve_headless_prompt(
    raw_prompt: str | None,
    *,
    stdin: TextIO | None = None,
    read_stdin: bool = True,
) -> str:
    """Combine an optional ``-p`` prompt value with non-TTY ``stdin`` content."""
    prompt_text = (raw_prompt or "").strip()
    piped_text = ""
    if read_stdin:
        stream = sys.stdin if stdin is None else stdin
        if not stream.isatty():
            piped_text = stream.read().strip()

    if prompt_text and piped_text:
        return f"{prompt_text}\n\n{piped_text}"
    if prompt_text:
        return prompt_text
    if piped_text:
        return piped_text
    raise HeadlessUsageError(
        'Error: No prompt provided. Pass -p "<prompt>" or pipe input via stdin.'
    )


def validate_headless_limits(
    max_turns: int | None,
    max_budget_usd: float | None,
) -> tuple[int, float | None]:
    """Validate ``--max-turns`` and ``--max-budget-usd`` CLI limit flags."""
    resolved_turns = DEFAULT_MAX_TURNS if max_turns is None else max_turns
    if resolved_turns <= 0:
        raise HeadlessUsageError(
            f"Error: --max-turns must be a positive integer, got {resolved_turns}."
        )
    if max_budget_usd is not None and (not math.isfinite(max_budget_usd) or max_budget_usd < 0):
        raise HeadlessUsageError(
            f"Error: --max-budget-usd must be a non-negative finite number, got {max_budget_usd}."
        )
    return resolved_turns, max_budget_usd


def serialize_event(event: AgentEvent) -> dict[str, Any]:
    """Convert any typed ``AgentEvent`` into a JSON-compatible dictionary."""
    payload: dict[str, Any] = {"type": type(event).__name__}
    for item in fields(event):
        payload[item.name] = _serialize_value(getattr(event, item.name))
    return payload


def emit_json_summary(
    tracker: HeadlessEventTracker,
    *,
    session: Session | None,
    model: str,
) -> None:
    """Write the single JSON summary object for ``--output-format json`` to stdout."""
    summary = tracker.to_summary_dict(session=session, model=model)
    _write_stdout(f"{json.dumps(summary)}\n", flush=True)


def make_event_handlers(
    output_format: OutputFormat,
    tracker: HeadlessEventTracker,
    *,
    verbose: bool = False,
) -> tuple[Callable[[AgentEvent], None], Callable[[Session | None], None]]:
    """Create ``(on_event, on_complete)`` callbacks for the requested output format."""
    if output_format == "stream-json":
        stream_renderer = StreamJsonRenderer()

        def _on_stream_event(event: AgentEvent) -> None:
            tracker.handle(event)
            stream_renderer.handle(event)

        return _on_stream_event, stream_renderer.finish

    if output_format == "json":
        return tracker.handle, lambda _session: None

    text_renderer = CliEventRenderer(stream_text=True, verbose=verbose)

    def _on_text_event(event: AgentEvent) -> None:
        tracker.handle(event)
        text_renderer.handle(event)

    return _on_text_event, text_renderer.finish


def write_stderr_line(text: str) -> None:
    """Write a single diagnostic line to stderr and flush."""
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _serialize_value(value: Any) -> Any:
    if isinstance(value, (TokenUsage, TodoItem)):
        return value.to_dict()
    if isinstance(value, PermissionMode):
        return value.value
    if isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    return value


def _render_cli_event(event: AgentEvent, *, verbose: bool = False) -> None:
    if verbose and isinstance(event, ToolCallStart):
        detail = truncate_output(event.arguments) if event.arguments else "(invalid arguments)"
        write_stderr_line(f"[tool] {event.name} {detail}")
    elif verbose and isinstance(event, ToolCallResult):
        write_stderr_line(event.result)
    elif isinstance(event, TurnError):
        write_stderr_line(event.message)
    elif isinstance(event, CompactionFailed):
        write_stderr_line(f"[compaction failed] {event.message}")
    elif verbose and isinstance(event, CompactionComplete):
        write_stderr_line(
            f"[compacted] {event.summarized_messages} message(s) summarized "
            f"(~{event.tokens_before:,} -> ~{event.tokens_after:,} tokens)"
        )
    elif isinstance(event, TurnComplete) and event.truncated:
        write_stderr_line("[truncated: response reached max output length]")


def _write_stdout(text: str, *, flush: bool = False) -> None:
    sys.stdout.write(text)
    if flush:
        sys.stdout.flush()
