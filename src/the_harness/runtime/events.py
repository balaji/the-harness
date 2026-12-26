from __future__ import annotations

from dataclasses import dataclass

from the_harness.session.models import TokenUsage


@dataclass(frozen=True)
class TurnStart:
    """Emitted at the beginning of each model turn."""

    turn: int


@dataclass(frozen=True)
class TextDelta:
    """Emitted when assistant text content is produced."""

    turn: int
    delta: str


@dataclass(frozen=True)
class ReasoningDelta:
    """Emitted when assistant reasoning content is produced."""

    turn: int
    delta: str


@dataclass(frozen=True)
class ToolCallStart:
    """Emitted immediately before executing a requested tool call."""

    turn: int
    tool_call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCallResult:
    """Emitted after executing a tool call."""

    turn: int
    tool_call_id: str
    name: str
    result: str
    is_error: bool = False


@dataclass(frozen=True)
class TurnUsage:
    """Emitted when a model response includes token usage metadata."""

    turn: int
    usage: TokenUsage
    cumulative: TokenUsage | None = None


@dataclass(frozen=True)
class TurnError:
    """Emitted when the agent loop encounters a fatal turn error or hits max turns."""

    turn: int
    message: str
    cause: str | None = None


@dataclass(frozen=True)
class TurnComplete:
    """Emitted when the agent loop finishes with a final assistant message."""

    turn: int
    content: str | None
    finish_reason: str | None = None
    truncated: bool = False


AgentEvent = (
    TurnStart
    | TextDelta
    | ReasoningDelta
    | ToolCallStart
    | ToolCallResult
    | TurnUsage
    | TurnError
    | TurnComplete
)
