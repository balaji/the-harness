from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from the_harness.runtime.permissions import PermissionMode
    from the_harness.session.models import TokenUsage
    from the_harness.tools.protocol import RiskTier, ToolOutputStream

ToolCallStatus = Literal["success", "error", "timeout", "denied"]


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
class ToolOutputDelta:
    """Emitted incrementally as a running tool streams stdout or stderr output."""

    turn: int
    tool_call_id: str
    stream: ToolOutputStream
    chunk: str


@dataclass(frozen=True)
class ApprovalRequired:
    """Emitted immediately before awaiting approval for a gated tool call."""

    turn: int
    tool_call_id: str
    name: str
    arguments: str
    reason: str
    risk_tier: RiskTier
    mode: PermissionMode
    is_sensitive: bool = False
    is_external: bool = False
    allow_session_allowed: bool = True
    session_scope: str | None = None
    target_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolCallResult:
    """Emitted after executing a tool call."""

    turn: int
    tool_call_id: str
    name: str
    result: str
    is_error: bool = False
    status: ToolCallStatus = "success"

    def __post_init__(self) -> None:
        if self.is_error and self.status == "success":
            object.__setattr__(self, "status", "error")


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
    | ToolOutputDelta
    | ApprovalRequired
    | ToolCallResult
    | TurnUsage
    | TurnError
    | TurnComplete
)
