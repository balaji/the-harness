from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from the_harness.runtime.permissions import PermissionMode
    from the_harness.session.models import TokenUsage
    from the_harness.tools.protocol import RiskTier, ToolOutputStream
    from the_harness.utils.todos import TodoItem

ToolCallStatus = Literal["success", "error", "timeout", "denied"]
SubagentState = Literal["running", "waiting", "completed", "error"]
CompactionTriggerKind = Literal["manual", "auto"]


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
    is_sandbox_escalation: bool = False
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
    context_tokens: int | None = None
    context_window: int | None = None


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


@dataclass(frozen=True)
class CompactionStart:
    """Emitted before summarizing older conversation turns to free context."""

    turn: int
    trigger: CompactionTriggerKind
    tokens_before: int
    context_window: int | None = None


@dataclass(frozen=True)
class CompactionComplete:
    """Emitted after the active message window was replaced by a compaction summary."""

    turn: int
    trigger: CompactionTriggerKind
    tokens_before: int
    tokens_after: int
    summarized_messages: int


@dataclass(frozen=True)
class CompactionFailed:
    """Emitted when compaction fails non-fatally; session messages are left unchanged."""

    turn: int
    trigger: CompactionTriggerKind
    message: str


@dataclass(frozen=True)
class UserInputRequired:
    """Emitted immediately before awaiting structured user input for a backend request."""

    turn: int
    request_id: str
    tool_call_id: str | None = None
    message: str = ""
    question_count: int = 0


@dataclass(frozen=True)
class TodoUpdated:
    """Emitted when the session's structured todo checklist is updated."""

    turn: int
    todos: tuple[TodoItem, ...]


@dataclass(frozen=True)
class SubagentStatus:
    """Emitted as a subagent starts, advances steps, waits, completes, or fails."""

    turn: int
    subagent_id: str
    label: str
    status: SubagentState
    step: str
    parent_id: str | None = None
    step_turn: int | None = None


AgentEvent = (
    TurnStart
    | TextDelta
    | ReasoningDelta
    | ToolCallStart
    | ToolOutputDelta
    | ApprovalRequired
    | UserInputRequired
    | ToolCallResult
    | TurnUsage
    | TurnError
    | TurnComplete
    | CompactionStart
    | CompactionComplete
    | CompactionFailed
    | TodoUpdated
    | SubagentStatus
)
