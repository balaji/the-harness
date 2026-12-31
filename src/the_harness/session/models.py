from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

from the_harness.session.content import ContentBlock, ImageBlock, TextBlock, content_block_from_dict
from the_harness.utils.todos import TodoItem

MessageRole = Literal["system", "user", "assistant", "tool"]

_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _new_session_id() -> str:
    return uuid4().hex


@dataclass(frozen=True)
class TokenUsage:
    """Cumulative or per-turn token accounting and estimated cost."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    estimated_cost: float | None = None

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            estimated_cost=_combine_costs(self, other),
        )

    def to_dict(self) -> dict[str, int | float | None]:
        """Serialize token usage to a JSON-compatible dictionary."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "estimated_cost": self.estimated_cost,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenUsage:
        """Deserialize token usage from a dictionary."""
        raw_cost = data.get("estimated_cost")
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            estimated_cost=None if raw_cost is None else float(raw_cost),
        )


def _is_empty_usage(usage: TokenUsage) -> bool:
    return (
        usage.input_tokens == 0
        and usage.output_tokens == 0
        and usage.cached_tokens == 0
        and usage.estimated_cost is None
    )


def _combine_costs(left: TokenUsage, right: TokenUsage) -> float | None:
    if _is_empty_usage(left):
        return right.estimated_cost
    if _is_empty_usage(right):
        return left.estimated_cost
    if left.estimated_cost is None or right.estimated_cost is None:
        return None
    return left.estimated_cost + right.estimated_cost


@dataclass(frozen=True)
class ToolCallRecord:
    """Provider-independent representation of a requested tool call."""

    id: str
    name: str
    arguments: str
    type: str = "function"
    provider_extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the tool call record to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "type": self.type,
        }
        if self.provider_extras:
            data["provider_extras"] = copy.deepcopy(self.provider_extras)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCallRecord:
        """Deserialize a tool call record from a dictionary."""
        raw_extras = data.get("provider_extras") or {}
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            arguments=str(data["arguments"]),
            type=str(data.get("type", "function")),
            provider_extras=copy.deepcopy(dict(raw_extras)),
        )


@dataclass
class Message:
    """Single conversation message with metadata and provider extensions."""

    role: MessageRole
    content: str | None = None
    content_blocks: tuple[ContentBlock, ...] = ()
    reasoning: str | None = None
    tool_calls: tuple[ToolCallRecord, ...] = ()
    tool_call_id: str | None = None
    timestamp: str = field(default_factory=_utc_now_iso)
    provider_extras: dict[str, Any] = field(default_factory=dict)

    @property
    def images(self) -> tuple[ImageBlock, ...]:
        """Return all ``ImageBlock`` entries attached to this message."""
        return tuple(block for block in self.content_blocks if isinstance(block, ImageBlock))

    @property
    def has_images(self) -> bool:
        """Return whether this message contains any image content blocks."""
        return any(isinstance(block, ImageBlock) for block in self.content_blocks)

    @property
    def text_content(self) -> str:
        """Return the plain-text portion of this message."""
        if self.content is not None:
            return self.content
        text_parts = [block.text for block in self.content_blocks if isinstance(block, TextBlock)]
        return "\n".join(text_parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the message to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "reasoning": self.reasoning,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "timestamp": self.timestamp,
            "provider_extras": copy.deepcopy(self.provider_extras),
        }
        if self.content_blocks:
            data["content_blocks"] = [block.to_dict() for block in self.content_blocks]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        """Deserialize a message from a dictionary."""
        role = data.get("role")
        if role not in _VALID_ROLES:
            raise ValueError(f"Invalid message role: {role!r}")
        raw_tool_calls = data.get("tool_calls") or ()
        raw_extras = data.get("provider_extras") or {}
        raw_blocks = data.get("content_blocks") or ()
        return cls(
            role=role,
            content=data.get("content"),
            content_blocks=tuple(content_block_from_dict(b) for b in raw_blocks),
            reasoning=data.get("reasoning"),
            tool_calls=tuple(ToolCallRecord.from_dict(tc) for tc in raw_tool_calls),
            tool_call_id=data.get("tool_call_id"),
            timestamp=str(data.get("timestamp") or _utc_now_iso()),
            provider_extras=copy.deepcopy(dict(raw_extras)),
        )


@dataclass
class Session:
    """Domain state container for a single agent conversation."""

    id: str = field(default_factory=_new_session_id)
    workspace_root: Path = field(default_factory=lambda: Path.cwd().resolve())
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    messages: list[Message] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    turn_usage: list[TokenUsage] = field(default_factory=list)
    model_usage: dict[str, TokenUsage] = field(default_factory=dict)
    model_turns: dict[str, int] = field(default_factory=dict)
    todos: list[TodoItem] = field(default_factory=list)
    backend_transport: str | None = None
    backend_provider: str | None = None
    backend_session_id: str | None = None

    def add_system_message(
        self,
        content: str,
        *,
        timestamp: str | None = None,
        provider_extras: dict[str, Any] | None = None,
    ) -> Message:
        """Append a system message to the session."""
        return self.append_message(
            Message(
                role="system",
                content=content,
                timestamp=timestamp or _utc_now_iso(),
                provider_extras=copy.deepcopy(provider_extras) if provider_extras else {},
            )
        )

    def add_user_message(
        self,
        content: str | None,
        *,
        content_blocks: Sequence[ContentBlock] = (),
        timestamp: str | None = None,
        provider_extras: dict[str, Any] | None = None,
    ) -> Message:
        """Append a user message to the session."""
        return self.append_message(
            Message(
                role="user",
                content=content,
                content_blocks=tuple(content_blocks),
                timestamp=timestamp or _utc_now_iso(),
                provider_extras=copy.deepcopy(provider_extras) if provider_extras else {},
            )
        )

    def add_assistant_message(
        self,
        content: str | None = None,
        *,
        tool_calls: Sequence[ToolCallRecord] = (),
        reasoning: str | None = None,
        timestamp: str | None = None,
        provider_extras: dict[str, Any] | None = None,
    ) -> Message:
        """Append an assistant message with optional tool calls and reasoning."""
        return self.append_message(
            Message(
                role="assistant",
                content=content,
                reasoning=reasoning,
                tool_calls=tuple(tool_calls),
                timestamp=timestamp or _utc_now_iso(),
                provider_extras=copy.deepcopy(provider_extras) if provider_extras else {},
            )
        )

    def add_tool_message(
        self,
        tool_call_id: str,
        content: str,
        *,
        content_blocks: Sequence[ContentBlock] = (),
        timestamp: str | None = None,
        provider_extras: dict[str, Any] | None = None,
    ) -> Message:
        """Append a tool result message to the session."""
        return self.append_message(
            Message(
                role="tool",
                content=content,
                content_blocks=tuple(content_blocks),
                tool_call_id=tool_call_id,
                timestamp=timestamp or _utc_now_iso(),
                provider_extras=copy.deepcopy(provider_extras) if provider_extras else {},
            )
        )

    def append_message(self, message: Message) -> Message:
        """Append an existing message and refresh ``updated_at``."""
        self.messages.append(message)
        self.updated_at = message.timestamp
        return message

    def record_usage(self, usage: TokenUsage, *, model_key: str | None = None) -> None:
        """Record per-turn usage, accumulate totals, and refresh ``updated_at``."""
        self.turn_usage.append(usage)
        self.usage = self.usage + usage
        if model_key:
            self.model_usage[model_key] = self.model_usage.get(model_key, TokenUsage()) + usage
            self.model_turns[model_key] = self.model_turns.get(model_key, 0) + 1
        self.updated_at = _utc_now_iso()

    def set_todos(self, items: Sequence[TodoItem], *, timestamp: str | None = None) -> None:
        """Replace the session's structured todo checklist and refresh ``updated_at``."""
        self.todos = list(items)
        self.updated_at = timestamp or _utc_now_iso()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the session to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "id": self.id,
            "workspace_root": str(self.workspace_root),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [msg.to_dict() for msg in self.messages],
            "usage": self.usage.to_dict(),
            "turn_usage": [entry.to_dict() for entry in self.turn_usage],
            "model_usage": {k: v.to_dict() for k, v in self.model_usage.items()},
            "model_turns": dict(self.model_turns),
        }
        if self.todos:
            data["todos"] = [item.to_dict() for item in self.todos]
        if self.backend_transport is not None:
            data["backend_transport"] = self.backend_transport
        if self.backend_provider is not None:
            data["backend_provider"] = self.backend_provider
        if self.backend_session_id is not None:
            data["backend_session_id"] = self.backend_session_id
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Session:
        """Deserialize a session from a dictionary."""
        raw_model_usage = data.get("model_usage") or {}
        raw_model_turns = data.get("model_turns") or {}
        raw_todos = data.get("todos") or ()
        raw_transport = data.get("backend_transport")
        raw_provider = data.get("backend_provider")
        raw_backend_sid = data.get("backend_session_id")
        return cls(
            id=str(data["id"]),
            workspace_root=Path(str(data["workspace_root"])),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            messages=[Message.from_dict(m) for m in data.get("messages", ())],
            usage=TokenUsage.from_dict(data.get("usage") or {}),
            turn_usage=[TokenUsage.from_dict(entry) for entry in data.get("turn_usage", ())],
            model_usage={k: TokenUsage.from_dict(v) for k, v in raw_model_usage.items()},
            model_turns={k: int(v) for k, v in raw_model_turns.items()},
            todos=[TodoItem.from_dict(item) for item in raw_todos],
            backend_transport=str(raw_transport) if raw_transport is not None else None,
            backend_provider=str(raw_provider) if raw_provider is not None else None,
            backend_session_id=str(raw_backend_sid) if raw_backend_sid is not None else None,
        )
