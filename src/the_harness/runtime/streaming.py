from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from the_harness.runtime.events import ReasoningDelta, TextDelta
from the_harness.session import Message, Session, TokenUsage, ToolCallRecord

_REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning", "reasoning_details")
_RESERVED_DELTA_KEYS: frozenset[str] = frozenset(
    {"role", "content", "tool_calls", "refusal", *_REASONING_FIELDS}
)


@dataclass
class _ToolCallBuffer:
    id: str = ""
    type: str = "function"
    name: str = ""
    arguments: str = ""
    provider_extras: dict[str, Any] = field(default_factory=dict)

    def add_delta(self, delta: Any) -> None:
        delta_id = getattr(delta, "id", None)
        if isinstance(delta_id, str):
            self.id += delta_id
        delta_type = getattr(delta, "type", None)
        if isinstance(delta_type, str) and delta_type:
            self.type = delta_type
        func = getattr(delta, "function", None)
        if func is not None:
            name = getattr(func, "name", None)
            if isinstance(name, str):
                self.name += name
            arguments = getattr(func, "arguments", None)
            if isinstance(arguments, str):
                self.arguments += arguments
        extras = getattr(delta, "model_extra", None)
        if isinstance(extras, dict) and extras:
            _merge_extras(self.provider_extras, extras)

    def to_record(self, fallback_id: str = "") -> ToolCallRecord:
        return ToolCallRecord(
            id=self.id or fallback_id,
            name=self.name,
            arguments=self.arguments,
            type=self.type,
            provider_extras=copy.deepcopy(self.provider_extras),
        )


class StreamAccumulator:
    """Accumulates streamed chat completion chunks into turn state and events."""

    def __init__(self, turn: int) -> None:
        self._turn = turn
        self._content_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._reasoning_content_parts: list[str] = []
        self._reasoning_str_parts: list[str] = []
        self._reasoning_details: list[dict[str, Any]] = []
        self._refusal_parts: list[str] = []
        self._tool_calls: dict[int, _ToolCallBuffer] = {}
        self._extras: dict[str, Any] = {}
        self._finish_reason: str | None = None
        self._usage: TokenUsage | None = None
        self._saw_choice = False

    @property
    def finish_reason(self) -> str | None:
        """Final finish reason observed across streamed chunks, if any."""
        return self._finish_reason

    @property
    def usage(self) -> TokenUsage | None:
        """Token usage reported by the stream, if any."""
        return self._usage

    @property
    def saw_choice(self) -> bool:
        """Whether at least one chunk contained a non-empty choices list."""
        return self._saw_choice

    @property
    def has_emitted_output(self) -> bool:
        """Whether any assistant text or reasoning deltas have already been emitted."""
        return bool(self._content_parts or self._reasoning_parts)

    @property
    def has_received_token(self) -> bool:
        """Whether any assistant text, reasoning, tool-call, or refusal delta has been received."""
        return bool(
            self._content_parts
            or self._reasoning_parts
            or self._reasoning_details
            or self._tool_calls
            or self._refusal_parts
        )

    @property
    def content(self) -> str | None:
        """Concatenated assistant text content, or ``None`` if empty."""
        return "".join(self._content_parts) if self._content_parts else None

    @property
    def tool_calls(self) -> tuple[ToolCallRecord, ...]:
        """Reassembled tool call records ordered by stream index."""
        return tuple(
            buf.to_record(fallback_id=f"call_{self._turn}_{idx}")
            for idx, buf in sorted(self._tool_calls.items())
        )

    def add_chunk(self, chunk: Any) -> list[ReasoningDelta | TextDelta]:
        """Process one streamed completion chunk and return emitted delta events."""
        events: list[ReasoningDelta | TextDelta] = []
        choices = getattr(chunk, "choices", None) or ()
        if choices and choices[0] is not None:
            self._saw_choice = True
            self._process_choice(choices[0], events)

        token_usage = _extract_usage(chunk)
        if token_usage is not None:
            self._usage = token_usage
        return events

    def record_assistant_message(self, session: Session) -> Message:
        """Persist the accumulated assistant message and extras on ``session``."""
        extras = copy.deepcopy(self._extras)
        if self._reasoning_content_parts:
            extras["reasoning_content"] = "".join(self._reasoning_content_parts)
        if self._reasoning_str_parts:
            extras["reasoning"] = "".join(self._reasoning_str_parts)
        if self._reasoning_details:
            extras["reasoning_details"] = copy.deepcopy(self._reasoning_details)
        if self._refusal_parts:
            extras["refusal"] = "".join(self._refusal_parts)

        reasoning = "".join(self._reasoning_parts) if self._reasoning_parts else None
        return session.add_assistant_message(
            content=self.content,
            tool_calls=self.tool_calls,
            reasoning=reasoning,
            provider_extras=extras,
        )

    def _process_choice(
        self,
        choice: Any,
        events: list[ReasoningDelta | TextDelta],
    ) -> None:
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is not None:
            self._finish_reason = finish_reason

        delta = getattr(choice, "delta", None)
        if delta is None:
            return

        reasoning_text = self._record_reasoning(delta)
        if reasoning_text:
            self._reasoning_parts.append(reasoning_text)
            events.append(ReasoningDelta(turn=self._turn, delta=reasoning_text))

        content = getattr(delta, "content", None)
        if isinstance(content, str) and content:
            self._content_parts.append(content)
            events.append(TextDelta(turn=self._turn, delta=content))

        refusal = getattr(delta, "refusal", None)
        if isinstance(refusal, str) and refusal:
            self._refusal_parts.append(refusal)

        for tc_delta in getattr(delta, "tool_calls", None) or ():
            index = self._resolve_tool_call_index(tc_delta)
            buffer = self._tool_calls.setdefault(index, _ToolCallBuffer())
            buffer.add_delta(tc_delta)

        extras = getattr(delta, "model_extra", None)
        if isinstance(extras, dict):
            filtered = {k: v for k, v in extras.items() if k not in _RESERVED_DELTA_KEYS}
            if filtered:
                _merge_extras(self._extras, filtered)

    def _resolve_tool_call_index(self, tc_delta: Any) -> int:
        raw_index = getattr(tc_delta, "index", None)
        if raw_index is not None:
            return int(raw_index)
        delta_id = getattr(tc_delta, "id", None)
        if isinstance(delta_id, str) and delta_id:
            for idx, buf in self._tool_calls.items():
                if buf.id == delta_id:
                    return idx
            # Providers like Gemini omit index and emit each tool call in its own chunk.
            return max(self._tool_calls, default=-1) + 1
        return max(self._tool_calls, default=0)

    def _record_reasoning(self, delta: Any) -> str | None:
        rc = _get_delta_field(delta, "reasoning_content")
        if isinstance(rc, str) and rc:
            self._reasoning_content_parts.append(rc)

        reasoning = _get_delta_field(delta, "reasoning")
        if isinstance(reasoning, str) and reasoning:
            self._reasoning_str_parts.append(reasoning)

        details = _get_delta_field(delta, "reasoning_details")
        if details is not None:
            _merge_reasoning_details(self._reasoning_details, details)

        if isinstance(rc, str) and rc:
            return rc
        if isinstance(reasoning, str) and reasoning:
            return reasoning
        return _reasoning_text_from_details(details)


def _get_delta_field(delta: Any, name: str) -> Any:
    value = getattr(delta, name, None)
    if value is not None:
        return value
    extras = getattr(delta, "model_extra", None)
    if isinstance(extras, dict):
        return extras.get(name)
    return None


def _reasoning_text_from_details(details: Any) -> str | None:
    if isinstance(details, str):
        return details or None
    if isinstance(details, dict):
        return _text_from_detail_entry(details)
    if isinstance(details, list):
        parts = [
            text
            for item in details
            if (text := (_text_from_detail_entry(item) if isinstance(item, dict) else item))
            and isinstance(text, str)
        ]
        return "".join(parts) if parts else None
    return None


def _text_from_detail_entry(entry: dict[str, Any]) -> str | None:
    if entry.get("type") == "reasoning.encrypted":
        return None
    for key in ("text", "summary"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _merge_reasoning_details(target: list[dict[str, Any]], incoming: Any) -> None:
    items = incoming if isinstance(incoming, list) else [incoming]
    for item in items:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        entry_type = item.get("type")
        existing = _find_detail_entry(target, index, entry_type)
        if existing is None:
            target.append(copy.deepcopy(item))
            continue
        for key, value in item.items():
            if key in ("text", "summary") and isinstance(value, str):
                prev = existing.get(key)
                existing[key] = f"{prev}{value}" if isinstance(prev, str) else value
            elif key != "index":
                existing[key] = copy.deepcopy(value)


def _find_detail_entry(
    target: list[dict[str, Any]],
    index: Any,
    entry_type: Any,
) -> dict[str, Any] | None:
    if index is None:
        return None
    for entry in target:
        if entry.get("index") == index and entry.get("type") == entry_type:
            return entry
    return None


def _merge_extras(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key, value in incoming.items():
        existing = target.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            _merge_extras(existing, value)
        else:
            target[key] = copy.deepcopy(value)


def extract_chunk_usage(chunk: Any) -> TokenUsage | None:
    """Extract normalized ``TokenUsage`` from a streaming completion chunk, if present."""
    return _extract_usage(chunk)


def _extract_usage(chunk: Any) -> TokenUsage | None:
    usage = getattr(chunk, "usage", None)
    if usage is None:
        return None
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    raw_cached = (
        details.get("cached_tokens", 0)
        if isinstance(details, dict)
        else getattr(details, "cached_tokens", 0)
    )
    cached_tokens = int(raw_cached or getattr(usage, "cache_read_input_tokens", 0) or 0)
    return TokenUsage(
        input_tokens=prompt_tokens, output_tokens=completion_tokens, cached_tokens=cached_tokens
    )
