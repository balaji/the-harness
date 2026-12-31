from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from the_harness.session import apply_cache_control, is_tool_image_message, to_openai_messages

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.config import Config, ModelSpec
    from the_harness.session import Message, Session

BYTES_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4
TOOL_CALL_OVERHEAD_TOKENS = 6
REQUEST_OVERHEAD_TOKENS = 3
IMAGE_BLOCK_ESTIMATED_TOKENS = 1_200
IMAGE_BLOCK_LOW_DETAIL_TOKENS = 256
CONTEXT_OVERFLOW_CAUSE = "context_overflow"
STALE_TOOL_STUB_PREFIX = "[Pruned stale tool output:"
STALE_TOOL_IMAGE_STUB = "[Pruned stale tool image attachment to fit context budget]"

_REASONING_KEYS: tuple[str, ...] = (
    "reasoning_content",
    "reasoning",
    "reasoning_details",
    "refusal",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContextBudget:
    """Resolved context window and safety headroom for a single request."""

    context_window: int
    safety_reserve: int

    @property
    def effective_limit(self) -> int:
        """Maximum estimated input tokens allowed after reserving output headroom."""
        return self.context_window - self.safety_reserve


@dataclass(frozen=True)
class PreparedRequest:
    """Projected outbound messages and token budget accounting for one turn."""

    messages: list[ChatCompletionMessageParam]
    estimated_input_tokens: int
    original_input_tokens: int
    pruned_tool_call_ids: tuple[str, ...] = ()
    budget: ContextBudget | None = None

    @property
    def pruned_count(self) -> int:
        """Number of stale tool outputs replaced with stubs."""
        return len(self.pruned_tool_call_ids)


class ContextBudgetExceededError(RuntimeError):
    """Raised when a request cannot fit inside ``context_window - safety_reserve``."""

    def __init__(self, *, estimated_tokens: int, budget: ContextBudget, pruned_count: int) -> None:
        self.estimated_tokens = estimated_tokens
        self.budget = budget
        self.pruned_count = pruned_count
        super().__init__(_format_overflow_message(estimated_tokens, budget, pruned_count))


def resolve_context_budget(
    config: Config,
    model_spec: ModelSpec | None,
    *,
    safety_reserve_override: int | None = None,
) -> ContextBudget | None:
    """Resolve the active context budget from override, model spec, and config."""
    if model_spec is None or model_spec.context_window <= 0:
        return None
    if safety_reserve_override is not None:
        reserve = safety_reserve_override
    elif model_spec.context_safety_reserve is not None:
        reserve = model_spec.context_safety_reserve
    else:
        reserve = config.context_safety_reserve
    return ContextBudget(context_window=model_spec.context_window, safety_reserve=reserve)


def estimate_text_tokens(text: str | None) -> int:
    """Deterministically estimate token count from UTF-8 byte length."""
    if not text:
        return 0
    return max(1, (len(text.encode("utf-8")) + BYTES_PER_TOKEN - 1) // BYTES_PER_TOKEN)


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Estimate token cost for one projected OpenAI-compatible message."""
    total = MESSAGE_OVERHEAD_TOKENS
    total += _estimate_value_tokens(message.get("content"))
    tool_call_id = message.get("tool_call_id")
    if isinstance(tool_call_id, str):
        total += estimate_text_tokens(tool_call_id)
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list | tuple):
        for tc in raw_calls:
            total += _estimate_projected_tool_call_tokens(tc)
    for key in _REASONING_KEYS:
        if key in message:
            total += _estimate_value_tokens(message.get(key))
    return total


def estimate_request_tokens(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> int:
    """Estimate total input tokens for projected messages and tool definitions."""
    total = REQUEST_OVERHEAD_TOKENS
    for message in messages:
        total += estimate_message_tokens(message)
    if tools:
        total += estimate_text_tokens(json.dumps(tools, sort_keys=True, separators=(",", ":")))
    return total


def estimate_assistant_output_tokens(message: Message) -> int:
    """Estimate completion tokens from a recorded assistant domain message."""
    total = estimate_text_tokens(message.content)
    total += estimate_text_tokens(message.reasoning)
    for tc in message.tool_calls:
        total += (
            TOOL_CALL_OVERHEAD_TOKENS
            + estimate_text_tokens(tc.name)
            + estimate_text_tokens(tc.arguments)
        )
    refusal = message.provider_extras.get("refusal")
    if isinstance(refusal, str):
        total += estimate_text_tokens(refusal)
    return total


def prepare_request_messages(  # noqa: PLR0913
    session: Session,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    budget: ContextBudget | None = None,
    max_image_bytes: int | None = None,
    strip_images: bool = False,
    cache_control: Mapping[str, Any] | None = None,
) -> PreparedRequest:
    """Project session messages and prune stale tool outputs to fit ``budget``."""
    projected = to_openai_messages(
        session,
        max_image_bytes=max_image_bytes,
        strip_images=strip_images,
    )
    original_tokens = estimate_request_tokens(projected, tools=tools)
    if budget is None:
        final_messages = (
            apply_cache_control(projected, cache_control)
            if cache_control is not None
            else projected
        )
        return PreparedRequest(final_messages, original_tokens, original_tokens, budget=None)
    if budget.effective_limit <= 0:
        raise ContextBudgetExceededError(
            estimated_tokens=original_tokens, budget=budget, pruned_count=0
        )
    if original_tokens <= budget.effective_limit:
        final_messages = (
            apply_cache_control(projected, cache_control)
            if cache_control is not None
            else projected
        )
        return PreparedRequest(final_messages, original_tokens, original_tokens, budget=budget)
    current_tokens, pruned_ids = _prune_stale_tool_outputs(projected, original_tokens, budget)
    if current_tokens > budget.effective_limit:
        raise ContextBudgetExceededError(
            estimated_tokens=current_tokens, budget=budget, pruned_count=len(pruned_ids)
        )
    logger.info(
        "Pruned %d stale tool output(s) to fit context budget (%d -> %d / %d tokens)",
        len(pruned_ids),
        original_tokens,
        current_tokens,
        budget.effective_limit,
    )
    final_messages = (
        apply_cache_control(projected, cache_control) if cache_control is not None else projected
    )
    return PreparedRequest(
        final_messages, current_tokens, original_tokens, tuple(pruned_ids), budget
    )


def _prune_stale_tool_outputs(
    projected: list[ChatCompletionMessageParam],
    original_tokens: int,
    budget: ContextBudget,
) -> tuple[int, list[str]]:
    trailing_tool_start = _find_trailing_tool_start(projected)
    tool_names = _index_tool_names(projected)
    current_tokens = original_tokens
    pruned_ids: list[str] = []

    for index in range(trailing_tool_start):
        raw_message = cast("Mapping[str, Any]", projected[index])
        if is_tool_image_message(raw_message):
            old_tokens = _estimate_value_tokens(raw_message.get("content"))
            new_tokens = estimate_text_tokens(STALE_TOOL_IMAGE_STUB)
            if new_tokens < old_tokens:
                projected[index] = cast(
                    "ChatCompletionMessageParam",
                    {"role": "user", "content": STALE_TOOL_IMAGE_STUB},
                )
                current_tokens -= old_tokens - new_tokens
                pruned_ids.append(f"image@{index}")
                if current_tokens <= budget.effective_limit:
                    break
            continue
        if raw_message.get("role") != "tool":
            continue
        content = raw_message.get("content")
        if not isinstance(content, str) or not content:
            continue
        call_id = str(raw_message.get("tool_call_id") or "")
        stub = _build_stale_tool_stub(tool_names.get(call_id), call_id, content)
        old_tokens = estimate_text_tokens(content)
        new_tokens = estimate_text_tokens(stub)
        if new_tokens >= old_tokens:
            continue
        projected[index] = cast(
            "ChatCompletionMessageParam",
            {"role": "tool", "tool_call_id": call_id, "content": stub},
        )
        current_tokens -= old_tokens - new_tokens
        pruned_ids.append(call_id)
        if current_tokens <= budget.effective_limit:
            break

    return current_tokens, pruned_ids


def _find_trailing_tool_start(projected: Sequence[Any]) -> int:
    index = len(projected)
    if index > 1:
        last = cast("Mapping[str, Any]", projected[index - 1])
        prev = cast("Mapping[str, Any]", projected[index - 2])
        if is_tool_image_message(last) and prev.get("role") == "tool":
            index -= 1
    while index > 0:
        msg = cast("Mapping[str, Any]", projected[index - 1])
        if msg.get("role") != "tool":
            break
        index -= 1
    return index


def _index_tool_names(projected: Sequence[Any]) -> dict[str, str]:
    names: dict[str, str] = {}
    for entry in projected:
        msg = cast("Mapping[str, Any]", entry)
        raw_calls = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        if not isinstance(raw_calls, list | tuple):
            continue
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            call_id, func = tc.get("id"), tc.get("function")
            if (
                isinstance(call_id, str)
                and isinstance(func, dict)
                and isinstance(func.get("name"), str)
                and func["name"]
            ):
                names[call_id] = func["name"]
    return names


def _build_stale_tool_stub(tool_name: str | None, call_id: str, content: str) -> str:
    char_count = len(content)
    line_count = len(content.splitlines()) or 1
    return (
        f"{STALE_TOOL_STUB_PREFIX} tool={tool_name or 'unknown'}, "
        f"tool_call_id={call_id}, {char_count} chars, {line_count} lines "
        "omitted to fit context budget]"
    )


def _estimate_projected_tool_call_tokens(tool_call: Any) -> int:
    if not isinstance(tool_call, dict):
        return _estimate_value_tokens(tool_call)
    total = TOOL_CALL_OVERHEAD_TOKENS
    call_id = tool_call.get("id")
    if isinstance(call_id, str):
        total += estimate_text_tokens(call_id)
    func = tool_call.get("function")
    if isinstance(func, dict):
        total += _estimate_value_tokens(func.get("name"))
        total += _estimate_value_tokens(func.get("arguments"))
    return total


def _estimate_value_tokens(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return estimate_text_tokens(value)
    if isinstance(value, list):
        return sum(_estimate_content_part_tokens(part) for part in value)
    return estimate_text_tokens(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _estimate_content_part_tokens(part: Any) -> int:
    if not isinstance(part, dict):
        return estimate_text_tokens(json.dumps(part, sort_keys=True, separators=(",", ":")))
    part_type = part.get("type")
    if part_type == "text":
        return estimate_text_tokens(part.get("text") if isinstance(part.get("text"), str) else "")
    if part_type == "image_url":
        image_url = part.get("image_url")
        detail = image_url.get("detail") if isinstance(image_url, dict) else None
        return IMAGE_BLOCK_LOW_DETAIL_TOKENS if detail == "low" else IMAGE_BLOCK_ESTIMATED_TOKENS
    return estimate_text_tokens(json.dumps(part, sort_keys=True, separators=(",", ":")))


def _format_overflow_message(
    estimated_tokens: int,
    budget: ContextBudget,
    pruned_count: int,
) -> str:
    if budget.effective_limit <= 0:
        return (
            f"Context safety reserve ({budget.safety_reserve:,} tokens) leaves no room "
            f"within model context window ({budget.context_window:,} tokens)."
        )
    return (
        f"Context budget exceeded: estimated request ({estimated_tokens:,} tokens) exceeds "
        f"effective limit ({budget.effective_limit:,} tokens = "
        f"{budget.context_window:,} window - {budget.safety_reserve:,} safety reserve) "
        f"after pruning {pruned_count} stale tool output(s)."
    )
