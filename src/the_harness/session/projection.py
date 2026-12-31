from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from the_harness.session.content import ContentBlock, ImageBlock, TextBlock
from the_harness.session.models import Message, MessageRole, Session, ToolCallRecord
from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    VALID_IMAGE_DETAILS,
    ImageDetail,
    ImageValidationError,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openai.types.chat import ChatCompletionMessageParam

TOOL_IMAGE_MESSAGE_PREFIX = "[Tool image attachment]"

_PROTECTED_ASSISTANT_KEYS: frozenset[str] = frozenset({"role", "content", "tool_calls"})
_PROTECTED_TOOL_CALL_KEYS: frozenset[str] = frozenset({"id", "type", "function"})
_KNOWN_RAW_MESSAGE_KEYS: frozenset[str] = frozenset(
    {"role", "content", "tool_calls", "tool_call_id"}
)
_HISTORY_CACHE_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool"})


def is_tool_image_message(message: Mapping[str, Any]) -> bool:
    """Return ``True`` when ``message`` is a synthetic user message carrying only tool images."""
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if not isinstance(content, list) or len(content) < 2:
        return False
    first = content[0]
    if not isinstance(first, dict) or first.get("type") != "text":
        return False
    text = first.get("text")
    if not (isinstance(text, str) and text.startswith(TOOL_IMAGE_MESSAGE_PREFIX)):
        return False
    return all(isinstance(part, dict) and part.get("type") == "image_url" for part in content[1:])


def session_from_raw_messages(
    messages: list[ChatCompletionMessageParam],
    workspace_root: Any,
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> Session:
    """Convert raw OpenAI message params into a ``Session``."""
    session = Session(workspace_root=workspace_root)
    for raw in messages:
        data = cast("dict[str, Any]", raw)
        role = cast("MessageRole", data["role"])
        raw_calls = data.get("tool_calls") or ()
        tool_calls = tuple(
            ToolCallRecord(
                id=str(tc["id"]),
                name=str(tc["function"]["name"]),
                arguments=str(tc["function"]["arguments"]),
                type=str(tc.get("type", "function")),
            )
            for tc in raw_calls
        )
        extras = {k: v for k, v in data.items() if k not in _KNOWN_RAW_MESSAGE_KEYS}
        reasoning = (
            extras.get("reasoning_content")
            if isinstance(extras.get("reasoning_content"), str)
            else None
        )
        content, content_blocks = _parse_raw_content(
            data.get("content"),
            max_image_bytes=max_image_bytes,
        )
        session.append_message(
            Message(
                role=role,
                content=content,
                content_blocks=content_blocks,
                reasoning=reasoning,
                tool_calls=tool_calls,
                tool_call_id=data.get("tool_call_id"),
                provider_extras=extras,
            )
        )
    return session


def to_openai_messages(
    session_or_messages: Session | Sequence[Message],
    *,
    max_image_bytes: int | None = None,
    strip_images: bool = False,
    cache_control: Mapping[str, Any] | None = None,
) -> list[ChatCompletionMessageParam]:
    """Project domain messages into API-ready OpenAI message params.

    Merges all system messages into at most one leading system message, normalizes
    ``content=None`` on assistant messages with tool calls, preserves reasoning
    fields on assistant round-trips, and keeps ``tool`` messages strictly textual
    by flushing tool-attached images into a separate following ``user`` message.
    When ``strip_images`` is ``True``, image blocks are replaced with plain-text
    placeholders without mutating the canonical session.
    When ``cache_control`` is provided, attaches cache breakpoints to the leading
    system message and the last eligible message in the stable history prefix.
    """
    messages = (
        session_or_messages.messages
        if isinstance(session_or_messages, Session)
        else session_or_messages
    )
    system_parts: list[str] = []
    projected: list[ChatCompletionMessageParam] = []
    pending_tool_images: list[ImageBlock] = []

    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        if msg.role == "tool":
            projected.append(_project_tool_message(msg, strip_images=strip_images))
            if msg.images and not strip_images:
                pending_tool_images.extend(msg.images)
            continue
        if pending_tool_images:
            projected.append(
                _build_tool_image_user_message(
                    pending_tool_images,
                    max_image_bytes=max_image_bytes,
                )
            )
            pending_tool_images = []
        if msg.role == "user":
            projected.append(
                _project_user_message(
                    msg,
                    max_image_bytes=max_image_bytes,
                    strip_images=strip_images,
                )
            )
            continue
        projected.append(_project_assistant_message(msg))

    if pending_tool_images:
        projected.append(
            _build_tool_image_user_message(
                pending_tool_images,
                max_image_bytes=max_image_bytes,
            )
        )

    return _finalize_projected_messages(system_parts, projected, cache_control=cache_control)


def _finalize_projected_messages(
    system_parts: list[str],
    projected: list[ChatCompletionMessageParam],
    *,
    cache_control: Mapping[str, Any] | None = None,
) -> list[ChatCompletionMessageParam]:
    if system_parts:
        merged_system = cast(
            "ChatCompletionMessageParam",
            {"role": "system", "content": "\n\n".join(system_parts)},
        )
        result = [merged_system, *projected]
    else:
        result = projected
    if cache_control is not None:
        return apply_cache_control(result, cache_control)
    return result


def apply_cache_control(
    messages: Sequence[ChatCompletionMessageParam],
    cache_control: Mapping[str, Any],
) -> list[ChatCompletionMessageParam]:
    """Return projected messages with ``cache_control`` breakpoints on stable prefixes.

    Places a breakpoint on the leading ``system`` message (when present) and on the
    last eligible history message strictly before the final message in ``messages``.
    Does not mutate input message dicts or nested content lists.
    """
    if not messages:
        return []
    result = list(messages)
    history_start = 0
    first = cast("Mapping[str, Any]", result[0])
    if first.get("role") == "system":
        marked = _with_cache_control(result[0], cache_control)
        if marked is not None:
            result[0] = marked
        history_start = 1

    for index in range(len(result) - 2, history_start - 1, -1):
        candidate = cast("Mapping[str, Any]", result[index])
        if candidate.get("role") not in _HISTORY_CACHE_ROLES:
            continue
        marked = _with_cache_control(result[index], cache_control)
        if marked is not None:
            result[index] = marked
            break
    return result


def _parse_raw_content(
    raw_content: Any,
    *,
    max_image_bytes: int,
) -> tuple[str | None, tuple[ContentBlock, ...]]:
    if not isinstance(raw_content, list):
        return raw_content, ()
    blocks: list[ContentBlock] = []
    for part in raw_content:
        if not isinstance(part, Mapping):
            raise TypeError("Multimodal content part must be a mapping")
        part_type = part.get("type")
        if part_type == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("Text content part requires a string 'text' field")
            blocks.append(TextBlock(text=text))
        elif part_type == "image_url":
            blocks.append(_parse_image_url_part(part, max_image_bytes=max_image_bytes))
        else:
            raise ValueError(f"Unsupported multimodal content part type: {part_type!r}")
    return _normalize_parsed_blocks(blocks)


def _parse_image_url_part(part: Mapping[str, Any], *, max_image_bytes: int) -> ImageBlock:
    image_url = part.get("image_url")
    if not isinstance(image_url, Mapping):
        raise ImageValidationError("image_url content part must be a mapping.")
    url = image_url.get("url")
    if not isinstance(url, str):
        raise ImageValidationError("image_url.url must be a string.")
    raw_detail = image_url.get("detail", "auto")
    if not isinstance(raw_detail, str) or raw_detail not in VALID_IMAGE_DETAILS:
        raise ImageValidationError(f"Invalid image detail: {raw_detail!r}")
    return ImageBlock.from_data_uri(
        url,
        detail=cast("ImageDetail", raw_detail),
        max_bytes=max_image_bytes,
    )


def _normalize_parsed_blocks(
    blocks: Sequence[ContentBlock],
) -> tuple[str | None, tuple[ContentBlock, ...]]:
    if not blocks:
        return "", ()
    has_images = any(isinstance(b, ImageBlock) for b in blocks)
    if not has_images:
        text = "\n".join(b.text for b in blocks if isinstance(b, TextBlock))
        return text, ()
    if isinstance(blocks[0], TextBlock) and all(isinstance(b, ImageBlock) for b in blocks[1:]):
        return blocks[0].text, tuple(blocks[1:])
    if all(isinstance(b, ImageBlock) for b in blocks):
        return None, tuple(blocks)
    return None, tuple(blocks)


def _project_user_message(
    msg: Message,
    *,
    max_image_bytes: int | None = None,
    strip_images: bool = False,
) -> ChatCompletionMessageParam:
    if strip_images and msg.has_images:
        return cast(
            "ChatCompletionMessageParam",
            {"role": "user", "content": _render_stripped_user_content(msg)},
        )
    if not msg.content_blocks:
        return cast(
            "ChatCompletionMessageParam",
            {"role": "user", "content": "" if msg.content is None else msg.content},
        )
    parts: list[dict[str, Any]] = []
    has_text_block = any(isinstance(block, TextBlock) for block in msg.content_blocks)
    if msg.content and not has_text_block:
        parts.append({"type": "text", "text": msg.content})
    for block in msg.content_blocks:
        if isinstance(block, TextBlock):
            parts.append({"type": "text", "text": block.text})
        else:
            parts.append(_project_image_part(block, max_image_bytes=max_image_bytes))
    return cast("ChatCompletionMessageParam", {"role": "user", "content": parts})


def _render_stripped_user_content(msg: Message) -> str:
    pieces: list[str] = []
    has_text_block = any(isinstance(block, TextBlock) for block in msg.content_blocks)
    if msg.content and not has_text_block:
        pieces.append(msg.content)
    for block in msg.content_blocks:
        if isinstance(block, TextBlock):
            pieces.append(block.text)
        else:
            pieces.append(_omitted_image_placeholder(block))
    return "\n".join(piece for piece in pieces if piece)


def _omitted_image_placeholder(block: ImageBlock) -> str:
    return f"[Omitted image for text-only model: {block.format_summary()}]"


def _build_tool_image_user_message(
    images: Sequence[ImageBlock],
    *,
    max_image_bytes: int | None = None,
) -> ChatCompletionMessageParam:
    parts: list[dict[str, Any]] = [_tool_image_header_part(images)]
    parts.extend(_project_image_part(img, max_image_bytes=max_image_bytes) for img in images)
    return cast("ChatCompletionMessageParam", {"role": "user", "content": parts})


def _tool_image_header_part(images: Sequence[ImageBlock]) -> dict[str, str]:
    labels = [img.label for img in images if img.label]
    if labels:
        joined = ", ".join(labels)
        return {
            "type": "text",
            "text": f"{TOOL_IMAGE_MESSAGE_PREFIX} Attached from tool result: {joined}",
        }
    noun = "image" if len(images) == 1 else "images"
    return {
        "type": "text",
        "text": f"{TOOL_IMAGE_MESSAGE_PREFIX} {len(images)} {noun} attached from tool result.",
    }


def _project_image_part(block: ImageBlock, *, max_image_bytes: int | None = None) -> dict[str, Any]:
    if max_image_bytes is not None and block.size_bytes > max_image_bytes:
        raise ImageValidationError(
            f"Image size ({block.size_bytes:,} bytes) exceeds maximum allowed ({max_image_bytes:,} bytes)."
        )
    image_url: dict[str, Any] = {"url": block.data_uri}
    if block.detail != "auto":
        image_url["detail"] = block.detail
    return {"type": "image_url", "image_url": image_url}


def _project_tool_message(
    msg: Message,
    *,
    strip_images: bool = False,
) -> ChatCompletionMessageParam:
    content = msg.text_content
    if strip_images and msg.images:
        placeholders = "\n".join(_omitted_image_placeholder(img) for img in msg.images)
        content = f"{content}\n{placeholders}" if content else placeholders
    return cast(
        "ChatCompletionMessageParam",
        {
            "role": "tool",
            "tool_call_id": msg.tool_call_id or "",
            "content": content,
        },
    )


def _project_assistant_message(msg: Message) -> ChatCompletionMessageParam:
    param: dict[str, Any] = {
        "role": "assistant",
        "content": msg.content if msg.tool_calls else ("" if msg.content is None else msg.content),
    }
    if msg.tool_calls:
        param["tool_calls"] = [_project_tool_call(tc) for tc in msg.tool_calls]

    for key, value in msg.provider_extras.items():
        if key not in _PROTECTED_ASSISTANT_KEYS:
            param[key] = copy.deepcopy(value)

    if msg.reasoning is not None and "reasoning_content" not in param:
        param["reasoning_content"] = msg.reasoning

    return cast("ChatCompletionMessageParam", param)


def _project_tool_call(tool_call: ToolCallRecord) -> dict[str, Any]:
    projected: dict[str, Any] = {
        "id": tool_call.id,
        "type": tool_call.type,
        "function": {
            "name": tool_call.name,
            "arguments": tool_call.arguments,
        },
    }
    for key, value in tool_call.provider_extras.items():
        if key not in _PROTECTED_TOOL_CALL_KEYS:
            projected[key] = copy.deepcopy(value)
    return projected


def _with_cache_control(
    message: ChatCompletionMessageParam,
    cache_control: Mapping[str, Any],
) -> ChatCompletionMessageParam | None:
    data = cast("Mapping[str, Any]", message)
    content = data.get("content")
    if isinstance(content, str):
        if not content:
            return None
        updated = dict(data)
        updated["content"] = [
            {"type": "text", "text": content, "cache_control": dict(cache_control)}
        ]
        return cast("ChatCompletionMessageParam", updated)
    if isinstance(content, list) and content:
        last_part = content[-1]
        if not isinstance(last_part, Mapping):
            return None
        new_parts = list(content)
        new_last = dict(last_part)
        new_last["cache_control"] = dict(cache_control)
        new_parts[-1] = new_last
        updated = dict(data)
        updated["content"] = new_parts
        return cast("ChatCompletionMessageParam", updated)
    return None
