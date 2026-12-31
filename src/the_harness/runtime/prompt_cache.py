from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from openai import APIError
    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.config.models import Config

CACHE_CONTROL_EPHEMERAL: dict[str, str] = {"type": "ephemeral"}

_CACHE_REJECTION_TERMS: tuple[str, ...] = ("cache_control", "ephemeral", "prompt caching")


def resolve_prompt_cache_control(config: Config) -> dict[str, str] | None:
    """Return provider-compatible ``cache_control`` hint for ``config``, or ``None``."""
    if config.is_cli_backend:
        return None
    if _supports_anthropic_cache_control(config):
        return dict(CACHE_CONTROL_EPHEMERAL)
    return None


def messages_have_cache_control(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Return ``True`` when any projected message content part carries ``cache_control``."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, Mapping) and "cache_control" in part:
                return True
    return False


def strip_cache_control(
    messages: Sequence[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Return a copy of ``messages`` with all ``cache_control`` metadata removed."""
    cleaned: list[ChatCompletionMessageParam] = []
    for raw in messages:
        message = dict(cast("Mapping[str, Any]", raw))
        content = message.get("content")
        if isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, Mapping) and "cache_control" in part:
                    new_parts.append({k: v for k, v in part.items() if k != "cache_control"})
                else:
                    new_parts.append(part)
            message["content"] = _collapse_single_text_part(new_parts, message.get("role"))
        cleaned.append(cast("ChatCompletionMessageParam", message))
    return cleaned


def is_cache_control_rejection(exc: APIError) -> bool:
    """Return ``True`` when an HTTP 400 error indicates unsupported ``cache_control`` hints."""
    if getattr(exc, "status_code", None) != 400:
        return False
    message = str(exc).lower()
    return any(term in message for term in _CACHE_REJECTION_TERMS)


def _supports_anthropic_cache_control(config: Config) -> bool:
    provider = config.provider.lower()
    base_url = config.base_url.lower()
    model = config.model.lower()
    if provider == "anthropic" or "api.anthropic.com" in base_url:
        return True
    if provider == "openrouter" or "openrouter.ai" in base_url:
        return model.startswith("anthropic/") or "claude" in model
    return False


def _collapse_single_text_part(parts: list[Any], role: Any) -> Any:
    if (
        role in {"system", "user", "assistant", "tool"}
        and len(parts) == 1
        and isinstance(parts[0], Mapping)
        and set(parts[0].keys()) == {"type", "text"}
        and parts[0].get("type") == "text"
        and isinstance(parts[0].get("text"), str)
    ):
        return parts[0]["text"]
    return parts
