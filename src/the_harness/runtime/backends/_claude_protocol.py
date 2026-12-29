from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.runtime.permissions import PermissionMode
from the_harness.session import ImageBlock, TokenUsage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.config import Config, ProviderProfile

DEFAULT_CLAUDE_BINARY: tuple[str, ...] = ("claude",)
DEFAULT_CLAUDE_MAX_TURNS = 100

CLAUDE_MODE_MAP: dict[PermissionMode, str] = {
    PermissionMode.plan: "plan",
    PermissionMode.ask: "default",
    PermissionMode.auto_edit: "acceptEdits",
    PermissionMode.full_auto: "default",
}


def build_claude_command(
    profile: ProviderProfile,
    config: Config,
    *,
    mode: PermissionMode,
    resume_session_id: str | None = None,
    max_turns: int | None = None,
) -> tuple[str, ...]:
    """Build the argv tuple for launching ``claude`` in bidirectional ``stream-json`` mode."""
    base_cmd = profile.command or DEFAULT_CLAUDE_BINARY
    cmd: list[str] = [
        *base_cmd,
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--permission-prompt-tool",
        "stdio",
        "--verbose",
        "--include-partial-messages",
        "--permission-mode",
        CLAUDE_MODE_MAP[mode],
    ]
    if config.model and config.model != "default":
        cmd.extend(["--model", config.model])
    if resume_session_id:
        cmd.extend(["--resume", resume_session_id])
    if max_turns is not None and max_turns != DEFAULT_CLAUDE_MAX_TURNS:
        cmd.extend(["--max-turns", str(max_turns)])
    if profile.args:
        cmd.extend(profile.args)
    return tuple(cmd)


def encode_user_message(
    text: str,
    images: Sequence[ImageBlock] = (),
) -> dict[str, Any]:
    """Encode a user turn as a Claude Code ``stream-json`` NDJSON payload."""
    if not images:
        content: Any = text
    else:
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.extend(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image.mime_type,
                    "data": image.data_base64,
                },
            }
            for image in images
        )
        content = blocks
    return {"type": "user", "message": {"role": "user", "content": content}}


def encode_control_response_allow(
    request_id: str,
    updated_input: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Encode an allow ``control_response`` for a Claude ``can_use_tool`` request."""
    return {
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": request_id,
            "response": {
                "behavior": "allow",
                "updatedInput": dict(updated_input) if isinstance(updated_input, Mapping) else {},
            },
        },
    }


def encode_control_response_deny(request_id: str, message: str) -> dict[str, Any]:
    """Encode a deny ``control_response`` for a Claude ``can_use_tool`` request."""
    return {
        "type": "control_response",
        "response": {
            "subtype": "success",
            "request_id": request_id,
            "response": {
                "behavior": "deny",
                "message": message,
            },
        },
    }


def encode_interrupt_request(request_id: str) -> dict[str, Any]:
    """Encode a cooperative ``interrupt`` ``control_request``."""
    return {
        "type": "control_request",
        "request_id": request_id,
        "request": {"subtype": "interrupt"},
    }


def encode_set_permission_mode(request_id: str, mode: PermissionMode) -> dict[str, Any]:
    """Encode a ``set_permission_mode`` ``control_request`` for mode changes mid-session."""
    return {
        "type": "control_request",
        "request_id": request_id,
        "request": {"subtype": "set_permission_mode", "mode": CLAUDE_MODE_MAP[mode]},
    }


def parse_control_request(msg: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    """Extract ``(request_id, subtype, body)`` from nested or flat ``control_request`` frames."""
    request_id = msg.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        return None
    nested = msg.get("request")
    if isinstance(nested, Mapping):
        subtype = nested.get("subtype")
        if isinstance(subtype, str) and subtype:
            return request_id, subtype, dict(nested)
    subtype = msg.get("subtype")
    if isinstance(subtype, str) and subtype:
        return request_id, subtype, dict(msg)
    return None


def parse_claude_usage(raw_usage: Mapping[str, Any] | None) -> TokenUsage | None:
    """Convert Claude CLI token usage counts into ``TokenUsage`` without USD cost."""
    if not isinstance(raw_usage, Mapping):
        return None
    input_tokens = _safe_int(raw_usage.get("input_tokens"))
    output_tokens = _safe_int(raw_usage.get("output_tokens"))
    cached_tokens = _safe_int(raw_usage.get("cache_read_input_tokens"))
    if input_tokens == 0 and output_tokens == 0 and cached_tokens == 0:
        return None
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        estimated_cost=None,
    )


def extract_tool_result_text(content: Any) -> str:
    """Normalize a Claude ``tool_result`` content payload into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return json.dumps(content, ensure_ascii=False)


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(int(value), 0)
