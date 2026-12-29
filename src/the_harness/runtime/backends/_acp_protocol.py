from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from the_harness.runtime.permissions import PermissionMode
from the_harness.session import ImageBlock, TokenUsage

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from the_harness.config import ProviderProfile

DEFAULT_AGY_BINARY: tuple[str, ...] = ("agy",)
ACP_PROTOCOL_VERSION = 1
METHOD_NOT_FOUND_CODE = -32601

_MODE_CANDIDATES: dict[PermissionMode, tuple[str, ...]] = {
    PermissionMode.plan: ("plan",),
    PermissionMode.ask: ("ask", "default", "agent", "interactive"),
    PermissionMode.auto_edit: ("accept-edits", "accept_edits", "auto_edit", "auto-edit", "code"),
    PermissionMode.full_auto: ("auto", "full_auto", "yolo", "default"),
}


def build_agy_acp_command(profile: ProviderProfile) -> tuple[str, ...]:
    """Build the argv tuple for launching ``agy acp`` over stdio JSON-RPC."""
    base_cmd = list(profile.command or DEFAULT_AGY_BINARY)
    if base_cmd[-1] != "acp":
        base_cmd.append("acp")
    if profile.args:
        base_cmd.extend(profile.args)
    return tuple(base_cmd)


def encode_initialize_request(req_id: int) -> dict[str, Any]:
    """Encode an ACP ``initialize`` JSON-RPC 2.0 request."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "initialize",
        "params": {
            "protocolVersion": ACP_PROTOCOL_VERSION,
            "clientInfo": {"name": "the-harness", "version": "0.1.0"},
            "clientCapabilities": {},
        },
    }


def encode_session_new_request(req_id: int, workspace_root: Path) -> dict[str, Any]:
    """Encode an ACP ``session/new`` request."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/new",
        "params": {"cwd": str(workspace_root), "mcpServers": []},
    }


def encode_session_load_request(
    req_id: int,
    session_id: str,
    workspace_root: Path,
) -> dict[str, Any]:
    """Encode an ACP ``session/load`` request to resume an existing conversation."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/load",
        "params": {"sessionId": session_id, "cwd": str(workspace_root), "mcpServers": []},
    }


def encode_session_set_mode_request(req_id: int, session_id: str, mode_id: str) -> dict[str, Any]:
    """Encode an ACP ``session/set_mode`` request."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/set_mode",
        "params": {"sessionId": session_id, "modeId": mode_id},
    }


def encode_session_set_model_request(req_id: int, session_id: str, model_id: str) -> dict[str, Any]:
    """Encode an ACP ``session/set_model`` request."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/set_model",
        "params": {"sessionId": session_id, "modelId": model_id},
    }


def encode_session_prompt_request(
    req_id: int,
    session_id: str,
    text: str,
    images: Sequence[ImageBlock] = (),
) -> dict[str, Any]:
    """Encode an ACP ``session/prompt`` request with optional image blocks."""
    prompt_blocks: list[dict[str, Any]] = []
    if text or not images:
        prompt_blocks.append({"type": "text", "text": text})
    prompt_blocks.extend(
        {
            "type": "image",
            "mimeType": image.mime_type,
            "data": image.data_base64,
        }
        for image in images
    )
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/prompt",
        "params": {"sessionId": session_id, "prompt": prompt_blocks},
    }


def encode_session_cancel_notification(session_id: str) -> dict[str, Any]:
    """Encode an ACP ``session/cancel`` JSON-RPC notification."""
    return {
        "jsonrpc": "2.0",
        "method": "session/cancel",
        "params": {"sessionId": session_id},
    }


def encode_permission_response(
    req_id: Any,
    *,
    option_id: str | None,
) -> dict[str, Any]:
    """Encode a JSON-RPC response to an ACP ``session/request_permission`` request."""
    if option_id is None:
        outcome: dict[str, Any] = {"outcome": "cancelled"}
    else:
        outcome = {"outcome": "selected", "optionId": option_id}
    return {"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}}


def encode_method_not_found_error(req_id: Any, method: str) -> dict[str, Any]:
    """Encode a JSON-RPC ``-32601`` error response for unsupported agent requests."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": METHOD_NOT_FOUND_CODE, "message": f"Method not supported: {method}"},
    }


def select_acp_mode_id(
    mode: PermissionMode,
    available_modes: Sequence[Mapping[str, Any]],
) -> str | None:
    """Choose the best matching ACP mode ID for ``mode`` from advertised modes."""
    if not available_modes:
        return None
    by_lower: dict[str, str] = {}
    for entry in available_modes:
        mode_id = entry.get("id")
        if isinstance(mode_id, str) and mode_id:
            by_lower[mode_id.lower()] = mode_id
    for candidate in _MODE_CANDIDATES.get(mode, ()):
        if candidate in by_lower:
            return by_lower[candidate]
    return None


def select_acp_permission_option(
    options: Sequence[Mapping[str, Any]],
    *,
    allowed: bool,
    allow_session: bool,
) -> str | None:
    """Select the matching ``optionId`` from ACP permission options."""
    if not options:
        return None
    preferred_kinds: tuple[str, ...]
    if allowed:
        preferred_kinds = ("allow_always", "allow_once") if allow_session else ("allow_once",)
    else:
        preferred_kinds = ("reject_once", "reject_always")
    for target_kind in preferred_kinds:
        for opt in options:
            if opt.get("kind") == target_kind and isinstance(opt.get("optionId"), str):
                return str(opt["optionId"])
    return None


def extract_acp_usage(payload: Mapping[str, Any] | None) -> TokenUsage | None:
    """Extract token counts from an ACP ``usage_update`` or prompt result payload."""
    if not isinstance(payload, Mapping):
        return None
    inp = _first_int(payload, "inputTokens", "input_tokens", "promptTokens", "used")
    out = _first_int(payload, "outputTokens", "output_tokens", "completionTokens")
    cached = _first_int(payload, "cachedReadTokens", "cached_tokens", "cacheReadTokens")
    if inp == 0 and out == 0 and cached == 0:
        return None
    return TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        cached_tokens=cached,
        estimated_cost=None,
    )


def extract_acp_content_text(content: Any) -> str:
    """Extract displayable text from ACP tool call or message content payloads."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text
        nested = content.get("content")
        return (
            extract_acp_content_text(nested)
            if nested is not None
            else json.dumps(content, ensure_ascii=False)
        )
    if isinstance(content, list):
        return "\n".join(part for item in content if (part := extract_acp_content_text(item)))
    return str(content)


def _first_int(payload: Mapping[str, Any], *keys: str) -> int:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return max(int(value), 0)
    return 0
