from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.runtime.permissions import PermissionMode
from the_harness.runtime.reasoning import ReasoningEffort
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
    PermissionMode.auto: ("auto", "full_auto", "yolo", "default"),
}
_ACP_EFFORT_TO_ENUM: dict[str, ReasoningEffort] = {
    "none": ReasoningEffort.off,
    "minimal": ReasoningEffort.minimal,
    "low": ReasoningEffort.low,
    "medium": ReasoningEffort.medium,
    "high": ReasoningEffort.high,
    "xhigh": ReasoningEffort.xhigh,
    "max": ReasoningEffort.max,
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AcpConfigOption:
    """Single select-style option advertised in ACP ``configOptions``."""

    id: str
    category: str | None
    current_value: str | None
    option_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class AcpEffortState:
    """Live effort (``thought_level``) state reported by an ACP backend session."""

    config_id: str
    available: tuple[str, ...] = ()
    current: str | None = None
    default: str | None = None

    @property
    def enum_options(self) -> tuple[ReasoningEffort, ...]:
        """Return advertised effort values mapped to ``ReasoningEffort`` in server order."""
        return effort_values_to_enum(self.available)

    @property
    def current_enum(self) -> ReasoningEffort | None:
        """Return the active backend value mapped to ``ReasoningEffort``, if recognized."""
        if not self.current:
            return None
        return _ACP_EFFORT_TO_ENUM.get(self.current.strip().lower())

    @property
    def default_enum(self) -> ReasoningEffort | None:
        """Return the model's initial backend default mapped to ``ReasoningEffort``."""
        if not self.default:
            return None
        return _ACP_EFFORT_TO_ENUM.get(self.default.strip().lower())


def build_agy_acp_command(profile: ProviderProfile) -> tuple[str, ...]:
    """Build the argv tuple for launching ``agy acp`` over stdio JSON-RPC."""
    base_cmd = list(profile.command or DEFAULT_AGY_BINARY)
    if base_cmd[-1] != "acp":
        base_cmd.append("acp")
    if profile.args:
        base_cmd.extend(profile.args)
    return tuple(base_cmd)


def encode_initialize_request(
    req_id: int,
    *,
    enable_elicitation: bool = False,
) -> dict[str, Any]:
    """Encode an ACP ``initialize`` JSON-RPC 2.0 request."""
    capabilities: dict[str, Any] = {"elicitation": {"form": {}}} if enable_elicitation else {}
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "initialize",
        "params": {
            "protocolVersion": ACP_PROTOCOL_VERSION,
            "clientInfo": {"name": "the-harness", "version": "0.1.0"},
            "clientCapabilities": capabilities,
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


def encode_session_set_config_option_request(
    req_id: int,
    session_id: str,
    config_id: str,
    value: str,
) -> dict[str, Any]:
    """Encode an ACP ``session/set_config_option`` request."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/set_config_option",
        "params": {"sessionId": session_id, "configId": config_id, "value": value},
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


def extract_acp_context_used(payload: Mapping[str, Any] | None) -> int | None:
    """Extract current context occupancy (``used``) from an ACP ``usage_update`` payload."""
    return _optional_non_negative_int(payload, "used")


def extract_acp_context_window(payload: Mapping[str, Any] | None) -> int | None:
    """Extract context window capacity (``size``) from an ACP ``usage_update`` payload."""
    value = _optional_non_negative_int(payload, "size")
    return value if value is not None and value > 0 else None


def _optional_non_negative_int(payload: Mapping[str, Any] | None, key: str) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(int(value), 0)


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


def parse_acp_config_options(payload: Mapping[str, Any] | None) -> tuple[AcpConfigOption, ...]:
    """Parse ``configOptions`` from an ACP session response."""
    if not isinstance(payload, Mapping):
        return ()
    raw_options = payload.get("configOptions")
    if not isinstance(raw_options, list):
        return ()
    parsed: list[AcpConfigOption] = []
    for entry in raw_options:
        if not isinstance(entry, Mapping):
            continue
        opt_id = entry.get("id")
        if not isinstance(opt_id, str) or not opt_id:
            continue
        raw_cat = entry.get("category")
        category = raw_cat if isinstance(raw_cat, str) and raw_cat else None
        raw_val = entry.get("currentValue")
        current = raw_val if isinstance(raw_val, str) and raw_val else None
        values = _extract_option_values(entry.get("options"))
        parsed.append(
            AcpConfigOption(
                id=opt_id,
                category=category,
                current_value=current,
                option_values=values,
            )
        )
    return tuple(parsed)


def find_acp_model_option(options: Sequence[AcpConfigOption]) -> AcpConfigOption | None:
    """Return the ACP ``model`` config option if advertised."""
    return _find_config_option(options, "model")


def extract_acp_effort_state(options: Sequence[AcpConfigOption]) -> AcpEffortState | None:
    """Extract ``thought_level`` state from parsed ACP config options."""
    opt = _find_config_option(options, "thought_level")
    if opt is None:
        return None
    return AcpEffortState(
        config_id=opt.id,
        available=opt.option_values,
        current=opt.current_value,
    )


def effort_values_to_enum(values: Sequence[str]) -> tuple[ReasoningEffort, ...]:
    """Map ACP effort strings to ``ReasoningEffort``, skipping unrecognized values."""
    mapped: list[ReasoningEffort] = []
    seen: set[ReasoningEffort] = set()
    for raw in values:
        normalized = raw.strip().lower()
        enum_val = _ACP_EFFORT_TO_ENUM.get(normalized)
        if enum_val is None:
            logger.debug("Ignoring unrecognized ACP effort option %r", raw)
            continue
        if enum_val not in seen:
            seen.add(enum_val)
            mapped.append(enum_val)
    return tuple(mapped)


def effort_to_acp_value(effort: ReasoningEffort, available: Sequence[str]) -> str | None:
    """Map ``effort`` to an advertised ACP ``thought_level`` wire value, or ``None`` if unsupported."""
    lookup = {value.strip().lower(): value for value in available}
    target = "none" if effort is ReasoningEffort.off else effort.value
    return lookup.get(target)


def _find_config_option(options: Sequence[AcpConfigOption], target: str) -> AcpConfigOption | None:
    for opt in options:
        if target in {opt.category, opt.id}:
            return opt
    return None


def _extract_option_values(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    values: list[str] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        value = item.get("value")
        if isinstance(value, str) and value:
            values.append(value)
    return tuple(values)


def _first_int(payload: Mapping[str, Any], *keys: str) -> int:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return max(int(value), 0)
    return 0
