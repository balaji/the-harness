from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from the_harness.runtime import (
    classify_execution_result,
    format_usd,
    is_compaction_ack,
    is_compaction_continuation,
    is_compaction_summary,
)
from the_harness.utils.redaction import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from the_harness.config import Config
    from the_harness.session import ImageBlock, Message, Session, ToolCallRecord
    from the_harness.tui.event_controller import RecordedTurnError

EXPORT_SCHEMA_VERSION = 1
EXPORT_FORMAT_ID = "the-harness-transcript"

_BACKTICK_RUN_RE = re.compile(r"`+")
_MISSING_TOOL_RESULT = "No result recorded (interrupted)"


def build_export_payload(
    session: Session,
    config: Config,
    *,
    secrets: Iterable[str] = (),
    turn_errors: Sequence[RecordedTurnError] = (),
    exported_at: str | None = None,
) -> dict[str, Any]:
    """Build a canonical, secret-redacted dictionary representing the session transcript."""
    payload: dict[str, Any] = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "format": EXPORT_FORMAT_ID,
        "exported_at": exported_at or datetime.now(UTC).isoformat(),
        "session": _build_session_meta(session, config),
        "messages": _serialize_messages(session.messages),
        "errors": [
            {
                "turn": err.turn,
                "cause": err.cause,
                "message": err.message,
                "timestamp": err.timestamp,
            }
            for err in turn_errors
        ],
        "usage": _build_usage_section(session, config),
    }
    return _redact_value(payload, tuple(secrets))


def format_transcript_json(
    session: Session,
    config: Config,
    *,
    secrets: Iterable[str] = (),
    turn_errors: Sequence[RecordedTurnError] = (),
    exported_at: str | None = None,
) -> str:
    """Format a redacted session transcript as indented UTF-8 JSON."""
    payload = build_export_payload(
        session,
        config,
        secrets=secrets,
        turn_errors=turn_errors,
        exported_at=exported_at,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def format_transcript_markdown(
    session: Session,
    config: Config,
    *,
    secrets: Iterable[str] = (),
    turn_errors: Sequence[RecordedTurnError] = (),
    exported_at: str | None = None,
) -> str:
    """Format a redacted session transcript as clean Markdown."""
    payload = build_export_payload(
        session,
        config,
        secrets=secrets,
        turn_errors=turn_errors,
        exported_at=exported_at,
    )
    sections = [_render_markdown_header(payload)]
    sections.extend(_render_markdown_messages(payload["messages"]))
    if payload["errors"]:
        sections.append(_render_markdown_errors(payload["errors"]))
    sections.append(_render_markdown_usage(payload["usage"]))
    return "\n\n---\n\n".join(sections) + "\n"


def _build_session_meta(session: Session, config: Config) -> dict[str, Any]:
    return {
        "id": session.id,
        "workspace_root": str(session.workspace_root),
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "provider": config.provider,
        "model": config.model,
        "transport": config.transport,
        "billing_label": config.billing_label,
    }


def _serialize_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    tool_results: dict[str, Message] = {
        msg.tool_call_id: msg
        for msg in messages
        if msg.role == "tool" and msg.tool_call_id is not None
    }
    matched_ids: set[str] = set()
    entries: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system" or is_compaction_ack(msg) or is_compaction_continuation(msg):
            continue
        if msg.role == "user":
            entries.append(
                {
                    "role": "user",
                    "timestamp": msg.timestamp,
                    "content": msg.text_content,
                    "images": [_serialize_image(img) for img in msg.images],
                    "is_compaction_summary": is_compaction_summary(msg),
                }
            )
        elif msg.role == "assistant":
            entries.append(
                {
                    "role": "assistant",
                    "timestamp": msg.timestamp,
                    "content": msg.text_content or None,
                    "reasoning": msg.reasoning or None,
                    "tool_calls": [
                        _serialize_tool_call(tc, tool_results, matched_ids) for tc in msg.tool_calls
                    ],
                }
            )
        elif msg.role == "tool" and msg.tool_call_id not in matched_ids:
            entries.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "timestamp": msg.timestamp,
                    "content": msg.text_content,
                    "images": [_serialize_image(img) for img in msg.images],
                }
            )
    return entries


def _serialize_image(img: ImageBlock) -> dict[str, Any]:
    return {
        "mime_type": img.mime_type,
        "size_bytes": img.size_bytes,
        "label": img.label,
        "summary": img.format_summary(),
    }


def _serialize_tool_call(
    tool_call: ToolCallRecord,
    tool_results: dict[str, Message],
    matched_ids: set[str],
) -> dict[str, Any]:
    try:
        parsed: Any = json.loads(tool_call.arguments)
    except json.JSONDecodeError:
        parsed = None
    tool_msg = tool_results.get(tool_call.id)
    if tool_msg is None:
        return {
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
            "parsed_arguments": parsed,
            "result": _MISSING_TOOL_RESULT,
            "status": "error",
            "is_error": True,
            "images": [],
        }
    matched_ids.add(tool_call.id)
    result = tool_msg.text_content
    is_error, status = classify_execution_result(tool_call.name, result)
    if result.startswith("Error: Permission denied"):
        is_error, status = True, "denied"
    return {
        "id": tool_call.id,
        "name": tool_call.name,
        "arguments": tool_call.arguments,
        "parsed_arguments": parsed,
        "result": result,
        "status": status,
        "is_error": is_error,
        "images": [_serialize_image(img) for img in tool_msg.images],
    }


def _build_usage_section(session: Session, config: Config) -> dict[str, Any]:
    is_cli = config.is_cli_backend
    billing_mode = (config.billing_label or "subscription") if is_cli else "api"
    per_model = {
        _display_model_key(key): {
            "turns": session.model_turns.get(key, 0),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cached_tokens": usage.cached_tokens,
            "estimated_cost_usd": None if is_cli else usage.estimated_cost,
        }
        for key, usage in sorted(session.model_usage.items())
    }
    return {
        "turns": len(session.turn_usage),
        "input_tokens": session.usage.input_tokens,
        "output_tokens": session.usage.output_tokens,
        "cached_tokens": session.usage.cached_tokens,
        "estimated_cost_usd": None if is_cli else session.usage.estimated_cost,
        "billing_mode": billing_mode,
        "per_model": per_model,
    }


def _display_model_key(model_key: str) -> str:
    if ":" in model_key:
        provider, model_id = model_key.split(":", 1)
        return f"{provider}/{model_id}"
    return model_key


def _redact_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, secrets)
    if isinstance(value, list):
        return [_redact_value(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            (redact_secrets(k, secrets) if isinstance(k, str) else k): _redact_value(v, secrets)
            for k, v in value.items()
        }
    return value


def _render_markdown_header(payload: dict[str, Any]) -> str:
    meta = payload["session"]
    lines = [
        f"# Transcript: {meta['id']}",
        "",
        f"- **Provider:** {meta['provider']}",
        f"- **Model:** {meta['model']}",
    ]
    if meta["transport"] != "openai_compat":
        lines.append(f"- **Transport:** {meta['transport']}")
    lines.extend(
        [
            f"- **Workspace:** `{meta['workspace_root']}`",
            f"- **Created:** {meta['created_at']}",
            f"- **Updated:** {meta['updated_at']}",
            f"- **Exported:** {payload['exported_at']}",
        ]
    )
    return "\n".join(lines)


def _render_markdown_messages(messages: Sequence[dict[str, Any]]) -> list[str]:
    if not messages:
        return ["*No conversation messages yet.*"]
    rendered: list[str] = []
    for msg in messages:
        role = msg["role"]
        if role == "user":
            rendered.append(_render_user_message(msg))
        elif role == "assistant":
            rendered.append(_render_assistant_message(msg))
        else:
            rendered.append(_render_orphan_tool_message(msg))
    return rendered


def _render_user_message(msg: dict[str, Any]) -> str:
    heading = "## Compaction Summary" if msg["is_compaction_summary"] else "## User"
    parts = [heading]
    if msg["content"]:
        parts.append(msg["content"])
    if msg["images"]:
        parts.append("\n".join(f"- {img['summary']}" for img in msg["images"]))
    return "\n\n".join(parts)


def _render_assistant_message(msg: dict[str, Any]) -> str:
    parts = ["## Assistant"]
    if msg["reasoning"]:
        parts.append(f"<details>\n<summary>Reasoning</summary>\n\n{msg['reasoning']}\n\n</details>")
    if msg["content"]:
        parts.append(msg["content"])
    if msg["tool_calls"]:
        parts.append(_render_tool_calls(msg["tool_calls"]))
    return "\n\n".join(parts)


def _render_tool_calls(tool_calls: Sequence[dict[str, Any]]) -> str:
    parts = ["### Tool Calls"]
    for tc in tool_calls:
        parts.append(f"#### `{tc['name']}` (`{tc['id']}`) — `{tc['status']}`")
        if tc["parsed_arguments"] is not None:
            args_text = json.dumps(tc["parsed_arguments"], indent=2, ensure_ascii=False)
            args_lang = "json"
        else:
            args_text = tc["arguments"]
            args_lang = "text"
        parts.append(f"**Arguments:**\n{_fenced_block(args_text, args_lang)}")
        parts.append(f"**Result:**\n{_fenced_block(tc['result'], 'text')}")
        if tc["images"]:
            parts.append("\n".join(f"- {img['summary']}" for img in tc["images"]))
    return "\n\n".join(parts)


def _render_orphan_tool_message(msg: dict[str, Any]) -> str:
    call_id = msg["tool_call_id"] or "unknown"
    parts = [f"## Tool Result (`{call_id}`)", _fenced_block(msg["content"], "text")]
    if msg["images"]:
        parts.append("\n".join(f"- {img['summary']}" for img in msg["images"]))
    return "\n\n".join(parts)


def _render_markdown_errors(errors: Sequence[dict[str, Any]]) -> str:
    return "\n".join(
        [
            "## Errors",
            "",
            *(f"- **[Turn {err['turn']} · {err['cause']}]** {err['message']}" for err in errors),
        ]
    )


def _render_markdown_usage(usage: dict[str, Any]) -> str:
    cost_label = _format_usage_cost(usage["estimated_cost_usd"], usage["billing_mode"])
    lines = [
        "## Usage & Cost",
        "",
        f"- **Turns:** {usage['turns']}",
        f"- **Input tokens:** {usage['input_tokens']:,}",
        f"- **Output tokens:** {usage['output_tokens']:,}",
        f"- **Cached tokens:** {usage['cached_tokens']:,}",
        f"- **Estimated cost:** {cost_label}",
    ]
    per_model: dict[str, dict[str, Any]] = usage["per_model"]
    if len(per_model) > 1:
        lines.extend(["", "### Per-Model Breakdown", ""])
        for model_key, entry in per_model.items():
            model_cost = _format_usage_cost(entry["estimated_cost_usd"], usage["billing_mode"])
            turn_label = "1 turn" if entry["turns"] == 1 else f"{entry['turns']} turns"
            lines.append(
                f"- `{model_key}` ({turn_label}): input={entry['input_tokens']:,}, "
                f"output={entry['output_tokens']:,}, cached={entry['cached_tokens']:,}, "
                f"cost={model_cost}"
            )
    return "\n".join(lines)


def _format_usage_cost(cost: float | None, billing_mode: str) -> str:
    if billing_mode == "api-key":
        return "CLI-managed API key"
    if billing_mode != "api":
        return "subscription (CLI-managed; USD cost N/A)"
    if cost is None:
        return "unpriced"
    return format_usd(cost)


def _fenced_block(text: str, language: str = "") -> str:
    max_run = max((len(m.group(0)) for m in _BACKTICK_RUN_RE.finditer(text)), default=0)
    fence = "`" * max(3, max_run + 1)
    return f"{fence}{language}\n{text}\n{fence}"
