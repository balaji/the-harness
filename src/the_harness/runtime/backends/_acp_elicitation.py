from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from the_harness.runtime.user_input import (
    UserInputOption,
    UserInputQuestion,
    UserInputRequest,
    UserInputResponse,
)

DEFAULT_OTHER_PLACEHOLDER = "Type your answer..."


def parse_elicitation_request(msg: Mapping[str, Any]) -> UserInputRequest | None:
    """Parse an ACP ``elicitation/create`` form-mode JSON-RPC request.

    Returns ``None`` for unsupported modes (such as ``url``) or schemas without questions.
    """
    params = msg.get("params")
    if not isinstance(params, Mapping):
        return None
    if params.get("mode") != "form":
        return None
    schema = params.get("requestedSchema")
    if not isinstance(schema, Mapping):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return None

    required_keys = _parse_required_keys(schema.get("required"))
    paired_other_keys = _find_paired_other_keys(properties)
    questions: list[UserInputQuestion] = []
    for key, spec in properties.items():
        if key in paired_other_keys or not isinstance(spec, Mapping):
            continue
        other_key = f"{key}_other"
        other_spec = properties.get(other_key) if other_key in paired_other_keys else None
        question = _parse_question(
            str(key),
            spec,
            other_key=other_key if isinstance(other_spec, Mapping) else None,
            other_spec=other_spec if isinstance(other_spec, Mapping) else None,
            required=str(key) in required_keys,
        )
        if question is not None:
            questions.append(question)
    if not questions:
        return None

    raw_tool_call_id = params.get("toolCallId")
    tool_call_id = (
        raw_tool_call_id if isinstance(raw_tool_call_id, str) and raw_tool_call_id else None
    )
    raw_message = params.get("message")
    message = raw_message.strip() if isinstance(raw_message, str) else ""
    return UserInputRequest(
        request_id=str(msg.get("id", "")),
        questions=tuple(questions),
        tool_call_id=tool_call_id,
        message=message,
    )


def encode_elicitation_response(
    req_id: Any,
    response: UserInputResponse,
) -> dict[str, Any]:
    """Encode a JSON-RPC response to an ACP ``elicitation/create`` request.

    ``req_id`` is echoed verbatim because ACP servers may send string request IDs.
    """
    if response.action != "accept":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"action": response.action}}
    content: dict[str, Any] = {}
    for key, value in response.answers.items():
        if isinstance(value, tuple):
            items = [str(item) for item in value if str(item)]
            if items:
                content[key] = items
        elif value:
            content[key] = value
    return {"jsonrpc": "2.0", "id": req_id, "result": {"action": "accept", "content": content}}


def _parse_required_keys(raw: Any) -> set[str]:
    if not isinstance(raw, list):
        return set()
    return {item for item in raw if isinstance(item, str)}


def _find_paired_other_keys(properties: Mapping[str, Any]) -> set[str]:
    paired: set[str] = set()
    for key, spec in properties.items():
        if not isinstance(key, str) or not isinstance(spec, Mapping):
            continue
        if key.endswith("_other") or spec.get("type") not in {"string", "array"}:
            continue
        candidate = f"{key}_other"
        other_spec = properties.get(candidate)
        if isinstance(other_spec, Mapping) and _is_plain_string_schema(other_spec):
            paired.add(candidate)
    return paired


def _is_plain_string_schema(spec: Mapping[str, Any]) -> bool:
    if spec.get("type") != "string":
        return False
    return "oneOf" not in spec and "enum" not in spec


def _parse_question(
    key: str,
    spec: Mapping[str, Any],
    *,
    other_key: str | None,
    other_spec: Mapping[str, Any] | None,
    required: bool,
) -> UserInputQuestion | None:
    prompt = _pick_text(spec, "title", "description") or key
    other_placeholder = _extract_other_placeholder(other_spec)
    schema_type = spec.get("type")
    if schema_type == "array":
        items = spec.get("items")
        options = _parse_options(items) if isinstance(items, Mapping) else ()
        if not options:
            return None
        return UserInputQuestion(
            key=key,
            prompt=prompt,
            options=options,
            multi_select=True,
            allow_other=other_key is not None,
            other_key=other_key,
            other_placeholder=other_placeholder,
            required=required,
        )
    if schema_type == "string":
        options = _parse_options(spec)
        return UserInputQuestion(
            key=key,
            prompt=prompt,
            options=options,
            multi_select=False,
            allow_other=(other_key is not None) or not options,
            other_key=other_key,
            other_placeholder=other_placeholder,
            required=required,
        )
    return None


def _parse_options(spec: Mapping[str, Any]) -> tuple[UserInputOption, ...]:
    choices = spec.get("oneOf")
    if not isinstance(choices, list):
        choices = spec.get("anyOf")
    if isinstance(choices, list):
        parsed = [_parse_choice_entry(entry) for entry in choices]
        return tuple(opt for opt in parsed if opt is not None)
    raw_enum = spec.get("enum")
    if isinstance(raw_enum, list):
        return tuple(
            UserInputOption(value=str(val), label=str(val))
            for val in raw_enum
            if isinstance(val, (str, int, float)) and not isinstance(val, bool)
        )
    return ()


def _parse_choice_entry(entry: Any) -> UserInputOption | None:
    if not isinstance(entry, Mapping):
        return None
    raw_value = entry.get("const")
    if raw_value is None:
        return None
    value = str(raw_value)
    label = _pick_text(entry, "title") or value
    description = _pick_text(entry, "description")
    return UserInputOption(value=value, label=label, description=description)


def _extract_other_placeholder(other_spec: Mapping[str, Any] | None) -> str:
    if other_spec is None:
        return DEFAULT_OTHER_PLACEHOLDER
    raw = _pick_text(other_spec, "description", "title")
    if not raw or raw.lower() == "other":
        return DEFAULT_OTHER_PLACEHOLDER
    return raw


def _pick_text(mapping: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
