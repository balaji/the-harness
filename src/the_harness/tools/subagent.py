from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.skills.skill import (
    SubagentOptions,
    validate_allowed_tools,
    validate_skill_model,
)
from the_harness.utils.text import optional_str, require_str

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext

DEFAULT_SUBAGENT_MAX_TURNS = 20
MAX_SUBAGENT_TURNS = 50

logger = logging.getLogger(__name__)


class SubagentTool:
    """Tool that delegates a bounded task to an isolated subagent via ``ctx.subagent_runner``."""

    name: str = "Subagent"
    description: str = (
        "Delegate a focused research or bounded subtask to a subagent running in an "
        "isolated conversation context. The subagent shares workspace guardrails and "
        "permission policy, never persists to the parent session transcript, and returns "
        "its final concise answer."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Self-contained task prompt for the subagent to execute in an isolated context."
                ),
            },
            "allowed_tools": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional allowlist of tool names exposed to the subagent "
                    '(e.g. ["Read", "Glob", "Grep", "LSP"] for read-only research). '
                    "Nested subagents cannot widen parent restrictions."
                ),
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional configured/catalog model override (<id> or <provider>:<id>). "
                    "CLI backends are not supported for subagents."
                ),
            },
            "max_turns": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_SUBAGENT_TURNS,
                "description": (
                    f"Optional turn limit for the subagent (default {DEFAULT_SUBAGENT_MAX_TURNS}, "
                    f"capped at {MAX_SUBAGENT_TURNS})."
                ),
            },
        },
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute a delegated task inside an isolated subagent session."""
        prompt = require_str(args, "prompt").strip()
        if not prompt:
            return "Error: prompt argument must not be empty"

        options, err = _parse_options(args)
        if err is not None or options is None:
            return err or "Error: invalid subagent options"

        runner = ctx.subagent_runner
        if runner is None:
            return "Error: subagent runner is not configured"

        logger.info("[subagent] tool run started (max_turns=%d)", options.max_turns)
        output = await runner(prompt, options=options)
        logger.info("[subagent] tool run finished")
        if output is None:
            return "Error: subagent did not complete"
        return output


def _parse_options(args: dict[str, Any]) -> tuple[SubagentOptions | None, str | None]:
    allowed_tools, tools_err = _parse_allowed_tools(args)
    if tools_err is not None:
        return None, tools_err
    model, model_err = _parse_model(optional_str(args, "model"))
    if model_err is not None:
        return None, model_err
    max_turns, turns_err = _parse_max_turns(args)
    if turns_err is not None:
        return None, turns_err
    return (
        SubagentOptions(
            allowed_tools=allowed_tools,
            model=model,
            max_turns=max_turns,
            require_known_model=True,
        ),
        None,
    )


def _parse_allowed_tools(args: dict[str, Any]) -> tuple[tuple[str, ...] | None, str | None]:
    raw = args.get("allowed_tools")
    if raw is None:
        return None, None
    if not isinstance(raw, list):
        return None, "Error: allowed_tools must be an array of strings"
    for entry in raw:
        if not isinstance(entry, str):
            return None, "Error: allowed_tools entries must be strings"
    deduped = tuple(dict.fromkeys(raw))
    try:
        validate_allowed_tools(deduped)
    except ValueError as exc:
        return None, f"Error: {exc}"
    return deduped, None


def _parse_model(raw_model: str | None) -> tuple[str | None, str | None]:
    if raw_model is None:
        return None, None
    try:
        validate_skill_model(raw_model)
    except ValueError:
        return None, f"Error: invalid subagent model {raw_model!r}; expected non-empty identifier"
    return raw_model, None


def _parse_max_turns(args: dict[str, Any]) -> tuple[int, str | None]:
    raw = args.get("max_turns")
    if raw is None:
        return DEFAULT_SUBAGENT_MAX_TURNS, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0, "Error: max_turns must be an integer"
    if raw < 1:
        return 0, "Error: max_turns must be at least 1"
    return min(raw, MAX_SUBAGENT_TURNS), None
