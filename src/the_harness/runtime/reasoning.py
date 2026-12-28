from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from the_harness.config.models import Config, ModelSpec


class ReasoningEffort(StrEnum):
    """Configurable reasoning-effort levels for compatible model endpoints."""

    off = "off"
    low = "low"
    medium = "medium"
    high = "high"


REASONING_EFFORT_CYCLE: tuple[ReasoningEffort, ...] = (
    ReasoningEffort.off,
    ReasoningEffort.low,
    ReasoningEffort.medium,
    ReasoningEffort.high,
)


def next_reasoning_effort(effort: ReasoningEffort) -> ReasoningEffort:
    """Return the next reasoning-effort level in the interactive cycling order."""
    idx = REASONING_EFFORT_CYCLE.index(effort)
    return REASONING_EFFORT_CYCLE[(idx + 1) % len(REASONING_EFFORT_CYCLE)]


def parse_reasoning_effort(raw: str) -> ReasoningEffort:
    """Parse a reasoning-effort string or raise ``ValueError`` with valid options."""
    normalized = raw.strip().lower()
    try:
        return ReasoningEffort(normalized)
    except ValueError as exc:
        valid = ", ".join(level.value for level in REASONING_EFFORT_CYCLE)
        raise ValueError(f"Invalid reasoning effort '{raw.strip()}'. Choose from: {valid}") from exc


def build_reasoning_request_kwargs(
    config: Config,
    effort: ReasoningEffort,
    model_spec: ModelSpec | None = None,
) -> dict[str, Any]:
    """Map ``effort`` to OpenAI-compatible or OpenRouter chat-completion kwargs."""
    if effort is ReasoningEffort.off:
        return {}
    if model_spec is not None and not model_spec.is_fallback and not model_spec.supports_reasoning:
        return {}
    if config.provider == "openrouter" or "openrouter.ai" in config.base_url.lower():
        return {"extra_body": {"reasoning": {"effort": effort.value}}}
    return {"reasoning_effort": effort.value}
