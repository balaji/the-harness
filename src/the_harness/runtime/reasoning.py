from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from the_harness.config.models import Config, ModelSpec


class ReasoningEffort(StrEnum):
    """Configurable reasoning-effort levels for compatible model endpoints."""

    off = "off"
    minimal = "minimal"
    low = "low"
    medium = "medium"
    high = "high"
    xhigh = "xhigh"
    max = "max"


REASONING_EFFORT_CYCLE: tuple[ReasoningEffort, ...] = (
    ReasoningEffort.off,
    ReasoningEffort.low,
    ReasoningEffort.medium,
    ReasoningEffort.high,
)

_CANONICAL_EFFORT_ORDER: tuple[ReasoningEffort, ...] = (
    ReasoningEffort.off,
    ReasoningEffort.minimal,
    ReasoningEffort.low,
    ReasoningEffort.medium,
    ReasoningEffort.high,
    ReasoningEffort.xhigh,
    ReasoningEffort.max,
)

_CATALOG_EFFORT_TO_ENUM: dict[str, ReasoningEffort] = {
    "none": ReasoningEffort.off,
    "minimal": ReasoningEffort.minimal,
    "low": ReasoningEffort.low,
    "medium": ReasoningEffort.medium,
    "high": ReasoningEffort.high,
    "xhigh": ReasoningEffort.xhigh,
    "max": ReasoningEffort.max,
}


def allowed_reasoning_efforts(model_spec: ModelSpec | None = None) -> tuple[ReasoningEffort, ...]:
    """Return allowed ``ReasoningEffort`` levels for ``model_spec`` in canonical order."""
    if model_spec is None or model_spec.is_fallback or not model_spec.reasoning_efforts:
        return REASONING_EFFORT_CYCLE
    supported = {level.lower() for level in model_spec.reasoning_efforts}
    allowed: list[ReasoningEffort] = []
    if "none" in supported or model_spec.reasoning_toggle is True:
        allowed.append(ReasoningEffort.off)
    allowed.extend(
        level
        for level in _CANONICAL_EFFORT_ORDER
        if level is not ReasoningEffort.off and level.value in supported
    )
    return tuple(allowed) if allowed else REASONING_EFFORT_CYCLE


def clamp_reasoning_effort(
    effort: ReasoningEffort,
    model_spec: ModelSpec | None = None,
) -> ReasoningEffort:
    """Return ``effort`` if allowed by ``model_spec``, otherwise its default or minimum level."""
    allowed = allowed_reasoning_efforts(model_spec)
    if effort in allowed:
        return effort
    if model_spec is not None and model_spec.default_reasoning_effort:
        default_enum = _CATALOG_EFFORT_TO_ENUM.get(model_spec.default_reasoning_effort.lower())
        if default_enum in allowed:
            return default_enum
    return allowed[0]


def next_reasoning_effort(
    effort: ReasoningEffort,
    model_spec: ModelSpec | None = None,
) -> ReasoningEffort:
    """Return the next allowed reasoning-effort level in the interactive cycling order."""
    allowed = allowed_reasoning_efforts(model_spec)
    if effort not in allowed:
        return allowed[0]
    idx = allowed.index(effort)
    return allowed[(idx + 1) % len(allowed)]


def parse_reasoning_effort(raw: str) -> ReasoningEffort:
    """Parse a reasoning-effort string or raise ``ValueError`` with valid options."""
    normalized = raw.strip().lower()
    try:
        return ReasoningEffort(normalized)
    except ValueError as exc:
        valid = ", ".join(level.value for level in _CANONICAL_EFFORT_ORDER)
        raise ValueError(f"Invalid reasoning effort '{raw.strip()}'. Choose from: {valid}") from exc


def build_reasoning_request_kwargs(
    config: Config,
    effort: ReasoningEffort,
    model_spec: ModelSpec | None = None,
) -> dict[str, Any]:
    """Map ``effort`` to OpenAI-compatible or OpenRouter chat-completion kwargs."""
    if model_spec is not None and not model_spec.is_fallback and not model_spec.supports_reasoning:
        return {}
    effective = clamp_reasoning_effort(effort, model_spec)
    if effective is ReasoningEffort.off:
        return _build_off_reasoning_kwargs(config, model_spec)
    if _is_openrouter(config):
        return {"extra_body": {"reasoning": {"effort": effective.value}}}
    return {"reasoning_effort": effective.value}


def _is_openrouter(config: Config) -> bool:
    return config.provider == "openrouter" or "openrouter.ai" in config.base_url.lower()


def _build_off_reasoning_kwargs(
    config: Config,
    model_spec: ModelSpec | None,
) -> dict[str, Any]:
    if model_spec is None or model_spec.is_fallback:
        return {}
    supported = {level.lower() for level in model_spec.reasoning_efforts}
    if "none" in supported:
        if _is_openrouter(config):
            return {"extra_body": {"reasoning": {"effort": "none"}}}
        return {"reasoning_effort": "none"}
    if model_spec.reasoning_toggle is True and _is_openrouter(config):
        return {"extra_body": {"reasoning": {"enabled": False}}}
    return {}
