from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.session.models import TokenUsage

if TYPE_CHECKING:
    from the_harness.config.models import ModelSpec

TOKENS_PER_MILLION = 1_000_000


def is_model_priced(model_spec: ModelSpec | None) -> bool:
    """Return whether ``model_spec`` has input and output pricing metadata."""
    return (
        model_spec is not None
        and model_spec.input_cost_per_million is not None
        and model_spec.output_cost_per_million is not None
    )


def estimate_cost(usage: TokenUsage, model_spec: ModelSpec | None) -> float | None:
    """Estimate USD cost for ``usage`` from ``model_spec`` rates, or ``None`` if unpriced."""
    if not is_model_priced(model_spec):
        return None
    assert model_spec is not None
    input_rate = model_spec.input_cost_per_million
    output_rate = model_spec.output_cost_per_million
    assert input_rate is not None and output_rate is not None

    input_tokens = max(usage.input_tokens, 0)
    output_tokens = max(usage.output_tokens, 0)
    cached_tokens = min(max(usage.cached_tokens, 0), input_tokens)
    uncached_input = input_tokens - cached_tokens
    cache_rate = (
        model_spec.cache_read_cost_per_million
        if model_spec.cache_read_cost_per_million is not None
        else input_rate
    )
    return (
        uncached_input * input_rate + cached_tokens * cache_rate + output_tokens * output_rate
    ) / TOKENS_PER_MILLION


def attach_estimated_cost(usage: TokenUsage, model_spec: ModelSpec | None) -> TokenUsage:
    """Return a copy of ``usage`` with ``estimated_cost`` populated from ``model_spec``."""
    return TokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        estimated_cost=estimate_cost(usage, model_spec),
    )


def format_usage_summary(usage: TokenUsage) -> str:
    """Format a concise stderr summary of token counts and optional USD cost."""
    summary = (
        f"[usage] input={usage.input_tokens} "
        f"output={usage.output_tokens} "
        f"cached={usage.cached_tokens}"
    )
    if usage.estimated_cost is not None:
        if 0 < usage.estimated_cost < 0.01:
            summary += f" cost=${usage.estimated_cost:.6f}"
        else:
            summary += f" cost=${usage.estimated_cost:.4f}"
    return summary
