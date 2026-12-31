from __future__ import annotations

from typing import TYPE_CHECKING

from the_harness.session.models import TokenUsage

if TYPE_CHECKING:
    from collections.abc import Mapping

    from the_harness.config.models import Config, ModelSpec
    from the_harness.session.models import Session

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


def format_usd(amount: float) -> str:
    """Format a USD cost value with extra precision for sub-cent amounts."""
    if 0 < amount < 0.01:
        return f"${amount:.6f}"
    return f"${amount:.4f}"


def cache_hit_ratio(usage: TokenUsage) -> float | None:
    """Return ``cached_tokens / input_tokens`` clamped to ``[0.0, 1.0]``, or ``None`` if no input."""
    if usage.input_tokens <= 0:
        return None
    cached = min(max(usage.cached_tokens, 0), usage.input_tokens)
    return cached / usage.input_tokens


def format_cache_hit_ratio(usage: TokenUsage) -> str | None:
    """Format cache hit ratio as a percentage string, or ``None`` when ``input_tokens == 0``."""
    ratio = cache_hit_ratio(usage)
    if ratio is None:
        return None
    return f"{ratio * 100:.1f}%"


def format_usage_summary(usage: TokenUsage) -> str:
    """Format a concise stderr summary of token counts, cache hit ratio, and optional USD cost."""
    summary = (
        f"[usage] input={usage.input_tokens} "
        f"output={usage.output_tokens} "
        f"cached={usage.cached_tokens}"
    )
    ratio_text = format_cache_hit_ratio(usage)
    if ratio_text is not None:
        summary += f" cache_hit={ratio_text}"
    if usage.estimated_cost is not None:
        summary += f" cost={format_usd(usage.estimated_cost)}"
    return summary


def format_cost_report(session: Session | None, config: Config) -> str:
    """Format a multi-line session cost and token breakdown for the TUI transcript."""
    usage = session.usage if session is not None else TokenUsage()
    turns = len(session.turn_usage) if session is not None else 0
    model_usage = session.model_usage if session is not None else {}
    model_turns = session.model_turns if session is not None else {}

    active_label = f"{config.provider}/{config.model}"
    if config.is_cli_backend:
        billing = (
            "CLI-managed API key (inherit_api_key_env=true)"
            if config.billing_label == "api-key"
            else "subscription (CLI-managed; USD cost N/A)"
        )
        ratio_text = format_cache_hit_ratio(usage) or "n/a"
        return "\n".join(
            [
                "Session usage summary:",
                f"  backend: {active_label} ({config.transport})",
                f"  turns: {turns}",
                (
                    f"  tokens: input={usage.input_tokens:,} "
                    f"output={usage.output_tokens:,} cached={usage.cached_tokens:,}"
                ),
                f"  cache hit ratio: {ratio_text}",
                f"  billing: {billing}",
            ]
        )
    active_spec = resolve_spec_for_key(config, f"{config.provider}:{config.model}")
    if turns == 0:
        cost_text = (
            format_usd(0.0)
            if is_model_priced(active_spec)
            else f"unpriced (missing pricing metadata for {active_label})"
        )
        return _format_summary_lines(active_label, turns, usage, cost_text)

    if len(model_usage) <= 1:
        model_key = next(iter(model_usage), f"{config.provider}:{config.model}")
        display_label = display_model_key(model_key)
        spec = resolve_spec_for_key(config, model_key)
        cost_text = (
            format_usd(usage.estimated_cost)
            if usage.estimated_cost is not None and is_model_priced(spec)
            else f"unpriced (missing pricing metadata for {display_label})"
        )
        return _format_summary_lines(display_label, turns, usage, cost_text)

    total_cost_text = _format_multimodel_total(model_usage, config)
    header = _format_summary_lines(None, turns, usage, total_cost_text)
    breakdown = _format_model_breakdown(model_usage, model_turns, config)
    return f"{header}\n{breakdown}"


def _format_summary_lines(
    model_label: str | None,
    turns: int,
    usage: TokenUsage,
    cost_text: str,
) -> str:
    lines = ["Session cost summary:"]
    if model_label is not None:
        lines.append(f"  model: {model_label}")
    ratio_text = format_cache_hit_ratio(usage) or "n/a"
    lines.extend(
        [
            f"  turns: {turns}",
            (
                f"  tokens: input={usage.input_tokens:,} "
                f"output={usage.output_tokens:,} cached={usage.cached_tokens:,}"
            ),
            f"  cache hit ratio: {ratio_text}",
            f"  estimated cost: {cost_text}",
        ]
    )
    return "\n".join(lines)


def _format_multimodel_total(
    model_usage: Mapping[str, TokenUsage],
    config: Config,
) -> str:
    known_sum = 0.0
    priced_count = 0
    unpriced_count = 0
    for key, entry in model_usage.items():
        spec = resolve_spec_for_key(config, key)
        if is_model_priced(spec) and entry.estimated_cost is not None:
            known_sum += entry.estimated_cost
            priced_count += 1
        else:
            unpriced_count += 1
    if unpriced_count == 0:
        return format_usd(known_sum)
    if priced_count == 0:
        return "unpriced (missing pricing metadata)"
    return f"partial ({format_usd(known_sum)} + unpriced models)"


def _format_model_breakdown(
    model_usage: Mapping[str, TokenUsage],
    model_turns: Mapping[str, int],
    config: Config,
) -> str:
    lines = ["  Per-model breakdown:"]
    for key in sorted(model_usage):
        entry = model_usage[key]
        turn_count = model_turns.get(key, 0)
        turn_label = "1 turn" if turn_count == 1 else f"{turn_count} turns"
        spec = resolve_spec_for_key(config, key)
        cost_label = (
            format_usd(entry.estimated_cost)
            if is_model_priced(spec) and entry.estimated_cost is not None
            else "unpriced"
        )
        ratio_text = format_cache_hit_ratio(entry)
        cache_segment = f" cache_hit={ratio_text}" if ratio_text is not None else ""
        lines.append(
            f"    - {display_model_key(key)} ({turn_label}): "
            f"input={entry.input_tokens:,} output={entry.output_tokens:,} "
            f"cached={entry.cached_tokens:,}{cache_segment} cost={cost_label}"
        )
    return "\n".join(lines)


def resolve_model_billing_mode(config: Config, model_key: str) -> str:
    """Return ``"api"``, ``"api-key"``, or ``"subscription"`` for ``model_key``."""
    provider = model_key.split(":", 1)[0] if ":" in model_key else config.provider
    profile = config.providers.get(provider)
    if profile is None:
        if provider == config.provider and config.is_cli_backend:
            return config.billing_label or "subscription"
        return "api"
    if not profile.is_cli_backend:
        return "api"
    return "api-key" if profile.inherit_api_key_env else "subscription"


def resolve_spec_for_key(config: Config, model_key: str) -> ModelSpec | None:
    """Resolve ``ModelSpec`` metadata for a ``provider:model`` or bare model key."""
    if ":" in model_key:
        provider, model_id = model_key.split(":", 1)
    else:
        provider, model_id = config.provider, model_key
    return config.get_model_spec(model_id, provider=provider)


def display_model_key(model_key: str) -> str:
    """Format a ``provider:model`` key as ``provider/model`` for display."""
    if ":" in model_key:
        provider, model_id = model_key.split(":", 1)
        return f"{provider}/{model_id}"
    return model_key
