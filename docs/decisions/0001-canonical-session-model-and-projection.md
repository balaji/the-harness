# 0001. Canonical `Session` model and OpenAI message projection

- **Status:** Accepted
- **Date:** 2026-12-28 (retroactive)

## Context

Early agent loops commonly store conversation history directly as raw `list[ChatCompletionMessageParam]` dicts. That couples persistence, TUI rendering, token/cost tracking, and future non-OpenAI backends (e.g., Phase 3 CLI agent runtimes) to OpenAI's wire schema. OpenAI-compatible providers also differ on multiple system messages, `content=None` on assistant tool-call turns, and provider-specific reasoning fields (`reasoning_content`, `reasoning`, `reasoning_details`).

## Possible Approaches

- **Store raw OpenAI message dicts directly** — Minimal upfront code, but scatters provider-quirk handling across callers, mixes non-API metadata into request payloads, and blocks future non-OpenAI backends (rejected).
- **Canonical domain model with wire projection** — Small translation layer, but decouples persistence, UI, and usage tracking from any provider wire format (chosen).

## Decision

Define canonical domain dataclasses (`Session`, `Message`, `ToolCallRecord`, `TokenUsage`) in `src/the_harness/session/models.py` and isolate OpenAI wire conversion inside `src/the_harness/session/projection.py` (`to_openai_messages()` and `session_from_raw_messages()`).

## Consequences

- `to_openai_messages()` merges all `system` messages into at most one leading system message, normalizes `content=None` on assistant tool-call messages, and preserves `provider_extras` (including reasoning fields) across round-trips.
- Non-API metadata (timestamps, `turn_usage`, `model_usage`, `workspace_root`) lives cleanly on `Session` without polluting API payloads.
- Adding a new backend requires a new projection/adapter rather than migrating stored session formats.

## References

- `src/the_harness/session/models.py`
- `src/the_harness/session/projection.py`
- `tests/test_session.py`, `tests/test_messages.py`
