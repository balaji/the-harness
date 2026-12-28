# 0003. Direct `openai` SDK with explicit compatibility normalization

- **Status:** Accepted
- **Date:** 2026-12-28 (retroactive)

## Context

`the-harness` must support arbitrary OpenAI-compatible API endpoints (OpenRouter, OpenAI, Gemini, Ollama, custom gateways) with minimal dependencies and predictable debugging. Heavy abstraction libraries (e.g., LiteLLM) hide provider quirks, inflate startup time/dependencies, and complicate error handling and streaming reassembly. Scraping consumer OAuth tokens violates platform boundaries and introduces security risk.

## Possible Approaches

- **LiteLLM or multi-vendor SDK wrappers** — Broad provider coverage out of the box, but adds heavy dependencies, obscures wire-level quirks, and complicates streaming/error debugging (rejected).
- **Embedded OAuth / consumer token scraping** — Avoids requiring API keys, but introduces credential security risk and crosses platform boundaries (rejected).
- **Direct `openai.AsyncOpenAI` with explicit normalization** — Lean dependency footprint and transparent behavior against arbitrary OpenAI-compatible endpoints, at the cost of maintaining small normalization modules (chosen).

## Decision

Use `openai.AsyncOpenAI` directly (`max_retries=0` so retry logic is deterministic and owned by the harness) with small, explicit runtime normalization modules:

- `runtime/streaming.py` — indexed `tool_calls` chunk reassembly and reasoning field normalization (`reasoning_content`, `reasoning`, `reasoning_details`).
- `runtime/retry.py` & `runtime/errors.py` — bounded exponential backoff with jitter, `Retry-After` handling, error normalization, and secret redaction.
- `runtime/reasoning.py` — maps `ReasoningEffort` to `extra_body.reasoning` (OpenRouter) or `reasoning_effort` (other compatible APIs).
- `runtime/pricing.py` — explicit USD estimation from `ModelSpec` rates, with `stream_options.include_usage` HTTP `400` fallback in `runtime/loop.py`.
- `config/` — env-only API key resolution; raw `api_key` fields in TOML are rejected.

## Consequences

- Fewer dependencies and transparent wire behavior when an OpenAI-compatible gateway misbehaves.
- Provider quirks must be handled explicitly in `runtime/` with targeted unit tests.
- Subscription-backed access (when added in Phase 3) will delegate to official local CLI binaries over stdio rather than storing consumer tokens.

## References

- `src/the_harness/runtime/streaming.py`
- `src/the_harness/runtime/retry.py`, `src/the_harness/runtime/errors.py`
- `src/the_harness/runtime/reasoning.py`, `src/the_harness/runtime/pricing.py`
- `src/the_harness/config/toml_loader.py`
