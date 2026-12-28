# 0002. Typed `AgentEvent` seam between runtime and UI/CLI

- **Status:** Accepted
- **Date:** 2026-12-28 (retroactive)

## Context

`the-harness` drives the same agent loop from two frontends today—an interactive Textual TUI (`src/the_harness/tui/`) and a headless CLI (`src/the_harness/headless.py` supporting `text`, `json`, and `stream-json`). Coupling `AgentLoop` to Textual widgets, stdout printing, or OpenAI chunk objects would duplicate orchestration logic and break frontend isolation.

## Possible Approaches

- **Frontend-specific callback hooks inside `AgentLoop`** — Direct, but duplicates orchestration logic and couples the runtime loop to Textual and CLI rendering details (rejected).
- **Stream raw OpenAI chunk objects to UI/CLI** — Avoids defining event dataclasses, but leaks SDK types into `tui/` and prevents plugging in non-OpenAI backends (rejected).
- **Yield a typed `AgentEvent` union** — Keeps one shared event contract for TUI, headless CLI, persistence hooks, and future CLI agent backends (chosen).

## Decision

`AgentLoop` yields a stream of frozen, typed dataclasses forming the `AgentEvent` union (`TurnStart`, `TextDelta`, `ReasoningDelta`, `ToolCallStart`, `ToolOutputDelta`, `ApprovalRequired`, `ToolCallResult`, `TurnUsage`, `TurnError`, `TurnComplete`) in `src/the_harness/runtime/events.py`. Both TUI and headless consumers subscribe to this stream through `Harness.stream()`.

## Consequences

- `tui/` never imports `openai`, `tools/`, or `lsp/` (enforced by `tests/test_tui_boundaries.py` and `tests/test_architecture_and_docs.py`).
- `Harness._stream_and_persist()` hooks incremental `SessionStore` persistence onto lifecycle events without `AgentLoop` knowing about disk storage.
- Future CLI agent backends (`claude_cli`, `agy_acp`) can emit the exact same `AgentEvent` union without rewriting TUI or headless rendering.

## References

- `src/the_harness/runtime/events.py`
- `src/the_harness/harness.py`
- `src/the_harness/headless.py`
- `src/the_harness/tui/app.py`
- `tests/test_tui_boundaries.py`
