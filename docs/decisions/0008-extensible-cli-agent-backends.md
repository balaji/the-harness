# 0008. Extensible CLI agent backends over native stdio protocols

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Subscription-plan users (Claude Pro/Max, Google AI Pro/Ultra) want to drive `the-harness` using their already-authenticated official CLIs (`claude`, `agy`) without extracting OAuth tokens or pulling vendor SDKs and Node runtimes into a lean Python harness. `AgentEvent` (ADR 0002) already separates runtime execution from TUI and headless rendering, and `ProviderProfile` models provider connections.

## Possible Approaches

- **Vendor SDK wrappers** — Bundles heavy SDK/runtime dependencies and ties the harness to vendor release churn (rejected).
- **Consumer OAuth scraping/replay** — Fragile, violates terms of service, and explicitly out of scope (rejected).
- **Zero-SDK stdio `AgentBackend` adapters** — Spawns the user's official CLI as a persistent subprocess using documented NDJSON / JSON-RPC 2.0 stdio protocols and adapts events into the existing `AgentEvent` union (chosen).

## Decision

Introduce the `AgentBackend` protocol alongside `AgentLoop` under `src/the_harness/runtime/backends/`:

- `claude_cli` drives `claude -p --input-format stream-json --output-format stream-json --permission-prompt-tool stdio --verbose --include-partial-messages` over bidirectional NDJSON (`control_request` / `control_response`).
- `agy_acp` drives `agy acp` over newline-delimited JSON-RPC 2.0 Agent Client Protocol (ACP) stdio.
- Built-in `claude` and `agy` profiles extend `[providers.<name>]` with `transport`, `command`, `args`, and `inherit_api_key_env` while setting `requires_api_key = false`.
- Conflicting metered API-key environment variables (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` for `claude_cli`; `GEMINI_API_KEY`, `GOOGLE_API_KEY` for `agy_acp`) are stripped by default to prevent accidental metered billing unless `inherit_api_key_env = true`.
- Host-consulted approval callbacks (`can_use_tool`, `session/request_permission`) route through `PermissionPolicy` and inline `ApprovalPrompt`, failing closed in headless mode when no callback is attached. CLI-internal auto-allowed tools cannot be intercepted by the host (documented trust boundary).
- Native CLI `session_id` / `conversation_id` values persist inside `Session` metadata (`backend_transport`, `backend_provider`, `backend_session_id`) so `-c`, `-r`, and `/resume` reconnect natively, while switching between backends mid-conversation requires `/clear` or `/fork`.

## Consequences

- TUI rendering, headless output formats (`text`, `json`, `stream-json`), and exit codes remain backend-agnostic.
- Future CLI or ACP agents (such as `codex`) plug in by registering a new transport builder in `src/the_harness/runtime/backends/factory.py`.
- Harness-local compaction, stale-read snapshots, passive LSP diagnostics, per-turn `/undo` checkpoints, and USD cost tracking gracefully defer to the CLI backend; `--max-budget-usd` warns and skips.
- Every CLI subprocess runs with `start_new_session=True`, continuous stderr draining, cooperative cancellation (`interrupt` / `session/cancel`), and bounded process-group `SIGTERM`/`SIGKILL` teardown.

## References

- `src/the_harness/runtime/backends/`
- `src/the_harness/config/models.py`
- `src/the_harness/harness.py`
- `docs/decisions/0002-typed-agent-event-seam.md`
- `tests/test_claude_cli_backend.py`
- `tests/test_agy_acp_backend.py`
