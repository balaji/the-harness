# 0009. Stdlib MCP Client and Namespaced Tool Registration

- **Status:** Accepted (connection timing amended by [0011](0011-lazy-mcp-connect-at-first-turn.md))
- **Date:** 2026-12-29

## Context

`the-harness` previously registered only built-in local tools inside `ToolRegistry`. Users wanted to integrate external developer tools via the Model Context Protocol (MCP) over both local `stdio` subprocesses and remote Streamable HTTP servers without pulling heavy third-party MCP SDKs into the runtime or breaking package boundaries.

## Possible Approaches

- **Option A — Zero-dependency stdlib `src/the_harness/mcp/` leaf package + dynamic `mcp__<server>__<tool>` registration** *(chosen)*: Mirrors ADR 0007 (`lsp/`). Implements NDJSON JSON-RPC 2.0 over `subprocess.Popen` (`stdio`) and `http.client` + SSE streaming (`streamable_http`), layered `[mcp.servers.<name>]` TOML config with embedded-secret rejection, and `MCPTool` adapters registered dynamically per `Harness` instance.
- **Option B — Official `mcp` Python SDK dependency**: Pulls in async framework/validation dependencies (`anyio`, `httpx`, `pydantic`, `sse-starlette`), increases startup weight, and complicates synchronous/thread-isolated teardown alongside `StdioLSPClient`.
- **Option C — External MCP proxy daemon**: Requires users to install and manage a separate sidecar process, hurting local daily-driver ergonomics.

## Decision

Add a pure-stdlib leaf package `src/the_harness/mcp/` (`protocol.py`, `_process.py`, `stdio_client.py`, `http_client.py`, `manager.py`) and wire it into `config/`, `tools/`, `runtime/`, and `Harness`:

- Configure servers under `[mcp]` / `[mcp.servers.<name>]` in user and project `config.toml` (plus `HARNESS_MCP_ENABLED`). Raw secrets, `env`, `headers`, and URL credentials are rejected; references resolve strictly from environment variables via `env_vars`, `headers_env`, and `bearer_token_env`.
- Sanitize and namespace discovered tools deterministically as `mcp__<server>__<tool>` (capped at 64 chars with SHA-256 suffix disambiguation on truncation or collision).
- Isolate each `Harness` instance's `ToolRegistry` so `_DEFAULT_REGISTRY` is never mutated, and unregister/close MCP clients cleanly on `Harness.close()` / `Harness.aclose()`.
- Default `MCPTool.risk_tier` to `"execute"` and classify `mcp__*` as external access in `PermissionPolicy`, failing closed in headless mode without an approval callback. Add additive `allow_tools` / `deny_tools` glob rules under `[permissions]` (deny always wins across all modes).
- Restrict `stdio` subprocess environments to safe OS baseline variables plus explicitly declared `env_vars` so unrelated LLM API keys are never leaked to child MCP servers.

## Consequences

- Zero new runtime dependencies; `src/the_harness/mcp/` stays a strict leaf package and `tui/` never imports it.
- Server startup failures, missing binaries, disconnects, and request timeouts degrade gracefully per server without crashing the harness.
- Both `stdio` and Streamable HTTP (`application/json` and `text/event-stream`) transports are tested deterministically offline with fake local servers and live under `evals/`.
- MCP resources/prompts browsers and running `the-harness` as an MCP server remain out of scope.

## References

- `src/the_harness/mcp/`
- `src/the_harness/config/mcp_models.py`, `src/the_harness/config/mcp_loader.py`
- `src/the_harness/tools/mcp.py`
- `src/the_harness/runtime/permissions.py`, `src/the_harness/runtime/permission_rules.py`
- `tests/test_mcp_config.py`, `tests/test_mcp_stdio.py`, `tests/test_mcp_http.py`, `tests/test_mcp_integration.py`
