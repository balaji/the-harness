# 0011. Lazy MCP Connection at First Turn Instead of Session Creation

- **Status:** Accepted
- **Date:** 2026-01-02

## Context

Starting the TUI took over five seconds before the composer appeared. Profiling showed the entire delay came from `Harness.create_session()`, which called `ensure_mcp()` → `MCPManager.connect_all()`. For a remote Streamable HTTP server that means an `initialize` request plus a paginated `tools/list`, measured at roughly 1.9s each (~3.8s total) for a 47-tool server such as GitHub's MCP endpoint.

`HarnessTuiApp.on_mount()` awaited `asyncio.to_thread(self._create_session)` before the composer and status bar finished mounting, so the network round-trips blocked first paint. A server that hangs for its full 15s `startup_timeout_seconds` would freeze launch for 15 seconds.

## Possible Approaches

- **Option A — Connect MCP lazily, after first paint** *(chosen)*: stop connecting MCP servers in `create_session()`; warm them on a background worker from `on_mount()`, and keep the existing idempotent `ensure_mcp` call before each turn so a turn that outruns the warm-up waits only for the remaining work.
- **Option B — Cache `tools/list` results with a TTL**: keeps eager semantics but still pays a full round-trip on every cold cache, and does not fix the general case of a slow or hung server.
- **Option C — Leave startup as-is and document disabling MCP**: no code change, but every user with a remote MCP server keeps the multi-second stall.

## Decision

- Remove `ensure_mcp` from `create_harness_session()` (`harness/messages.py`); session creation now only assembles the system prompt and persists the record.
- Add `Harness.warm_mcp_tools()` as the public, idempotent entry point for connecting servers and registering discovered tools.
- Call `warm_mcp_tools()` from a dedicated Textual worker (`@work(exclusive=True, group="mcp-warmup")`) in `HarnessTuiApp.on_mount()`, so the composer is interactive immediately.
- Guard `HarnessResources.ensure_mcp_initialized()` with a lock, because the warm-up worker and a first turn can now race on check-and-connect.
- Also call the existing `ensure_mcp` hook from `compact_session()`, since compaction reads the tool catalog and would otherwise miss MCP tools on a cold start.

## Consequences

- Session creation drops from ~3.9s to ~20ms when a remote MCP server is configured; first paint no longer waits on the network.
- A turn started before warm-up finishes blocks on the remaining connection work, then sees discovered tools — tools are never silently missing from a turn.
- `warm_mcp_tools()` is idempotent and thread-safe; calling it twice does not double-connect.
- Tests that build a config without an explicit `cwd` would otherwise discover this repository's own `.agents/mcp_config.json` and hit the network at turn start. `tests/conftest.py` stubs `load_agents_mcp_file` for repo-level paths so the unit suite stays offline.
- The MCP integration test now asserts that `create_session()` does **not** register MCP tools, and that a turn does.

## References

- `src/the_harness/harness/messages.py`
- `src/the_harness/harness/__init__.py`, `src/the_harness/harness/resources.py`, `src/the_harness/harness/execution.py`
- `src/the_harness/tui/app.py`
- `tests/test_mcp_integration.py`, `tests/test_tui_commands.py`, `tests/conftest.py`
- Supersedes the eager-connect implication in [0009](0009-stdlib-mcp-client-and-tool-namespacing.md)
