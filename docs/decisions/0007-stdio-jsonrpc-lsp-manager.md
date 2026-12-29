# 0007. Standard Stdio JSON-RPC 2.0 LSP Manager

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

The original `src/the_harness/lsp/lsp_client.py` was a toy HTTP adapter tied to the `CODECRAFTERS_LSP_URL` environment variable. Real users do not run a separate HTTP proxy for LSP; they have standard stdio language servers (`basedpyright-langserver`, `pyright-langserver`, `pylsp`, `typescript-language-server`, `rust-analyzer`, `gopls`, `clangd`) installed locally on `PATH`.

The harness also needed to stay zero-dependency (stdlib only), keep `src/the_harness/lsp/` as a leaf package with no cross-package imports, support both `AgentLoop` async execution and synchronous helpers (`LSPTool.poll_diagnostics`, `CheckpointStore.undo`) without binding subprocesses to a single asyncio event loop, and shut down cleanly with no orphaned child processes.

## Possible Approaches

- **Option A — Stdlib threaded `subprocess.Popen` + JSON-RPC 2.0 framing + lazy `LSPManager`** *(chosen)*: Spawns language servers on demand in their own process group with dedicated stdout reader and stderr drain daemon threads, separate write/pending/notification locks, condition-variable notification waiting, and deterministic `shutdown`/`exit` + `SIGTERM`/`SIGKILL` process-group cleanup. Works across asyncio loops and synchronous call sites without blocking Textual when called via `asyncio.to_thread()`.
- **Option B — `asyncio.create_subprocess_exec` transport**: Avoids threads but ties client lifecycle to one running event loop, complicating synchronous callers (`CheckpointStore.undo`, `app.run_agent`, unit tests) and repeated `asyncio.run()` boundaries.
- **Option C — Third-party LSP client library (e.g., `pygls` / `multilspy`)**: Adds heavy runtime dependencies, pulls in opinionated server installers, and blurs leaf-package boundaries.
- **Option D — Keep the HTTP `CODECRAFTERS_LSP_URL` bridge**: Useless outside the original course environment and cannot speak to standard local LSP binaries.

## Decision

Remove `CODECRAFTERS_LSP_URL` and replace `lsp_client.py` with a stdlib-only stdio JSON-RPC 2.0 package (`protocol.py`, `servers.py`, `_process.py`, `_diagnostics.py`, `stdio_client.py`, `manager.py`) supporting:

- Built-in server specs for `python`, `typescript`, `rust`, `go`, and `clangd`, layered with `[lsp]` / `[lsp.servers.<name>]` TOML overrides and `HARNESS_LSP_ENABLED`.
- Lazy per-language spawning, graceful session disablement when binaries are missing, single restart on crash, and SHA-256 document sync (`didOpen`/`didChange`/`didSave`/`didClose`).
- Navigation/introspection operations `goToDefinition`, `findReferences`, `hover`, and `documentSymbol`, plus severity-labeled `<new-diagnostics>` injection.
- Server-to-client request handling (`workspace/configuration`, `client/registerCapability`, `window/workDoneProgress/create`, `workspace/workspaceFolders`) to prevent initialization deadlocks.

## Consequences

- Zero new external dependencies; `src/the_harness/lsp/` remains a leaf package.
- Missing LSP binaries never block startup or fail turns; the `LSP` tool returns an actionable fallback message.
- `Edit`, `Write`, `LSPDispatchTool`, and `AgentLoop._attach_new_diagnostics()` invoke blocking LSP calls via `asyncio.to_thread()` so the TUI remains responsive.
- `Harness.close()` must be invoked at CLI/TUI exit (backed up by `weakref.finalize` on `StdioLSPClient`).

## References

- `src/the_harness/lsp/`
- `src/the_harness/config/lsp_loader.py`
- `src/the_harness/tools/lsp.py`, `src/the_harness/tools/_lsp_format.py`
- `tests/test_lsp_stdio.py`, `tests/test_lsp_manager.py`, `tests/test_lsp_tool.py`
