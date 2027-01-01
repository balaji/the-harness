# Architecture

`the-harness` is a local terminal coding harness built on Python 3.14, Textual, and the OpenAI-compatible `openai` Python SDK.

## Documentation Map

| Document | Audience | Lifecycle | Purpose |
| :--- | :--- | :--- | :--- |
| `docs/ARCHITECTURE.md` | Maintainers & agents | Low churn | Package map, dependency DAG, data flows, invariants, and extension recipes. |
| `docs/decisions/` | Maintainers & agents | Append-only | Short ADRs recording the *why* behind non-obvious choices and trade-offs. |
| `docs/REFERENCE.md` | Users & maintainers | PR-gated | Living reference of *currently implemented* CLI flags, commands, tools, config, and safety rules. |
| `docs/MVP_FEATURES.md` | Product planning | Roadmap | Target parity specification and phased MVP roadmap (not guaranteed to reflect merged PRs immediately). |

## Package Map & Dependency DAG

`src/the_harness/` separates root composition modules from nine cohesive subpackages. Dependencies flow downward; reverse edges are forbidden and checked by `tests/test_architecture_and_docs.py` (and `tests/test_tui_boundaries.py`).

```mermaid
flowchart TD
    root["Root: __init__, app, harness, headless, logging"]
    tui["tui (Textual UI, Rich)"]
    runtime["runtime (AgentLoop, permissions, retries, budget)"]
    prompt["prompt (system prompt, AGENTS.md/CLAUDE.md)"]
    tools["tools (Read, Write, Edit, Glob, Grep, Bash, TaskOutput, TaskStop, Skill, Subagent, LSP, MCP, WebFetch, WebSearch, AskQuestion, Todo)"]
    session["session (Session model, projection, JSONL store)"]
    skills["skills (SKILL.md loader, fork resolution)"]
    config["config (layered TOML, profiles, switching)"]
    lsp["lsp (stdio JSON-RPC 2.0 LSPManager)"]
    mcp["mcp (stdio & Streamable HTTP MCPManager)"]
    utils["utils (domain-agnostic helpers)"]

    root --> tui
    root --> runtime
    root --> prompt
    root --> tools
    root --> session
    root --> skills
    root --> config
    root --> lsp
    root --> mcp
    root --> utils

    tui --> runtime
    tui --> session
    tui --> skills
    tui --> config
    tui --> prompt
    tui --> utils
    tui --> root

    runtime --> config
    runtime --> session
    runtime --> tools
    runtime --> utils

    prompt --> skills
    prompt --> tools
    prompt --> utils

    tools --> lsp
    tools --> mcp
    tools --> skills
    tools --> utils

    session --> utils
    skills --> utils
```

### Package Responsibilities & Allowed Internal Imports

| Package | Responsibility | Allowed `the_harness.*` Imports |
| :--- | :--- | :--- |
| `utils/` | Shared, domain-agnostic helpers (`files.py`, `git.py`, `images.py`, `redaction.py`, `search.py`, `shell.py`, `text.py`, `todos.py`). | None |
| `config/` | Layered TOML config (rejecting removed `[hooks]`/`[mcp]` tables), provider/model registries, `[lsp]`, `[web_search]`, `[plugins]`, and `[sandbox]` overrides (project configs cannot weaken user-enabled sandboxing), Antigravity-compatible `hooks.json` / `mcp_config.json` loaders, `.agents/plugins/<name>/` bundle discovery, global `trusted_workspaces.json` store, env-only key lookup, model switching. | None |
| `lsp/` | Stdio JSON-RPC 2.0 transport, built-in/custom server specs, lazy multi-language `LSPManager`. | None |
| `mcp/` | Stdlib MCP client supporting `stdio` (NDJSON JSON-RPC 2.0) and Streamable HTTP (`application/json` & SSE) transports via `MCPManager`. | None |
| `session/` | Canonical `Session`/`Message`/`ContentBlock` (`TextBlock`, `ImageBlock`)/`TokenUsage`/`TodoItem` models, OpenAI projection (keeping `tool` messages strictly textual with follow-up synthetic user image messages), crash-safe JSONL store & index (persisting `todos` records alongside messages and usage). | `utils/` |
| `skills/` | `~/.config/the-harness/skills/<name>/SKILL.md`, optional plugin `skills/` directories (via `extra_dirs`), `.claude/skills/<name>/SKILL.md`, and `.agents/skills/<name>/SKILL.md` discovery (precedence: `.agents/skills` > `.claude/skills` > plugins > user-global), frontmatter validation (`arguments`, `context`, `allowed-tools`, `model`), argument substitution, fork execution. | `utils/` |
| `tools/` | Built-in tools, dynamic `MCPTool` adapter, `Tool` protocol, `ToolContext`, `ToolRegistry` schema export & validation. | `lsp/`, `mcp/`, `skills/`, `utils/` |
| `prompt/` | Static-first system prompt builder, workspace environment collection, hierarchical instruction discovery (including optional plugin rule files via `extra_files`), `@file` mention parsing/fuzzy indexing/context resolution. | `skills/`, `tools/`, `utils/` |
| `runtime/` | `AgentBackend` protocol, `AgentLoop`, `runtime/backends/` zero-SDK stdio CLI adapter (`agy_acp`), `AgentEvent` union, streaming accumulator, retries/errors, context budget/pruning, conversation compaction, pricing, reasoning, `PermissionPolicy`, guardrails, declarative permission-rule matching (`permission_rules.py`), conflict-aware tool batching (`tool_batching.py`), lifecycle shell hooks (`hooks.py`), opt-in structured JSONL telemetry (`telemetry.py`). | `config/`, `session/`, `tools/`, `utils/` |
| `tui/` | Textual app, transcript/composer/status widgets, inline approval prompts, diffs, slash commands, autocomplete (slash commands + `@file` picker). | `config/`, `harness`, `logging`, `prompt/`, `runtime/`, `session/`, `skills/`, `utils/` (never `openai`, `tools/`, `lsp/`, `mcp/`) |

### Root Composition Modules

- `__init__.py` — `th` CLI entrypoint, `argparse` definition (`_build_parser`), logging setup, TTY check, dispatch to headless or TUI.
- `app.py` — Wires `load_config()`, `PermissionPolicy`, `Harness`, and either `HeadlessEventTracker` (`the_loop`) or `HarnessTuiApp` (`run_tui`).
- `harness/` — High-level `Harness` orchestrator package (`__init__.py` facade, `execution.py` turn/prompt/compaction runners, `resources.py` lazy LSP/MCP/WebSearch/hook and harness-scoped `BackgroundTaskManager` lifecycle plus secret redaction, `messages.py` prompt/skill/message assembly, `subagents.py` forked skill runner, and `backends.py` CLI backend lifecycle and model switching).
- `headless.py` — Headless `-p` prompt resolution (including stdin), output rendering (`text`, `json`, `stream-json`), and deterministic exit codes.
- `logging.py` — `configure_logging()`, `suppress_stderr_logging()`, `add_logging_secrets()`, `SecretRedactionFilter`, `--trace-file` JSONL telemetry handler, quiet defaults for `the_harness` and third-party HTTP/SDK loggers.

## Core Execution & Data Flows

### 0. MCP Connection Timing

MCP servers require blocking `initialize` + `tools/list` round-trips (seconds for remote Streamable HTTP servers), so they are **never** connected during process startup:

- `Harness.create_session()` no longer connects MCP servers; it only assembles the system prompt and persists the session, so the TUI can paint the composer immediately.
- `HarnessTuiApp.on_mount()` schedules `Harness.warm_mcp_tools()` on a background worker, so the composer and status bar are interactive while servers connect. A blocked warm-up never delays first paint.
- `HarnessExecutor._stream_openai()` and `compact_session()` still call the idempotent `ensure_mcp` hook before building a turn, so a turn that starts before warm-up completes simply waits for the remaining connection work and then sees the discovered tools.
- `ensure_mcp_initialized` serializes check-and-connect with a lock, so a turn racing the warm-up worker cannot double-connect; `warm_mcp_tools()` is idempotent.

### 1. CLI Dispatch

`__init__.py:main()` → configures logging → branches on `-p`:
- Headless: `app.the_loop()` → `Harness.run_prompt()` → `headless.py` renderer + `HeadlessEventTracker` → deterministic exit code.
- Interactive TUI: requires TTY on stdin/stdout → `app.run_tui()` → `HarnessTuiApp` (with stderr logging suppressed while mounted).

### 2. Turn Execution (`AgentLoop`)

1. `Harness.stream(session)` builds a `ToolContext` (workspace root, optional `LSPTool`, subagent runner, session `allowed_read_paths`) and runs `AgentLoop`. `HookRunner` executes configured `SessionStart` hooks once per session (and on TUI `/clear` or `/resume`), `PreToolUse`/`PostToolUse` around tool calls (with hooked tools scheduled as sequential barriers), and `TurnComplete` hooks before yielding `TurnComplete`.
2. Before each API call, `runtime/auto_compaction.py:AutoCompactor` checks whether context usage approaches `85%` of `context_window` (after stale tool-output pruning) and, if needed, compacts older turns while preserving the full raw transcript via `SessionStore.record_compaction()` and appending active `session.todos` verbatim. Then `runtime/context_budget.py:prepare_request_messages()` projects `Session` via `session/projection.py`, estimates input tokens, and prunes bulky stale tool outputs when approaching `context_window - safety_reserve`.
3. `AsyncOpenAI` streams chat completions (`stream=True`, `include_usage=True` with HTTP 400 fallback). `StreamAccumulator` reassembles indexed `tool_calls` chunks, normalizes reasoning fields, and emits `TextDelta` / `ReasoningDelta`.
4. `AgentLoop` executes requested tool calls via conflict-aware lazy batching (`runtime/tool_batching.py` and `runtime/tool_execution.py`):
   - Each batch is resolved against current canonical paths after prior batches finish. `read_only` tools run concurrently with other `read_only` calls and disjoint `Write`/`Edit` calls within a bounded `asyncio.Semaphore`; overlapping paths, unresolvable paths, `Skill`, `Subagent`, `AskQuestion`, `Todo`, and `execute` (`Bash`) calls run via sequential barriers.
   - `ToolRegistry.prepare_call()` validates arguments against the tool's JSON Schema, and `PermissionPolicy.evaluate()` / approval prompts run serially in original order before dispatching concurrent tasks (checking configured deny/allow rules via `runtime/permission_rules.py`; deny always wins across all modes).
   - `ToolRegistry.execute_prepared()` runs each approved call, optionally streaming `ToolOutputDelta` chunks (`Bash`). `session.add_tool_message(...)` and doom-loop tracking always commit in original `tool_calls` order regardless of completion order, and cancellation or doom-loop triggers drain in-flight tasks and backfill missing results.
5. `Harness._stream_and_persist()` forwards typed `AgentEvent` objects to the UI/headless consumer and incrementally persists updates via `SessionStore` on `TurnUsage`, `ToolCallStart`, `ToolCallResult`, `TodoUpdated`, `TurnComplete`, and `TurnError`.
6. When the active provider uses a delegated CLI transport (`agy_acp`), `Harness` instead instantiates a persistent `AgentBackend` from `runtime/backends/` (`AgyAcpBackend`) that strips conflicting metered API-key env vars by default, runs binary/auth preflight checks, routes host-consulted approval callbacks through `PermissionPolicy`, routes interactive ACP `elicitation/create` form requests through `Harness.user_input_callback` (`UserInputRequired` → `UserInputPrompt` in TUI mode; capability omitted in headless mode), persists native `backend_session_id` / `backend_transport` / `backend_provider` metadata via `SessionStore` (`backend_meta` JSONL record), and streams the exact same `AgentEvent` union through `_stream_and_persist()`. See ADR [0008](decisions/0008-extensible-cli-agent-backends.md).

### 3. Prompt & Skill Assembly

`Harness.create_session()` invokes `prompt/builder.py:build_system_prompt()`:
1. Static prefix (core guidelines + sorted registered tool names & guidance).
2. Dynamic workspace environment (OS, shell, workspace root, git root, branch, clean/dirty state).
3. Hierarchically discovered `AGENTS.md` / `CLAUDE.md` files (user-global `~/.config/the-harness/` then `git_root` to `workspace_root`, outermost-to-innermost, size-capped).
4. Discovered user-global (`~/.config/the-harness/skills/<name>/SKILL.md`), `.claude/skills/<name>/SKILL.md`, and `.agents/skills/<name>/SKILL.md` metadata for slash-command invocation and the `Skill` tool.

`Harness.initialize_messages` (headless/eval flows) and `HarnessTuiApp._run_turn` share `prompt/file_mentions.py:resolve_prompt_mentions()` to expand `@path` / `@path:start-end` tokens into line-numbered context blocks after slash-skill expansion; sensitive, external, binary, directory, and oversized mentions become non-fatal notices.

## Load-Bearing Invariants ("Do NOT Break")

1. **`AgentEvent` is the runtime/UI seam.** `tui/` and `headless.py` consume `AgentEvent` from `runtime/events.py`; `tui/` never imports `openai`, `tools/`, or `lsp/`. This keeps future backends (e.g., CLI agent subprocesses) decoupled from rendering. See ADR [0002](decisions/0002-typed-agent-event-seam.md).
2. **`Session` is canonical state; OpenAI dicts are a projection.** Never store raw SDK payloads as primary session state. All OpenAI serialization goes through `session/projection.py`, which merges system messages into one leading system message, normalizes `content=None` on tool-call assistant messages, and preserves reasoning extras. See ADR [0001](decisions/0001-canonical-session-model-and-projection.md).
3. **Static-first system prompt ordering.** Keep `SystemPrompt.static_prefix` strictly ahead of dynamic workspace/instruction content in `prompt/builder.py` so provider prompt caching stays effective.
4. **Strict secret & approval boundaries.**
   - `config/toml_loader.py:reject_embedded_secrets()` forbids raw `api_key` fields in TOML; keys resolve solely from environment variables via `api_key_env`.
   - Sensitive files (`.env`, `.env.*` except example/sample/template, `*.pem`, `*.key`, `~/.ssh/*`) never receive session grants and redact approval previews.
   - Headless mode fails closed whenever approval is required and no handler is attached. See ADR [0004](decisions/0004-permission-policy-and-fail-closed-guardrails.md).
   - Hooks (`hooks.json`) and stdio MCP servers (`mcp_config.json`) from project `.agents/` or `.agents/plugins/<name>/` are skipped until the workspace is approved via the one-time TUI trust prompt (persisted atomically in `~/.config/the-harness/trusted_workspaces.json` with mode `0600`) or `HARNESS_ALLOW_PROJECT_HOOKS=1`; user-global `~/.config/the-harness/{hooks.json,mcp_config.json}` remain always trusted. `[hooks]` and `[mcp]` TOML tables in `config.toml` are rejected with `ConfigError`. `PreToolUse` fails closed on block decisions, unrecognized decisions (including `"ask"`/`"force_ask"`), non-zero exits, timeouts, and errors, while `PostToolUse`/`SessionStart`/`TurnComplete` failures are non-fatal.
   - Optional OS-level `Bash` sandboxing (`[sandbox]`, `src/the_harness/tools/_sandbox.py`) wraps foreground and background shell commands in `sandbox-exec` (macOS) or `bwrap` (Linux) via `run_exec_process` (no shell interpolation, omitting `bwrap --new-session` so process-group `SIGKILL` still reaps children), rejects project configs that weaken user-enabled sandboxing, fails or warns explicitly on missing sandbox binaries, and forces per-command approval (no session grants, fail-closed in headless mode) for `unsandboxed: true` escalations even in `auto` mode.
5. **Stale-read guard via `ToolContext.file_snapshots`.** `Read` records SHA-256 content hashes; `Write` and `Edit` verify against snapshots before mutating existing files.
6. **Append-only JSONL persistence & atomic index.** `session/storage.py` appends deltas to `<sha256(canonical_cwd)>/<session_id>.jsonl`, preserves raw pre-compaction history via compaction view records, and updates `index.json` atomically. See ADR [0005](decisions/0005-append-only-jsonl-session-storage.md).
7. **Logging hygiene.** Never use `print()` under `src/` (Ruff `T201`); use `logging.getLogger(__name__)` for diagnostics and `sys.stdout`/`sys.stderr` strictly for CLI output. Keep `propagate = True`, keep third-party loggers quiet by default, suppress stderr logs while Textual is mounted, and route logs/errors through `SecretRedactionFilter`.

## Extension Recipes ("Where does new X go?")

### Add a built-in tool
1. Implement the `Tool` protocol (`name`, `description`, `parameters`, `risk_tier`, `execute`) in `src/the_harness/tools/<name>.py`.
2. Register it in `build_default_registry()` in `src/the_harness/tools/__init__.py`.
3. Add path argument mapping in `src/the_harness/runtime/guardrails.py` (`_TOOL_PATH_ARGS`) if the tool accepts paths, and verify its risk-tier behavior in `runtime/permissions.py`.
4. Add unit tests under `tests/`, live evals under `evals/`, and document it in `docs/REFERENCE.md`.

### Add a built-in TUI slash command
1. Register its `SlashCommand` entry in `BUILTIN_SLASH_COMMANDS` (`src/the_harness/tui/autocomplete.py`).
2. Add it to `_EXACT_COMMANDS` or `_ARG_COMMANDS` and implement handling in `src/the_harness/tui/commands.py`. For a command that renders widgets or mutates session state, put the worker logic in the module that owns that surface (e.g. `tui/compaction.py`, `tui/shell.py`, `tui/resume.py`, `tui/undo.py`) and call it from a thin `@work` wrapper in `tui/app.py`.
3. Add unit tests under `tests/` and document it in `docs/REFERENCE.md`.

### Add a configuration field or provider option
1. Update the dataclass in `src/the_harness/config/models.py` (and defaults in `src/the_harness/config/defaults.py` if built-in). Model metadata is loaded from `models.dev` via `src/the_harness/config/models_dev_catalog.py` rather than TOML `[models]` tables (see ADR [0006](decisions/0006-models-dev-catalog-over-toml-model-registry.md)).
2. Parse and validate it in `src/the_harness/config/toml_loader.py` and wire precedence in `src/the_harness/config/loader.py`.
3. Add unit tests in `tests/test_config.py` and update `docs/REFERENCE.md`.

### Add an `AgentEvent`
1. Define the frozen dataclass and add it to the `AgentEvent` union in `src/the_harness/runtime/events.py`.
2. Emit it from `src/the_harness/runtime/loop.py` (or `tool_execution.py`).
3. Handle it in `src/the_harness/tui/event_controller.py`, `src/the_harness/headless.py`, and `PERSIST_EVENTS` in `src/the_harness/harness/execution.py` if it affects persistence.

### Add a CLI flag
1. Add the option to `_build_parser()` in `src/the_harness/__init__.py`.
2. Wire it through `src/the_harness/app.py` (`_cli_overrides` / `the_loop` / `run_tui`) and `src/the_harness/headless.py` if headless-specific.
3. Add tests in `tests/test_cli_dispatch.py` (or `tests/test_headless.py`) and document the exact flag in `docs/REFERENCE.md`.

### Add an ADR
1. Copy the template from `docs/decisions/README.md` to `docs/decisions/NNNN-short-kebab-title.md`.
2. Add a row to the table in `docs/decisions/README.md` (verified by `tests/test_architecture_and_docs.py`).
