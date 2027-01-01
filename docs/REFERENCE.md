# `the-harness` Reference

This document records the **currently implemented** user-facing behavior of `the-harness` (`th`). It is verified against code registries and CLI definitions by `tests/test_architecture_and_docs.py`. For roadmap items not yet built, see [MVP_FEATURES.md](MVP_FEATURES.md).

## CLI Usage & Flags

Run `th` with no `-p` flag to launch the interactive TUI (requires a TTY on stdin and stdout). Pass `-p` for headless single-prompt execution.

```text
th [options]
th -p "<prompt>" [options]
cat diff.txt | th -p "Review these changes" [options]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-p` | `None` | Run a single prompt headlessly. Reads piped stdin when stdin is non-TTY. |
| `-c`, `--continue` | `False` | Continue the most recent saved session for the current workspace (requires TTY; mutually exclusive with `-r`/`--resume` and `-p`). |
| `-r`, `--resume` | `False` | Open an interactive picker to resume a saved session for the current workspace (requires TTY; mutually exclusive with `-c`/`--continue` and `-p`). |
| `--provider` | Config/env | Override the active provider profile name. |
| `--model` | Config/env | Override the active model identifier. |
| `--base-url` | Config/env | Override the OpenAI-compatible API base URL. |
| `--permission-mode` | `auto` | Permission mode controlling tool approvals (`plan`, `ask`, `auto_edit`, `auto`). |
| `--sandbox`, `--no-sandbox` | Config/env | Enable or disable optional OS-level command sandboxing for `Bash` (`sandbox-exec` on macOS, `bwrap` on Linux). |
| `--output-format` | `text` | Headless output format: `text`, `json`, or `stream-json`. |
| `--max-turns` | `100` | Maximum number of agent turns before stopping (headless) or prompting to continue (TUI). |
| `--max-budget-usd` | `None` | Maximum estimated USD spend in headless mode (warned and skipped for unpriced models). |
| `-v`, `--verbose` | `False` | Enable `INFO` logs on stderr and verbose headless progress output. |
| `--debug` | `False` | Enable `DEBUG` logs (overrides `--verbose`); third-party loggers stay quiet. |
| `--log-file` | `None` | Write formatted logs to the given file path (creates parent directories). |
| `--trace-file` | `None` | Write redacted structured JSONL API turn, retry, and tool timing logs to the given file path (creates parent directories). |

### Headless Output Formats & Exit Codes

- `text` — Streams assistant output text directly.
- `json` — Emits a single JSON summary object (`result`, `session_id`, `model`, `turns`, stop reason, and usage/cost including `usage.cache_hit_ratio`).
- `stream-json` — Emits incremental JSONL event records as the turn executes.

| Exit Code | Stop Reason | Meaning |
| :--- | :--- | :--- |
| `0` | `end_turn` / `length` | Completed normally (or truncated at token limit). |
| `1` | `error` | Runtime or provider API error. |
| `2` | Invalid args | Invalid CLI arguments, unreadable `--log-file` or `--trace-file`, missing prompt, or non-TTY TUI launch. |
| `3` | `max_turns` | Exceeded `--max-turns`. |
| `4` | `max_budget` | Exceeded `--max-budget-usd`. |
| `5` | `permission_denied` | A tool call was denied (including fail-closed headless approvals). |
| `6` | `doom_loop` | Stopped after repeated identical failing tool calls. |
| `130` | `interrupted` | Interrupted by `SIGINT`. |

## Interactive TUI & Keybindings

The TUI provides a scrollable conversation transcript, a compact collapsible `TodoPanel` above the composer when a checklist is active, a live status bar (model, provider, `cwd`, git branch, context usage, estimated cost, permission mode, reasoning effort), a rounded auto-expanding composer (1 line by default, up to 8 content lines with `↑`/`↓ N more lines` overflow indicators) with slash-command and `@file` autocomplete, collapsible reasoning blocks, one-line collapsed `ToolCard` widgets with two-level click/keyboard expansion (preview then full output/diff/content), slim right half-block vertical scrollbars, and terminal-adaptive light/dark text-only theming (transparent background; override with `THE_HARNESS_THEME=light|dark`).

The composer always owns the text cursor: clicking the transcript, status bar, or a tool card, running a turn (the composer stays editable so you can queue follow-up or steering prompts), and returning from the background (`Cmd+Tab`/`Alt+Tab`) all keep or restore focus in the composer. Only interactive overlays (approval/continuation prompts, pickers, and dialogs) temporarily take keyboard focus until dismissed.

While a turn is active, submitting a normal prompt (including `@file` mentions and staged images) queues it visibly above the composer in FIFO order without cancelling the active turn. Queued prompts are injected at the next safe turn boundary in `AgentLoop` (after the current tool batch finishes, before the next LLM call) or dispatched automatically after `TurnComplete` (including for delegated CLI backends, `!command`, and `/compact`). Built-in slash commands (other than `/exit`) and `!command` inline shell submissions are rejected with a warning and restored to the draft while busy. Queued prompts are preserved on `TurnError`, cleared on `Esc` (before cancelling the active turn), cleared when cancelling a turn with `Ctrl+C` / a second `Esc`, and never leak across `/clear` or `/resume`.

| Key | Action |
| :--- | :--- |
| `Enter` | Submit the prompt (or accept the highlighted autocomplete suggestion). |
| `Tab` | Accept the highlighted autocomplete suggestion. |
| `Shift+Enter` / `Alt+Enter` / `Ctrl+J` | Insert a newline in the composer. |
| `Ctrl+V` | Paste a clipboard image (as an attachment chip) when present, otherwise paste text. |
| `Up` / `Down` | Cycle persistent prompt history when empty (or at the first / last line while browsing history); move cursor inside text without cycling drafts. |
| `Alt+F` / `Alt+B` | Move cursor forward / backward by word. |
| `PageUp` / `PageDown` | Scroll the transcript when the composer is not scrollable. |
| `Shift+Tab` | Cycle permission mode (`plan` → `ask` → `auto_edit` → `auto`). |
| `Ctrl+T` | Cycle effort level (model-scoped; defaults to `off` → `low` → `medium` → `high` for uncataloged OpenAI-compatible models). |
| `Esc` | Dismiss active overlays/autocomplete, clear queued prompts, cancel the active turn, or clear staged attachments when idle. |
| `Ctrl+C` | Interrupt the active turn (and clear queued prompts); press twice within 1.5s while idle to exit. |

Prefix a prompt with `!` (e.g. `!git status`) to run a shell command asynchronously in the workspace root without sending an LLM turn or mutating the session transcript. Prompt history is persisted to `~/.config/the-harness/history.jsonl` (bounded, skipping empty entries and consecutive duplicates).

Model and effort switches are persisted to `~/.config/the-harness/selection.json` (mode `0600`) and re-applied on the next restart, including headless `-p` runs, so `/model`, `/effort`, and `Ctrl+T` choices survive restarts. API-key providers share one selection (`{"shared": {"provider": ..., "model": ..., "effort": ...}}`) while each delegated CLI backend keeps its own scope named after its transport (`{"agy_acp": {...}}`, since its model ids and effort levels come from ACP `configOptions`). Startup precedence is: `--provider`/`--model`/`HARNESS_MODEL` and other CLI/env/`config.toml` settings win; the persisted selection is applied only when the resulting `(provider, model)` is still resolvable (the provider stays configured and enabled), and a persisted effort is applied only when the harness has no explicit effort and is clamped to the restored model's allowed levels. Headless runs persist switches too but never let a persisted selection override an explicit `--model`/`--provider` invocation.

### File Mentions (`@file`)

Type `@<query>` at the start of a line or after whitespace (ignoring email-like `user@domain` text) to open a fuzzy workspace-path picker that excludes `.gitignore`d files and skipped directories (`.git`, `node_modules`, `.venv`, `__pycache__`). Use `Up`/`Down`, `Tab`, `Enter`, `Escape`, or click an option to select; accepting replaces only the active `@query` token.

Submitting a prompt containing `@path/to/file` or `@path/to/file:start-end` resolves each valid workspace file into a structured 1-based line-numbered context block appended to the user message in both the TUI and headless `-p`/eval flows. Supported image mentions (`@image.png`, `.jpg`/`.jpeg`, `.gif`, `.webp`) attach validated base64 `image_url` blocks (rejecting line ranges on images and enforcing `max_image_bytes` and per-message count caps). Pasting a local workspace image path, a terminal clipboard temp image path (from `$TMPDIR`), a macOS screenshot thumbnail temp path (`$TMPDIR/TemporaryItems/NSIRD_screencaptureui_*`), or a clipboard image in the TUI stages an attachment chip above the composer (`Esc` clears staged attachments when idle), while other external and sensitive paths remain blocked. Unmatched `@tokens` (decorators, nonexistent paths) remain literal. Sensitive paths (`.env`, `*.pem`, `*.key`, `~/.ssh/*`), paths outside `workspace_root`, non-image binary files, directories, and invalid ranges are blocked with explicit non-fatal notices, and per-file/total line/character caps truncate oversized text attachments with a visible notice. Sending images against a text-only model (`supports_vision=false`) emits a clear warning/error instead of sending unsupported image blocks.

## Built-in Slash Commands

Leading slash commands are completed by the autocomplete dropdown alongside discovered workspace skills.

| Command | Behavior |
| :--- | :--- |
| `/clear` | Clear the conversation and start a new session. |
| `/compact` | Summarize older conversation turns into a structured continuation state to free context (optional focus: `/compact <focus>`), preserving the full raw transcript on disk. |
| `/cost` | Open a dismissible overlay dialog above the composer showing session token usage, cache hit ratio, and estimated USD cost breakdown (including per-model totals after switches; `Esc`/`Enter`/`q`/click hint to dismiss). |
| `/diff` | Open a full-screen read-only diff viewer (no composer) showing uncommitted workspace changes and newly created session files as unified diffs, with each file starting folded. Per-file headers are collapsible with `Enter` or a click; vi keys `j`/`k` move the cursor, `gg`/`G` jump to top/bottom, `Ctrl+d`/`Ctrl+u` half-page, `{`/`}` jump between files; `q`/`Esc` or click hint dismisses. |
| `/exit` | Exit `the-harness`. |
| `/export` | Export the active transcript as redacted Markdown or JSON (`/export [md\|json] [path]`, defaulting to `md` and `<session-id>.<ext>` in `workspace_root`). Writes atomically with mode `0600` and rejects unsafe overwrites, symlinks, directories, sensitive paths, `.git/`, and internal session storage paths. |
| `/fork` | Clone the active session (or up through a specified 1-based user turn: `/fork [turn]`) into a new independent persisted session ID without mutating the original, and switch the active TUI session to the fork. |
| `/help` | Open a scrollable, dismissible overlay dialog displaying built-in slash commands, loaded skills, `!command` usage, and active keybindings (`↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`, `Home`/`End`, `Esc`/`Enter`/`q`) without starting an LLM turn. |
| `/model` | Open the interactive filterable model picker (`/model`, `/model <query>` — `↑`/`↓`, `PgUp`/`PgDn`, live filter, `Enter` select, `Esc` cancel), or switch directly with `/model <id>`, `/model <provider>:<id>` (including unlisted models), or `/model <#>`. |
| `/effort` | Open the interactive effort picker (`/effort` — `↑`/`↓`, `Enter` select, `Esc` cancel), or set explicitly with `/effort off\|minimal\|low\|medium\|high\|xhigh\|max`. |
| `/resume` | Open the interactive session picker to load a saved session for the current workspace, re-hydrating the transcript and status bar. |
| `/rewind` | Open an interactive prior-turn picker (`/rewind`) or jump directly (`/rewind <turn> [--rollback]`) to keep conversation history through an earlier user turn, optionally rolling back matching in-session file checkpoints (`r`/`Space` toggle in picker), and re-hydrate the transcript and status bar. |
| `/undo` | Roll back file edits and deletions created by `Write`/`Edit` in the last checkpointed turn (LIFO, without touching git state). |

## Built-in Tools

All tools are registered in `src/the_harness/tools/__init__.py` (`build_default_registry()`).

| Tool | Risk Tier | Parameters | Key Behavior |
| :--- | :--- | :--- | :--- |
| `Read` | `read_only` | `file_path`, `offset`, `limit` | 1-based line numbers, pagination, binary detection, supported image attachment (`PNG`, `JPEG`, `GIF`, `WebP`) for vision-capable models (warning on text-only models, size-capped by `max_image_bytes`), directory listing fallback, SHA-256 snapshot recording. |
| `Write` | `write` | `file_path`, `content` | Creates parent dirs, stale-read guard against snapshots, preserves permissions, atomic write, unified diff, LSP notify. |
| `Edit` | `write` | `file_path`, `old_string`, `new_string`, `replace_all` | Unique search/replace (or `replace_all`), CRLF preservation, stale-read guard, unified diff, LSP notify. |
| `Glob` | `read_only` | `pattern`, `path` | `rg --files` with Python fallback, respects `.gitignore`, skips noisy dirs, newest-mtime order. |
| `Grep` | `read_only` | `pattern`, `path`, `glob`, `type`, `case_insensitive`, `literal`, `context`, `output_mode` | `ripgrep` with Python fallback; bounded content, count, or `files_with_matches` output. |
| `Bash` | `execute` | `command`, `timeout`, `cwd`, `run_in_background`, `unsandboxed` | Async subprocess with `start_new_session=True`, process-group kill, live output streaming, default `60`s / max `600`s timeout, truncated output spilled to temp `the-harness-bash-*.log` (allow-listed for `Read`). Set `run_in_background: true` to launch a background shell task immediately without blocking (with optional max-lifetime `timeout`). When `[sandbox]` is enabled, wraps foreground and background commands in OS-level sandboxing (`sandbox-exec` on macOS, `bwrap` on Linux) restricting writes to `workspace_root`, `/tmp`, and configured `writable_paths` with network disabled by default; set `unsandboxed: true` to request explicit per-command escalation approval. |
| `TaskOutput` | `read_only` | `task_id`, `offset`, `limit` | List active and completed background shell tasks (when `task_id` is omitted) with status, PID, exit code, elapsed time, and redacted command, or read bounded, redacted incremental stdout/stderr logs for a task (`offset` defaults to the task's incremental cursor; `limit` defaults to `16_000`, max `20_000`). |
| `TaskStop` | `execute` | `task_id` | Terminate a running background shell task and its process group (`SIGTERM` with bounded grace escalation to `SIGKILL`) and report final status/exit code. Surviving tasks are also cleaned up on `Harness.close()` / `Harness.aclose()`, TUI unmount, and CLI exit. |
| `Skill` | `read_only` | `name`, `args` | Resolves a discovered user-global (`~/.config/the-harness/skills/<name>/SKILL.md`), `.claude/skills/<name>/SKILL.md`, or `.agents/skills/<name>/SKILL.md` skill with argument substitution, optional `allowed-tools` restriction, optional `model` override for forked runs, and optional forked execution. |
| `Subagent` | `read_only` | `prompt`, `allowed_tools`, `model`, `max_turns` | Delegates a focused task to an isolated in-memory subagent session sharing workspace guardrails, `PermissionPolicy`, and file snapshots without persisting subagent turns to the parent `SessionStore`. Supports optional tool allowlists (nested subagents cannot widen parent restrictions), optional configured/catalog `model` overrides (`<id>` or `<provider>:<id>`; CLI backends rejected), bounded `max_turns` (default `20`, capped at `50` and parent harness limit), and parent cancellation propagation. |
| `LSP` | `read_only` | `operation`, `filePath`, `line`, `character`, `query` | Queries local stdio JSON-RPC 2.0 LSP servers (`python`, `typescript`, `rust`, `go`, `clangd`, or custom `[lsp.servers.<name>]`) for `goToDefinition`, `findReferences`, `hover`, `documentSymbol`, `workspaceSymbol`, `goToImplementation`, `goToTypeDefinition`, `prepareCallHierarchy`, `incomingCalls`, and `outgoingCalls`. `line`/`character` are 1-based and required for position ops (`documentSymbol` and `workspaceSymbol` omit them); `workspaceSymbol` requires a non-empty `query` and accepts an optional `filePath` language hint, otherwise fanning out across relevant enabled/running servers. Results are bounded and reported with workspace-relative paths and 1-based line/column numbers; unsupported server capabilities return an actionable fallback. Includes passive severity-labeled `<new-diagnostics>` after edits and gracefully disables when no server binary is installed. |
| `WebFetch` | `read_only` | `url`, `timeout`, `max_chars` | Read-only HTTP/HTTPS fetcher converting HTML to clean Markdown (pretty-printing JSON, passing plain text through, refusing binary bodies). Enforces `http`/`https` scheme validation, embedded-credential rejection, SSRF/private-network IP blocking with DNS pinning across redirects (up to `5` hops), auth-header stripping on cross-origin redirects, gzip/deflate byte cap (`1_000_000` bytes), timeout (default `20`s / max `60`s), and character cap (default/max `20_000`). Gated as external network access by `PermissionPolicy`. |
| `WebSearch` | `read_only` | `query`, `max_results` | Optional pluggable web search tool backed by `[web_search]` config (`tavily`, `brave`, `serper`, `searxng`, `custom`). Resolves API keys strictly from environment variables and returns an actionable disabled notice when unconfigured. Gated as external network access by `PermissionPolicy`. |
| `AskQuestion` | `read_only` | `questions` | Presents one or more structured questions (single-select, multi-select, or free-text with optional custom `Other` input) through `Harness.user_input_callback` / inline `UserInputPrompt` (always allowed in `plan` mode; runs as a sequential barrier). Returns a non-interactive error notice in headless mode (`th -p`) when no handler is attached. |
| `Todo` | `read_only` | `todos` | Creates or replaces the session's ordered structured task checklist (`id`, `content`, `status` in `pending`, `in_progress`, `done`; max `50` items; empty array clears). Allowed in all modes including `plan` (runs as a sequential barrier), persisted on `Session` across `th -c`/`th -r`/`/resume`/`/fork`, rendered live in the collapsible TUI `TodoPanel`, and preserved verbatim across manual `/compact` and automatic compaction. |

## Configuration & Providers

Configuration loads in strict precedence order:

1. CLI flags (`--provider`, `--model`, `--base-url`, etc.)
2. Environment variables (`.env` loaded via `python-dotenv` at CLI startup)
3. Project config: `.harness/config.toml`
4. User config: `~/.config/the-harness/config.toml`
5. Built-in defaults

Raw `api_key` fields are **rejected** in TOML configs; always configure `api_key_env` pointing to an environment variable name.

### Built-in Providers

| Provider | Default Base URL | Default Model | API Key Env | Requires Key |
| :--- | :--- | :--- | :--- | :--- |
| `openrouter` | `https://openrouter.ai/api/v1` | `deepseek/deepseek-v4.1-flash-1214` | `OPENROUTER_API_KEY` | Yes |
| `openai` | `https://api.openai.com/v1` | `gpt-6-luna` | `OPENAI_API_KEY` | Yes |
| `google` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-helium` | `GEMINI_API_KEY` | Yes |
| `ollama` | `http://localhost:11434/v1` | `llama3.2` | `OLLAMA_API_KEY` | No |
| `agy` | *(local ACP stdio)* | `default` | *(CLI login)* | No |

Built-in providers act as presets (so zero-config env usage and direct `/model <provider>:<id>` switches work without writing `config.toml`), while catalog shard fetching/loading and `/model` listing are scoped strictly to **enabled providers**: providers declared under `[providers.<name>]` in user/project `config.toml`, the active provider, or providers whose `api_key_env` is set in the environment. Built-in providers map to `models.dev` v2 catalog provider IDs (`openrouter` → `openrouter`, `openai` → `openai`, `google` → `google`, `ollama` → none/local fallback; custom `gemini` profiles also alias to `google`). Dynamic chat-model metadata from `https://models.dev/experimental/v2.0/providers/{provider}.json` is cached atomically per provider shard under `~/.cache/the-harness/models_dev_<provider>.json`, refreshed in a background daemon thread for stale/missing shards only (merging refreshed metadata into the active session), and never blocks startup or makes import-time network calls. When offline, stale cached metadata is reused; if a model is absent from the catalog (e.g., private, preview, or local Ollama models), resolution falls back to conservative unpriced defaults (`context_window = 0`, `None` pricing so cost displays as unknown rather than `$0.00`, `is_fallback = true`, reasoning effort still passed through).

### TOML Schema & Environment Variables

Top-level TOML keys: `provider`, `model`, `base_url`, `request_timeout_seconds` (default `120`), `context_safety_reserve` (default `4096`), `max_image_bytes` (default `5242880`), `model_catalog_ttl_seconds` (default `86400`).

`[models]` TOML tables are rejected with a `ConfigError`; model metadata comes solely from the cached `models.dev` catalog (or conservative fallback). To narrow `/model` listings for providers with large catalogs, configure an optional name-only `models = [...]` string list under `[providers.<name>]`. Custom providers can also set `catalog_provider` to map onto a `models.dev` provider key, or set `transport = "agy_acp"` (with optional `command`, `args`, and `inherit_api_key_env`) to run a local CLI agent backend.

### CLI Agent Backends (`agy_acp`)

Subscription-plan users can run the already-authenticated local Antigravity CLI (`th --provider agy`) over the official zero-SDK stdio Agent Client Protocol (ACP) without OAuth scraping or vendor SDKs:

- **`agy_acp`:** Runs `agy acp` (newline-delimited JSON-RPC 2.0 ACP over stdio).
- **Provider fields:**
  - `transport`: `"openai_compat"` (default) or `"agy_acp"`. For CLI transports, `base_url` and `default_model` are optional and `requires_api_key` defaults to `false`.
  - `command`: Optional binary path string or argv list overriding `agy`.
  - `args`: Optional list of extra CLI arguments appended to the backend command.
  - `inherit_api_key_env`: Boolean (default `false`). By default, conflicting metered API-key env vars are stripped before spawning (`GEMINI_API_KEY`, `GOOGLE_API_KEY` for `agy_acp`) so shell exports never silently flip subscription traffic onto metered billing. Set `inherit_api_key_env = true` to keep them.
- **Preflight checks:** Verifies binary availability and auth status (`agy login --status`) before starting a session, failing with actionable hints (`agy login`).
- **Permission bridging & trust boundary:** Maps `plan`, `ask`, `auto_edit`, and `auto` onto CLI modes and routes host-consulted approval callbacks (`session/request_permission`) through `PermissionPolicy` and inline `ApprovalPrompt` (failing closed with exit code `5` in headless mode when no approval handler is attached; declarative deny rules and sensitive-file checks still apply, and one-time approvals never escalate to `allow_always`). *Trust boundary:* tools the underlying CLI auto-allows internally without consulting the host cannot be intercepted by `the-harness`.
- **Interactive user-input elicitation:** In TUI mode, `agy_acp` advertises `clientCapabilities.elicitation.form` and routes ACP `elicitation/create` form requests (such as `ask_question` single-select, multi-select, multi-question, and paired `*_other` free-text fields) to an inline `UserInputPrompt` widget (`↑`/`↓` navigate, `Space` toggle multi-select, `1`–`9` jump/toggle, `←`/`→` step across questions, `Enter` select/next/submit, `Esc` cancel). Unsupported modes (such as `url`) are declined, and headless mode (`th -p`) omits the capability so the backend falls back cleanly without hanging (returning `cancel` if an elicitation request arrives anyway).
- **Lifecycle, resume & switching:** Keeps one persistent `start_new_session=True` subprocess per TUI session with cooperative cancel (`session/cancel`) and bounded process-group `SIGTERM`/`SIGKILL` teardown. Native CLI `session_id`/`conversation_id` persists inside `Session` metadata (`th -c`, `th -r`, `/resume` reconnect natively via `session/load`). Switching between API-key and CLI-agent backends (or between different CLI backends) mid-conversation is blocked until you run `/clear` or `/fork`, and resuming an incompatible or unconfigured session is rejected with an actionable error.
- **Telemetry & capability boundaries:** The status bar displays `plan:subscription` (or `plan:api-key` when `inherit_api_key_env = true`) instead of USD cost, `/cost` shows CLI-reported token counts and billing mode, and `--max-budget-usd` emits a warning and skips enforcement. Context compaction (`/compact`), stale-read snapshots, passive LSP diagnostics, and per-turn `/undo` checkpoints are delegated or N/A (use `/diff` or `git` to review changes).

```toml
provider = "openrouter"
model = "anthropic/claude-haiku-4.5"
request_timeout_seconds = 120
context_safety_reserve = 4096
model_catalog_ttl_seconds = 86400

[providers.openrouter]
base_url = "https://openrouter.ai/api/v1"
default_model = "anthropic/claude-haiku-4.5"
api_key_env = "OPENROUTER_API_KEY"
models = ["anthropic/claude-haiku-4.5", "openai/gpt-4o"]

[providers.custom]
base_url = "https://example.com/v1"
default_model = "my-model"
api_key_env = "CUSTOM_API_KEY"
requires_api_key = true
catalog_provider = "openai"
```

Recognized environment overrides: `HARNESS_PROVIDER`, `HARNESS_MODEL`, `HARNESS_BASE_URL`, `HARNESS_REQUEST_TIMEOUT_SECONDS`, `HARNESS_CONTEXT_SAFETY_RESERVE`, `HARNESS_MAX_IMAGE_BYTES`, `HARNESS_MODEL_CATALOG_TTL_SECONDS`, `HARNESS_LSP_ENABLED`, `HARNESS_MCP_ENABLED`, `HARNESS_HOOKS_ENABLED`, `HARNESS_ALLOW_PROJECT_HOOKS`, `HARNESS_SANDBOX_ENABLED`, `HARNESS_SANDBOX_ALLOW_NETWORK`, `HARNESS_SANDBOX_ON_MISSING_BINARY`, `HARNESS_WEB_SEARCH_PROVIDER`, `HARNESS_WEB_SEARCH_BASE_URL`, `HARNESS_WEB_SEARCH_API_KEY_ENV`, `HARNESS_WEB_SEARCH_TIMEOUT_SECONDS`, `HARNESS_WEB_SEARCH_MAX_RESULTS`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, and each provider's `api_key_env`.

### LSP Configuration

The optional `[lsp]` table configures local stdio JSON-RPC 2.0 language servers (enabled by default; servers spawn lazily only when a matching file is queried or edited, and disable gracefully if no binary is found on `PATH`):

```toml
[lsp]
enabled = true
request_timeout_seconds = 15.0
diagnostics_wait_seconds = 1.5

[lsp.servers.python]
command = ["basedpyright-langserver", "--stdio"]
enabled = true

[lsp.servers.zig]
command = ["zls"]
extensions = [".zig"]
language_id = "zig"
```

- Built-in server keys: `python` (`basedpyright-langserver`, `pyright-langserver`, `pylsp`), `typescript` (`typescript-language-server`), `rust` (`rust-analyzer`), `go` (`gopls`), and `clangd` (`clangd`).
- Supported `[lsp]` keys: `enabled`, `request_timeout_seconds` (> 0), `diagnostics_wait_seconds` (>= 0), and `servers`.
- Supported `[lsp.servers.<name>]` keys: `enabled`, `command` (argv list), `extensions` (dot-prefixed list), `language_id`, `extension_to_language`, and `initialization_options`. Unknown keys or invalid values raise `ConfigError`.
- `HARNESS_LSP_ENABLED` accepts `true`/`false`/`1`/`0`/`yes`/`no` and overrides TOML.

### MCP Configuration (`mcp_config.json`)

MCP servers are configured solely in JSON using the Antigravity-compatible `mcp_config.json` format (`[mcp]` tables in `config.toml` are **rejected** with `ConfigError`). Discovery order (first wins on server-name collision, with a warning logged for duplicates):

1. User-global: `~/.config/the-harness/mcp_config.json` (always trusted)
2. Project: `.agents/mcp_config.json` (stdio servers require workspace trust)
3. Enabled plugins: `.agents/plugins/<name>/mcp_config.json` sorted by directory name (stdio servers require workspace trust)

Discovered tools are registered dynamically into the session's `ToolRegistry` as `mcp__<server>__<tool>` (sanitized and capped at `64` characters with SHA-256 suffix disambiguation on truncation or collision):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
      "env": {
        "NODE_ENV": "production"
      }
    },
    "docs": {
      "url": "https://mcp.example.com/mcp"
    }
  }
}
```

- Server names must match `[A-Za-z0-9][A-Za-z0-9_-]*` without `__`; invalid names, malformed JSON, non-`http`/`https` URLs, and URLs with embedded credentials are logged and skipped.
- Streamable HTTP accepts `url` or the legacy alias `serverUrl`, plus optional env-var references `bearer_token_env` and `headers_env` (mapping header names to host env var names; setting both `bearer_token_env` and an `Authorization` entry in `headers_env` is skipped with a warning).
- `stdio` servers receive safe OS baseline environment variables plus any declared `env` literal map (registered for secret redaction). Unrelated LLM API keys are never inherited.
- Project and plugin `stdio` servers default `cwd` to `workspace_root` (for `.agents/mcp_config.json`) or the plugin directory (for plugin `mcp_config.json`), and are **trust-gated** behind Workspace Trust (`~/.config/the-harness/trusted_workspaces.json`, startup TUI prompt, or `HARNESS_ALLOW_PROJECT_HOOKS=1`).
- `HARNESS_MCP_ENABLED` accepts `true`/`false`/`1`/`0`/`yes`/`no` and toggles MCP globally.
- Startup failures, missing binaries, disconnects, and request timeouts degrade gracefully per server without crashing the harness; `Harness.close()` / `Harness.aclose()` unregisters dynamic tools and terminates subprocesses / sends HTTP `DELETE` session cleanup.
- MCP tools default to `risk_tier = "execute"` and external-access classification under `PermissionPolicy`: denied in `plan` mode, prompt for approval in `ask`/`auto_edit` (fail-closed exit code `5` in headless mode without a handler), and auto-allowed in `auto` unless blocked by `deny_tools`. Session grants scope per tool (`mcp__<server>__<tool>`).

### Web Search Configuration

The optional `[web_search]` table configures a pluggable backend for `WebSearch` (disabled cleanly with an actionable notice when unset):

```toml
[web_search]
provider = "tavily"
# Optional overrides:
# base_url = "https://api.tavily.com/search"
# api_key_env = "TAVILY_API_KEY"
# requires_api_key = true
# timeout_seconds = 15.0
# max_results = 5
# auth_header = "Authorization"   # custom provider only
# query_param = "q"               # custom provider only
```

- Supported providers:
  - `tavily` (default endpoint `https://api.tavily.com/search`, env `TAVILY_API_KEY`, key required)
  - `brave` (default endpoint `https://api.search.brave.com/res/v1/web/search`, env `BRAVE_API_KEY`, key required)
  - `serper` (default endpoint `https://google.serper.dev/search`, env `SERPER_API_KEY`, key required)
  - `searxng` (self-hosted; requires `base_url`, key optional)
  - `custom` (generic GET JSON API; requires `base_url`, key optional)
- Raw `api_key` fields inside `[web_search]` are rejected with `ConfigError`; always specify `api_key_env`.
- Changing `provider` in a higher-precedence layer resets inherited provider-specific fields (`base_url`, `api_key_env`, `requires_api_key`, `auth_header`, `query_param`).
- Default cloud endpoints (`tavily`/`brave`/`serper` using built-in `base_url`) enforce public-IP SSRF checks; self-hosted `searxng`/`custom` or explicit `base_url` overrides allow private/local endpoints.
- Environment overrides: `HARNESS_WEB_SEARCH_PROVIDER`, `HARNESS_WEB_SEARCH_BASE_URL`, `HARNESS_WEB_SEARCH_API_KEY_ENV`, `HARNESS_WEB_SEARCH_TIMEOUT_SECONDS`, and `HARNESS_WEB_SEARCH_MAX_RESULTS`.
- Unknown keys, unsupported providers, invalid `base_url` schemes, non-positive timeouts, out-of-range `max_results` (must be `1..20`), or missing `base_url` for `searxng`/`custom` raise `ConfigError`.

### Terminal Notifications

The optional `[notifications]` table configures built-in zero-config terminal notifications emitted by the interactive TUI when a turn finishes (`TurnComplete` returning control to the user) or fails (`TurnError`):

```toml
[notifications]
enabled = true
bell = true
osc = true
only_when_unfocused = true
min_duration_seconds = 0.0
```

- **Keys & defaults:**
  - `enabled` (boolean, default `true`): Master switch for built-in terminal notifications.
  - `bell` (boolean, default `true`): Emit terminal bell (`\a`) via Textual `bell()`.
  - `osc` (boolean, default `true`): Emit a sanitized terminal escape notification (`OSC 777` on terminals that advertise it such as Ghostty, WezTerm, Rex, Contour, Rio, `rxvt`, and `foot`; `OSC 9` elsewhere).
  - `only_when_unfocused` (boolean, default `true`): Suppress notifications while the terminal window is focused (`AppFocus`/`AppBlur`). Because focus defaults to focused, terminals must report `FocusOut` events (for `tmux`, enable `set -g focus-events on`) or set `only_when_unfocused = false` to receive notifications.
  - `min_duration_seconds` (finite number `>= 0`, default `0.0`): Only notify when total elapsed busy duration meets or exceeds this threshold.
- **Layering & validation:** Project config (`.harness/config.toml`) overrides user config (`~/.config/the-harness/config.toml`) per key. Unknown keys or invalid types/ranges raise `ConfigError`.
- **Suppression & safety:** No notification fires on user-cancelled turns (`Esc`/`Ctrl+C`), intermediate auto-dispatched queued prompts, declined continuation prompts (`max_turns`/`truncated`), `/compact`, inline `!command` runs, or app unmount. Only one notification is emitted per terminal outcome (`TurnError` takes precedence over `TurnComplete` if both occur in the same stream). Notification text is redacted for known secrets/key patterns and stripped of ANSI/OSC/DCS/C0/C1 control sequences and newlines (with `;` stripped in OSC 777 titles). Write/bell errors are logged at `WARNING` and never interrupt turns.
- **Multiplexer passthrough:** Under `tmux` (`TMUX` set), OSC sequences are wrapped in DCS passthrough (`\x1bPtmux;...\x1b\\`; enable `set -g allow-passthrough on` in tmux 3.3+ for notifications to reach the outer terminal). Under GNU `screen` (`STY` set or `TERM=screen*`), OSC sequences use `\x1bP...\x1b\\`. Bell is emitted directly so multiplexers handle it natively.

### Lifecycle Hooks (`hooks.json`)

Lifecycle shell hooks are configured solely in JSON using the Antigravity-compatible `hooks.json` format (`[hooks]` tables in `config.toml` are **rejected** with `ConfigError`). Hooks merge additively in order:

1. User-global: `~/.config/the-harness/hooks.json` (always trusted)
2. Project: `.agents/hooks.json` (trust-gated, `cwd = .agents/`)
3. Enabled plugins: `.agents/plugins/<name>/hooks.json` sorted by directory name (root-only, trust-gated, `cwd = plugin_dir`, `PLUGIN_ROOT` exported)

```json
{
  "ruff-format": {
    "PostToolUse": [
      {
        "matcher": "edit_file|write_file",
        "hooks": [
          {
            "type": "command",
            "command": "cd .. && uv run ruff format >&2; echo '{}'",
            "timeout": 30
          }
        ]
      }
    ]
  },
  "startup": {
    "SessionStart": [
      { "type": "command", "command": "echo starting" }
    ],
    "Stop": [
      { "type": "command", "command": "notify-send 'turn finished'" }
    ]
  }
}
```

- **Supported events:** `PreToolUse` and `PostToolUse` (grouped with `matcher` and `hooks`), plus flat `SessionStart`, `TurnComplete`, and `Stop` (`Stop` maps to `TurnComplete`). `PreInvocation`, `PostInvocation`, unknown events, non-`"command"` types, invalid timeouts, and malformed JSON are logged and skipped without crashing startup.
- **Settings & timeouts:** Set `"enabled": false` on a named hook group to disable it. Default handler `timeout` is `30` seconds (finite number `> 0` and `<= 600`).
- **Matchers & tool aliases (`PreToolUse` / `PostToolUse` only):** Matchers use `re.fullmatch` (`""` and `"*"` match all tools). `|`-separated Antigravity tool names expand automatically alongside the original token: `edit_file` → `Edit`, `write_file` → `Write`, `read_file` → `Read`, `run_command` → `Bash`.
- **Execution contract:** Hooks run via `run_shell_process` with `cwd` set to the directory containing `hooks.json` (and `PLUGIN_ROOT` exported for plugin hooks), `start_new_session=True`, bounded timeouts, and process-group `SIGKILL` cleanup on timeout or cancellation. Hooked tools execute as sequential barriers while unhooked read-only calls still run concurrently.
- **JSON stdin payload & env vars:** Every hook receives a JSON object on `stdin` containing `hook_event`, `session_id`, `workspace_root`, `cwd`, `provider`, `model`, `permission_mode`, and `timestamp` (UTC ISO-8601), plus event-specific fields:
  - `SessionStart`: `resumed`, `source` (`"new"`, `"resume"`, or `"clear"`).
  - `PreToolUse`: `turn`, `tool_call_id`, `tool_name`, `tool_input`, `raw_arguments`, `risk_tier`.
  - `PostToolUse`: same as `PreToolUse` plus `tool_output` (bounded to `65_536` chars), `status`, `is_error`.
  - `TurnComplete`: `turn`, `content`, `finish_reason`, `truncated`, `usage`.
  - Environment variables exported to every hook: `HARNESS_HOOK_EVENT`, `HARNESS_SESSION_ID`, `HARNESS_WORKSPACE_ROOT`, `HARNESS_TOOL_NAME` (for tool hooks), and `PLUGIN_ROOT` (for plugin hooks).
- **Decisions & annotations:**
  - `PermissionPolicy` hard denials (`plan` mode, `deny_commands`, `deny_paths`) always run **before** `PreToolUse` hooks.
  - `PreToolUse` fails closed: non-zero exit, timeout, spawn error, exit `0` with JSON `{"decision": "block" | "deny", "reason": "..."}`, or exit `0` with an unrecognized `"decision"` value (including `"ask"` / `"force_ask"`; only `"allow"`, `"block"`, and `"deny"` are recognized) blocks the tool call (skipping any `ApprovalRequired` prompt) and returns redacted, bounded feedback to the model as a denied `ToolCallResult`.
  - Exit `0` with JSON containing a non-empty `"annotation"`, `"message"`, or `"additionalContext"` string attaches `[PreToolUse hook]: ...` or `[PostToolUse hook]: ...` notes to the tool result without changing its status.
  - When a `PostToolUse` hook runs after a successful `Write` or `Edit`, tracked file snapshots are refreshed so formatting hooks (such as `ruff format`) do not trigger false stale-read errors on the next edit.
  - `PostToolUse`, `SessionStart`, and `TurnComplete` failures/timeouts are logged as warnings (redacted) and are strictly non-fatal.
  - Subagents inherit `PreToolUse`/`PostToolUse` hooks without firing user-level `SessionStart`/`TurnComplete`.
  - Delegated CLI backends (such as `agy_acp`) run `SessionStart` (after preflight succeeds) and `TurnComplete` hooks, but do not run `PreToolUse` or `PostToolUse` hooks because tool calls execute inside the delegated CLI process.
- **Workspace Trust boundary:** Project and plugin hooks and stdio MCP servers are skipped in untrusted workspaces. On TUI startup, a one-time inline trust prompt lists the discovered `.agents/` files (**Trust and enable** / **Stay restricted**); approving saves the workspace atomically to `~/.config/the-harness/trusted_workspaces.json` (`{"trustedWorkspaces": [...]}` with mode `0600`). Headless/CI stays fail-closed unless pre-trusted or `HARNESS_ALLOW_PROJECT_HOOKS=1`. User-global `~/.config/the-harness/{hooks.json,mcp_config.json}` remain always trusted.
- **Environment overrides:** `HARNESS_HOOKS_ENABLED` and `HARNESS_ALLOW_PROJECT_HOOKS` accept `true`/`false`/`1`/`0`/`yes`/`no` (raising `ConfigError` on invalid values).

### Plugins (`.agents/plugins/<name>/`)

Workspace plugin bundles are discovered automatically from `.agents/plugins/<name>/` (sorted by directory name). Each plugin directory requires a valid `plugin.json` manifest (optional `name`, `disabled`, `author`, `homepage`, `repository`):

```text
.agents/plugins/<name>/
├── plugin.json        # Required manifest
├── hooks.json         # Optional (plugin root only; trust-gated)
├── mcp_config.json    # Optional (stdio trust-gated)
├── rules/             # Optional (*.md; AGENTS.md/GEMINI.md ordered first)
└── skills/<skill>/SKILL.md
```

- **Enable/disable overrides:** Plugins are enabled by default unless `plugin.json` sets `"disabled": true`. Override per plugin in user or project `config.toml` keyed by directory name (`[plugins.<name>] enabled = true|false`); `config.toml` always wins over `plugin.json`.
- **Precedence:**
  - Skills: `user-global < plugins < .claude/skills < .agents/skills` (available in `Skill` tool and TUI slash-command autocomplete).
  - Rules: `user-global < plugins < repo AGENTS.md` (deduplicated by resolved path and bounded by instruction char caps).
  - Hooks: additive (`user` → `.agents/hooks.json` → active plugins by directory name).
  - MCP servers: first-wins (`user` → `.agents/mcp_config.json` → active plugins by directory name).
- **Malformed bundles:** Invalid JSON or malformed manifests/configs log a warning and are skipped without crashing unrelated features. `hooks/hooks.json` is ignored; plugin `hooks.json` must sit at the plugin root.

### OS Command Sandboxing

The optional `[sandbox]` table configures native OS-level containment for `Bash` (foreground and background commands), using `sandbox-exec` with a generated Seatbelt profile on macOS and `bubblewrap` (`bwrap`) bind mounts with `--unshare-net` on Linux:

```toml
[sandbox]
enabled = true
allow_network = false
writable_paths = []
on_missing_binary = "error" # or "warn"
```

- **Filesystem & network policy:** Writes are restricted to `workspace_root`, `/tmp`, and configured `writable_paths` (plus safe `/dev/*` pseudo-devices); network access is disabled unless `allow_network = true`. If host `TMPDIR` lies outside writable roots, it is redirected to `/tmp` inside the sandboxed process.
- **Layered precedence & weakening protection:** CLI `--sandbox` / `--no-sandbox` overrides env (`HARNESS_SANDBOX_ENABLED`, `HARNESS_SANDBOX_ALLOW_NETWORK`, `HARNESS_SANDBOX_ON_MISSING_BINARY`) and TOML. `writable_paths` merges additively across user and project configs, except filesystem root (`/`) is always rejected and project config (`.harness/config.toml`) cannot add `writable_paths` outside `workspace_root` (including via symlinks) when user config enables sandboxing. Project config also cannot disable a user-enabled sandbox, enable `allow_network` when user config disables it, or weaken `on_missing_binary` from `"error"` to `"warn"` (raises `ConfigError`).
- **Missing binary handling:** When sandboxing is enabled and `sandbox-exec`/`bwrap` is unavailable (or the OS is unsupported), `on_missing_binary = "error"` (default) blocks execution with an explicit error; `on_missing_binary = "warn"` logs a warning and runs the command unsandboxed with a visible warning banner in the tool output.
- **Escalation approval:** When sandboxing is enabled, `Bash` calls with `unsandboxed: true` always require explicit per-command approval (tagged `sandbox escalation`, no session grants) even in `auto` mode or when matching allow rules, and fail closed (exit code `5`) in headless mode without an approval handler. `plan` mode and deny rules still hard-deny.

### Permission Rules

The optional `[permissions]` table in user/project `config.toml` declares allow/deny rules for command prefixes and path globs:

```toml
[permissions]
allow_commands = ["git status", "git diff", "pytest", "ruff"]
deny_commands = ["git push --force", "rm -rf"]
allow_paths = ["src/**", "tests/**"]
deny_paths = ["**/.env*", "**/secrets/**"]
allow_tools = ["mcp__docs__*"]
deny_tools = ["mcp__docs__delete_*"]
```

- Rules are merged **additively** across user and project configs (project rules augment global rules).
- `allow_commands`/`deny_commands` are tokenized command prefixes: a rule matches when the (shell-parsed) command tokens start with the rule's tokens. Allow matching requires a single unchained command (no `&&`, `;`, `|`, subshells, etc.), while deny matching also applies to each chained segment, so `git status && rm -rf /` is denied when `rm -rf` is denied but never allowed by `git status`.
- `allow_paths`/`deny_paths` use glob matching (`**`, workspace-relative paths like `src/**`, `~/` home paths, and absolute paths). `deny_paths` applies to path-accepting tools (`Read`, `Write`, `Edit`, `Glob`, `Grep`, `LSP`) and the `Bash` `cwd`; `allow_paths` applies only to path-accepting tools (use `allow_commands` for `Bash`).
- `allow_tools`/`deny_tools` use case-sensitive glob matching (`fnmatchcase`) against tool names (e.g., `mcp__<server>__*`). `deny_tools` wins across all permission modes (including `auto`) and overrides `allow_tools`; `allow_tools` never weakens `plan` mode or sensitive-path guardrails.
- **Deny always wins**: any matching deny rule hard-denies the call across all permission modes (including `auto`) with `stop_reason` `permission_denied` (exit code 5), overriding allow rules. Existing sensitive-path and `plan` guardrails are never weakened by allow rules; a matching allow rule auto-approves the call without an `ApprovalRequired` prompt (unless deny or guardrails apply).
- Unknown keys in `[permissions]`, invalid rule types, malformed command quotes, or empty patterns raise `ConfigError` at load time.

## Permission Modes, Reasoning & Safety

### Permission Modes

| Mode | Behavior |
| :--- | :--- |
| `plan` | Read-only workspace calls allowed; mutating, executing, external, and sensitive-file calls denied. |
| `ask` | Workspace read-only calls allowed; write, execute, external, and sensitive-file calls prompt inline. |
| `auto_edit` | Workspace read-only and write calls allowed; execute, external, and sensitive-file calls prompt inline. |
| `auto` | Default. Auto-allows non-sensitive tool calls; sensitive files still require explicit per-call approval. |

Inline approval prompts offer **Allow once**, **Allow for session**, and **Deny** (with optional feedback returned to the model). Headless mode fails closed whenever approval is required and exits with code `5`.

### Workspace Boundary & Secret Guardrails

- External paths outside `workspace_root` prompt for approval (except session `Bash` spill logs allow-listed for `Read`).
- External network tools (`WebFetch`, `WebSearch`) are classified as external access by `PermissionPolicy`: denied in `plan` mode, prompt for approval in `ask`/`auto_edit` (fail-closed exit code `5` in headless mode without a handler), and auto-allowed in `auto`. Session grants for `WebFetch` are scoped per host (`WebFetch:host:<hostname>`, never granted for malformed/non-HTTP URLs); `WebFetch` also enforces scheme validation, embedded-credential rejection, DNS-pinned SSRF/private-network blocking across redirects, and cross-origin auth-header stripping.
- Sensitive paths (`.env`, `.env.*` except `.env.example`/`.env.sample`/`.env.template`, `*.pem`, `*.key`, and `~/.ssh/*`) require explicit per-call approval, never receive session grants, and redact approval previews.
- `SecretRedactionFilter` scrubs API keys, `Bearer` tokens, and common secret patterns from logs and normalized API errors.

### Structured JSONL Telemetry (`--trace-file`)

Default runtime logging stays quiet (`WARNING` on `the_harness` and third-party loggers `openai`, `httpx`, `httpx2`, `httpcore`, with `propagate = True`). Pass `--trace-file <path>` to append redacted single-line JSONL telemetry records to a file (parent directories are created automatically). Using `--trace-file` alone keeps stderr quiet; it can also be combined with `--debug` and/or `--log-file`.

Each JSONL line includes `schema_version` (`1`), `event`, and UTC ISO-8601 `timestamp`:

- **`api_turn`**: `session_id`, `turn`, `provider`, `model`, `attempt_count`, `retries`, `latency_ms`, `ttft_ms`, `finish_reason`, `input_tokens`, `output_tokens`, `cached_tokens`, `usage_estimated`, `status` (`"ok"` or `"error"`), and `error` (`{cause, message, status_code}` or `null`).
- **`api_retry`**: `session_id`, `turn`, `provider`, `model`, `attempt`, `max_retries`, `latency_ms`, `retry_delay_ms`, and `error` (`{cause, message, status_code}`).
- **`tool_call`**: `session_id`, `turn`, `tool_call_id`, `tool_name`, `risk_tier`, `permission_decision` (`"allow"`, `"allow_once"`, `"allow_session"`, `"deny"`, `"user_deny"`, `"fail_closed_deny"`, `"hook_deny"`, or `"skipped"`), `duration_ms`, `status` (`"success"`, `"error"`, `"timeout"`, or `"denied"`), and `is_error`.

All telemetry payloads pass through recursive `SecretRedactionFilter` / `redact_value` scrubbing with known provider, web-search, and MCP secrets before serialization. Unicode line separators (`U+2028`/`U+2029`) are escaped so every line remains valid single-line JSON. Telemetry covers native OpenAI-compatible `AgentLoop` turns, retries, and tool executions; delegated CLI backends manage their internal turns and tool calls inside their subprocess.

### Effort (`reasoning_effort` / `thought_level`)

Supported levels: `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. The status bar displays `effort:<value>` across backends.

- **OpenAI-compatible backends (`openai_compat`):** When the `models.dev` catalog reports `capabilities.reasoning` metadata (`effort`, `default`, `toggle`), the `/effort` picker, `Ctrl+T` cycling, and `/effort <level>` validation are constrained to the active model's supported levels (mapping `none` or `toggle=true` to `off`), startup, model switching, and background catalog refresh clamp the active effort to a mandatory-reasoning model's default or minimum, and requests clamp `off` when reasoning cannot be disabled. When `off` is active, models advertising `"none"` in `capabilities.reasoning.effort` send `extra_body={"reasoning": {"effort": "none"}}` on OpenRouter or `reasoning_effort="none"` on other OpenAI-compatible endpoints, and models advertising `capabilities.reasoning.toggle=true` send `extra_body={"reasoning": {"enabled": False}}` on OpenRouter. For non-`off` levels, OpenRouter endpoints send `extra_body={"reasoning": {"effort": "<level>"}}` and other reasoning-capable OpenAI-compatible endpoints send `reasoning_effort="<level>"`. Parameters are omitted when `supports_reasoning=false`, for legacy metadata without `effort`/`toggle` on `off`, and for unlisted fallback models on `off`.
- **Delegated CLI backends (`agy_acp`):** Uses ACP `configOptions` as the source of truth (preferring `session/set_config_option` for both `model` and `thought_level`, with fallback to `session/set_model` when `configOptions` is absent). Before the first turn spawns the subprocess, the status bar displays `effort:default` (unless an explicit `/effort` override was chosen), and running `/effort` connects the persistent ACP session first so the picker shows the active model's exact options and `(default)` / `(current)` labels instead of a generic fallback list. Once `session/new` or `session/load` returns `configOptions`, the status bar shows the backend's active `thought_level` and `/effort` / `Ctrl+T` are constrained to the active model's advertised options (never sending `"none"` unless listed). If the active model omits `thought_level` in `configOptions`, the `effort:` segment is omitted from the status bar and `Ctrl+T` is a no-op. Switching models resets any prior CLI effort override so the new model uses its advertised default.

## Instructions, Skills, Context Budget & Session Storage

- **Instruction discovery:** Loads `AGENTS.md` / `CLAUDE.md` from `~/.config/the-harness/` and from `git_root` down to `workspace_root`, ordered outermost-to-innermost (default caps: `16_000` chars per file, `32_000` chars total).
- **Skills:** Discovers `~/.config/the-harness/skills/<name>/SKILL.md`, `.claude/skills/<name>/SKILL.md`, and `.agents/skills/<name>/SKILL.md` (precedence: `.agents/skills` > `.claude/skills` > user-global; all loaded skills appear in TUI slash autocomplete and `/help`) using YAML frontmatter fields `name`, `description`, optional `arguments`, optional `context: fork` (runs in an isolated subagent), optional `allowed-tools` (list of tool names restricting exposed tools for forked subagents — nested forks intersect and cannot widen — and for leading inline slash commands in `run_prompt`, while prepending an allowed-tools notice when an inline skill is loaded via `Skill`), and optional `model` (`<id>` or `<provider>:<id>` override used when running `context: fork` subagents; CLI backends are rejected for forked subagents). Malformed definitions are logged and skipped.
- **Context budget & pruning:** Estimates tokens locally (`4` UTF-8 bytes/token) when provider usage is absent, enforces `context_window - context_safety_reserve` (default reserve `4096`), and prunes bulky stale tool outputs before raising a context-overflow error.
- **Conversation compaction:** Supports manual `/compact [focus]` and automatic compaction at `85%` of `ModelSpec.context_window` (emitting `CompactionStart`, `CompactionComplete`, and `CompactionFailed`). Compaction coordinates with stale tool-output pruning, preserves five structured sections (active user goal & constraints, architectural/design decisions, modified/inspected file paths, verification status, and active tasks & next steps) plus active `Todo` items verbatim, reuses the retry policy and records summarization tokens/cost in session usage (`/cost` and `--max-budget-usd`), persists the full pre-compaction raw transcript via `SessionStore.record_compaction()`, and leaves `Session.messages` intact on non-fatal failure.
- **Retries & usage:** Retries transient errors (`429`, `5xx`, timeouts, connection errors) up to 3 times with exponential backoff, jitter, and `Retry-After` handling. Sends `stream_options={"include_usage": True}` with HTTP `400` fallback.
- **Doom-loop safeguard:** Stops the loop with `TurnError(cause="doom_loop")` (exit code `6` in headless mode) after `3` consecutive identical failing tool calls (normalized by tool name and JSON arguments), resetting on any succeeding or different call.
- **Local session storage:** Persists append-only JSONL transcripts and an atomic `index.json` under `~/.local/share/the-harness/sessions/<sha256(canonical_workspace_root)>/`.
