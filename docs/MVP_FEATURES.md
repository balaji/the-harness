# `the-harness` — Bare-Minimum (MVP) Feature Specification

> **Role:** Product Owner Specification (v1.0 Parity Baseline)
> **Scope:** Minimum viable feature set to bring `the-harness` from a single-shot Python script to daily-driver TUI parity with modern terminal coding harnesses.
> **Runtime Constraint:** Python (`>=3.14`), user-supplied API keys for OpenAI-compatible endpoints accessed via the `openai` Python SDK, plus optional local CLI agent runtimes (`claude`, `agy`) driven over native stdio protocols for subscription-plan users.
> **Reference Parity Targets:** `claude` (Claude Code), `codex` (OpenAI Codex CLI), `opencode`, `pi`, `maki`, `agy`.

---

## 1. Product Overview & Legend

`the-harness` has an interactive Textual TUI, streaming headless CLI (`th -p "<prompt>"`), layered TOML configuration, core coding tools (`Read`, `Write`, `Edit`, `Glob`, `Grep`, `Bash`, `Skill`, `LSP`), dynamic system prompt assembly with `AGENTS.md`/`CLAUDE.md` discovery and `@file` mentions, conversation compaction, local session persistence and resume (`th -c`/`-r`, `/resume`), permission modes with inline approvals, declarative allow/deny rules, per-turn checkpoints (`/undo`), and retry/pricing telemetry. To reach full daily-driver TUI parity while staying lean—supporting both OpenAI-compatible API keys and optional subscription-backed local CLI agent backends (`claude`, `agy`)—this specification defines the **bare-minimum feature set** organized into **8 product pillars**.

### Priority Legend

| Priority | Label | Meaning |
| :--- | :--- | :--- |
| **`P0`** | **Table-Stakes MVP** | Required to replace a manual copy-paste workflow or basic CLI tool. Ship cannot be called a coding harness without it. |
| **`P1`** | **Daily-Driver Parity** | Expected by developers switching from `claude`, `codex`, `opencode`, `pi`, `maki`, or `agy`. |
| **`P2`** | **Power-User Polish** | High-value differentiators that can trail the initial MVP release without blocking daily adoption. |

### Status Legend

| Status | Meaning |
| :--- | :--- |
| `Implemented` | Working in `src/the_harness/` today and aligned with MVP expectations. |
| `Partial` | Exists in prototype/minimal form; needs upgrades or generalization to meet MVP acceptance criteria. |
| `Missing` | Not yet present in the repository. |

### Current Baseline Snapshot

| Product Pillar | Current Status | Grounded Codebase Reality |
| :--- | :--- | :--- |
| **1. Interactive TUI & CLI Ergonomics** | `Implemented` | Textual TUI ([`src/the_harness/tui/`](../src/the_harness/tui/)) with live Markdown streaming, collapsible reasoning, `ToolCard` diffs/spinners, status bar, `Esc`/`Ctrl+C` cancellation, mid-turn prompt queuing and steering ([`src/the_harness/tui/queue.py`](../src/the_harness/tui/queue.py)), persistent prompt history ([`src/the_harness/tui/history.py`](../src/the_harness/tui/history.py)), `@file` fuzzy picker ([`src/the_harness/tui/mentions.py`](../src/the_harness/tui/mentions.py)), clipboard/pasted image attachments ([`src/the_harness/tui/clipboard.py`](../src/the_harness/tui/clipboard.py)), `!command` inline shell ([`src/the_harness/tui/shell.py`](../src/the_harness/tui/shell.py)), interactive `/model`/`/reasoning`/`/resume` pickers, and slash-command autocomplete (`/clear`, `/compact`, `/cost`, `/diff`, `/exit`, `/export`, `/help`, `/model`, `/reasoning`, `/resume`, `/undo`, skills). Upgraded headless `th -p` ([`src/the_harness/headless.py`](../src/the_harness/headless.py)) with stdin piping, `text`/`json`/`stream-json`, `--max-turns`, `--max-budget-usd`, and deterministic exit codes. |
| **2. Agent Loop, Providers & Model Runtime** | `Partial` | Async streaming `AgentLoop` ([`src/the_harness/runtime/`](../src/the_harness/runtime/)) plus extensible `AgentBackend` CLI adapter (`agy_acp` in [`src/the_harness/runtime/backends/`](../src/the_harness/runtime/backends/)) with tool-call chunk reassembly, parallel safe tool execution ([`src/the_harness/runtime/tool_batching.py`](../src/the_harness/runtime/tool_batching.py), [`src/the_harness/runtime/tool_conflicts.py`](../src/the_harness/runtime/tool_conflicts.py)), prompt caching hints ([`src/the_harness/runtime/prompt_cache.py`](../src/the_harness/runtime/prompt_cache.py)), reasoning normalization, `RetryPolicy` backoff+jitter, error normalization, `stream_options.include_usage` with HTTP `400` fallback, local token estimation fallback, USD cost tracking, `/cost` breakdown, interactive `/model` picker ([`src/the_harness/config/switching.py`](../src/the_harness/config/switching.py), [`src/the_harness/tui/model_picker.py`](../src/the_harness/tui/model_picker.py)), cached `models.dev` v2 catalog metadata ([`src/the_harness/config/models_dev_catalog.py`](../src/the_harness/config/models_dev_catalog.py)), interactive `/reasoning` picker with model-scoped efforts (`off`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`, `Ctrl+T` in [`src/the_harness/runtime/reasoning.py`](../src/the_harness/runtime/reasoning.py), [`src/the_harness/tui/reasoning_picker.py`](../src/the_harness/tui/reasoning_picker.py)), interactive `ContinuationPrompt` for `max_turns` and `finish_reason="length"` ([`src/the_harness/tui/continuation.py`](../src/the_harness/tui/continuation.py)), and doom-loop detection ([`src/the_harness/runtime/doom_loop.py`](../src/the_harness/runtime/doom_loop.py)). Built-in profiles for `openrouter`, `openai`, `google`, `ollama`, `agy` plus custom TOML/`--base-url`. Missing built-in profiles for vLLM/LM Studio/DeepSeek/Fireworks/Groq. |
| **3. Core Coding Toolset** | `Implemented` | Full `Read` (line-numbered, paginated, binary detection, vision image attachment, dir listing, snapshots), `Write` (stale-read guard, permissions, unified diff, LSP notify), `Edit` (unique search/replace, `replace_all`, CRLF, stale-read guard, unified diff), `Glob` (`rg` + Python fallback, mtime-sorted, `.gitignore`), `Grep` (`rg` + Python fallback, modes, context), streaming `Bash` (`cwd`, configurable timeout, temp spill files, `run_in_background`), background shell task tools (`TaskOutput`, `TaskStop`), structured `Todo` checklist tool (persisted on `Session`, live TUI `TodoPanel`, preserved verbatim across compaction), stdio JSON-RPC 2.0 `LSP` (`goToDefinition`, `findReferences`, `hover`, `documentSymbol`, passive `<new-diagnostics>`), and SSRF-guarded `WebFetch` + pluggable `WebSearch` in [`src/the_harness/tools/`](../src/the_harness/tools/) and [`src/the_harness/lsp/`](../src/the_harness/lsp/). |
| **4. Context Engineering & Memory** | `Implemented` | Static-first dynamic system prompt ([`src/the_harness/prompt/builder.py`](../src/the_harness/prompt/builder.py)) with OS/shell/cwd/git status and hierarchical `AGENTS.md`/`CLAUDE.md` discovery ([`src/the_harness/prompt/instructions.py`](../src/the_harness/prompt/instructions.py)). Status bar displays `tokens/window (%)`. Configurable `context_safety_reserve`, local token estimation fallback, and automatic stale-tool-output pruning ([`src/the_harness/runtime/context_budget.py`](../src/the_harness/runtime/context_budget.py)), manual `/compact [focus]` and 85% auto-compaction ([`src/the_harness/runtime/compaction.py`](../src/the_harness/runtime/compaction.py), [`src/the_harness/runtime/auto_compaction.py`](../src/the_harness/runtime/auto_compaction.py)), and deterministic `@file[:line-range]` mentions ([`src/the_harness/prompt/file_mentions.py`](../src/the_harness/prompt/file_mentions.py)). |
| **5. Safety, Permissions & Sandboxing** | `Implemented` / `Partial` | `PermissionPolicy` ([`src/the_harness/runtime/permissions.py`](../src/the_harness/runtime/permissions.py)) with risk tiers, 4 modes (`plan`, `ask`, `auto_edit`, `auto`) cycled via `Shift+Tab`, inline `ApprovalPrompt` with diff/new-file previews and deny feedback, declarative `[permissions]` allow/deny rules ([`src/the_harness/runtime/permission_rules.py`](../src/the_harness/runtime/permission_rules.py)), optional OS-level `Bash` sandboxing (`sandbox-exec` / `bwrap` in [`src/the_harness/tools/_sandbox.py`](../src/the_harness/tools/_sandbox.py)) with per-command escalation approval, per-turn file checkpoints with `/undo` ([`src/the_harness/runtime/checkpoints.py`](../src/the_harness/runtime/checkpoints.py)), workspace boundaries, sensitive file guards (`.env*`, `*.pem`, `*.key`, `~/.ssh`), and secret redaction in logs, errors, and rendered TUI tool outputs ([`src/the_harness/tui/tool_card.py`](../src/the_harness/tui/tool_card.py), [`src/the_harness/tui/tool_format.py`](../src/the_harness/tui/tool_format.py)). Missing broader credential-store guards. |
| **6. Session Persistence & State** | `Implemented` | In-memory `Session` domain model with `to_dict()`/`from_dict()` serialization and OpenAI projection ([`src/the_harness/session/`](../src/the_harness/session/)), workspace-keyed append-only JSONL persistence and atomic `index.json` ([`src/the_harness/session/storage.py`](../src/the_harness/session/storage.py)), plus `th -c`/`--continue`, `th -r`/`--resume`, and interactive `/resume` picker with transcript/status hydration ([`src/the_harness/tui/session_picker.py`](../src/the_harness/tui/session_picker.py), [`src/the_harness/tui/hydration.py`](../src/the_harness/tui/hydration.py)), redacted Markdown/JSON transcript export via `/export` ([`src/the_harness/tui/export.py`](../src/the_harness/tui/export.py)), and `/fork` / `/rewind` with optional checkpoint rollback ([`src/the_harness/runtime/turns.py`](../src/the_harness/runtime/turns.py), [`src/the_harness/tui/rewind_picker.py`](../src/the_harness/tui/rewind_picker.py)). |
| **7. Extensibility & Configuration** | `Implemented` | Layered TOML config ([`src/the_harness/config/`](../src/the_harness/config/)) with precedence CLI > env > `.harness/config.toml` > `~/.config/the-harness/config.toml` > defaults and embedded-secret rejection. User-global (`~/.config/the-harness/skills/<name>/SKILL.md`), `.claude/skills/<name>/SKILL.md`, and `.agents/skills/<name>/SKILL.md` loader ([`src/the_harness/skills/loader.py`](../src/the_harness/skills/loader.py)) with `arguments`, `context: fork`, `allowed-tools`, and `model` frontmatter overrides, async forked subagents, standalone `Subagent` tool ([`src/the_harness/tools/subagent.py`](../src/the_harness/tools/subagent.py)), and TUI slash autocomplete / `/help`. Configurable lifecycle shell hooks (`PreToolUse`, `PostToolUse`, `SessionStart`, `TurnComplete`) with JSON stdin payloads, matchers, bounded timeouts, and project-level trust boundaries ([`src/the_harness/config/hooks_loader.py`](../src/the_harness/config/hooks_loader.py), [`src/the_harness/runtime/hooks.py`](../src/the_harness/runtime/hooks.py)). |
| **8. Verification, Observability & Quality** | `Implemented` | Offline unit tests under [`tests/`](../tests/) covering tools, streaming, retries, pricing, headless CLI, config, permissions, prompts, logging, telemetry, sessions, and TUI, plus live LLM evals under [`evals/`](../evals/). Redacted logging with `--verbose`, `--debug`, `--log-file`, and structured JSONL API/tool timing logs via `--trace-file` ([`src/the_harness/logging.py`](../src/the_harness/logging.py), [`src/the_harness/runtime/telemetry.py`](../src/the_harness/runtime/telemetry.py)), and in-TUI `/diff` review ([`src/the_harness/tui/session_diff.py`](../src/the_harness/tui/session_diff.py)). |

> **Alignment with [`README.md`](../README.md) & [`REFERENCE.md`](REFERENCE.md):** The six existing milestones (*Multi-Turn Loops & CLI Ergonomics*, *Tools*, *Context Management*, *Safety & Permissions*, *Persistence*, *Verification*) map cleanly onto Pillars 1–8 below, with Provider Runtime and Extensibility separated out for clearer product ownership. For the living, code-verified record of currently implemented user-facing behavior, see [`REFERENCE.md`](REFERENCE.md).

---

## 2. Pillar 1: Interactive TUI & CLI Ergonomics

**User Value:** Developers can stay in a single responsive terminal session—watching reasoning and edits stream live, interrupting mistakes immediately, or piping prompts cleanly in scripts.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Interactive Multi-Turn TUI** | `Implemented` | Launching `th` with no `-p` opens a persistent terminal UI with: (1) scrollable conversation pane, (2) sticky multi-line input composer, (3) live status bar showing active model, provider, `cwd`, git branch, context usage (`tokens` / `%`), estimated session cost, and permission mode. |
| `P0` | **Streaming Output & Rich Rendering** | `Implemented` | Assistant text streams token-by-token (`stream=True`) with live Markdown rendering and syntax-highlighted code blocks. Reasoning/thinking tokens render in a distinct, collapsible block instead of polluting final prose. |
| `P0` | **Structured Tool Execution Display** | `Implemented` | Each tool call displays a compact header (tool name + target path or command), a live running indicator/elapsed time, colored unified diffs for file writes/edits, and collapsible output blocks for long results. |
| `P0` | **Graceful Cancellation (`Esc` / `Ctrl+C`)** | `Implemented` | Pressing `Esc` or `Ctrl+C` mid-turn cancels the active HTTP stream and terminates any running subprocess cleanly, leaving the conversation valid for the next prompt. Double `Ctrl+C` exits the app without tracebacks or orphaned child processes. |
| `P0` | **Headless / Non-Interactive & Piped Mode** | `Implemented` | Upgrade `th -p` ([`src/the_harness/__init__.py`](../src/the_harness/__init__.py), [`src/the_harness/headless.py`](../src/the_harness/headless.py)) to accept stdin piping (`cat diff.txt \| th -p "review"`), `--output-format text\|json\|stream-json`, `--max-turns`, `--max-budget-usd`, and deterministic non-zero exit codes on API/tool/budget failure for CI and shell automation. |
| `P1` | **Composer Ergonomics** | `Implemented` | Multi-line editing (`Shift+Enter`/`Alt+Enter`/`Ctrl+J`), slash-command autocomplete (`/clear`, `/compact`, `/cost`, `/diff`, `/exit`, `/export`, `/help`, `/model`, `/reasoning`, `/resume`, `/undo`, discovered skills), persistent prompt history (`history.jsonl`, up/down arrows across sessions in [`src/the_harness/tui/history.py`](../src/the_harness/tui/history.py)), `@file` fuzzy path picker ([`src/the_harness/tui/mentions.py`](../src/the_harness/tui/mentions.py)), and `!command` inline shell execution ([`src/the_harness/tui/shell.py`](../src/the_harness/tui/shell.py)) are implemented in [`src/the_harness/tui/composer.py`](../src/the_harness/tui/composer.py) and [`src/the_harness/tui/autocomplete.py`](../src/the_harness/tui/autocomplete.py). |
| `P1` | **Prompt Queuing / Mid-Turn Steering** | `Implemented` | Users can type and queue follow-up prompts or steering corrections while the agent is mid-turn ([`src/the_harness/tui/queue.py`](../src/the_harness/tui/queue.py), [`src/the_harness/tui/composer.py`](../src/the_harness/tui/composer.py), [`src/the_harness/runtime/loop.py`](../src/the_harness/runtime/loop.py)), visibly rendered above the composer, clearable with `Esc`, injected at the next safe turn boundary (after the current tool batch finishes, before the next LLM call) or auto-dispatched after `TurnComplete`. |
| `P2` | **Image / Multimodal Input** | `Implemented` | Attach local image paths (`@image.png`, pasted paths, `Read`) or pasted clipboard images (`Ctrl+V`) as validated base64 `image_url` content blocks (MIME magic-byte validation and configurable `max_image_bytes` cap) when the active model declares vision support; show a clear warning/error if the model is text-only and enforce workspace/sensitive-path guardrails. |

---

## 3. Pillar 2: Agent Loop, Providers & Model Runtime

**User Value:** Reliable, cost-transparent agent execution across any API-key-backed OpenAI-compatible provider (local or hosted) or subscription-backed local CLI agent runtime (`claude`, `agy`)—without brittle hangs, OAuth token scraping, or surprise bills.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Multi-Provider OpenAI-Compatible Registry** | `Partial` | Named `ProviderProfile` registry implemented in [`src/the_harness/config/`](../src/the_harness/config/) with built-in defaults for `openrouter`, `openai`, `google`, and `ollama`, TOML-defined custom providers (with name-only `models = [...]` filtering; TOML `[models]` tables are rejected), env-var API keys, and cached `models.dev` v2 catalog metadata ([`src/the_harness/config/models_dev_catalog.py`](../src/the_harness/config/models_dev_catalog.py)) providing context window, tool/vision/reasoning flags, and input/output/cache pricing with conservative unpriced fallback. Still missing built-in default profiles for vLLM, LM Studio, DeepSeek, Fireworks, and Groq. |
| `P0` | **Resilient Turn Loop & Retries** | `Implemented` | Exponential backoff with jitter and `Retry-After` on `429`, `5xx`, and transient network/timeout errors ([`src/the_harness/runtime/retry.py`](../src/the_harness/runtime/retry.py), [`src/the_harness/runtime/errors.py`](../src/the_harness/runtime/errors.py)); tool schema/argument errors returned to the model; empty `choices` handled cleanly; `finish_reason="length"` preserves content, emits a truncation notice, and offers an interactive `ContinuationPrompt` ([`src/the_harness/tui/continuation.py`](../src/the_harness/tui/continuation.py)) in TUI mode. |
| `P0` | **Token Usage & Cost Accounting** | `Implemented` | Captures per-turn and cumulative input, output, and cached token counts via `stream_options={"include_usage": True}` with HTTP `400` fallback ([`src/the_harness/runtime/loop.py`](../src/the_harness/runtime/loop.py), [`src/the_harness/runtime/pricing.py`](../src/the_harness/runtime/pricing.py)), plus local token estimation fallback when usage is omitted ([`src/the_harness/runtime/context_budget.py`](../src/the_harness/runtime/context_budget.py)). Computes estimated USD cost and displays it in the status bar, `/cost` breakdown, and headless JSON/verbose summaries. |
| `P0` | **Runtime Model & Reasoning Controls** | `Implemented` | CLI `--model`, `--provider`, and `--base-url` flags ([`src/the_harness/__init__.py`](../src/the_harness/__init__.py)), interactive filterable `/model` picker and switcher ([`src/the_harness/config/switching.py`](../src/the_harness/config/switching.py), [`src/the_harness/tui/model_picker.py`](../src/the_harness/tui/model_picker.py), [`src/the_harness/tui/commands.py`](../src/the_harness/tui/commands.py)), and interactive `/reasoning` picker + `Ctrl+T` control supporting model-scoped effort levels (`off` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`, mapped to `reasoning_effort` or OpenRouter `extra_body` in [`src/the_harness/runtime/reasoning.py`](../src/the_harness/runtime/reasoning.py), [`src/the_harness/tui/reasoning_picker.py`](../src/the_harness/tui/reasoning_picker.py)). |
| `P1` | **Parallel Safe Tool Execution** | `Implemented` | Read-only calls (`Read`, `Glob`, `Grep`, `LSP`, etc.) and disjoint `Write`/`Edit` calls execute concurrently in bounded batches (`DEFAULT_MAX_TOOL_CONCURRENCY = 8`) while conflicting or mutating calls (`Bash`, overlapping paths) serialize safely and tool-call response order is preserved ([`src/the_harness/runtime/tool_batching.py`](../src/the_harness/runtime/tool_batching.py), [`src/the_harness/runtime/tool_conflicts.py`](../src/the_harness/runtime/tool_conflicts.py), [`src/the_harness/runtime/tool_execution.py`](../src/the_harness/runtime/tool_execution.py)). |
| `P1` | **Prompt Caching Support** | `Implemented` | Emits provider- and model-aware `cache_control: {"type": "ephemeral"}` breakpoints on the leading system prompt and stable history prefix (with HTTP `400` fallback) and reports cache hit ratio in `/cost`, usage summaries, and headless JSON output. |
| `P1` | **Loop & Doom-Loop Safeguards** | `Implemented` | Configurable `--max-turns` (default `100`) emits `TurnError(cause="max_turns")` with exit code `3` in headless mode and opens an interactive `ContinuationPrompt` ([`src/the_harness/tui/continuation.py`](../src/the_harness/tui/continuation.py)) in TUI mode. `DoomLoopDetector` ([`src/the_harness/runtime/doom_loop.py`](../src/the_harness/runtime/doom_loop.py)) stops after `3` consecutive identical failing tool calls with `TurnError(cause="doom_loop")` (exit code `6`). |
| `P1` | **CLI Agent Backends (`agy_acp`)** | `Implemented` | Extensible `AgentBackend` runtime interface alongside `AgentLoop` yielding the same typed `AgentEvent` stream to TUI and headless CLI (allowing future ACP/CLI runtimes such as `codex` to plug in cleanly). Selected via unified `--provider` / `[providers.<name>]` transport discriminator (`openai_compat` \| `agy_acp`) with built-in `agy` profile (`requires_api_key = false`, optional custom binary `command` / extra `args`). Delegated runtime via native zero-SDK stdio adapter: `agy acp` (JSON-RPC 2.0 over stdio). (`claude_cli` is deferred/out of scope for now due to Anthropic Consumer Terms restrictions on Pro/Max OAuth in third-party harnesses.) Bridge `PermissionMode` (`plan`, `ask`, `auto_edit`, `auto`) and approval callbacks (`session/request_permission`) through `PermissionPolicy` and inline `ApprovalPrompt` (fail-closed in headless unless `auto`; document trust boundary for CLI-internal auto-allowed tools). Strip conflicting metered API-key env vars by default (`GEMINI_API_KEY`, `GOOGLE_API_KEY` for `agy`) with explicit `inherit_api_key_env = true` opt-in, and run binary/auth preflight checks with actionable login hints (`agy login`). Maintain one persistent stdio subprocess per TUI session, persist native CLI `session_id`/`conversation_id` in `Session` metadata for `th -c`/`th -r`/`/resume`, require `/clear` or `/fork` when switching between API-key and CLI-agent backends, show subscription/quota/token info in the status bar instead of USD cost, and warn/skip `--max-budget-usd`. |

---

## 4. Pillar 3: Core Coding Toolset

**User Value:** Fast, token-efficient codebase navigation and surgical editing—avoiding full-file overwrites and blind shell hacks.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **`Edit` (Surgical Patching)** | `Implemented` | Targeted search-and-replace ([`src/the_harness/tools/edit.py`](../src/the_harness/tools/edit.py)) with `file_path`, `old_string`, `new_string`, optional `replace_all`, unique-match enforcement, actionable mismatch/ambiguity errors, CRLF preservation, stale-read guard, permission preservation, unified diff output, and LSP notification. |
| `P0` | **`Read` (Upgraded)** | `Implemented` | [`src/the_harness/tools/read.py`](../src/the_harness/tools/read.py) supports 1-based line numbers, `offset`/`limit` pagination, binary file detection, validated image attachment (`PNG`, `JPEG`, `GIF`, `WebP`) for vision models (warning on text-only models), directory listing fallback, line truncation, and SHA-256 snapshot tracking. |
| `P0` | **`Write` (Upgraded)** | `Implemented` | [`src/the_harness/tools/write.py`](../src/the_harness/tools/write.py) creates parent directories, notifies LSP, enforces stale-read protection (rejects overwriting unread or externally modified files), emits a unified diff against previous contents, preserves file permissions, and writes atomically. |
| `P0` | **`Glob` (Fast File Discovery)** | `Implemented` | [`src/the_harness/tools/glob.py`](../src/the_harness/tools/glob.py) matches glob patterns relative to `cwd` or explicit `path`, sorted newest mtime first, using `rg --files` with pure-Python fallback, respecting `.gitignore`, skipping noisy dirs (`.git`, `node_modules`, `.venv`, `__pycache__`), and capping results. |
| `P0` | **`Grep` (Fast Content Search)** | `Implemented` | [`src/the_harness/tools/grep.py`](../src/the_harness/tools/grep.py) performs regex/literal search backed by `ripgrep` (`rg`) with a pure-Python fallback, supporting `path`, `glob`, `type`, `context`, `files_with_matches` / `count` / `content` modes, case sensitivity toggle, and bounded output. |
| `P0` | **`Bash` (Upgraded Shell Tool)** | `Implemented` | [`src/the_harness/tools/bash.py`](../src/the_harness/tools/bash.py) uses `start_new_session=True`, process-group `SIGKILL`, live async stdout/stderr streaming via `ToolOutputDelta`, explicit `cwd` parameter, configurable timeout (default 60s, max 600s), and spilling truncated output to a temp file (`the-harness-bash-*.log`) whose path is returned and allow-listed for `Read`. |
| `P1` | **Background Shell Tasks** | `Implemented` | `Bash(run_in_background=true)` launches long-running commands asynchronously (`start_new_session=True`) without blocking the agent loop; `BackgroundTaskManager` ([`src/the_harness/tools/_background.py`](../src/the_harness/tools/_background.py)), `TaskOutput`, and `TaskStop` ([`src/the_harness/tools/background.py`](../src/the_harness/tools/background.py)) list status/elapsed time, read bounded redacted incremental logs, and terminate process groups cleanly on demand and on `Harness.close()` / unmount / exit. |
| `P1` | **`Todo` / Plan State Tool** | `Implemented` | Structured in-session task checklist tool (`pending` / `in_progress` / `done`) in [`src/the_harness/tools/todo.py`](../src/the_harness/tools/todo.py), persisted on `Session`, rendered live in the collapsible TUI `TodoPanel` ([`src/the_harness/tui/todo_panel.py`](../src/the_harness/tui/todo_panel.py)), and preserved verbatim across manual and automatic conversation compaction. |
| `P1` | **`LSP` (Standard Stdio Servers)** | `Implemented` | [`src/the_harness/lsp/`](../src/the_harness/lsp/) and [`src/the_harness/tools/lsp.py`](../src/the_harness/tools/lsp.py) spawn/manage standard local stdio JSON-RPC 2.0 LSP servers lazily (`python`, `typescript`, `rust`, `go`, `clangd`, plus custom `[lsp.servers.<name>]` TOML overrides), support `goToDefinition`, `findReferences`, `hover`, `documentSymbol`, and severity-labeled `<new-diagnostics>`, handle server-to-client requests without deadlocks, and gracefully disable when no server binary is installed. |
| `P2` | **`WebFetch` / `WebSearch`** | `Implemented` | Read-only URL fetch (`WebFetch`) converting HTML to clean Markdown (with scheme validation, SSRF/private-network checks across redirects, byte/size cap, timeout, and `PermissionPolicy` gating) and an optional pluggable `WebSearch` tool configured via layered `[web_search]` TOML / env-var API keys (cleanly disabled when unconfigured). |

---

## 5. Pillar 4: Context Engineering & Memory Management

**User Value:** The agent stays sharp on long refactors, obeys repo conventions automatically, and never crashes into context-window limits.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Dynamic System Prompt** | `Implemented` | Assembled at session start ([`src/the_harness/prompt/builder.py`](../src/the_harness/prompt/builder.py), [`src/the_harness/prompt/environment.py`](../src/the_harness/prompt/environment.py)) with OS, shell, workspace root, git branch/clean-dirty status, registered tools and guidance, coding discipline, and verification instructions, keeping a deterministic static prefix first for prompt caching. |
| `P0` | **Instruction File Discovery (`AGENTS.md` / `CLAUDE.md`)** | `Implemented` | Hierarchically discovers and injects user-global (`~/.config/the-harness/AGENTS.md` or `CLAUDE.md`) and `git_root`-to-`workspace_root` `AGENTS.md`/`CLAUDE.md` files with outermost-to-innermost precedence, deduplication, and size caps ([`src/the_harness/prompt/instructions.py`](../src/the_harness/prompt/instructions.py)). Nested subdirectories below `workspace_root` are not yet loaded dynamically on file access. |
| `P0` | **Context Budget Tracking & Pruning** | `Implemented` | Live token utilization against the active model's `context_window` is tracked and displayed in the TUI status bar (`ctx:tokens/window (%)`). Configurable `context_safety_reserve`, local token estimation fallback, and automatic pruning/stubbing of bulky stale tool outputs are implemented in [`src/the_harness/runtime/context_budget.py`](../src/the_harness/runtime/context_budget.py). |
| `P0` | **Conversation Compaction (`/compact` + Auto-Compact)** | `Implemented` | Manual `/compact [focus]` and automatic compaction at `85%` of `context_window` ([`src/the_harness/runtime/compaction.py`](../src/the_harness/runtime/compaction.py), [`src/the_harness/runtime/auto_compaction.py`](../src/the_harness/runtime/auto_compaction.py), [`src/the_harness/tui/compaction.py`](../src/the_harness/tui/compaction.py)). Summarization preserves five structured sections (active user goal & constraints, architectural decisions, modified/inspected file paths, verification status, active tasks & next steps), coordinates with stale tool-output pruning, tracks tokens/cost, persists the raw pre-compaction transcript via `SessionStore.record_compaction()`, and keeps `Session.messages` intact on non-fatal failure. |
| `P1` | **Explicit `@file` & Line-Range Mentions** | `Implemented` | Deterministically resolves `@path/to/file` and `@path/to/file:start-end` in user prompts across TUI and headless `-p`/eval flows ([`src/the_harness/prompt/file_mentions.py`](../src/the_harness/prompt/file_mentions.py)), paired with an interactive fuzzy workspace-path picker in the TUI composer ([`src/the_harness/tui/mentions.py`](../src/the_harness/tui/mentions.py)). Attaches 1-based line-numbered context blocks while enforcing sensitive-path, workspace-boundary, binary, and size-cap guardrails. |

---

## 6. Pillar 5: Safety, Permissions & Sandboxing

**User Value:** Developers can delegate real edits and shell commands confidently without risking accidental `rm -rf`, leaked `.env` secrets, or irreversible workspace damage.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Interactive Approval Prompts** | `Implemented` | Every tool call is risk-tiered (`read_only`, `write`, `execute`): workspace read-only calls auto-allow; mutating/executing calls prompt inline ([`src/the_harness/tui/approval.py`](../src/the_harness/tui/approval.py), [`src/the_harness/tui/approval_preview.py`](../src/the_harness/tui/approval_preview.py)) with pre-approval diff/new-file preview and **Allow once**, **Allow for session**, and **Deny (with optional feedback returned to model)**. Headless mode fails closed without a handler. |
| `P0` | **Permission Modes** | `Implemented` | `PermissionMode` (`plan`, `ask`, `auto_edit`, `auto`) cycled via `Shift+Tab`, displayed in the status bar, and configurable via `--permission-mode` (defaults to `auto`). |
| `P0` | **Workspace Boundary & Secret Guardrails** | `Partial` | External paths prompt (or deny in Plan mode; session Bash spill files are exempt for `Read`). Sensitive files (`.env`, `.env.*` except example/sample/template, `*.pem`, `*.key`, `~/.ssh/*`) require explicit per-call approval (no session grants) and redact approval previews ([`src/the_harness/runtime/guardrails.py`](../src/the_harness/runtime/guardrails.py)). Secrets are redacted in logs, API errors, and rendered TUI tool targets/outputs ([`src/the_harness/tui/tool_card.py`](../src/the_harness/tui/tool_card.py), [`src/the_harness/tui/tool_format.py`](../src/the_harness/tui/tool_format.py)). Still missing broader credential-store guards. |
| `P1` | **Declarative Allow / Deny Rules** | `Implemented` | `[permissions]` table in user and project `config.toml` ([`src/the_harness/runtime/permission_rules.py`](../src/the_harness/runtime/permission_rules.py)) supporting additive `allow_commands`, `deny_commands`, `allow_paths`, and `deny_paths` rules. Deny rules always override allow rules and permission modes (including `auto`, exiting with code `5` in headless mode); allow rules never weaken sensitive-path or `plan` guardrails. |
| `P1` | **Checkpoints & `/undo` (File + Turn Rollback)** | `Implemented` | `CheckpointStore` ([`src/the_harness/runtime/checkpoints.py`](../src/the_harness/runtime/checkpoints.py)) records off-workspace content-addressed pre-mutation snapshots for `Write`/`Edit` per turn so `/undo` cleanly rolls back the last checkpointed turn's edits and creations (LIFO) without touching git history. |
| `P1` | **OS-Level Command Sandboxing** | `Implemented` | Optional native wrapper (`sandbox-exec` on macOS, `bubblewrap` on Linux) for `Bash` ([`src/the_harness/tools/_sandbox.py`](../src/the_harness/tools/_sandbox.py), `[sandbox]` in [`src/the_harness/config/sandbox_loader.py`](../src/the_harness/config/sandbox_loader.py), `--sandbox`/`--no-sandbox`) restricting filesystem writes to `workspace_root`, `/tmp`, and configured `writable_paths` and disabling network by default, with explicit missing-binary error/warn handling and per-command escalation approval (fail-closed in headless mode). |

---

## 7. Pillar 6: Session Persistence & Workspace State

**User Value:** Work survives terminal closes, crashes, and context switches; developers can branch experiments without losing good threads.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Local Session Storage** | `Implemented` | Crash-safe, workspace-keyed local persistence under `~/.local/share/the-harness/sessions/<sha256(canonical_workspace_root)>/` using append-only JSONL transcripts and an atomic `index.json` ([`src/the_harness/session/storage.py`](../src/the_harness/session/storage.py), `delta.py`, `index.py`, `transcript.py`). Preserves uncompacted raw history via compaction view records. |
| `P0` | **Continue, Resume & List** | `Implemented` | Supports `th -c` / `--continue` (reopen latest session for `cwd`), `th -r` / `--resume` (interactive picker showing saved workspace sessions), and `/resume` inside an active TUI session with transcript and status-bar hydration ([`src/the_harness/tui/session_picker.py`](../src/the_harness/tui/session_picker.py), [`src/the_harness/tui/hydration.py`](../src/the_harness/tui/hydration.py)). |
| `P1` | **Session Forking & Rewind** | `Implemented` | `/fork` clones the current conversation (or an earlier turn) into a new session ID without mutating the original. `/rewind` steps back to a prior user turn, optionally rolling back file checkpoints to match ([`src/the_harness/runtime/turns.py`](../src/the_harness/runtime/turns.py), [`src/the_harness/tui/fork_rewind.py`](../src/the_harness/tui/fork_rewind.py), [`src/the_harness/tui/rewind_picker.py`](../src/the_harness/tui/rewind_picker.py)). |
| `P2` | **Transcript Export** | `Implemented` | `/export [md\|json] [path]` ([`src/the_harness/tui/export.py`](../src/the_harness/tui/export.py)) exports a clean, shareable, secret-redacted Markdown or JSON transcript atomically (mode `0600`) for bug reports, code reviews, or personal notes. |

---

## 8. Pillar 7: Extensibility, Configuration & Ecosystem Interop

**User Value:** Clean, composable customization so users can bring their own prompts, skills, subagents, and MCP servers without editing harness source code.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Layered Configuration System** | `Implemented` | Precedence implemented in [`src/the_harness/config/loader.py`](../src/the_harness/config/loader.py): **CLI flags > env vars > project config (`.harness/config.toml`) > global config (`~/.config/the-harness/config.toml`) > defaults**. Rejects embedded `api_key` fields in TOML; resolves API keys strictly from environment / `.env`. |
| `P1` | **Skills & Custom Slash Commands (Upgraded)** | `Implemented` | User-global (`~/.config/the-harness/skills/`), `.claude/skills`, and `.agents/skills` loader ([`src/the_harness/skills/loader.py`](../src/the_harness/skills/loader.py); precedence `.agents/skills` > `.claude/skills` > user-global) with `arguments`, `context: fork`, `allowed-tools`, and `model` frontmatter overrides, plus live TUI slash-command autocomplete ([`src/the_harness/tui/autocomplete.py`](../src/the_harness/tui/autocomplete.py)) and `/help`. |
| `P1` | **General-Purpose `Subagent` Tool** | `Implemented` | Standalone `Subagent` tool ([`src/the_harness/tools/subagent.py`](../src/the_harness/tools/subagent.py)) sharing the async subagent runner with `Skill.resolve()` ([`src/the_harness/skills/skill.py`](../src/the_harness/skills/skill.py)). Supports isolated in-memory history (never persisted to `SessionStore`), optional tool allowlist restriction (no nested widening), configured/catalog `model` override validation, bounded `max_turns`, shared `PermissionPolicy`, and parent cancellation propagation. |
| `P1` | **MCP (Model Context Protocol) Client** | `Implemented` | Connect to `stdio` and Streamable HTTP MCP servers declared in layered config (`[mcp.servers.<name>]`). Dynamically register discovered tools into the OpenAI tool catalog with clear namespacing (`mcp__<server>__<tool>`), enforce Pillar 5 permissions (including `allow_tools`/`deny_tools`), and handle server disconnects and teardown gracefully. |
| `P2` | **Lifecycle Hooks** | `Implemented` | Configurable shell hooks for `PreToolUse`, `PostToolUse`, `SessionStart`, and `TurnComplete` (e.g., auto-run `ruff format` after edits, custom safety gates, desktop notification when a long task completes) with JSON stdin payloads, tool-name matchers, bounded timeouts, process-group cleanup, `PreToolUse` blocking/annotations, and project-level trust boundaries. |

---

## 9. Pillar 8: Verification, Observability & Quality

**User Value:** Fast feedback on what the agent actually changed, plus reliable diagnostics when an OpenAI-compatible provider misbehaves.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Session Diff Review (`/diff`)** | `Implemented` | Running `/diff` in the TUI displays current uncommitted workspace changes (plus untracked files created during the session) as syntax-colored unified diffs with summary stats (`+added / -removed`) via [`src/the_harness/tui/session_diff.py`](../src/the_harness/tui/session_diff.py) and [`src/the_harness/tui/commands.py`](../src/the_harness/tui/commands.py). *(Per-call diff rendering also exists in [`src/the_harness/tui/diff.py`](../src/the_harness/tui/diff.py) for `Edit`/`Write` cards and approval previews.)* |
| `P1` | **Debug Logging & API Payload Redaction** | `Implemented` | `--verbose`, `--debug`, and `--log-file` with `SecretRedactionFilter` (scrubs API keys, `Bearer` tokens, and common secret patterns) are implemented in [`src/the_harness/logging.py`](../src/the_harness/logging.py), along with opt-in `--trace-file` structured JSONL `api_turn`, `api_retry`, and `tool_call` timing/usage/error logs in [`src/the_harness/runtime/telemetry.py`](../src/the_harness/runtime/telemetry.py). |
| `P1` | **Deterministic Replay / Mock Test Suite** | `Implemented` | Offline unit/mock tests under [`tests/`](../tests/) cover streaming tool-call chunk reassembly, provider errors/retries, pricing/usage, headless CLI, config layering, permissions/guardrails, `Read`, `Write`, `Edit`, `Glob`, `Grep`, `Bash`, diagnostics, skills, system prompt/instructions, logging, session projection, and TUI widgets/approvals/cancellation. Live LLM evals live under [`evals/`](../evals/). |

---

## 10. OpenAI-Compatible SDK Integration Realities

Because `the-harness` targets arbitrary OpenAI-compatible endpoints via the `openai` Python SDK (not just OpenAI's own API), MVP implementation **must** handle these recurring compatibility pitfalls:

- **Streaming `tool_calls` chunk reassembly:** Providers send partial `id`, `function.name`, and JSON `function.arguments` fragments keyed by `delta.tool_calls[i].index`. Buffer per index until the stream finishes before parsing JSON; handle providers that emit `index=0` sequentially or repeat `id`/`name`.
- **`stream_options={"include_usage": True}` fallback:** Some OpenAI-compatible servers (older vLLM/Ollama/gateways) return HTTP `400` or omit the final usage chunk. Detect/fallback cleanly without failing the turn and estimate tokens locally when usage is absent.
- **Reasoning/thinking field normalization:** Reasoning tokens appear under different fields across providers (`reasoning_content`, `reasoning`, `reasoning_details` via `model_extra`). Normalize into a single internal representation for UI rendering and preserve provider-required fields verbatim on round-trips when needed (especially for interleaved thinking + tool calls).
- **Message & role quirks:** Avoid mixing multiple mid-conversation `system` messages (some models reject non-leading system roles—merge into leading system prompt or downgrade to context user block). Normalize `content=None` vs `""` on assistant `tool_calls` messages and map `developer` vs `system` role per provider profile.
- **Tool JSON Schema compatibility:** Keep built-in tool schemas minimal and standards-compliant (avoid exotic JSON Schema keywords like `oneOf`/`patternProperties` where gateways choke). Support toggling `strict: true` per model profile rather than assuming universal support.
- **Error normalization:** Map disparate HTTP bodies and SDK exceptions (OpenRouter upstream errors, Ollama OOM/model-not-found, vLLM context-length messages, rate-limit headers) into consistent, actionable user-facing errors and retry decisions.

---

## 11. CLI Agent Backend Integration Realities

To let Claude Pro/Max and Google AI Pro/Ultra users run `the-harness` without extracting consumer OAuth tokens or installing vendor SDKs/Node runtimes, CLI agent backends spawn the user's already-authenticated official CLI as a delegated runtime subprocess. Implementations **must** respect these protocol, security, and lifecycle boundaries:

- **Delegated runtime architecture & native wire protocols:** Introduce an extensible `AgentBackend` interface beside `AgentLoop` that yields the exact same typed `AgentEvent` stream (`TurnStart`, `TextDelta`, `ReasoningDelta`, `ToolCallStart`, `ApprovalRequired`, `ToolCallResult`, `TurnUsage`, `TurnComplete`, `TurnError`), keeping TUI rendering and headless `th -p` largely backend-agnostic. Use native zero-SDK stdio adapters:
  - `claude_cli`: `claude -p --input-format stream-json --output-format stream-json --permission-prompt-tool stdio --verbose` (bidirectional NDJSON with `control_request` / `control_response`).
  - `agy_acp`: `agy acp` (official Agent Client Protocol JSON-RPC 2.0 over stdio).
  - Future CLI or ACP-compliant agents (e.g., `codex`) plug in as additional transport adapters without changing the UI layer.
- **Unified config, preflight checks & billing-safe env isolation:** Extend `[providers.<name>]` with a backend/transport discriminator (`openai_compat` | `claude_cli` | `agy_acp`), `requires_api_key = false`, and optional `command` / `args` overrides so `th --provider claude` and `th --provider agy` work alongside OpenAI-compatible profiles. Before starting a session, run binary discovery and login/status preflight checks emitting actionable guidance (`claude auth login`, `agy login`). Strip conflicting metered API-key environment variables by default (e.g., `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` when launching `claude` in subscription mode) so shell exports never silently flip subscription traffic onto metered API billing; offer an explicit `inherit_api_key_env = true` opt-in for users who intentionally want API billing.
- **Permission bridging & trust boundary:** Map `the-harness`'s 4 modes (`plan`, `ask`, `auto_edit`, `auto`) onto each CLI's flags and approval callbacks (`claude` `can_use_tool`, `agy acp` `session/request_permission`), routing gated requests through `PermissionPolicy` (applying workspace-boundary and sensitive-file checks whenever target paths are inspectable) and the inline TUI `ApprovalPrompt`. Headless mode fails closed when approval is required unless `--permission-mode auto` is set. *Trust boundary:* tools the underlying CLI auto-allows internally without consulting the host cannot be intercepted by `the-harness`.
- **Subprocess lifecycle, cancellation & session continuity:** Keep one persistent stdio subprocess per active TUI session launched with `start_new_session=True`. On `Esc` / `Ctrl+C`, send the backend's cooperative cancel/interrupt signal (e.g., ACP `session/cancel`) with bounded timeout fallback to process-group termination, leaving zero orphaned child processes on exit or crash. Persist each CLI's native `session_id` / `conversation_id` inside `the-harness`'s `Session` metadata so `th -c`, `th -r`, and `/resume` reconnect natively (`claude --resume <id>`, ACP `session/load`). Switching between API-key and CLI-agent backends requires `/clear` or `/fork` (no blind mid-thread transcript hot-swap).
- **Offline verification & live evals:** Ship deterministic fake stdio subprocess fixtures under `tests/` covering NDJSON/JSON-RPC streaming, permission round-trips, cancellation/teardown, env-var sanitization, and missing-binary/auth errors. Keep live CLI-backend evals under `evals/` (`pytest.mark.eval`) and auto-skip them when the local binary or subscription login is absent.

### Subscription Telemetry & Capability Boundaries

| Surface | Ownership | Behavior with CLI Agent Backends |
| :--- | :--- | :--- |
| Textual TUI rendering, headless `-p` (`text`/`json`/`stream-json`, exit codes) | **Harness-Owned** | Consumes adapted `AgentEvent` streams unchanged. |
| `Esc`/`Ctrl+C` cancellation & process teardown | **Harness-Owned** | Cooperative cancel signal with bounded process-group cleanup. |
| Bridged `ApprovalPrompt` & `PermissionMode` | **Harness-Owned** | Intercepts host-consulted callbacks via `PermissionPolicy`; CLI-internal auto-allows bypass host. |
| Git-based `/diff` & local session index/listing | **Harness-Owned** | Inspects workspace git state and indexes native CLI session/conversation IDs. |
| Internal turn loop, retries & built-in tools (`Read`/`Edit`/`Write`/`Bash`/search) | **Delegated to CLI** | Executed natively inside `claude` / `agy`; `the-harness` renders streamed tool events. |
| Context pruning, `/compact`, native `AGENTS.md`/`CLAUDE.md`, skills & MCP | **Delegated to CLI** | Managed by the underlying CLI's own context and extension mechanisms. |
| Per-token USD cost tracking & `--max-budget-usd` | **Gracefully Degraded / N/A** | Display subscription/quota or CLI-reported token info instead of fake USD cost; warn and skip `--max-budget-usd`. |
| Harness-local stale-read snapshots, passive LSP diagnostics & per-turn checkpoints | **Gracefully Degraded / N/A** | Not populated for delegated CLI tool calls; rely on the CLI's guards and git/`/diff`. |

---

## 12. Feature Parity Matrix

Legend: `✓` Native / mature · `◐` Partial / basic / plugin-dependent · `✗` Absent or out of scope

| Capability | `claude` | `codex` | `opencode` | `pi` | `maki` | `agy` | `the-harness` (Now) | `the-harness` (MVP Target) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Interactive streaming TUI | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Headless `-p` / piped JSON mode | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` (`P0`) |
| Multi-provider OpenAI-compat API keys | `◐` | `◐` | `✓` | `✓` | `✓` | `◐` | `◐` | `✓` (`P0`) |
| Local CLI / subscription agent backends | `✗` | `✗` | `✓` | `✗` | `✗` | `✗` | `✓` | `✓` (`P1`) |
| Cost & token usage tracking | `✓` | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` (`P0`) |
| Surgical `Edit` / patch tool | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| `Glob` + `Grep` (`rg`) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Paginated / line-numbered `Read` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Streaming `Bash` + timeout | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| `AGENTS.md` / `CLAUDE.md` discovery | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Context budget + `/compact` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Interactive permissions & modes | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Session persistence (`-c` / `-r`) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Layered config file (TOML) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| `/diff` review in TUI | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` | `✓` (`P0`) |
| Prompt queuing / mid-turn steering | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` (`P1`) |
| Checkpoints / `/undo` | `✓` | `◐` | `✓` | `◐` | `◐` | `✓` | `✓` | `✓` (`P1`) |
| OS command sandbox (`sandbox-exec`/`bwrap`) | `✓` | `✓` | `✗` | `✗` | `◐` | `✓` | `✓` | `✓` (`P1`) |
| Skills / custom slash commands | `✓` | `◐` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` (`P1`) |
| General `Subagent` tool | `✓` | `◐` | `✓` | `◐` | `✓` | `✓` | `✓` | `✓` (`P1`) |
| MCP client (`stdio` / HTTP) | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` | `✓` (`P1`) |
| Standard stdio LSP diagnostics | `◐` | `✗` | `✓` | `✗` | `◐` | `✓` | `✓` | `✓` (`P1`) |
| Lifecycle hooks | `✓` | `◐` | `◐` | `◐` | `✗` | `✓` | `✓` | `✓` (`P2`) |
| Image / multimodal input | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✓` (`P2`) |

*(Note: Parity indicators reflect typical public CLI/TUI capabilities as of this specification and serve as directional product benchmarks rather than strict feature audits.)*

---

## 13. Phased MVP Delivery Roadmap

### Phase 1 — Daily-Driver Core (`P0` Foundation)
**Exit Criterion:** A developer can open `th` in any repo, have a multi-turn streaming conversation, inspect and patch code safely, obey `AGENTS.md`, and interrupt cleanly.
- [x] Streaming agent loop with tool-call chunk reassembly, retries/backoff, token/cost accounting, and interactive `finish_reason="length"` continuation prompt.
- [x] Layered config (`config.toml` + env API keys) + multi-provider OpenAI-compatible registry with cached `models.dev` v2 catalog metadata (`Partial`: 4 built-in provider profiles; custom providers via TOML/`--base-url`).
- [x] `Edit` (surgical search/replace), `Glob`, `Grep` (`rg` + fallback), upgraded line-numbered/paginated `Read`, stale-read-guarded `Write`, and upgraded streaming `Bash`.
- [x] Dynamic system prompt + hierarchical `AGENTS.md` / `CLAUDE.md` loading.
- [x] Interactive multi-turn TUI (scrollable log, sticky composer, status bar, Markdown/diff rendering, `Esc`/`Ctrl+C` cancellation) + upgraded headless `-p` flags.
- [x] Interactive approval prompts, permission modes (`Plan`, `Ask`, `Auto-Edit`, `Auto`), and workspace/secret guardrails including TUI tool-output redaction (`Partial`: broader credential-store guards remaining).

### Phase 2 — Context, Persistence & Safety (`P0`/`P1`)
**Exit Criterion:** Long multi-hour tasks survive context limits, restarts, and bad turns without losing work.
- [x] Local session storage (append-only JSONL + atomic index) with `th -c`, `th -r`, and `/resume`.
- [x] Context utilization meter in status bar, automatic stale-output pruning, and manual/auto `/compact`.
- [x] Per-turn file checkpoints and `/undo` rollback.
- [x] Declarative allow/deny command and path rules.
- [x] Composer ergonomics: multi-line input, slash-command autocomplete (`/clear`, `/compact`, `/cost`, `/diff`, `/exit`, `/help`, `/model`, `/reasoning`, `/resume`, `/undo`, skills), persistent history, `@file[:line-range]` mentions, and `!command` inline shell.
- [x] `/diff` viewer and `/model` runtime switcher + reasoning-effort control (with interactive pickers).

### Phase 3 — Ecosystem & Power-User Parity (`P1`/`P2`)
**Exit Criterion:** Full parity with leading terminal coding harnesses for extensibility, isolation, and throughput.
- [x] General-purpose `Subagent` tool (generalized from forked skills) and upgraded skill discovery (user-global skills, `.claude/skills`, `.agents/skills`, `allowed-tools`, `model`).
- [x] Parallel execution for read-only and disjoint write/edit tool calls, doom-loop detection, and prompt caching hints.
- [x] MCP client (`stdio` + Streamable HTTP) with dynamic namespaced tool registration.
- [x] Standard stdio JSON-RPC LSP integration (`python`, `typescript`, `rust`, `go`, `clangd`, custom `[lsp.servers.<name>]`).
- [x] OS-level command sandboxing (`sandbox-exec` / `bubblewrap`).
- [x] Extensible CLI agent backend (`AgentBackend`) with unified `--provider` transport profiles (`agy_acp` via `agy acp`), bridged interactive permissions, billing-safe env-var stripping, persistent subprocess lifecycle with native session ID resume, subscription telemetry, and fake-subprocess replay tests (`claude_cli` deferred).
- [x] Multimodal image input (`@image.png`, `Ctrl+V` clipboard paste, pasted local paths, `Read` image handling, MIME/size caps, and text-only model warnings).
- [x] Background shell tasks, `Todo` tool, prompt queuing/steering, `/fork` & `/rewind`, basic redacted `--debug` logging, `--trace-file` structured JSONL telemetry, lifecycle hooks, and transcript `/export`.

---

## 14. Explicit Non-Goals for MVP

To protect shipping velocity and keep `the-harness` lightweight and hackable, the following are **explicitly out of scope** for MVP:

- **In-harness OAuth / consumer token extraction** — `the-harness` never implements embedded OAuth login flows or scrapes/replays consumer subscription tokens against private APIs. API-key endpoints use environment / `.env` keys, and subscription-plan users (Claude Pro/Max, Google AI Pro/Ultra) are supported exclusively via Phase 3 local CLI agent backends (`claude`, `agy`) driving already-authenticated official CLIs over documented stdio protocols.
- **IDE extensions, GUI, or web frontends** — Terminal UI and headless CLI only.
- **Cloud session sync, hosted accounts, or telemetry** — 100% local state and zero background phone-home.
- **Multi-agent git-worktree swarms or orchestration dashboards** — Single-session primary loop plus bounded forked `Subagent` delegation only.
- **Vector databases / embedding RAG indexing** — Proven `Glob` + `ripgrep` + `LSP` search outperforms brittle local indexes for MVP coding workflows.
