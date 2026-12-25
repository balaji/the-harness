# `the-harness` — Bare-Minimum (MVP) Feature Specification

> **Role:** Product Owner Specification (v1.0 Parity Baseline)
> **Scope:** Minimum viable feature set to bring `the-harness` from a single-shot Python script to daily-driver TUI parity with modern terminal coding harnesses.
> **Runtime Constraint:** Python (`>=3.14`), user-supplied API keys, and OpenAI-compatible endpoints accessed via the `openai` Python SDK.
> **Reference Parity Targets:** `claude` (Claude Code), `codex` (OpenAI Codex CLI), `opencode`, `pi`, `maki`, `agy`.

---

## 1. Product Overview & Legend

`the-harness` already has a clean toy agent loop (`th -p "<prompt>"`), basic file/shell tools, a Claude-style `SKILL.md` loader with forked subagent execution, and a prototype LSP client. To reach credible TUI parity while staying lean and API-key driven, this specification defines the **bare-minimum feature set** organized into **8 product pillars**.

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
| **1. Interactive TUI & CLI Ergonomics** | `Partial` / `Missing` | Single-shot `th -p "<prompt>"` via `argparse` ([`src/the_harness/__init__.py`](../src/the_harness/__init__.py)). No interactive TUI, streaming, Markdown rendering, or graceful cancellation. |
| **2. Agent Loop, Providers & Model Runtime** | `Partial` | Synchronous `OpenAI(api_key=..., base_url=..., timeout=120)` calling `client.chat.completions.create(...)` non-streaming ([`src/the_harness/app.py`](../src/the_harness/app.py)). Hardcoded OpenRouter env defaults (`OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`), `max_turns=30`, sequential tool dispatch, no retries, no usage/cost tracking. |
| **3. Core Coding Toolset** | `Partial` | Has `Read`, `Write`, `Bash`, `Skill`, and prototype `LSP` ([`src/the_harness/tools/`](../src/the_harness/tools/)). Missing surgical `Edit`, `Glob`, `Grep`, paginated/line-numbered `Read`, stale-read protection, and streaming `Bash`. |
| **4. Context Engineering & Memory** | `Missing` | No dynamic system prompt, no `AGENTS.md`/`CLAUDE.md` discovery (even though [`AGENTS.md`](../AGENTS.md) exists in the repo root), no token budgeting, no pruning, no compaction. |
| **5. Safety, Permissions & Sandboxing** | `Missing` | Tools execute immediately without confirmation, permission modes, workspace boundary enforcement, secret guards, undo checkpoints, or OS sandboxing. |
| **6. Session Persistence & State** | `Missing` | Conversation `messages` live only in memory for one CLI invocation. No storage, continue, resume, fork, or export. |
| **7. Extensibility & Configuration** | `Partial` | `.claude/skills/<name>/SKILL.md` discovery with YAML frontmatter (`name`, `description`, `arguments`, `context: fork`), leading slash-command parsing, and synchronous forked subagents ([`src/the_harness/skills/skill.py`](../src/the_harness/skills/skill.py), [`src/the_harness/prompt/parser.py`](../src/the_harness/prompt/parser.py), [`src/the_harness/utils/skill_utils.py`](../src/the_harness/utils/skill_utils.py)). No layered config, general `Subagent` tool, MCP client, or hooks. |
| **8. Verification, Observability & Quality** | `Partial` | Unit tests exist under [`tests/`](../tests/), but no `/diff` viewer, structured debug logging, or streaming/provider replay tests. |

> **Alignment with [`README.md`](../README.md):** The six existing milestones (*Multi-Turn Loops & CLI Ergonomics*, *Tools*, *Context Management*, *Safety & Permissions*, *Persistence*, *Verification*) map cleanly onto Pillars 1–8 below, with Provider Runtime and Extensibility separated out for clearer product ownership.

---

## 2. Pillar 1: Interactive TUI & CLI Ergonomics

**User Value:** Developers can stay in a single responsive terminal session—watching reasoning and edits stream live, interrupting mistakes immediately, or piping prompts cleanly in scripts.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Interactive Multi-Turn TUI** | `Missing` | Launching `th` with no `-p` opens a persistent terminal UI with: (1) scrollable conversation pane, (2) sticky multi-line input composer, (3) live status bar showing active model, provider, `cwd`, git branch, context usage (`tokens` / `%`), estimated session cost, and permission mode. |
| `P0` | **Streaming Output & Rich Rendering** | `Missing` | Assistant text streams token-by-token (`stream=True`) with live Markdown rendering and syntax-highlighted code blocks. Reasoning/thinking tokens render in a distinct, collapsible block instead of polluting final prose. |
| `P0` | **Structured Tool Execution Display** | `Missing` | Each tool call displays a compact header (tool name + target path or command), a live running indicator/elapsed time, colored unified diffs for file writes/edits, and collapsible output blocks for long results. |
| `P0` | **Graceful Cancellation (`Esc` / `Ctrl+C`)** | `Missing` | Pressing `Esc` or `Ctrl+C` mid-turn cancels the active HTTP stream and terminates any running subprocess cleanly, leaving the conversation valid for the next prompt. Double `Ctrl+C` exits the app without tracebacks or orphaned child processes. |
| `P0` | **Headless / Non-Interactive & Piped Mode** | `Partial` | Upgrade `th -p` ([`src/the_harness/__init__.py`](../src/the_harness/__init__.py)) to accept stdin piping (`cat diff.txt \| th -p "review"`), `--output-format text\|json\|stream-json`, `--max-turns`, `--max-budget-usd`, and deterministic non-zero exit codes on API/tool/budget failure for CI and shell automation. |
| `P1` | **Composer Ergonomics** | `Missing` | Multi-line editing (`Shift+Enter`/`Alt+Enter`), persistent prompt history (up/down arrows across sessions), slash-command autocomplete (`/help`, `/clear`, `/compact`, `/model`, `/resume`, `/diff`, `/undo`, `/cost`, `/exit`), `@file` fuzzy path picker, and `!command` inline shell execution (optionally attaching output to context). |
| `P1` | **Prompt Queuing / Mid-Turn Steering** | `Missing` | Users can type and queue a follow-up prompt or steering correction while the agent is mid-turn, injected at the next safe turn boundary (parity with `pi`, `claude`, `opencode`). |
| `P2` | **Image / Multimodal Input** | `Missing` | Attach local image paths or pasted clipboard images as base64 image content blocks when the active model declares vision support; show a clear warning if the model is text-only. |

---

## 3. Pillar 2: Agent Loop, Providers & Model Runtime

**User Value:** Reliable, cost-transparent agent execution across any API-key-backed OpenAI-compatible provider—local or hosted—without brittle hangs or surprise bills.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Multi-Provider OpenAI-Compatible Registry** | `Partial` | Currently hardcoded to OpenRouter env vars in [`src/the_harness/app.py`](../src/the_harness/app.py). Replace with named provider profiles (OpenRouter, OpenAI, Gemini OpenAI-compat, Ollama, vLLM, LM Studio, DeepSeek, Fireworks, Groq, custom `base_url`) mapped to env-var API keys, plus per-model metadata: context window size, tool-calling flag, vision flag, reasoning support, and input/output/cache pricing. |
| `P0` | **Resilient Turn Loop & Retries** | `Partial` | Basic loop and invalid-JSON handling exist ([`src/the_harness/app.py`](../src/the_harness/app.py)). Add exponential backoff with jitter on `429`, `5xx`, and transient network/timeout errors; surface tool schema/argument errors back to the model so it can self-correct; handle empty `choices` and `finish_reason="length"` gracefully (offer continuation instead of dropping content). |
| `P0` | **Token Usage & Cost Accounting** | `Missing` | Capture per-turn and cumulative input, output, and cached token counts (via `stream_options={"include_usage": True}` with safe fallback when unsupported). Compute estimated USD cost from model metadata and display in the status bar and `/cost`. |
| `P0` | **Runtime Model & Reasoning Controls** | `Missing` | Support CLI `--model` / `--provider` flags and an in-session `/model` switcher that preserves conversation history. Expose a reasoning-effort toggle (`off` / `low` / `medium` / `high`) mapped to `reasoning_effort` or provider-specific `extra_body`. |
| `P1` | **Parallel Safe Tool Execution** | `Missing` | Currently strictly sequential in `run_agent()`. When the model emits multiple tool calls in a single turn, run concurrent read-only calls (`Read`, `Glob`, `Grep`, `LSP`) in parallel while serializing mutating calls (`Edit`, `Write`, `Bash`) and preserving tool-call response order. |
| `P1` | **Prompt Caching Support** | `Missing` | Emit provider-compatible cache control hints where supported (e.g., Anthropic-via-OpenRouter cache breakpoints on system prompts and stable history prefixes) and report cache hit ratio in usage telemetry. |
| `P1` | **Loop & Doom-Loop Safeguards** | `Partial` | Replace hardcoded `max_turns=30` returning `None` with a configurable turn limit that pauses with an interactive *Continue?* prompt in TUI mode. Detect repeated identical failing tool calls (e.g., 3 consecutive identical errors) and pause for user guidance. |

---

## 4. Pillar 3: Core Coding Toolset

**User Value:** Fast, token-efficient codebase navigation and surgical editing—avoiding full-file overwrites and blind shell hacks.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **`Edit` (Surgical Patching)** | `Missing` | *Critical gap.* Targeted search-and-replace (`file_path`, `old_string`, `new_string`, optional `replace_all`) enforcing unique match when `replace_all=false` and returning actionable mismatch errors, **or** unified-diff `apply_patch` mode. Must return a unified diff of the change and notify LSP if active. |
| `P0` | **`Read` (Upgraded)** | `Partial` | [`src/the_harness/tools/read.py`](../src/the_harness/tools/read.py) reads raw bytes capped at `MAX_READ_BYTES = 1_000_000` and `MAX_OUTPUT_CHARS = 20_000` ([`src/the_harness/utils/string_utils.py`](../src/the_harness/utils/string_utils.py)). Add 1-based line numbers, `offset` and `limit` pagination, binary file detection (skip dumping garbage), image handling for vision models, and directory listing fallback. |
| `P0` | **`Write` (Upgraded)** | `Partial` | [`src/the_harness/tools/write.py`](../src/the_harness/tools/write.py) creates parent directories and notifies LSP, but overwrites unconditionally. Add stale-read protection (reject/warn if file changed on disk since last `Read`), emit a unified diff against previous contents, and preserve file permissions. |
| `P0` | **`Glob` (Fast File Discovery)** | `Missing` | *Critical gap.* Match glob patterns relative to `cwd` or explicit `path`, sorted by modification time (newest first), respecting `.gitignore` and excluding noisy dirs (`.git`, `node_modules`, `.venv`, `__pycache__`) with capped result counts. |
| `P0` | **`Grep` (Fast Content Search)** | `Missing` | *Critical gap.* Regex/literal search backed by `ripgrep` (`rg`) with a pure-Python fallback when `rg` is absent. Support `path`, `glob`, `type`, context lines (`-C`), `files_with_matches` / `count` / `content` modes, case sensitivity toggle, and bounded output. |
| `P0` | **`Bash` (Upgraded Shell Tool)** | `Partial` | [`src/the_harness/tools/bash.py`](../src/the_harness/tools/bash.py) already uses `start_new_session=True`, 60s timeout, process-group `SIGKILL`, and head+tail truncation. Upgrade with: live stdout/stderr streaming to TUI, working-directory continuity (or explicit `cwd` parameter), configurable timeout, and spilling truncated output to a temp file whose path is returned so the model can inspect the full log. |
| `P1` | **Background Shell Tasks** | `Missing` | Start long-running commands (dev servers, watchers, large test suites) asynchronously without blocking the agent loop; expose tools/commands to list status, read incremental logs, and terminate by task ID. |
| `P1` | **`Todo` / Plan State Tool** | `Missing` | Structured in-session task checklist tool (`pending` / `in_progress` / `done`) rendered live in the TUI and preserved verbatim across conversation compaction. |
| `P1` | **`LSP` (Standard Stdio Servers)** | `Partial` | [`src/the_harness/tools/lsp.py`](../src/the_harness/tools/lsp.py) and [`src/the_harness/lsp/lsp_client.py`](../src/the_harness/lsp/lsp_client.py) support `goToDefinition`, `findReferences`, and passive `<new-diagnostics>` injection, but require the `CODECRAFTERS_LSP_URL` HTTP adapter. Generalize to spawn/manage standard local stdio JSON-RPC LSP servers (`pyright`, `typescript-language-server`, `rust-analyzer`, `gopls`), add `hover` and `documentSymbol`, and gracefully disable when no server binary is installed. |
| `P2` | **`WebFetch` / `WebSearch`** | `Missing` | Read-only URL fetch converting HTML to clean Markdown (with size cap, timeout, and permission check) and an optional pluggable web-search tool (no forced vendor lock-in). |

---

## 5. Pillar 4: Context Engineering & Memory Management

**User Value:** The agent stays sharp on long refactors, obeys repo conventions automatically, and never crashes into context-window limits.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Dynamic System Prompt** | `Missing` | Assemble the system prompt at session start (and update dynamic sections cleanly) with OS, shell, `cwd`, git branch/clean-status summary, available tools, concise coding discipline, and safety/verification instructions. Keep the static prefix stable for prompt caching. |
| `P0` | **Instruction File Discovery (`AGENTS.md` / `CLAUDE.md`)** | `Missing` | Hierarchically discover and inject user-global (`~/.config/the-harness/AGENTS.md`) and project/nested subdirectory `AGENTS.md` files (with `CLAUDE.md` compatibility fallback). Note: [`AGENTS.md`](../AGENTS.md) already exists in this repo and is currently ignored by the agent loop. |
| `P0` | **Context Budget Tracking & Pruning** | `Missing` | Track live token utilization against the active model's context window (with a configurable safety reserve). Before hitting the compaction threshold, automatically prune/stub bulky outputs from stale tool calls (e.g., old full-file reads or test logs) while keeping recent turns intact. |
| `P0` | **Conversation Compaction (`/compact` + Auto-Compact)** | `Missing` | Support manual `/compact [focus]` and automatic compaction near context limit (e.g., ~85–90% capacity). Summarization must preserve: active user goal, architectural decisions, modified/inspected file paths, verification status, and active todo items. Keep the raw pre-compaction transcript in session storage. |
| `P1` | **Explicit `@file` & Line-Range Mentions** | `Missing` | Deterministically resolve `@path/to/file` and `@path/to/file:10-80` in user prompts and attach their contents as structured context blocks with line numbers (respecting secret guardrails and size limits). |

---

## 6. Pillar 5: Safety, Permissions & Sandboxing

**User Value:** Developers can delegate real edits and shell commands confidently without risking accidental `rm -rf`, leaked `.env` secrets, or irreversible workspace damage.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Interactive Approval Prompts** | `Missing` | Risk-tier every tool call: read-only operations (`Read`, `Glob`, `Grep`, `LSP`) auto-allow inside workspace; mutating/executing calls (`Edit`, `Write`, `Bash`) prompt with **Allow once**, **Allow for session**, and **Deny (with optional feedback returned to model)**. |
| `P0` | **Permission Modes** | `Missing` | Cycle modes rapidly (e.g., `Shift+Tab`) and display active mode in the status bar: **Plan / Read-Only** (no writes/mutating commands), **Default (Ask)**, **Auto-Edit** (auto-approve workspace file edits, prompt on bash), and **Full-Auto / YOLO** (explicit CLI flag only, never default). |
| `P0` | **Workspace Boundary & Secret Guardrails** | `Missing` | Confine file writes/edits to the workspace root by default (prompting for external paths). Guard sensitive files (`.env*`, `*.pem`, `*.key`, `~/.ssh`, credential stores) from accidental reads/writes and ensure secret values are redacted from TUI output and logs. |
| `P1` | **Declarative Allow / Deny Rules** | `Missing` | Support glob and command-prefix allow/deny lists in both global and project config (e.g., auto-allow `pytest`, `ruff`, `git status`, `git diff`; hard-deny `rm -rf /`, `git push --force`). Deny rules always override allow rules and permission modes. |
| `P1` | **Checkpoints & `/undo` (File + Turn Rollback)** | `Missing` | Snapshot touched files before each mutating turn (e.g., lightweight shadow git index or content-addressed per-turn backups) so `/undo` cleanly reverts the last turn's edits without clobbering the user's own git history. |
| `P1` | **OS-Level Command Sandboxing** | `Missing` | Optional native wrapper (`sandbox-exec` on macOS, `bubblewrap` on Linux) for `Bash` restricting filesystem writes to workspace + `/tmp` and disabling network by default, with explicit per-command escalation prompt when needed. |

---

## 7. Pillar 6: Session Persistence & Workspace State

**User Value:** Work survives terminal closes, crashes, and context switches; developers can branch experiments without losing good threads.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Local Session Storage** | `Missing` | Persist sessions under `~/.local/share/the-harness/sessions/` (append-only JSONL or SQLite) keyed by canonical workspace path. Store messages, tool calls/results, model/provider metadata, timestamps, compaction markers, and cumulative token/cost totals. |
| `P0` | **Continue, Resume & List** | `Missing` | Support `th -c` / `--continue` (reopen latest session for `cwd`), `th -r` / `--resume` (interactive picker showing title/first prompt, updated time, turn count, and cost), and `/resume` inside an active TUI session. |
| `P1` | **Session Forking & Rewind** | `Missing` | `/fork` clones the current conversation (or an earlier turn) into a new session ID without mutating the original. `/rewind` steps back to a prior user turn, optionally rolling back file checkpoints to match. |
| `P2` | **Transcript Export** | `Missing` | `/export [md\|json] [path]` exports a clean, shareable transcript (with secret redaction) for bug reports, code reviews, or personal notes. |

---

## 8. Pillar 7: Extensibility, Configuration & Ecosystem Interop

**User Value:** Clean, composable customization so users can bring their own prompts, skills, subagents, and MCP servers without editing harness source code.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Layered Configuration System** | `Missing` | Predictable config precedence: **CLI flags > env vars > project config (`.harness/config.toml`) > global config (`~/.config/the-harness/config.toml`) > defaults**. API keys are read strictly from environment / `.env`—never written to or echoed from config files. |
| `P1` | **Skills & Custom Slash Commands (Upgraded)** | `Partial` | Extend existing `.claude/skills` loader ([`src/the_harness/utils/skill_utils.py`](../src/the_harness/utils/skill_utils.py)) to also scan `.agents/skills` and user-global skills (`~/.config/the-harness/skills/`). Add optional `allowed-tools` and `model` frontmatter overrides, plus live TUI slash-command autocomplete. |
| `P1` | **General-Purpose `Subagent` Tool** | `Partial` | Forked execution already works inside `Skill._run_subagent()` ([`src/the_harness/skills/skill.py`](../src/the_harness/skills/skill.py)). Generalize into a first-class `Subagent` / `Task` tool supporting an explicit task prompt, isolated message history, optional read-only tool allowlist, and cheaper/faster model profile override. |
| `P1` | **MCP (Model Context Protocol) Client** | `Missing` | Connect to `stdio` and Streamable HTTP MCP servers declared in layered config. Dynamically register discovered tools into the OpenAI tool catalog with clear namespacing (`mcp__<server>__<tool>`), enforce Pillar 5 permissions, and handle server disconnects gracefully. |
| `P2` | **Lifecycle Hooks** | `Missing` | Configurable shell hooks for `PreToolUse`, `PostToolUse`, `SessionStart`, and `TurnComplete` (e.g., auto-run `ruff format` after edits, custom safety gates, desktop notification when a long task completes). |

---

## 9. Pillar 8: Verification, Observability & Quality

**User Value:** Fast feedback on what the agent actually changed, plus reliable diagnostics when an OpenAI-compatible provider misbehaves.

| Priority | Feature | Status | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `P0` | **Session Diff Review (`/diff`)** | `Missing` | Running `/diff` in the TUI displays current uncommitted workspace changes (plus untracked files created during the session) as syntax-colored unified diffs with summary stats (`+added / -removed`). |
| `P1` | **Debug Logging & API Payload Redaction** | `Missing` | `--debug` writes structured JSONL logs capturing request/response metadata, latencies, retries, finish reasons, and tool timings. `Authorization` headers, API keys, and detected secret patterns are always scrubbed. |
| `P1` | **Deterministic Replay / Mock Test Suite** | `Partial` | [`tests/`](../tests/) covers current tools, dispatch, diagnostics, messages, slash commands, and skills. Expand with offline mock/replay tests for streaming tool-call chunk reassembly, provider quirks, `Edit` patching edge cases, compaction, and permission rule evaluation. |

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

## 11. Feature Parity Matrix

Legend: `✓` Native / mature · `◐` Partial / basic / plugin-dependent · `✗` Absent or out of scope

| Capability | `claude` | `codex` | `opencode` | `pi` | `maki` | `agy` | `the-harness` (Now) | `the-harness` (MVP Target) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Interactive streaming TUI | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Headless `-p` / piped JSON mode | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `◐` | `✓` (`P0`) |
| Multi-provider OpenAI-compat API keys | `◐` | `◐` | `✓` | `✓` | `✓` | `◐` | `◐` | `✓` (`P0`) |
| Cost & token usage tracking | `✓` | `✓` | `✓` | `✓` | `✓` | `◐` | `✗` | `✓` (`P0`) |
| Surgical `Edit` / patch tool | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| `Glob` + `Grep` (`rg`) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Paginated / line-numbered `Read` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` (`P0`) |
| Streaming `Bash` + timeout | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` (`P0`) |
| `AGENTS.md` / `CLAUDE.md` discovery | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Context budget + `/compact` | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Interactive permissions & modes | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Session persistence (`-c` / `-r`) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Layered config file (TOML) | `✓` | `✓` | `✓` | `✓` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| `/diff` review in TUI | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✗` | `✓` (`P0`) |
| Prompt queuing / mid-turn steering | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✗` | `✓` (`P1`) |
| Checkpoints / `/undo` | `✓` | `◐` | `✓` | `◐` | `◐` | `✓` | `✗` | `✓` (`P1`) |
| OS command sandbox (`sandbox-exec`/`bwrap`) | `✓` | `✓` | `✗` | `✗` | `◐` | `✓` | `✗` | `✓` (`P1`) |
| Skills / custom slash commands | `✓` | `◐` | `✓` | `✓` | `◐` | `✓` | `◐` | `✓` (`P1`) |
| General `Subagent` tool | `✓` | `◐` | `✓` | `◐` | `✓` | `✓` | `◐` | `✓` (`P1`) |
| MCP client (`stdio` / HTTP) | `✓` | `✓` | `✓` | `◐` | `✓` | `✓` | `✗` | `✓` (`P1`) |
| Standard stdio LSP diagnostics | `◐` | `✗` | `✓` | `✗` | `◐` | `✓` | `◐` | `✓` (`P1`) |
| Lifecycle hooks | `✓` | `◐` | `◐` | `◐` | `✗` | `✓` | `✗` | `✓` (`P2`) |
| Image / multimodal input | `✓` | `✓` | `✓` | `✓` | `◐` | `✓` | `✗` | `✓` (`P2`) |

*(Note: Parity indicators reflect typical public CLI/TUI capabilities as of this specification and serve as directional product benchmarks rather than strict feature audits.)*

---

## 12. Phased MVP Delivery Roadmap

### Phase 1 — Daily-Driver Core (`P0` Foundation)
**Exit Criterion:** A developer can open `th` in any repo, have a multi-turn streaming conversation, inspect and patch code safely, obey `AGENTS.md`, and interrupt cleanly.
- Streaming agent loop with tool-call chunk reassembly, retries/backoff, and token/cost accounting.
- Layered config (`config.toml` + env API keys) + multi-provider OpenAI-compatible registry.
- `Edit` (surgical search/replace or patch), `Glob`, `Grep` (`rg` + fallback), upgraded line-numbered/paginated `Read`, stale-read-guarded `Write`, and upgraded `Bash`.
- Dynamic system prompt + hierarchical `AGENTS.md` / `CLAUDE.md` loading.
- Interactive multi-turn TUI (scrollable log, sticky composer, status bar, Markdown/diff rendering, `Esc`/`Ctrl+C` cancellation) + upgraded headless `-p` flags.
- Interactive approval prompts, permission modes (`Plan`, `Ask`, `Auto-Edit`, explicit `Full-Auto`), and workspace/secret guardrails.

### Phase 2 — Context, Persistence & Safety (`P0`/`P1`)
**Exit Criterion:** Long multi-hour tasks survive context limits, restarts, and bad turns without losing work.
- Local session storage (JSONL/SQLite) with `th -c`, `th -r`, and `/resume`.
- Context utilization meter, automatic stale-output pruning, and manual/auto `/compact`.
- Per-turn file checkpoints and `/undo` rollback.
- Declarative allow/deny command and path rules.
- Composer ergonomics: multi-line input, history, slash-command autocomplete, `@file[:line-range]` mentions, and `!command` inline shell.
- `/diff` viewer and `/model` runtime switcher + reasoning-effort control.

### Phase 3 — Ecosystem & Power-User Parity (`P1`/`P2`)
**Exit Criterion:** Full parity with leading terminal coding harnesses for extensibility, isolation, and throughput.
- General-purpose `Subagent` tool (generalized from forked skills) and upgraded skill discovery (`.agents/skills`, global skills, `allowed-tools`, `model`).
- Parallel execution for read-only tool calls and doom-loop detection.
- MCP client (`stdio` + Streamable HTTP) with dynamic namespaced tool registration.
- Standard stdio JSON-RPC LSP integration (`pyright`, `tsserver`, `rust-analyzer`, `gopls`) replacing `CODECRAFTERS_LSP_URL`-only coupling.
- OS-level command sandboxing (`sandbox-exec` / `bubblewrap`).
- Background shell tasks, `Todo` tool, prompt queuing/steering, `/fork` & `/rewind`, `--debug` redacted logs, lifecycle hooks, transcript `/export`, and multimodal image input.

---

## 13. Explicit Non-Goals for MVP

To protect shipping velocity and keep `the-harness` lightweight and hackable, the following are **explicitly out of scope** for MVP:

- **OAuth / subscription login flows** — API keys via environment / `.env` and OpenAI-compatible endpoints only.
- **IDE extensions, GUI, or web frontends** — Terminal UI and headless CLI only.
- **Cloud session sync, hosted accounts, or telemetry** — 100% local state and zero background phone-home.
- **Multi-agent git-worktree swarms or orchestration dashboards** — Single-session primary loop plus bounded forked `Subagent` delegation only.
- **Vector databases / embedding RAG indexing** — Proven `Glob` + `ripgrep` + `LSP` search outperforms brittle local indexes for MVP coding workflows.
