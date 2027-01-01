# 0010. Standardize Hooks and MCP on `hooks.json` and `mcp_config.json` with Workspace Trust

- **Status:** Accepted
- **Date:** 2027-01-01

## Context

`the-harness` previously parsed lifecycle hooks (`[[hooks.<Event>]]`) and MCP servers (`[mcp.servers.<name>]`) solely from TOML `config.toml` files, while repositories shared with Antigravity placed hooks in `.agents/hooks.json` and bundled skills, rules, hooks, and MCP servers under `.agents/plugins/<name>/`. Maintaining both TOML and JSON schemas for the same concepts created configuration drift and friction. At the same time, project-level executable configs (hooks and stdio MCP servers) committed in cloned repositories must not execute silently without user consent.

## Possible Approaches

- **Option A — Support both TOML (`config.toml`) and JSON (`hooks.json`/`mcp_config.json`) in parallel** — Preserves backward compatibility, but leaves two competing formats, divergent field names, and split trust rules (rejected).
- **Option B — Remove `[hooks]` and `[mcp]` from `config.toml` completely and standardize on JSON + `agy`-style workspace trust** *(chosen)*: One schema across user-global, project, and plugin layers, matching Antigravity's `hooks.json`, `mcp_config.json`, and `plugin.json` conventions, paired with a global `trusted_workspaces.json` allowlist and a one-time TUI trust prompt.
- **Option C — Auto-trust project `.agents/hooks.json` and `.agents/mcp_config.json` whenever present** — Zero prompts, but executes arbitrary shell commands on startup inside untrusted cloned repos even in `plan` mode (rejected).

## Decision

- Remove `[hooks]` and `[mcp]` tables from `config.toml` completely; encountering either raises a `ConfigError` with migration guidance.
- Standardize hook configuration on `hooks.json` (user-global `~/.config/the-harness/hooks.json`, project `.agents/hooks.json`, plugin `.agents/plugins/<name>/hooks.json`) supporting `PreToolUse`/`PostToolUse` (grouped, regex matchers with Antigravity tool aliases), `SessionStart`, and `TurnComplete`/`Stop` (`Stop` mapped to `TurnComplete`), running with `cwd` set to the directory containing `hooks.json` (and exporting `PLUGIN_ROOT` for plugins).
- Standardize MCP configuration on `mcp_config.json` (user-global `~/.config/the-harness/mcp_config.json`, project `.agents/mcp_config.json`, plugin `.agents/plugins/<name>/mcp_config.json`) with `mcpServers` stdio (`command`, `args`, `env` literals passed through secret redaction) and Streamable HTTP (`url`/`serverUrl`). First-wins precedence applies (`user` > `project` > `plugins` sorted by directory name).
- Discover `.agents/plugins/<name>/plugin.json` bundles (respecting `disabled: true` and `[plugins.<name>] enabled` in `config.toml`) and ingest `skills/`, `rules/`, root `hooks.json`, and `mcp_config.json` inside `src/the_harness/config/` without violating leaf-package boundaries.
- Gate project and plugin hooks and stdio MCP servers behind Workspace Trust stored globally in `~/.config/the-harness/trusted_workspaces.json` (`{"trustedWorkspaces": [...]}` written atomically with mode `0600`), surfaced via a one-time inline TUI prompt reusing `OverlayController.request_user_input()`, with `HARNESS_ALLOW_PROJECT_HOOKS=1` for headless/CI. User-global files remain always trusted.

## Consequences

- Supersedes the TOML `[mcp.servers.<name>]` configuration portion of ADR [0009](0009-stdlib-mcp-client-and-tool-namespacing.md); stdio/HTTP transport clients, `mcp__<server>__<tool>` namespacing, and `PermissionPolicy` gating remain unchanged.
- Existing `config.toml` files containing `[hooks]` or `[mcp]` must migrate to `hooks.json` / `mcp_config.json` (clear `ConfigError` guides migration).
- Literal `env` entries in `mcp_config.json` are registered for secret redaction and only injected into trusted stdio servers.
- Inert plugin `rules/` and `skills/` metadata remain available in Restricted Mode, while hooks and stdio MCP servers require trust approval.

## References

- `src/the_harness/config/agents_hooks_loader.py`
- `src/the_harness/config/agents_mcp_loader.py`
- `src/the_harness/config/plugins_loader.py`
- `src/the_harness/config/trust.py`
- `src/the_harness/tui/app.py`
- `docs/decisions/0009-stdlib-mcp-client-and-tool-namespacing.md`
