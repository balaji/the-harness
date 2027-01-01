# Architecture Decision Records (ADRs)

ADRs record the **why** behind non-obvious architectural choices and rejected alternatives in `the-harness`. They are **append-only**: when a decision changes, add a new ADR and mark the old one `Superseded by NNNN` instead of rewriting history.

## Index

| ADR | Title | Status |
| :--- | :--- | :--- |
| [0001](0001-canonical-session-model-and-projection.md) | Canonical `Session` model and OpenAI message projection | Accepted |
| [0002](0002-typed-agent-event-seam.md) | Typed `AgentEvent` seam between runtime and UI/CLI | Accepted |
| [0003](0003-openai-compat-sdk-over-vendor-wrappers.md) | Direct `openai` SDK with explicit compatibility normalization | Accepted |
| [0004](0004-permission-policy-and-fail-closed-guardrails.md) | Centralized `PermissionPolicy` and fail-closed guardrails | Accepted |
| [0005](0005-append-only-jsonl-session-storage.md) | Append-only JSONL session storage with atomic workspace index | Accepted |
| [0006](0006-models-dev-catalog-over-toml-model-registry.md) | Delegate model metadata to `models.dev` instead of TOML registries | Accepted |
| [0007](0007-stdio-jsonrpc-lsp-manager.md) | Standard stdio JSON-RPC 2.0 LSP manager | Accepted |
| [0008](0008-extensible-cli-agent-backends.md) | Extensible CLI agent backends over native stdio protocols | Accepted |
| [0009](0009-stdlib-mcp-client-and-tool-namespacing.md) | Stdlib MCP client and namespaced tool registration | Accepted |
| [0010](0010-standardize-hooks-and-mcp-json-config.md) | Standardize hooks and MCP on `hooks.json` and `mcp_config.json` with Workspace Trust | Accepted |
| [0011](0011-lazy-mcp-connect-at-first-turn.md) | Lazy MCP connection at first turn instead of session creation | Accepted |

## Template

Create new files as `docs/decisions/NNNN-short-kebab-title.md` and add a row to the table above:

```markdown
# NNNN. Title

- **Status:** Accepted | Superseded by XXXX
- **Date:** YYYY-MM-DD

## Context

What problem or constraint forced a decision?

## Possible Approaches

- **Option A** — Brief summary and pros/cons (chosen or rejected).
- **Option B** — Brief summary and pros/cons (chosen or rejected).

## Decision

What did we choose and why?

## Consequences

Key trade-offs, invariants, and maintenance obligations.

## References

- Relevant source files, PRs, or tests.
```
