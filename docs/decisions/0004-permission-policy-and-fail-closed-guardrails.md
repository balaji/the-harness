# 0004. Centralized `PermissionPolicy` and fail-closed guardrails

- **Status:** Accepted
- **Date:** 2026-12-28 (retroactive)

## Context

An agent with `Write`, `Edit`, `Bash`, and filesystem read tools can modify code, traverse outside the workspace, or accidentally leak secrets (`.env`, private keys, `~/.ssh`). Scattering permission checks inside individual tools or UI prompts creates inconsistent behavior between TUI and headless execution.

## Possible Approaches

- **Per-tool ad-hoc confirmation flags** — Local to each tool, but creates inconsistent prompts and easy bypasses between TUI and headless execution (rejected).
- **Allow `full_auto` to auto-approve sensitive files** — Fewer prompts in automated runs, but risks silent leakage or modification of `.env`, keys, and `~/.ssh` (rejected).
- **Centralized `PermissionPolicy` and path guardrails with fail-closed headless mode** — Single testable enforcement point with uniform safety guarantees across frontends (chosen).

## Decision

Centralize risk classification and approval decisions in `src/the_harness/runtime/permissions.py` (`PermissionPolicy`, 4 `PermissionMode` values: `plan`, `ask`, `auto_edit`, `full_auto`) and path/secret inspection in `src/the_harness/runtime/guardrails.py`.

Every tool declares a `risk_tier` (`read_only`, `write`, `execute`). `runtime/tool_execution.py` evaluates `PermissionPolicy` before execution:
- Workspace `read_only` calls auto-allow; session `Bash` spill files are exempt for `Read`.
- External paths outside `workspace_root` require approval (or deny in `plan` mode).
- Sensitive paths (`.env`, `.env.*` except example/sample/template, `*.pem`, `*.key`, `~/.ssh/*`) always require explicit per-call approval, never grant session-scoped approvals, and redact approval previews.
- Headless mode fails closed (exit code `5`) when approval is required and no callback is attached.

## Consequences

- Uniform safety guarantees across TUI and headless CLI, testable independently of Textual.
- Adding a new tool requires declaring `risk_tier` and registering path argument names in `_TOOL_PATH_ARGS` inside `guardrails.py`.
- Denial feedback can be returned directly to the model so it can adjust its approach instead of looping blindly.

## References

- `src/the_harness/runtime/permissions.py`
- `src/the_harness/runtime/guardrails.py`
- `src/the_harness/runtime/tool_execution.py`
- `tests/test_permissions.py`
