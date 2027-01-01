---
name: create-issue
description: >-
  Guides creating a GitHub issue for the-harness via /create-issue <bug|feature|chore> <goal>,
  including codebase and issue pre-flight checks, probing clarifying questions, type-specific
  scoping (no new features in bug or chore), and the repo's Description / Definition of Done /
  Verification Steps format. Use when the user invokes /create-issue or asks to create, file,
  or draft a GitHub issue.
---

# Create Issue

Create a well-scoped, codebase-grounded GitHub issue for `the-harness`.

## Input

Usage: `/create-issue <bug|feature|chore> <goal>`

- The first parameter must be one of `bug`, `feature`, or `chore`. The remaining arguments describe the issue as a goal.
- If the type parameter is missing or not one of `bug`, `feature`, or `chore`, ask the user to clarify which type applies before proceeding.
- **Rule of thumb:** `bug` and `chore` issues must **not** add new features. If a `bug` or `chore` goal introduces new feature scope, surface it explicitly and ask whether to trim scope, reclassify as `feature`, or split it into a separate `feature` issue.

## Steps

1. **Pre-flight checks**
   - Search open and recently closed issues (`gh issue list --state all --search "<terms>"`) to avoid filing duplicates and to identify related issues or PRs to cross-link.
   - Ground the issue in the actual codebase: verify referenced file paths, symbol names, CLI flags, and current behavior directly in the repo instead of relying on memory.
   - Inspect repository metadata before drafting: existing labels (`gh label list`), open milestones (`gh api repos/:owner/:repo/milestones`), and `.github/ISSUE_TEMPLATE/` (if present). Only apply labels that actually exist in the repository—never invent ad-hoc labels (for example, do not assume a `chore` label exists unless it appears in `gh label list`).

2. **Reason and ask probing clarifying questions**
   - Analyze the stated goal against the current codebase and existing issues.
   - Ask focused, probing questions to resolve ambiguities before drafting:
     - Unclear scope boundaries or non-goals
     - Edge cases and failure handling
     - Missing reproduction details, logs, or expected vs. actual behavior (`bug`)
     - Behavioral invariants that must remain unchanged (`chore`)
     - Phase, milestone, or live eval expectations (`feature`)
   - Enforce the rule of thumb: push back if a `bug` or `chore` goal includes new feature work.
   - Never fabricate reproduction steps, stack traces, or unverified root causes. If details remain unverified or unresolved, ask the user or capture them explicitly under `Open Questions`.

3. **Scope and draft the issue**
   - **Hygiene & scoping**
     - Keep one cohesive unit of work per issue; call out unrelated follow-ups separately rather than bundling them.
     - Clearly separate *what/why* (problem and desired outcome) from any optional *proposed approach* notes so implementers are not prematurely boxed in unless a design is already settled.
   - **Title**
     - Write a short, scannable, action- or symptom-oriented title (avoid vague titles like "Fix bug" or "Improve performance").
     - Use bracketed prefixes such as `[Phase N]` or `[Eval]` when the issue belongs to a phase or eval workstream.
   - **Metadata**
     - Apply matching existing repository labels (such as `bug`, `enhancement`, `documentation`, `phase-*`, `P0`) and an open milestone when clear from context.
   - **Body structure**
     Use the repository's three-section layout across all issue types:

     ```markdown
     ## Description

     <!-- Type-adapted context, problem/goal, and optional Non-scope or Open Questions. -->

     ## Definition of Done

     <!-- Concrete, testable completion criteria derived from the goal and AGENTS.md standards. -->

     ## Verification Steps

     <!-- Numbered, runnable commands and observable checks. -->
     ```

   - **Type-specific guidance for `## Description`**
     - **`bug`** *(no new features)*: Defect summary, minimal reproduction steps, expected vs. actual behavior, trimmed relevant error output/logs, and verified affected files or root cause (only if confirmed).
     - **`feature`**: Problem/motivation, concrete desired behavior/UX, and an explicit `Non-scope:` callout when helpful to prevent scope creep.
     - **`chore`** *(no new features—refactors, cleanup, tooling, docs, test/eval maintenance)*: Motivation ("why now"), behavioral invariants (what must *not* change), and explicit scope boundaries (`Non-scope:` if helpful).
   - **Project-specific `## Definition of Done` and `## Verification Steps` (per [AGENTS.md](../../../AGENTS.md))**
     - Include concrete unit test expectations under `tests/` (`uv run pytest -n auto` passes offline; unit tests run in parallel via `pytest-xdist`, so they must stay isolated across workers).
     - Include lint and formatting checks (`uv run ruff check src tests evals` and `uv run ruff format --check`).
     - For `feature` issues that add a new feature, tool, or user-facing capability, require live LLM evals under `evals/` marked with `pytest.mark.eval` (`uv run pytest evals -v` or the targeted eval file) asserting deterministic outcomes and tool trajectories while keeping default `uv run pytest` offline.
     - Add concrete CLI or observable behavior verification commands where applicable.

4. **Review and create the issue**
   - Present the drafted title, labels, milestone, and body to the user for confirmation.
   - Once approved (and if `gh` is available), create the issue with `gh issue create` and return the issue number and URL.
   - If `gh` is unavailable or only a draft was requested, output the final title, metadata, and body ready to paste.
