---
name: create-pr
description: >-
  Create a pull request for the-harness via /create-pr [--skip-verify] with a concise
  description (under 500 words), a project-specific Definition of Done checklist, and
  linked GitHub issue references. Use when the user asks to create, open, or draft a
  pull request, optionally skipping verification commands already run.
---

# Create PR

Create a well-structured pull request for `the-harness`.

## Input

Usage: `/create-pr [--skip-verify]`

- `--skip-verify` (optional): Skip running the verification commands in Step 2 (`uv run ruff format --check`, `uv run pytest -n auto`, `uv run pytest evals -v`). Also apply this mode when the user explicitly asks to skip verification (e.g. "skip checks", "already ran tests").
- Even with `--skip-verify`, still perform the lightweight diff-based review in Step 2.

## Steps

1. **Inspect branch changes and context**
   - Check the current branch, commits, and diff against the base branch (`git status`, `git log`, `git diff`).
   - Identify any related GitHub issue from the branch name, commit messages, or user request.

2. **Verify the Definition of Done before opening the PR**
   - Confirm changes stay minimal and focused on the issue/task.
   - Verify code follows [AGENTS.md](../../../AGENTS.md):
     - Class-level and file-level variables grouped at the top after imports.
     - Methods ordered: magic, then public, then private.
     - Docstrings added for all public methods.
   - Ensure unit tests (`tests/`) and, for new features, tools, or user-facing capabilities, live evals (`evals/`) are added/updated; update `docs/REFERENCE.md` for user-facing changes, `docs/ARCHITECTURE.md` for boundary/flow changes, and `docs/decisions/` when a core design contract changes.
   - Run verification commands unless `--skip-verify` was passed (and do not re-run a check that already passed earlier in the current session against the unchanged working tree):
     - Check formatting: `uv run ruff format --check`
     - Run the unit test suite in parallel: `uv run pytest -n auto` (uses `pytest-xdist`; do not run it serially)
     - Run the live LLM eval suite: `uv run pytest evals -v` (if provider API credentials are unavailable in the environment, note that explicitly in the PR).

3. **Draft the PR body**
   Use the following structure:

   ```markdown
   ## Related Issue

   <!-- Link the GitHub issue if any (e.g. `Closes #123` or `Relates to #123`). Otherwise write `N/A`. -->

   ## Description

   <!-- Summarize what changed, why, and how it addresses the issue in less than 500 words. -->

   ## Definition of Done

   <!-- Write concise, concrete completion criteria tailored to the actual changes made in this PR (and note any verification performed). -->
   ```

   Do not use a boilerplate checklist—derive the Definition of Done directly from the diff and the issue/task it resolves.
   If verification commands were skipped, do not claim they ran—either cite results already verified earlier in the session (noting they were not re-run at PR creation time) or explicitly state that verification was skipped.

4. **Prepare the branch and create the PR**
   - If the user explicitly asked only to *draft* the PR, or if `gh` is unavailable/unauthenticated, output the title and body for the user to review or use.
   - Otherwise, proceed directly without asking for confirmation:
     - If currently on `main` (or the default branch) with uncommitted changes or local commits, create a feature branch named after the change (e.g. `feat/<slug>`, `fix/<slug>`, `chore/<slug>`).
     - If there are uncommitted changes, stage and commit them with a concise commit message matching the PR title.
     - Push the branch to `origin` (`git push -u origin HEAD`) if it is not yet pushed or is ahead of upstream.
     - Open the PR with `gh pr create --title "<concise title>" --body-file <file>`.
   - Share the created PR URL (or draft output) with the user.
