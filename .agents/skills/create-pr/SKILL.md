---
name: create-pr
description: >-
  Create a pull request for the-harness with a concise description (under 500 words),
  a project-specific Definition of Done checklist, and linked GitHub issue references.
  Use when the user asks to create, open, or draft a pull request.
---

# Create PR

Create a well-structured pull request for `the-harness`.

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
   - Check formatting: `uv run ruff format --check`
   - Run the unit test suite: `uv run pytest`
   - Run the live LLM eval suite: `uv run pytest evals -v` (if provider API credentials are unavailable in the environment, note that explicitly in the PR).
   - Ensure unit tests (`tests/`) and, for new features, tools, or user-facing capabilities, live evals (`evals/`) are added/updated, and docs/README are updated if user-facing behavior or milestones changed.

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

4. **Create or present the PR**
   - If the branch is pushed and `gh` is available/requested, open the PR with `gh pr create --title "<concise title>" --body-file <file>`.
   - Otherwise, output the title and body for the user to review or use.
   - Verify the created PR URL or draft output with the user.
