# Python Coding guidelines

## Code structure
- After imports, class-level and file-level variables should be grouped at the top of the file.
- Then comes the Magic methods, then public methods, then private.
- Create public methods only when needed, default to private.
- Keep `src/the_harness/utils/` strictly for domain-agnostic helpers shared across multiple packages; modules there must not import from other `the_harness.*` domain packages, and should be named by topic (e.g. `text.py`) rather than `*_utils.py`.
- Keep domain-specific helpers inside their owning package with a descriptive module name (e.g. `loader.py`, `args.py`) rather than generic `util.py` / `helpers.py` files.

## Code Size & Modularity
- Target files under 300 lines and functions/methods under 40 lines (excluding comments and blank lines).
- Use `wc -l <file>` as a quick upper-bound check on modified files; only inspect further if a file exceeds 300 total lines.
- Decompose newly written or substantially rewritten code that exceeds these limits into smaller, single-responsibility helpers or modules.
- For pre-existing oversized files/functions touched by a small fix, flag them instead of refactoring unrelated code unless asked.

## SOLID
- Apply SOLID only where it reduces coupling or improves testability; avoid speculative abstractions for one-off code.
- Separate I/O, business logic, and formatting; prefer small, caller-specific interfaces and injected boundaries over growing `if/else` chains or hardcoded concrete clients.

## Comments
- All public methods should have Docstrings.
- Default to no new inline comments. Add one when a future editor needs a verified fact that is hard to infer from the code, such as an external contract, a production limit, or the reason for a required ordering.
- When a workaround seems necessary, verify the constraint that requires it. If the constraint comes from our own design, consider fixing the design before documenting the workaround.
- Enforce required behavior with a type, test, or lint rule where practical. When behavior changes, update or remove any comment that describes the old behavior.

## Evaluations
- Whenever you add a new feature, tool, or user-facing capability to the harness, add corresponding live LLM eval tests under `evals/` (using `evals/harness.py`) alongside unit tests under `tests/`.
- Keep `evals/` isolated from default offline `uv run pytest` (marked with `pytest.mark.eval` and run explicitly via `uv run pytest evals -v`).
- Assert both deterministic outcomes (workspace state, exact ground-truth values) and tool trajectories (expected tool calls, no unintended side effects) rather than brittle prose matching.
