# Python Coding guidelines

## Code structure
- After imports, class-level and file-level variables should be grouped at the top of the file.
- Then comes the Magic methods, then public methods, then private.
- Create public methods only when needed, default to private.
- Keep `src/the_harness/utils/` strictly for domain-agnostic helpers shared across multiple packages; modules there must not import from other `the_harness.*` domain packages, and should be named by topic (e.g. `text.py`) rather than `*_utils.py`.
- Keep domain-specific helpers inside their owning package with a descriptive module name (e.g. `loader.py`, `args.py`) rather than generic `util.py` / `helpers.py` files.

## Code Size & Modularity
- Target files under 500 lines and functions/methods under 40 lines (excluding comments and blank lines).
- Use `wc -l <file>` as a quick upper-bound check on modified files; only inspect further if a file exceeds 500 total lines.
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

## Logging
- Never use `print()` under `src/` (enforced by Ruff `T201`); use module-level `logging.getLogger(__name__)` for internal operational/lifecycle diagnostics and explicit `sys.stdout`/`sys.stderr` writes strictly for user-facing CLI output rendering.
- Configure logging through `configure_logging()` in `src/the_harness/logging.py` at entry points; do not call `logging.basicConfig()` or attach handlers at import time.
- Keep default runtime logging quiet (`WARNING` for `the_harness` and third-party loggers `openai`, `httpx`, `httpx2`, `httpcore`); emit routine lifecycle events (connections, subagents, retries) at `INFO`/`DEBUG` and recoverable operational issues at `WARNING` without duplicating user-facing `TurnError` output.
- Use lazy `%`-formatting in log calls (e.g. `logger.warning("Failed %s: %s", path, exc)`) instead of f-strings, and never intentionally log secrets or API keys (`SecretRedactionFilter` is defense-in-depth).
- Preserve `propagate = True` on `the_harness` loggers so `pytest`'s `caplog` works, and restore logger state in tests that call `configure_logging()`.

## Testing
- Run the unit test suite in parallel: `uv run pytest -n auto` (parallelized with `pytest-xdist`). Tests must stay isolated so they remain safe to run across workers.

## Evaluations
- Whenever you add a new feature, tool, or user-facing capability to the harness, add corresponding live LLM eval tests under `evals/` (using `evals/harness.py`) alongside unit tests under `tests/`.
- Keep `evals/` isolated from default offline `uv run pytest` (marked with `pytest.mark.eval` and run explicitly via `uv run pytest evals -v`).
- Assert both deterministic outcomes (workspace state, exact ground-truth values) and tool trajectories (expected tool calls, no unintended side effects) rather than brittle prose matching.
- Describe the goal, not the tool name, in capability and feature eval prompts so the eval verifies unprompted tool selection; name a specific tool or parameter only when testing a harness guarantee or tool-specific contract (permissions, sandboxing, hooks, fallbacks, or specific parameters) where an alternative tool would invalidate the test.

## Architecture & Documentation
- Read `docs/ARCHITECTURE.md` before changing package boundaries, runtime/UI events, session storage, config loading, or adding a new tool/slash command/CLI flag.
- Consult `docs/decisions/` before simplifying or replacing a core design choice; ADRs are append-only (add a new ADR to supersede an old one rather than rewriting history).
- Update `docs/REFERENCE.md` in the same PR whenever user-facing CLI flags, slash commands, tools, config options, providers, permission modes, or reasoning levels change (enforced by `tests/test_architecture_and_docs.py`).
- Update `docs/ARCHITECTURE.md` when package dependencies, data flows, or extension recipes change, and keep `docs/MVP_FEATURES.md` strictly as the product roadmap/spec.
