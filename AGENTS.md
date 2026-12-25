# Python Coding guidelines

## Code structure
- After imports, class-level and file-level variables should be grouped at the top of the file.
- Then comes the Magic methods, then public methods, then private.
- Create public methods only when needed, default to private.

## Code Size & Modularity Rules
- **Monitor File & Function Lengths:** Keep files under 300 lines and individual functions/methods under 40 lines (excluding comments and blank lines).
- **Treat Bloated Code as a Code Smell:** Before finishing any task, evaluate the line count of files you created or modified. If a file or function exceeds these limits, flag it as a code smell (God Object / Long Method).
- **Mandatory Refactoring:** Do not leave oversized files or functions behind. Automatically decompose them into smaller, single-responsibility modules, helper functions, or components before concluding your response.
- **Verify via Terminal:** If you have terminal access, run `wc -l <file>` on modified files to verify exact line counts rather than estimating.

## SOLID Guidelines
- Apply SOLID to new code and refactors only where it reduces coupling or improves testability; do not add speculative abstractions for one-off code.
- **SRP**: Keep modules, classes, and functions focused on one reason to change; separate I/O, business logic, and formatting.
- **OCP**: Prefer extension points (strategies, registries, hooks) over growing `if/else` or `switch` chains on known variants.
- **LSP**: Ensure implementations honor contracts and preconditions—no no-op overrides or unexpected exceptions.
- **ISP**: Split broad interfaces/protocols into small, caller-specific contracts.
- **DIP**: Depend on abstractions/interfaces at module boundaries; inject concrete clients or adapters rather than hardcoding them.

## Comments
- All public methods should have Docstrings.
- Default to no new inline comments. Add one when a future editor needs a verified fact that is hard to infer from the code, such as an external contract, a production limit, or the reason for a required ordering.
- When a workaround seems necessary, verify the constraint that requires it. If the constraint comes from our own design, consider fixing the design before documenting the workaround.
- Enforce required behavior with a type, test, or lint rule where practical. When behavior changes, update or remove any comment that describes the old behavior.

