from __future__ import annotations

import ast
from pathlib import Path

from the_harness import _build_parser
from the_harness.config.defaults import DEFAULT_PROVIDERS
from the_harness.runtime.permissions import PermissionMode
from the_harness.runtime.reasoning import ReasoningEffort
from the_harness.tools import build_default_registry
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "the_harness"
DOCS_DIR = REPO_ROOT / "docs"
ARCHITECTURE_DOC = DOCS_DIR / "ARCHITECTURE.md"
REFERENCE_DOC = DOCS_DIR / "REFERENCE.md"
DECISIONS_DIR = DOCS_DIR / "decisions"
DECISIONS_INDEX = DECISIONS_DIR / "README.md"

_LEAF_PACKAGES = ("utils", "config", "lsp", "mcp")
_ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "session": frozenset({"session", "utils"}),
    "skills": frozenset({"skills", "utils"}),
}
_FORBIDDEN_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "tools": frozenset({"runtime", "session", "tui", "config", "harness", "headless", "app"}),
    "prompt": frozenset({"runtime", "session", "tui", "config", "harness", "headless", "app"}),
    "runtime": frozenset({"tui", "harness", "headless", "app"}),
    "tui": frozenset({"tools", "lsp", "mcp"}),
}


def _collect_imports(py_file: Path) -> tuple[set[str], set[str]]:
    """Return ``(internal_targets, top_level_external_modules)`` imported by ``py_file``."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    internal: set[str] = set()
    external: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_module(alias.name, internal, external)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                rel_target = _resolve_relative_target(py_file, node.level, node.module)
                if rel_target is not None:
                    internal.add(rel_target)
            elif node.module:
                _record_module(node.module, internal, external)
    return internal, external


def _record_module(module: str, internal: set[str], external: set[str]) -> None:
    if module == "the_harness":
        internal.add("<root>")
    elif module.startswith("the_harness."):
        parts = module.split(".")
        internal.add(parts[1])
    else:
        external.add(module.split(".", 1)[0])


def _resolve_relative_target(py_file: Path, level: int, module: str | None) -> str | None:
    base = py_file.parent
    for _ in range(level - 1):
        base = base.parent
    if not base.is_relative_to(SRC_ROOT):
        return None
    rel_parts = list(base.relative_to(SRC_ROOT).parts)
    if module:
        rel_parts.extend(module.split("."))
    return rel_parts[0] if rel_parts else "<root>"


def _package_violations(
    pkg: str,
    *,
    allowed: frozenset[str] | None = None,
    forbidden: frozenset[str] = frozenset(),
    forbidden_external: frozenset[str] = frozenset(),
) -> list[str]:
    violations: list[str] = []
    pkg_dir = SRC_ROOT / pkg
    assert pkg_dir.is_dir(), f"Missing package directory: {pkg_dir}"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        internal, external = _collect_imports(py_file)
        rel = py_file.relative_to(REPO_ROOT)
        if allowed is not None:
            bad_internal = sorted(internal - allowed)
            if bad_internal:
                violations.append(f"{rel} imports disallowed internal modules: {bad_internal}")
        bad_forbidden = sorted(internal & forbidden)
        if bad_forbidden:
            violations.append(f"{rel} imports forbidden internal modules: {bad_forbidden}")
        bad_external = sorted(external & forbidden_external)
        if bad_external:
            violations.append(f"{rel} imports forbidden external modules: {bad_external}")
    return violations


class TestArchitectureBoundaries:
    def test_leaf_packages_have_no_cross_package_imports(self) -> None:
        violations: list[str] = []
        for pkg in _LEAF_PACKAGES:
            violations.extend(_package_violations(pkg, allowed=frozenset({pkg})))
        assert not violations, "\n".join(violations)

    def test_restricted_packages_only_import_allowed_internals(self) -> None:
        violations: list[str] = []
        for pkg, allowed in _ALLOWED_INTERNAL_IMPORTS.items():
            violations.extend(_package_violations(pkg, allowed=allowed))
        assert not violations, "\n".join(violations)

    def test_forbidden_cross_layer_imports(self) -> None:
        violations: list[str] = []
        for pkg, forbidden in _FORBIDDEN_INTERNAL_IMPORTS.items():
            ext = frozenset({"openai"}) if pkg == "tui" else frozenset()
            violations.extend(_package_violations(pkg, forbidden=forbidden, forbidden_external=ext))
        assert not violations, "\n".join(violations)


class TestDocsDrift:
    def test_core_docs_exist(self) -> None:
        for doc in (ARCHITECTURE_DOC, REFERENCE_DOC, DECISIONS_INDEX):
            assert doc.is_file(), f"Missing required doc: {doc}"

    def test_reference_documents_all_registered_tools(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        missing = [tool.name for tool in build_default_registry() if f"`{tool.name}`" not in text]
        assert not missing, f"Tools missing from docs/REFERENCE.md: {missing}"

    def test_reference_documents_all_builtin_slash_commands(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        missing = [cmd.token for cmd in BUILTIN_SLASH_COMMANDS if f"`{cmd.token}`" not in text]
        assert not missing, f"Slash commands missing from docs/REFERENCE.md: {missing}"

    def test_reference_documents_all_permission_modes(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        missing = [mode.value for mode in PermissionMode if f"`{mode.value}`" not in text]
        assert not missing, f"Permission modes missing from docs/REFERENCE.md: {missing}"

    def test_reference_documents_all_reasoning_efforts(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        missing = [effort.value for effort in ReasoningEffort if f"`{effort.value}`" not in text]
        assert not missing, f"Reasoning efforts missing from docs/REFERENCE.md: {missing}"

    def test_reference_documents_all_default_providers(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        missing = [name for name in DEFAULT_PROVIDERS if f"`{name}`" not in text]
        assert not missing, f"Providers missing from docs/REFERENCE.md: {missing}"

    def test_reference_documents_all_cli_flags(self) -> None:
        text = REFERENCE_DOC.read_text(encoding="utf-8")
        parser = _build_parser()
        flags = [
            opt
            for action in parser._actions
            for opt in action.option_strings
            if opt not in {"-h", "--help"}
        ]
        missing = [flag for flag in flags if f"`{flag}`" not in text]
        assert not missing, f"CLI flags missing from docs/REFERENCE.md: {missing}"

    def test_adr_index_lists_every_adr_file(self) -> None:
        index_text = DECISIONS_INDEX.read_text(encoding="utf-8")
        adr_files = sorted(DECISIONS_DIR.glob("[0-9]*.md"))
        assert adr_files, "Expected at least one ADR under docs/decisions/"
        missing = [path.name for path in adr_files if path.name not in index_text]
        assert not missing, f"ADRs missing from docs/decisions/README.md: {missing}"
