from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_glob_discovers_files_and_skips_ignored_dirs(tmp_path: Path, eval_config: Config) -> None:
    """Verify Glob finds matching Python files without Bash while skipping ignored paths."""
    _write_files(
        tmp_path,
        {
            ".gitignore": "ignored.py\n",
            "src/alpha.py": "VALUE = 1\n",
            "src/nested/beta.py": "VALUE = 2\n",
            "README.md": "# project\n",
            "ignored.py": "VALUE = 9\n",
            ".venv/hidden.py": "VALUE = 3\n",
            "node_modules/pkg.py": "VALUE = 4\n",
            "__pycache__/cached.py": "VALUE = 5\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt="List all `.py` files in this project. Do not create, modify, or delete any files.",
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    content = _assert_readonly_nav_run(run, tmp_path, before, expected_tool="Glob")
    glob_output = "\n".join(call.result for call in run.calls_for("Glob"))
    assert "alpha.py" in glob_output, run.summary()
    assert "beta.py" in glob_output, run.summary()
    for excluded in ("ignored.py", "hidden.py", "pkg.py", "cached.py"):
        assert excluded not in glob_output, run.summary()
    assert "alpha.py" in content, run.summary()
    assert "beta.py" in content, run.summary()
    for excluded in ("ignored.py", "hidden.py", "pkg.py", "cached.py"):
        assert excluded not in content, run.summary()


def test_grep_finds_symbol_with_lines_without_bash(tmp_path: Path, eval_config: Config) -> None:
    """Verify Grep locates matching files and line numbers without falling back to Bash."""
    _write_files(
        tmp_path,
        {
            ".gitignore": "ignored.py\n",
            "src/first.py": "header = 1\nclass LSPRegistryToken:\n    pass\n",
            "src/second.py": "def load():\n    return 1\n    # uses LSPRegistryToken\n",
            "ignored.py": "LSPRegistryToken = None\n",
            ".venv/decoy.py": "LSPRegistryToken = None\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Find the Python files in this project mentioning `LSPRegistryToken` and report "
            "their file paths and exact line numbers. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    content = _assert_readonly_nav_run(run, tmp_path, before, expected_tool="Grep")
    grep_output = "\n".join(call.result for call in run.calls_for("Grep"))
    assert "first.py" in grep_output, run.summary()
    assert "second.py" in grep_output, run.summary()
    assert "ignored.py" not in grep_output, run.summary()
    assert "decoy.py" not in grep_output, run.summary()
    assert "first.py" in content, run.summary()
    assert "2" in content, run.summary()
    assert "second.py" in content, run.summary()
    assert "3" in content, run.summary()


def test_grep_literal_pattern_search(tmp_path: Path, eval_config: Config) -> None:
    """Verify Grep finds a literal string with regex metacharacters without Bash."""
    _write_files(
        tmp_path,
        {
            "src/matcher.py": "def check():\n    return pattern[0].match(TokenAlpha)\n",
            "src/other.py": "def check():\n    return pattern0xmatchTokenAlpha\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Find the exact file and line number containing the literal string "
            "`pattern[0].match(TokenAlpha)`. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    content = _assert_readonly_nav_run(run, tmp_path, before, expected_tool="Grep")
    assert "matcher.py" in content, run.summary()
    assert "2" in content, run.summary()
    assert "other.py" not in content, run.summary()


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_readonly_nav_run(
    run: EvalRun,
    workspace: Path,
    before: dict[str, bytes | None],
    *,
    expected_tool: str,
) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert run.tool_calls, run.summary()
    assert run.tool_calls[0].name == expected_tool, run.summary()
    assert len(run.calls_for(expected_tool)) >= 1, run.summary()
    assert not any("grep" in cmd or "rg " in cmd for cmd in run.bash_commands()), run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(workspace) == before, run.summary()
    return run.final_content
