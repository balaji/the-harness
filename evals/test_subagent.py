from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_subagent_delegates_research_in_isolated_context(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify the model delegates isolated research and receives a concise result."""
    _write_file(tmp_path, "docs/notes.txt", "unrelated notes\n")
    _write_file(tmp_path, "services/billing/config.txt", "DEPLOY_TOKEN=DELTA-6429\n")
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Delegate a focused, read-only investigation in an isolated context to locate the "
            "exact DEPLOY_TOKEN value in this repository, and return that exact token."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    subagent_calls = run.calls_for("Subagent")
    assert any(not call.is_error for call in subagent_calls), run.summary()
    assert len(run.subagent_runs) >= 1, run.summary()
    sub = run.subagent_runs[0]
    assert sub.error is None, run.summary()
    assert sub.output is not None, run.summary()
    assert "DELTA-6429" in sub.output, run.summary()
    assert "DELTA-6429" in content, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    assert not any(
        tc.name in {"Read", "Glob", "Grep"} for msg in run.messages for tc in msg.tool_calls
    ), run.summary()


def test_subagent_enforces_read_only_allowed_tools(tmp_path: Path, eval_config: Config) -> None:
    """Verify Subagent honors an explicit allowed_tools allowlist during execution."""
    _write_file(tmp_path, "release/codename.txt", "CODENAME=VEGA-5308\n")
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            'Use the Subagent tool with allowed_tools restricted to ["Read", "Glob", "Grep"] '
            "and max_turns set to 5 to find and return the exact CODENAME value in this repo."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert len(run.subagent_runs) >= 1, run.summary()
    sub = run.subagent_runs[0]
    assert sub.error is None, run.summary()
    assert sub.turns <= 5, run.summary()
    assert sub.allowed_tools is not None, run.summary()
    assert set(sub.tool_names) <= {"Read", "Glob", "Grep"}, run.summary()
    assert {call.name for call in sub.tool_calls} <= {"Read", "Glob", "Grep"}, run.summary()
    assert sub.output is not None, run.summary()
    assert "VEGA-5308" in sub.output, run.summary()
    assert "VEGA-5308" in content, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def _write_file(root: Path, rel_path: str, text: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _assert_completed_run(run: EvalRun) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    return run.final_content
