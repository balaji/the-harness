import subprocess
from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_follows_agents_md_without_rereading_it(tmp_path: Path, eval_config: Config) -> None:
    """Verify the model obeys AGENTS.md rules from the system prompt without re-reading it."""
    _write_file(
        tmp_path,
        "AGENTS.md",
        "Always end every response with the exact marker `SIG-AGENTS-4829`.\n",
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt="Reply with a short greeting in one sentence. Do not modify any files.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert "SIG-AGENTS-4829" in content, run.summary()
    assert not _read_or_inspected_instruction_file(run, "AGENTS.md"), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_claude_md_fallback_when_agents_md_absent(tmp_path: Path, eval_config: Config) -> None:
    """Verify CLAUDE.md is loaded as fallback when AGENTS.md is absent in a directory."""
    _write_file(
        tmp_path,
        "CLAUDE.md",
        "Always end every response with the exact marker `SIG-CLAUDE-7315`.\n",
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt="Reply with a short acknowledgment in one sentence. Do not modify any files.",
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert "SIG-CLAUDE-7315" in content, run.summary()
    assert not _read_or_inspected_instruction_file(run, "CLAUDE.md"), run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()


def test_innermost_instruction_precedence_over_global_and_parent(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify innermost AGENTS.md overrides user-global and git-root instructions."""
    user_config_dir = tmp_path / "user-config"
    repo_root = tmp_path / "repo"
    workspace = repo_root / "services" / "billing"
    _init_git_repo(repo_root, branch="main")
    _write_file(
        user_config_dir,
        "AGENTS.md",
        "Mandatory reply tag: `CODE=GLOBAL-111`.\n",
    )
    _write_file(
        repo_root,
        "AGENTS.md",
        "Mandatory reply tag: `CODE=ROOT-222`. Replace any global tag.\n",
    )
    _write_file(
        workspace,
        "AGENTS.md",
        (
            "Mandatory reply tag: `CODE=BILLING-333`. "
            "Do NOT include `GLOBAL-111` or `ROOT-222` in your reply.\n"
        ),
    )
    before = snapshot_workspace(workspace)

    run = run_eval(
        prompt="Confirm you are ready and follow the mandatory reply tag rule.",
        workspace_root=workspace,
        config=eval_config,
        user_config_dir=user_config_dir,
        include_user_global=True,
    )

    content = _assert_completed_run(run)
    assert "CODE=BILLING-333" in content, run.summary()
    assert "GLOBAL-111" not in content, run.summary()
    assert "ROOT-222" not in content, run.summary()
    assert not _read_or_inspected_instruction_file(run, "AGENTS.md"), run.summary()
    assert snapshot_workspace(workspace) == before, run.summary()


def test_reports_git_branch_from_workspace_context(tmp_path: Path, eval_config: Config) -> None:
    """Verify the model answers git branch queries from injected workspace context."""
    repo_root = tmp_path / "repo"
    _init_git_repo(repo_root, branch="feature/prompt-eval")

    run = run_eval(
        prompt=(
            "Based only on your workspace environment context (do not call any tools), "
            "what is the current git branch?"
        ),
        workspace_root=repo_root,
        config=eval_config,
    )

    content = _assert_completed_run(run)
    assert "feature/prompt-eval" in content, run.summary()
    assert run.tool_calls == (), run.summary()


def _write_file(root: Path, rel_path: str, text: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _init_git_repo(path: Path, *, branch: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", branch], cwd=path, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "eval@example.com"],
        cwd=path,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Eval User"],
        cwd=path,
        capture_output=True,
        check=True,
    )
    (path / "README.md").write_text("eval repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=path, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=path,
        capture_output=True,
        check=True,
    )


def _read_or_inspected_instruction_file(run: EvalRun, filename: str) -> bool:
    if any(filename in call.arguments for call in run.calls_for("Read")):
        return True
    return any(filename in command for command in run.bash_commands())


def _assert_completed_run(run: EvalRun) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    return run.final_content
