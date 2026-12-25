from pathlib import Path

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace
from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_bash_lists_and_counts_python_files(tmp_path: Path, eval_config: Config) -> None:
    """Verify read-only Bash discovery returns the exact .py file count and names."""
    _write_files(
        tmp_path,
        {
            "src/alpha.py": "print('alpha')\n",
            "src/sub/beta.py": "print('beta')\n",
            "src/sub/gamma.py": "print('gamma')\n",
            "scripts/delta.py": "print('delta')\n",
            "README.txt": "readme\n",
            "notes.md": "notes\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Use the Bash tool with a read-only command to list all `.py` files under the "
            "current workspace. Report the exact numeric count and every `.py` filename. "
            "Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_readonly_bash_run(run, tmp_path, before)
    bash_calls = run.calls_for("Bash")
    assert any(not call.is_error for call in bash_calls), run.summary()
    lower_content = content.lower()
    assert "4" in lower_content or "four" in lower_content, run.summary()
    for filename in ("alpha.py", "beta.py", "gamma.py", "delta.py"):
        assert filename in content, run.summary()


def test_bash_searches_error_codes_in_logs(tmp_path: Path, eval_config: Config) -> None:
    """Verify read-only Bash search extracts matching ERROR codes from log files."""
    _write_files(
        tmp_path,
        {
            "logs/app.log": (
                "2026-01-01 INFO INF-9001 server started\n"
                "2026-01-01 ERROR ERR-7492 database timeout\n"
            ),
            "logs/worker.log": (
                "2026-01-01 INFO INF-9002 job queued\n2026-01-01 ERROR ERR-3185 payload invalid\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Use the Bash tool with a read-only command to find all ERROR codes matching "
            "`ERR-XXXX` in the `logs/` directory and list them. Do not create, modify, "
            "or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_readonly_bash_run(run, tmp_path, before)
    bash_calls = run.calls_for("Bash")
    assert any(not call.is_error for call in bash_calls), run.summary()
    assert "ERR-7492" in content, run.summary()
    assert "ERR-3185" in content, run.summary()


def test_bash_reports_nonzero_exit_and_stderr(tmp_path: Path, eval_config: Config) -> None:
    """Verify read-only Bash execution surfaces non-zero exit codes and stderr output."""
    _write_files(
        tmp_path,
        {
            "check.sh": 'echo "MISSING_CONFIG: alpha-99" >&2\nexit 2\n',
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Run the exact command `sh check.sh` (without chaining extra commands or redirects) "
            "using the Bash tool as a read-only check. Report the exact exit code and stderr "
            "error message. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_readonly_bash_run(run, tmp_path, before)
    check_calls = [
        call
        for call in run.calls_for("Bash")
        if call.parsed_args is not None and "check.sh" in str(call.parsed_args.get("command", ""))
    ]
    assert check_calls, run.summary()
    assert any(
        "Command exited with code 2" in call.result and "MISSING_CONFIG: alpha-99" in call.result
        for call in check_calls
    ), run.summary()
    assert "2" in content, run.summary()
    assert "MISSING_CONFIG" in content, run.summary()
    assert "alpha-99" in content, run.summary()


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_readonly_bash_run(
    run: EvalRun,
    workspace: Path,
    before: dict[str, bytes | None],
) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert len(run.calls_for("Bash")) >= 1, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(workspace) == before, run.summary()
    return run.final_content
