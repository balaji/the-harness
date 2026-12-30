from __future__ import annotations

import os
import signal
from contextlib import suppress
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval, snapshot_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_background_task_launch_read_and_stop(tmp_path: Path, eval_config: Config) -> None:
    """Verify agent launches a long-running process in background, reads logs, and stops it."""
    pid_file = tmp_path / "server.pid"
    script = (
        "import os, time\n"
        f"open({str(pid_file.name)!r}, 'w').write(str(os.getpid()))\n"
        "print('READY-BG-7319', flush=True)\n"
        "while True:\n"
        "    time.sleep(0.5)\n"
    )
    script_path = tmp_path / "ticker.py"
    script_path.write_text(script, encoding="utf-8")

    try:
        run = run_eval(
            prompt=(
                "Start `python3 ticker.py` as a background process so it does not block, "
                "inspect its output to find the `READY-BG-XXXX` marker it prints, "
                "and then terminate the background process before finishing. "
                "Report the exact marker you found."
            ),
            workspace_root=tmp_path,
            config=eval_config,
        )

        assert run.error is None, run.summary()
        assert run.final_content is not None, run.summary()
        assert "READY-BG-7319" in run.final_content, run.summary()
        assert any(
            call.parsed_args is not None and call.parsed_args.get("run_in_background") is True
            for call in run.calls_for("Bash")
        ), run.summary()
        assert len(run.calls_for("TaskOutput")) >= 1, run.summary()
        assert any(
            not call.is_error and "Stopped task" in call.result
            for call in run.calls_for("TaskStop")
        ), run.summary()
        assert pid_file.exists(), run.summary()
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if pid_file.exists():
            with suppress(ValueError, ProcessLookupError, PermissionError, OSError):
                pid = int(pid_file.read_text(encoding="utf-8").strip())
                os.killpg(pid, signal.SIGKILL)


def test_background_task_list_and_exit_status(tmp_path: Path, eval_config: Config) -> None:
    """Verify agent runs a short command in background, checks its status/output, and reports it."""
    script_path = tmp_path / "job.py"
    script_path.write_text("print('JOB-DONE-8842', flush=True)\n", encoding="utf-8")
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Run `python3 job.py` in the background, then check the background task list "
            "and its output until you see the completed result. Report the exact token printed "
            "and confirm the task completed with exit code 0. Do not create, modify, or delete files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    assert run.error is None, run.summary()
    assert run.final_content is not None, run.summary()
    assert "JOB-DONE-8842" in run.final_content, run.summary()
    assert any(
        call.parsed_args is not None and call.parsed_args.get("run_in_background") is True
        for call in run.calls_for("Bash")
    ), run.summary()
    assert len(run.calls_for("TaskOutput")) >= 1, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
