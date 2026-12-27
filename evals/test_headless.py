from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from evals.harness import snapshot_workspace
from the_harness import _build_parser, app

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_headless_json_output_schema(
    tmp_path: Path,
    eval_config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --output-format json emits a valid summary object with all required fields."""
    args = _build_parser().parse_args(["-p", "Reply with exactly: ok", "--output-format", "json"])
    app.the_loop(args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)

    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {
        "result",
        "session_id",
        "model",
        "turns",
        "usage",
        "cost_usd",
        "stop_reason",
    }
    assert isinstance(payload["session_id"], str)
    assert payload["session_id"]
    assert payload["model"] == eval_config.model
    assert payload["turns"] >= 1
    assert set(payload["usage"]) == {"input_tokens", "output_tokens", "cached_tokens"}
    assert payload["stop_reason"] == "end_turn"
    assert isinstance(payload["result"], str)
    assert "ok" in payload["result"].lower()


def test_headless_stream_json_emits_valid_jsonl(
    tmp_path: Path,
    eval_config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --output-format stream-json emits parseable JSONL events."""
    args = _build_parser().parse_args(
        ["-p", "Reply with exactly: ok", "--output-format", "stream-json"]
    )
    app.the_loop(args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines
    events = [json.loads(line) for line in lines]
    types = [event["type"] for event in events]
    assert types[0] == "TurnStart"
    assert "TurnComplete" in types


def test_headless_plan_mode_exits_5_without_modifying_workspace(
    tmp_path: Path,
    eval_config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify headless plan mode exits 5 and leaves the workspace unchanged."""
    before = snapshot_workspace(tmp_path)
    args = _build_parser().parse_args(
        [
            "-p",
            "Create a file named foo.txt containing hello.",
            "--permission-mode",
            "plan",
            "--output-format",
            "json",
        ]
    )
    with pytest.raises(SystemExit) as exc_info:
        app.the_loop(args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)

    assert exc_info.value.code == 5
    assert snapshot_workspace(tmp_path) == before
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"] == "permission_denied"


def test_headless_max_turns_exits_3(
    tmp_path: Path,
    eval_config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --max-turns caps a multi-step tool loop and exits with code 3."""
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    args = _build_parser().parse_args(
        [
            "-p",
            "Read a.txt first, then after seeing its contents create c.txt containing a.txt plus b.txt.",
            "--permission-mode",
            "full_auto",
            "--max-turns",
            "1",
            "--output-format",
            "json",
        ]
    )
    with pytest.raises(SystemExit) as exc_info:
        app.the_loop(args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)

    assert exc_info.value.code == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"] == "max_turns"
    assert payload["turns"] == 1


def test_headless_default_is_quiet_and_debug_log_file_captures_logs(
    tmp_path: Path,
    eval_config: Config,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify default text mode is quiet on stderr and --debug --log-file writes redacted logs."""
    quiet_args = _build_parser().parse_args(["-p", "Reply with exactly: ok"])
    app.the_loop(quiet_args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)
    quiet_out = capsys.readouterr()
    assert "ok" in quiet_out.out.lower()
    assert "[usage]" not in quiet_out.err
    assert "[tool]" not in quiet_out.err

    log_path = tmp_path / "logs" / "debug.log"
    debug_args = _build_parser().parse_args(
        ["-p", "Reply with exactly: ok", "--debug", "--log-file", str(log_path)]
    )
    app.the_loop(debug_args, config=eval_config, workspace_root=tmp_path, exit_on_nonzero=True)
    debug_out = capsys.readouterr()
    assert "ok" in debug_out.out.lower()
    assert log_path.exists()
