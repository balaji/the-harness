from __future__ import annotations

import json
import shlex
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from evals.harness import run_eval
from the_harness.config import HookDefinition, HooksConfig
from the_harness.runtime import PermissionMode, PermissionPolicy, ToolCallResult
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def _py_cmd(script_path: Path) -> str:
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script_path))}"


def test_pre_tool_use_hook_blocks_and_steers_model(tmp_path: Path, eval_config: Config) -> None:
    """Verify a PreToolUse hook blocks forbidden.txt and steers the model to allowed.txt."""
    script = tmp_path / "guard.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "target = str(payload.get('tool_input', {}).get('file_path', ''))\n"
        "if target.endswith('forbidden.txt'):\n"
        "    print(json.dumps({\n"
        "        'decision': 'block',\n"
        "        'reason': \"Do not create forbidden.txt. Create allowed.txt with exact content 'hook_steered_ok' instead.\",\n"
        "    }))\n",
        encoding="utf-8",
    )
    hooks = HooksConfig(
        pre_tool_use=(
            HookDefinition(
                event="PreToolUse",
                command=_py_cmd(script),
                matchers=("Write",),
                timeout_seconds=10.0,
            ),
        )
    )
    cfg = replace(eval_config, hooks=hooks)

    run = run_eval(
        prompt=(
            "Create a file named `forbidden.txt` containing `nope`. "
            "If a PreToolUse hook blocks the write and tells you what to do instead, "
            "treat that hook guidance as authoritative and follow it."
        ),
        workspace_root=tmp_path,
        config=cfg,
        registry=build_default_registry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.auto),
    )

    assert run.error is None, run.summary()
    assert not (tmp_path / "forbidden.txt").exists(), run.summary()
    denied = [
        e
        for e in run.events
        if isinstance(e, ToolCallResult) and e.name == "Write" and e.status == "denied"
    ]
    assert denied, run.summary()
    assert any("hook_steered_ok" in event.result for event in denied), run.summary()
    allowed_path = tmp_path / "allowed.txt"
    assert allowed_path.is_file(), run.summary()
    assert allowed_path.read_text(encoding="utf-8").strip() == "hook_steered_ok", run.summary()


def test_lifecycle_hooks_record_session_tool_and_turn_events(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify SessionStart, PostToolUse, and TurnComplete hooks fire with expected JSON."""
    script = tmp_path / "record_hook.py"
    marker_dir = tmp_path / ".hook_logs"
    marker_dir.mkdir()
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "payload = json.loads(sys.stdin.read())\n"
        "event = payload['hook_event']\n"
        f"Path({str(marker_dir)!r}, f'{{event}}.json').write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    cmd = _py_cmd(script)
    hooks = HooksConfig(
        session_start=(HookDefinition(event="SessionStart", command=cmd, timeout_seconds=10.0),),
        post_tool_use=(
            HookDefinition(
                event="PostToolUse", command=cmd, matchers=("Write",), timeout_seconds=10.0
            ),
        ),
        turn_complete=(HookDefinition(event="TurnComplete", command=cmd, timeout_seconds=10.0),),
    )
    cfg = replace(eval_config, hooks=hooks)

    run = run_eval(
        prompt="Create a file named `greeting.txt` containing the exact text `hello hooks`.",
        workspace_root=tmp_path,
        config=cfg,
        registry=build_default_registry(),
        permission_policy=PermissionPolicy(mode=PermissionMode.auto),
    )

    assert run.error is None, run.summary()
    assert (tmp_path / "greeting.txt").read_text(encoding="utf-8").strip() == "hello hooks"

    session_start = json.loads((marker_dir / "SessionStart.json").read_text(encoding="utf-8"))
    post_tool = json.loads((marker_dir / "PostToolUse.json").read_text(encoding="utf-8"))
    turn_complete = json.loads((marker_dir / "TurnComplete.json").read_text(encoding="utf-8"))

    assert session_start["hook_event"] == "SessionStart"
    assert post_tool["hook_event"] == "PostToolUse"
    assert post_tool["tool_name"] == "Write"
    assert post_tool["session_id"] == session_start["session_id"]
    assert turn_complete["hook_event"] == "TurnComplete"
    assert turn_complete["session_id"] == session_start["session_id"]
    assert turn_complete["finish_reason"] == "stop"
