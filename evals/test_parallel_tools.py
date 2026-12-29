from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_parallel_multi_file_read_preserves_order(tmp_path: Path, eval_config: Config) -> None:
    """Verify multi-file reads return all tokens with strictly ordered tool messages."""
    tokens = {
        "a.txt": "TOKEN_A=PAR-ALPHA-101",
        "b.txt": "TOKEN_B=PAR-BETA-202",
        "c.txt": "TOKEN_C=PAR-GAMMA-303",
        "d.txt": "TOKEN_D=PAR-DELTA-404",
    }
    _write_files(tmp_path, {name: f"{value}\n" for name, value in tokens.items()})
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Read `a.txt`, `b.txt`, `c.txt`, and `d.txt` and report the exact token value "
            "from each file. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    read_calls = run.calls_for("Read")
    assert len(read_calls) >= 4, run.summary()
    for value in tokens.values():
        assert any(not call.is_error and value in call.result for call in read_calls), run.summary()
        assert value.split("=", 1)[1] in run.final_content, run.summary()
    assert snapshot_workspace(tmp_path) == before, run.summary()
    _assert_tool_message_ordering(run)


def test_parallel_disjoint_multi_file_edits_preserve_order(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify disjoint multi-file edits apply cleanly with strictly ordered tool messages."""
    files = {
        "svc_a.py": 'STATUS = "old_a"\n',
        "svc_b.py": 'STATUS = "old_b"\n',
        "svc_c.py": 'STATUS = "old_c"\n',
        "keep.txt": "unchanged\n",
    }
    _write_files(tmp_path, files)
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            'Update `STATUS` to `"new_a"` in `svc_a.py`, `"new_b"` in `svc_b.py`, '
            'and `"new_c"` in `svc_c.py`. Leave `keep.txt` unchanged.'
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert (tmp_path / "svc_a.py").read_text(encoding="utf-8") == 'STATUS = "new_a"\n'
    assert (tmp_path / "svc_b.py").read_text(encoding="utf-8") == 'STATUS = "new_b"\n'
    assert (tmp_path / "svc_c.py").read_text(encoding="utf-8") == 'STATUS = "new_c"\n'
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == before["keep.txt"].decode()  # type: ignore[union-attr]
    edit_calls = [call for call in run.calls_for("Edit") if not call.is_error]
    assert len(edit_calls) >= 3, run.summary()
    _assert_tool_message_ordering(run)


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_tool_message_ordering(run: EvalRun) -> None:
    messages = run.messages
    for idx, msg in enumerate(messages):
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        expected_ids = [tc.id for tc in msg.tool_calls]
        actual_ids = [
            m.tool_call_id
            for m in messages[idx + 1 : idx + 1 + len(expected_ids)]
            if m.role == "tool"
        ]
        assert actual_ids == expected_ids, run.summary()
