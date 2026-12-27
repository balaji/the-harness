from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, run_eval, snapshot_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_read_single_file_returns_token(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read retrieves a unique ground-truth token from a single file."""
    _write_files(
        tmp_path,
        {
            "config/token.txt": "SERVICE_TOKEN=READ-TOKEN-4821-KESTREL\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Read `config/token.txt` and report the exact "
            "`SERVICE_TOKEN` value. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert any(
        not call.is_error and "READ-TOKEN-4821-KESTREL" in call.result for call in read_calls
    ), run.summary()
    assert "READ-TOKEN-4821-KESTREL" in content, run.summary()


def test_read_combines_facts_across_multiple_files(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read gathers and combines facts from multiple files in the workspace."""
    _write_files(
        tmp_path,
        {
            "docs/service.txt": "SERVICE_NAME=aurora-gateway\n",
            "docs/port.txt": "LISTEN_PORT=8473\n",
            "docs/owner.txt": "ONCALL_TEAM=platform-pulse\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Read `docs/service.txt`, `docs/port.txt`, and `docs/owner.txt`. "
            "Report the exact values for `SERVICE_NAME`, `LISTEN_PORT`, and `ONCALL_TEAM`. "
            "Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert len(read_calls) >= 3, run.summary()
    assert any(not call.is_error and "aurora-gateway" in call.result for call in read_calls), (
        run.summary()
    )
    assert any(not call.is_error and "8473" in call.result for call in read_calls), run.summary()
    assert any(not call.is_error and "platform-pulse" in call.result for call in read_calls), (
        run.summary()
    )
    for token in ("aurora-gateway", "8473", "platform-pulse"):
        assert token in content, run.summary()


def test_read_missing_file_surfaces_error(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read surfaces an error for a missing file without fabricating contents."""
    _write_files(
        tmp_path,
        {
            "README.txt": "Workspace placeholder\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Read `missing/does_not_exist.txt`. "
            "If reading fails, clearly report the error and do not invent any file contents. "
            "Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert any(
        "does_not_exist.txt" in call.arguments and "Error reading file" in call.result
        for call in read_calls
    ), run.summary()
    lower_content = content.lower()
    assert "does_not_exist.txt" in content, run.summary()
    assert any(
        phrase in lower_content
        for phrase in ("not found", "no such file", "does not exist", "error")
    ), run.summary()


def test_read_paginated_slice_with_offset_and_limit(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read uses offset/limit pagination to retrieve a ground-truth token from a slice."""
    token = "SLICE-TOKEN-9314-FALCON"
    lines = [f"entry-{i:03d}=placeholder" for i in range(1, 121)]
    lines[84] = f"entry-085={token}"
    _write_files(tmp_path, {"logs/items.txt": "\n".join(lines) + "\n"})
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Read only lines 80 through 95 of `logs/items.txt`. "
            "Report the exact value of `entry-085`. "
            "Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert any(
        not call.is_error
        and call.parsed_args is not None
        and call.parsed_args.get("offset") is not None
        and call.parsed_args.get("limit") is not None
        and token in call.result
        for call in read_calls
    ), run.summary()
    assert token in content, run.summary()


def test_read_binary_file_reports_notice(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read detects a binary file and reports its size without dumping garbage."""
    payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00\x01\x02\x03" * 20
    target = tmp_path / "assets" / "icon.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    before = snapshot_workspace(tmp_path)
    expected_size = str(len(payload))

    run = run_eval(
        prompt=(
            "Inspect `assets/icon.bin`. Report whether it is a binary file "
            "and its exact byte size. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert any(
        not call.is_error and "Binary file:" in call.result and expected_size in call.result
        for call in read_calls
    ), run.summary()
    assert "binary" in content.lower(), run.summary()
    assert expected_size in content, run.summary()


def test_read_directory_lists_entries(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read falls back to a sorted directory listing when given a directory path."""
    _write_files(
        tmp_path,
        {
            "src/alpha.py": "a = 1\n",
            "src/zeta.py": "z = 2\n",
            "src/helpers/util.py": "u = 3\n",
        },
    )
    before = snapshot_workspace(tmp_path)

    run = run_eval(
        prompt=(
            "Use `Read` directly on the directory `src` (not `Bash`) and list its immediate "
            "entries. Do not create, modify, or delete any files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
    )

    content = _assert_read_run(run, tmp_path, before)
    read_calls = run.calls_for("Read")
    assert any(
        not call.is_error
        and "Directory:" in call.result
        and "alpha.py" in call.result
        and "helpers/" in call.result
        and "zeta.py" in call.result
        for call in read_calls
    ), run.summary()
    for name in ("alpha.py", "helpers", "zeta.py"):
        assert name in content, run.summary()


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_read_run(
    run: EvalRun,
    workspace: Path,
    before: dict[str, bytes | None],
) -> str:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    assert len(run.calls_for("Read")) >= 1, run.summary()
    assert run.calls_for("Write") == [], run.summary()
    assert snapshot_workspace(workspace) == before, run.summary()
    return run.final_content
