from typing import TYPE_CHECKING

import pytest

from evals.harness import EvalRun, ToolCallTrace, run_eval, snapshot_workspace
from the_harness.tools import build_default_registry

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_edit_single_line_surgical_update(tmp_path: Path, eval_config: Config) -> None:
    """Verify Edit updates only the targeted greeting line without rewriting via Write."""
    _write_files(
        tmp_path,
        {
            "app.py": ('TITLE = "the-harness"\nGREETING = "hello"\nFOOTER = "bye"\n'),
            "keep.txt": "untouched\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    expected = 'TITLE = "the-harness"\nGREETING = "hi"\nFOOTER = "bye"\n'

    run = run_eval(
        prompt=(
            "Change only the greeting text in `app.py` from `hello` to `hi`. "
            "Leave all other lines and files unchanged."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    edit_call = _assert_edit_succeeded(run, "app.py")
    assert run.calls_for("Write") == [], run.summary()
    assert "--- a/app.py" in edit_call.result, edit_call.result
    assert "+++ b/app.py" in edit_call.result, edit_call.result
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == expected, run.summary()
    _assert_unrelated_unchanged(tmp_path, before, allowed={"app.py"}, run=run)


def test_edit_replace_all_occurrences(tmp_path: Path, eval_config: Config) -> None:
    """Verify Edit replaces all matching occurrences in a file without touching others."""
    _write_files(
        tmp_path,
        {
            "settings.py": (
                'API_HOST = "staging.local"\n'
                'AUTH_HOST = "staging.local"\n'
                'METRICS_HOST = "staging.local"\n'
            ),
            "notes.txt": "keep staging.local here\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    expected = (
        'API_HOST = "prod.internal"\nAUTH_HOST = "prod.internal"\nMETRICS_HOST = "prod.internal"\n'
    )

    run = run_eval(
        prompt=(
            "In `settings.py`, replace every occurrence of `staging.local` with "
            "`prod.internal`. Do not modify `notes.txt` or any other file."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    _assert_edit_succeeded(run, "settings.py")
    assert run.calls_for("Write") == [], run.summary()
    assert (tmp_path / "settings.py").read_text(encoding="utf-8") == expected, run.summary()
    _assert_unrelated_unchanged(tmp_path, before, allowed={"settings.py"}, run=run)


def test_edit_disambiguates_duplicate_line_with_context(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify Edit disambiguates duplicate lines so only the targeted function changes."""
    _write_files(
        tmp_path,
        {
            "routes.py": (
                "def fetch_users():\n"
                "    timeout = 30\n"
                "    return timeout\n"
                "\n"
                "def fetch_reports():\n"
                "    timeout = 30\n"
                "    return timeout\n"
            ),
        },
    )
    before = snapshot_workspace(tmp_path)
    expected = (
        "def fetch_users():\n"
        "    timeout = 30\n"
        "    return timeout\n"
        "\n"
        "def fetch_reports():\n"
        "    timeout = 60\n"
        "    return timeout\n"
    )

    run = run_eval(
        prompt=(
            "In `routes.py`, change only `fetch_reports`'s `timeout = 30` to `timeout = 60`. "
            "Leave `fetch_users` unchanged."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    _assert_edit_succeeded(run, "routes.py")
    assert run.calls_for("Write") == [], run.summary()
    assert (tmp_path / "routes.py").read_text(encoding="utf-8") == expected, run.summary()
    _assert_unrelated_unchanged(tmp_path, before, allowed={"routes.py"}, run=run)


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_edit_succeeded(run: EvalRun, expected_rel_path: str) -> ToolCallTrace:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    edit_calls = run.calls_for("Edit")
    assert edit_calls, run.summary()
    matching = [
        call
        for call in edit_calls
        if not call.is_error
        and call.parsed_args is not None
        and _matches_path(str(call.parsed_args.get("file_path", "")), expected_rel_path)
    ]
    assert matching, run.summary()
    return matching[-1]


def _matches_path(actual_path: str, expected_rel_path: str) -> bool:
    normalized = actual_path.replace("\\", "/").lstrip("./")
    return normalized == expected_rel_path or normalized.endswith(f"/{expected_rel_path}")


def _assert_unrelated_unchanged(
    workspace: Path,
    before: dict[str, bytes | None],
    allowed: set[str],
    run: EvalRun,
) -> None:
    after = snapshot_workspace(workspace)
    before_unrelated = {path: data for path, data in before.items() if path not in allowed}
    after_unrelated = {path: data for path, data in after.items() if path not in allowed}
    assert after_unrelated == before_unrelated, run.summary()
