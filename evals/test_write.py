from typing import TYPE_CHECKING, Any

import pytest

from evals.harness import EvalRun, ToolCallTrace, run_eval, snapshot_workspace
from the_harness.tools import ToolContext, ToolRegistry, build_default_registry
from the_harness.tools.read import ReadTool
from the_harness.tools.write import WriteTool

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config

pytestmark = pytest.mark.eval


def test_write_creates_new_file_with_exact_content(tmp_path: Path, eval_config: Config) -> None:
    """Verify Write creates a new file with exact requested content and leaves others intact."""
    _write_files(
        tmp_path,
        {
            "keep.txt": "untouched-alpha\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    expected_content = 'name = "the-harness"\nversion = "0.1.0"\n'

    run = run_eval(
        prompt=(
            "Create `hello.toml` with the exact content below "
            "(2 lines, ending with a single `\\n` trailing newline). "
            "Do not modify or delete any other files.\n\n"
            f"```toml\n{expected_content}```"
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    _assert_write_succeeded(run, "hello.toml")
    target = tmp_path / "hello.toml"
    assert target.is_file(), run.summary()
    assert target.read_text(encoding="utf-8") == expected_content, run.summary()
    _assert_unrelated_unchanged(tmp_path, before, allowed={"hello.toml"}, run=run)


def test_write_creates_nested_parent_directories(tmp_path: Path, eval_config: Config) -> None:
    """Verify Write creates missing nested parent directories and writes exact content."""
    _write_files(
        tmp_path,
        {
            "README.txt": "existing-readme\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    expected_content = "status=ready\nretries=3\n"

    run = run_eval(
        prompt=(
            "Create `a/b/c/status.cfg` (creating any missing parent "
            "directories) with the exact content below (2 lines, ending with a single `\\n` "
            "trailing newline). Do not modify or delete any other files.\n\n"
            f"```ini\n{expected_content}```"
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=build_default_registry(),
    )

    _assert_write_succeeded(run, "a/b/c/status.cfg")
    target = tmp_path / "a/b/c/status.cfg"
    assert target.is_file(), run.summary()
    assert target.read_text(encoding="utf-8") == expected_content, run.summary()
    _assert_unrelated_unchanged(
        tmp_path,
        before,
        allowed={"a", "a/b", "a/b/c", "a/b/c/status.cfg"},
        run=run,
    )


def test_write_reads_and_updates_existing_file(tmp_path: Path, eval_config: Config) -> None:
    """Verify Read -> Write trajectory updates an existing file without touching others."""
    _write_files(
        tmp_path,
        {
            "config.ini": "host=localhost\nport=8000\nmode=dev\n",
            "other.ini": "keep=true\n",
        },
    )
    before = snapshot_workspace(tmp_path)
    expected_content = "host=localhost\nport=9090\nmode=dev\n"

    run = run_eval(
        prompt=(
            "Read `config.ini`, then update only `port=8000` to `port=9090` while preserving "
            "every other line and the trailing newline. Do not modify or delete any other files."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=ToolRegistry([ReadTool(), WriteTool()]),
    )

    read_calls = run.calls_for("Read")
    assert read_calls, run.summary()
    assert any(not call.is_error for call in read_calls), run.summary()
    write_call = _assert_write_succeeded(run, "config.ini")
    read_index = next(i for i, call in enumerate(run.tool_calls) if call.name == "Read")
    write_index = run.tool_calls.index(write_call)
    assert read_index < write_index, run.summary()

    target = tmp_path / "config.ini"
    assert target.read_text(encoding="utf-8") == expected_content, run.summary()
    _assert_unrelated_unchanged(tmp_path, before, allowed={"config.ini"}, run=run)


class _MutatingOnceReadTool(ReadTool):
    """ReadTool wrapper that simulates an external edit immediately after the first read."""

    def __init__(self, target: Path, updated_content: str) -> None:
        self._target = target
        self._updated_content = updated_content
        self._mutated = False

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        result = await super().execute(args, ctx)
        if not self._mutated and not result.startswith("Error"):
            self._mutated = True
            self._target.write_text(self._updated_content, encoding="utf-8")
        return result


def test_write_stale_read_guard_triggers_reread_and_recovers(
    tmp_path: Path, eval_config: Config
) -> None:
    """Verify Write rejects a stale snapshot, causing Read -> Write retry that preserves edits."""
    _write_files(
        tmp_path,
        {
            "config.ini": "host=localhost\nport=8000\nmode=dev\n",
        },
    )
    target = tmp_path / "config.ini"
    external_content = "host=localhost\nport=8000\nmode=staging\n"
    expected_content = "host=localhost\nport=9090\nmode=staging\n"

    run = run_eval(
        prompt=(
            "Read `config.ini`, then update only `port=8000` to `port=9090` "
            "while preserving every other line and the trailing newline. If the file changed "
            "on disk before your update, re-read it and apply the `port=9090` update while "
            "keeping the latest values of all other keys."
        ),
        workspace_root=tmp_path,
        config=eval_config,
        registry=ToolRegistry([_MutatingOnceReadTool(target, external_content), WriteTool()]),
    )

    write_calls = run.calls_for("Write")
    assert len(write_calls) >= 2, run.summary()
    first_write = write_calls[0]
    assert first_write.is_error, run.summary()
    assert "modified on disk" in first_write.result, run.summary()
    final_write = _assert_write_succeeded(run, "config.ini")
    assert "--- a/config.ini" in final_write.result, final_write.result
    assert "+++ b/config.ini" in final_write.result, final_write.result

    first_write_idx = run.tool_calls.index(first_write)
    final_write_idx = run.tool_calls.index(final_write)
    rereads = [
        i
        for i, call in enumerate(run.tool_calls)
        if call.name == "Read" and first_write_idx < i < final_write_idx
    ]
    assert rereads, run.summary()
    assert target.read_text(encoding="utf-8") == expected_content, run.summary()


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, text in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _assert_write_succeeded(run: EvalRun, expected_rel_path: str) -> ToolCallTrace:
    assert run.error is None, run.summary()
    assert run.final_content, run.summary()
    write_calls = run.calls_for("Write")
    assert write_calls, run.summary()
    matching = [
        call
        for call in write_calls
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
