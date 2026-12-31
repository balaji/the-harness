import asyncio
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

import pytest

from the_harness.tools import ToolContext, build_default_registry
from the_harness.tools.bash import BashTool
from the_harness.tools.read import ReadTool

SPILL_PATH_PATTERN = re.compile(r"saved to (\S+?\.log)\.")


class TestBashAsyncExecution:
    def test_does_not_block_event_loop(self) -> None:
        async def _run() -> tuple[str, int]:
            ticks = 0
            done = asyncio.Event()

            async def _ticker() -> None:
                nonlocal ticks
                while not done.is_set():
                    ticks += 1
                    await asyncio.sleep(0.02)

            async def _bash() -> str:
                try:
                    return await BashTool().execute(
                        {"command": "sleep 0.25 && echo ok"}, ToolContext()
                    )
                finally:
                    done.set()

            result, _ = await asyncio.gather(_bash(), _ticker())
            return result, ticks

        result, ticks = asyncio.run(_run())
        assert result.strip() == "ok"
        assert ticks >= 3

    def test_streams_stdout_and_stderr_to_sync_callback_incrementally(self) -> None:
        events: list[tuple[str, str, float]] = []
        started = time.monotonic()

        def _on_output(stream: str, chunk: str) -> None:
            events.append((stream, chunk, time.monotonic() - started))

        script = (
            "import sys, time; "
            "print('first', flush=True); "
            "print('warn', file=sys.stderr, flush=True); "
            "time.sleep(0.3); "
            "print('second', flush=True)"
        )
        command = _python_cmd(script)
        result = asyncio.run(
            BashTool().execute({"command": command}, ToolContext(on_tool_output=_on_output))
        )

        stdout_text = "".join(chunk for stream, chunk, _ in events if stream == "stdout")
        stderr_text = "".join(chunk for stream, chunk, _ in events if stream == "stderr")
        assert "first" in stdout_text
        assert "second" in stdout_text
        assert "warn" in stderr_text
        first_time = next(t for s, c, t in events if s == "stdout" and "first" in c)
        second_time = next(t for s, c, t in events if s == "stdout" and "second" in c)
        assert second_time - first_time >= 0.2
        assert "first" in result
        assert "second" in result
        assert "warn" in result

    def test_streams_stdout_and_stderr_to_async_callback(self) -> None:
        events: list[tuple[str, str]] = []

        async def _on_output(stream: str, chunk: str) -> None:
            await asyncio.sleep(0)
            events.append((stream, chunk))

        script = (
            "import sys; "
            "print('out-msg', flush=True); "
            "print('err-msg', file=sys.stderr, flush=True)"
        )
        asyncio.run(
            BashTool().execute(
                {"command": _python_cmd(script)}, ToolContext(on_tool_output=_on_output)
            )
        )

        assert any(s == "stdout" and "out-msg" in c for s, c in events)
        assert any(s == "stderr" and "err-msg" in c for s, c in events)

    def test_decodes_multibyte_utf8_across_chunk_boundary(self) -> None:
        script = "import sys; sys.stdout.buffer.write(b'a' * 4095 + 'é'.encode('utf-8'))"
        chunks: list[str] = []
        result = asyncio.run(
            BashTool().execute(
                {"command": _python_cmd(script)},
                ToolContext(on_tool_output=lambda _stream, chunk: chunks.append(chunk)),
            )
        )

        expected = "a" * 4095 + "é"
        assert result == expected
        assert "".join(chunks) == expected
        assert "\ufffd" not in result


class TestBashCwdAndTimeout:
    def test_cwd_defaults_relative_and_absolute(self, tmp_path: Path) -> None:
        workspace = tmp_path / "workspace"
        nested = workspace / "sub" / "dir"
        outside = tmp_path / "outside"
        nested.mkdir(parents=True)
        outside.mkdir()
        ctx = ToolContext(workspace_root=workspace)
        tool = BashTool()

        default_res = asyncio.run(tool.execute({"command": "pwd"}, ctx))
        assert Path(default_res.strip()).resolve() == workspace.resolve()

        rel_res = asyncio.run(tool.execute({"command": "pwd", "cwd": "sub/dir"}, ctx))
        assert Path(rel_res.strip()).resolve() == nested.resolve()

        abs_res = asyncio.run(tool.execute({"command": "pwd", "cwd": str(outside)}, ctx))
        assert Path(abs_res.strip()).resolve() == outside.resolve()

    def test_cwd_invalid_paths_return_clear_errors(self, tmp_path: Path) -> None:
        file_path = tmp_path / "not_a_dir.txt"
        file_path.write_text("hi", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)
        tool = BashTool()

        assert "does not exist" in asyncio.run(
            tool.execute({"command": "pwd", "cwd": "missing"}, ctx)
        )
        assert "not a directory" in asyncio.run(
            tool.execute({"command": "pwd", "cwd": str(file_path)}, ctx)
        )
        assert "must not be empty" in asyncio.run(
            tool.execute({"command": "pwd", "cwd": "  "}, ctx)
        )

    def test_timeout_override_cap_and_validation(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        tool = BashTool(timeout=60, max_timeout=2)

        started = time.monotonic()
        res = asyncio.run(tool.execute({"command": "sleep 10", "timeout": 1}, ctx))
        assert "timed out after 1s" in res
        assert time.monotonic() - started < 3

        capped_started = time.monotonic()
        capped_res = asyncio.run(tool.execute({"command": "sleep 10", "timeout": 999}, ctx))
        assert "timed out after 2s" in capped_res
        assert time.monotonic() - capped_started < 4

        for bad_timeout, expected in (
            (0, "positive integer"),
            (-5, "positive integer"),
            (True, "must be an integer"),
            ("2", "must be an integer"),
        ):
            assert expected in asyncio.run(
                tool.execute({"command": "true", "timeout": bad_timeout}, ctx)
            )

        registry = build_default_registry()
        dispatch_err = asyncio.run(
            registry.dispatch("Bash", json.dumps({"command": "true", "timeout": True}), ctx)
        )
        assert "timeout must be a integer" in dispatch_err

    def test_timeout_kills_process_group_children(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "child.pid"
        command = f"sleep 30 & echo $! > {shlex.quote(str(pid_file))}; wait"
        started = time.monotonic()
        result = asyncio.run(
            BashTool().execute(
                {"command": command, "timeout": 1},
                ToolContext(workspace_root=tmp_path),
            )
        )
        elapsed = time.monotonic() - started

        assert "timed out after 1s" in result
        assert elapsed < 3
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        _assert_pid_gone(child_pid)

    def test_cancellation_kills_process_group_children(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "child.pid"
        command = f"sleep 30 & echo $! > {shlex.quote(str(pid_file))}; wait"

        async def _run() -> None:
            task = asyncio.create_task(
                BashTool().execute({"command": command}, ToolContext(workspace_root=tmp_path))
            )
            deadline = time.monotonic() + 3
            while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
                if time.monotonic() > deadline:
                    task.cancel()
                    raise AssertionError("child PID file was not written in time")
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        _assert_pid_gone(child_pid)


class TestBashOutputAndSchema:
    def test_oversized_output_spills_to_readable_temp_file(self, tmp_path: Path) -> None:
        marker = "MIDDLE_SPILL_MARKER_42"
        script = f"print('H' * 12500 + '\\n{marker}\\n' + 'T' * 12500, end='')"
        expected_full = "H" * 12500 + f"\n{marker}\n" + "T" * 12500
        spill_path: Path | None = None
        try:
            result = asyncio.run(
                BashTool().execute(
                    {"command": _python_cmd(script)}, ToolContext(workspace_root=tmp_path)
                )
            )
            assert result.startswith("H" * 100)
            assert "T" * 100 in result
            assert marker not in result
            assert "more chars" in result
            spill_path = _extract_spill_path(result)
            assert spill_path.read_text(encoding="utf-8") == expected_full

            read_result = asyncio.run(
                ReadTool().execute(
                    {"file_path": str(spill_path)}, ToolContext(workspace_root=tmp_path)
                )
            )
            assert read_result.startswith("1\t" + "H" * 100)
            assert f"2\t{marker}" in read_result
            assert "3\t" + "T" * 100 in read_result
        finally:
            if spill_path is not None:
                spill_path.unlink(missing_ok=True)

    def test_output_within_limit_does_not_spill(self, tmp_path: Path) -> None:
        result = asyncio.run(
            BashTool(max_output_chars=100).execute(
                {"command": "printf '%0.sX' $(seq 1 100)"},
                ToolContext(workspace_root=tmp_path),
            )
        )
        assert result == "X" * 100
        assert "saved to" not in result

    def test_nonzero_exit_with_oversized_output_preserves_exit_code_and_spill(
        self, tmp_path: Path
    ) -> None:
        script = "import sys; print('A' * 12500 + 'MID' + 'B' * 12500); sys.exit(7)"
        spill_path: Path | None = None
        try:
            result = asyncio.run(
                BashTool().execute(
                    {"command": _python_cmd(script)}, ToolContext(workspace_root=tmp_path)
                )
            )
            assert result.startswith("Command exited with code 7:")
            spill_path = _extract_spill_path(result)
            assert "MID" in spill_path.read_text(encoding="utf-8")
        finally:
            if spill_path is not None:
                spill_path.unlink(missing_ok=True)

    def test_empty_output_and_nonzero_empty_output(self) -> None:
        tool = BashTool()
        assert asyncio.run(tool.execute({"command": "true"}, ToolContext())) == "(no output)"
        assert (
            asyncio.run(tool.execute({"command": "exit 3"}, ToolContext()))
            == "Command exited with code 3"
        )

    def test_catalog_schema_exposes_command_timeout_and_cwd(self) -> None:
        catalog = build_default_registry().catalog()
        bash_entry = next(entry for entry in catalog if entry["function"]["name"] == "Bash")
        params = bash_entry["function"]["parameters"]
        assert params["required"] == ["command"]
        assert set(params["properties"]) == {
            "command",
            "timeout",
            "cwd",
            "run_in_background",
            "unsandboxed",
        }
        assert params["properties"]["command"]["type"] == "string"
        assert params["properties"]["timeout"]["type"] == "integer"
        assert params["properties"]["cwd"]["type"] == "string"
        assert params["properties"]["run_in_background"]["type"] == "boolean"


def _python_cmd(script: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"


def _extract_spill_path(result: str) -> Path:
    match = SPILL_PATH_PATTERN.search(result)
    assert match is not None, f"expected spill file path in: {result!r}"
    return Path(match.group(1))


def _assert_pid_gone(pid: int) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
