from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sys
import time
from contextlib import suppress
from typing import TYPE_CHECKING

import pytest

from the_harness.config import Config, ModelSpec, PermissionRules, ProviderProfile
from the_harness.harness import Harness
from the_harness.prompt.builder import build_static_prefix
from the_harness.runtime import PermissionMode, PermissionPolicy
from the_harness.runtime.tool_execution import classify_execution_result, request_tool_approval
from the_harness.session import ToolCallRecord
from the_harness.tools import (
    BackgroundTaskError,
    BackgroundTaskManager,
    TaskOutputTool,
    TaskStopTool,
    ToolContext,
)
from the_harness.tools.bash import BashTool
from the_harness.tui.activity import format_tool_activity
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TASK_ID_RE = re.compile(r"Started background task (bg-\d+)")


def _group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_until(predicate: Callable[[], bool], *, limit_seconds: float = 5.0) -> None:
    deadline = time.monotonic() + limit_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"Condition not met within {limit_seconds}s")


def _extract_task_id(start_result: str) -> str:
    match = _TASK_ID_RE.search(start_result)
    assert match is not None, f"Could not find task ID in: {start_result!r}"
    return match.group(1)


def _kill_group_quietly(pid: int | None) -> None:
    if pid is not None and _group_alive(pid):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)


def _test_config() -> Config:
    return Config(
        provider="test",
        model="test-model",
        base_url="https://example.test/v1",
        api_key_env="TEST_API_KEY",
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={
            "test": ProviderProfile(
                name="test",
                base_url="https://example.test/v1",
                default_model="test-model",
                api_key_env="TEST_API_KEY",
                requires_api_key=False,
            )
        },
        models={"test:test-model": ModelSpec(id="test-model", provider="test")},
    )


class TestBackgroundTaskManager:
    def test_start_list_incremental_logs_and_exit_detection(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager()
            try:
                script = (
                    f"{sys.executable} -c "
                    '"import sys, time; '
                    "print('line-1', flush=True); "
                    "print('err-1', file=sys.stderr, flush=True); "
                    "time.sleep(0.25); "
                    "print('line-2', flush=True)\""
                )
                info = await manager.start(script, tmp_path)
                assert info.task_id == "bg-1"
                assert info.status == "running"
                assert info.pid is not None

                tasks = manager.list_tasks()
                assert [t.task_id for t in tasks] == ["bg-1"]

                await _wait_until(
                    lambda: (
                        "line-1" in manager.read_output("bg-1", offset=0).output
                        and "err-1" in manager.read_output("bg-1", offset=0).output
                    )
                )
                first = manager.read_output("bg-1")
                assert "line-1" in first.output
                assert "err-1" in first.output

                await _wait_until(lambda: manager.list_tasks()[0].status == "completed")
                second = manager.read_output("bg-1")
                assert "line-2" in second.output
                assert "line-1" not in second.output
                assert second.info.status == "completed"
                assert second.info.returncode == 0

                replay = manager.read_output("bg-1", offset=0)
                assert "line-1" in replay.output
                assert "line-2" in replay.output

                empty_tail = manager.read_output("bg-1")
                assert empty_tail.output == ""
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_nonzero_exit_reports_failed_status(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager()
            try:
                cmd = f"{sys.executable} -c \"import sys; print('boom', flush=True); sys.exit(7)\""
                info = await manager.start(cmd, tmp_path)
                await _wait_until(lambda: manager.list_tasks()[0].status != "running")
                final = manager.read_output(info.task_id)
                assert final.info.status == "failed"
                assert final.info.returncode == 7
                assert "boom" in final.output
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_bounded_buffer_evicts_oldest_output_and_reports_dropped_chars(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager(max_buffer_chars=120)
            try:
                cmd = (
                    f"{sys.executable} -c "
                    "\"for i in range(40): print(f'entry-{i:02d}-payload', flush=True)\""
                )
                info = await manager.start(cmd, tmp_path)
                await _wait_until(lambda: manager.list_tasks()[0].status == "completed")

                sliced = manager.read_output(info.task_id, offset=0, limit=500)
                assert sliced.dropped_chars > 0
                assert sliced.start_offset == sliced.info.base_offset
                assert "entry-00-payload" not in sliced.output
                assert "entry-39-payload" in sliced.output

                part = manager.read_output(info.task_id, offset=sliced.start_offset, limit=20)
                assert len(part.output) == 20
                assert part.has_more is True
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_redacts_secrets_in_logs_and_command_summary(self, tmp_path: Path) -> None:
        async def _run() -> None:
            secret = "my-super-secret-value-99"
            manager = BackgroundTaskManager(get_secrets=lambda: (secret,))
            try:
                cmd = (
                    f"{sys.executable} -c "
                    f'"import sys; '
                    f"print('hdr Bearer tok_abc123456', flush=True); "
                    f"print('val={secret}', flush=True); "
                    f"sys.stdout.write('key=sk-1234567890abcdef'); "
                    f'sys.stdout.flush()" # {secret}'
                )
                info = await manager.start(cmd, tmp_path)
                assert secret not in info.command
                assert "[REDACTED]" in info.command

                await _wait_until(lambda: manager.list_tasks()[0].status == "completed")
                log = manager.read_output(info.task_id)
                assert secret not in log.output
                assert "tok_abc123456" not in log.output
                assert "sk-1234567890abcdef" not in log.output
                assert log.output.count("[REDACTED]") >= 3
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_stop_terminates_process_group_including_child_processes(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "child.pid"
            manager = BackgroundTaskManager(kill_grace_seconds=0.3)
            try:
                cmd = (
                    f"{sys.executable} -c "
                    '"import subprocess, sys, time; '
                    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
                    'time.sleep(60)"'
                )
                info = await manager.start(cmd, tmp_path)
                assert info.pid is not None
                await _wait_until(pid_file.exists)
                child_pid = int(pid_file.read_text(encoding="utf-8").strip())
                assert _group_alive(info.pid)

                stopped_info, was_running = await manager.stop(info.task_id)
                assert was_running is True
                assert stopped_info.status == "killed"
                await _wait_until(lambda: not _group_alive(info.pid))
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)

                already_info, was_running_again = await manager.stop(info.task_id)
                assert was_running_again is False
                assert already_info.status == "killed"
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_optional_timeout_marks_task_timed_out(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager(kill_grace_seconds=0.2)
            try:
                cmd = f'{sys.executable} -c "import time; time.sleep(30)"'
                info = await manager.start(cmd, tmp_path, timeout_seconds=0.25)
                assert info.pid is not None
                await _wait_until(lambda: manager.list_tasks()[0].status == "timed_out")
                assert not _group_alive(info.pid)
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_active_limit_and_completed_eviction(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager(max_tasks=2, max_active_tasks=1)
            try:
                first = await manager.start(f"{sys.executable} -c \"print('done')\"", tmp_path)
                await _wait_until(lambda: manager.list_tasks()[0].status == "completed")
                second = await manager.start(f"{sys.executable} -c \"print('done2')\"", tmp_path)
                await _wait_until(
                    lambda: all(t.status == "completed" for t in manager.list_tasks())
                )
                third = await manager.start(
                    f'{sys.executable} -c "import time; time.sleep(30)"', tmp_path
                )
                ids = [t.task_id for t in manager.list_tasks()]
                assert first.task_id not in ids
                assert ids == [second.task_id, third.task_id]

                with pytest.raises(BackgroundTaskError, match="Maximum active"):
                    await manager.start(f"{sys.executable} -c \"print('blocked')\"", tmp_path)
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_stop_kills_sigterm_ignoring_child_after_leader_exits(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "stubborn.pid"
            child_script = tmp_path / "child.py"
            child_script.write_text(
                "import os, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            parent_script = tmp_path / "parent.py"
            parent_script.write_text(
                "import subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, {str(child_script)!r}])\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            manager = BackgroundTaskManager(kill_grace_seconds=0.25)
            info_pid: int | None = None
            child_pid: int | None = None
            try:
                info = await manager.start(f"{sys.executable} {parent_script}", tmp_path)
                info_pid = info.pid
                assert info_pid is not None
                await _wait_until(pid_file.exists)
                child_pid = int(pid_file.read_text(encoding="utf-8").strip())

                stopped_info, was_running = await manager.stop(info.task_id)
                assert was_running is True
                assert stopped_info.status == "killed"
                await _wait_until(lambda: not _group_alive(info_pid))
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                await manager.aclose()
                _kill_group_quietly(info_pid)
                if child_pid is not None:
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(child_pid, signal.SIGKILL)

        asyncio.run(_run())

    def test_stop_kills_background_child_after_shell_leader_exits(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "detached.pid"
            child_code = (
                "import os, time; "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "print('bg-child-ready', flush=True); "
                "time.sleep(60)"
            )
            manager = BackgroundTaskManager(kill_grace_seconds=0.2)
            info_pid: int | None = None
            child_pid: int | None = None
            try:
                info = await manager.start(f"{sys.executable} -c {child_code!r} &", tmp_path)
                info_pid = info.pid
                assert info_pid is not None
                await _wait_until(pid_file.exists)
                child_pid = int(pid_file.read_text(encoding="utf-8").strip())
                await _wait_until(
                    lambda: "bg-child-ready" in manager.read_output(info.task_id, offset=0).output
                )
                await asyncio.sleep(0.1)
                assert _group_alive(info_pid)

                stopped_info, was_running = await manager.stop(info.task_id)
                assert was_running is True
                assert stopped_info.status == "killed"
                await _wait_until(lambda: not _group_alive(info_pid))
                with pytest.raises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                await manager.aclose()
                _kill_group_quietly(info_pid)
                if child_pid is not None:
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(child_pid, signal.SIGKILL)

        asyncio.run(_run())

    def test_concurrent_stop_and_aclose_wait_for_termination(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "grace.pid"
            child_code = (
                "import os, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            manager = BackgroundTaskManager(kill_grace_seconds=0.3)
            info_pid: int | None = None
            try:
                info = await manager.start(f"{sys.executable} -c {child_code!r}", tmp_path)
                info_pid = info.pid
                assert info_pid is not None
                await _wait_until(pid_file.exists)

                stop_1 = asyncio.create_task(manager.stop(info.task_id))
                stop_2 = asyncio.create_task(manager.stop(info.task_id))
                close_task = asyncio.create_task(manager.aclose())
                (res_1, ran_1), (res_2, ran_2), _ = await asyncio.gather(stop_1, stop_2, close_task)
                assert sorted([ran_1, ran_2]) == [False, True]
                assert res_1.status == "killed"
                assert res_2.status == "killed"
                assert not _group_alive(info_pid)
            finally:
                await manager.aclose()
                _kill_group_quietly(info_pid)

        asyncio.run(_run())

    def test_aclose_waits_for_inflight_timeout_termination(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "timeout.pid"
            child_code = (
                "import os, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            manager = BackgroundTaskManager(kill_grace_seconds=0.5)
            info_pid: int | None = None
            try:
                info = await manager.start(
                    f"{sys.executable} -c {child_code!r}", tmp_path, timeout_seconds=0.4
                )
                info_pid = info.pid
                assert info_pid is not None
                await _wait_until(pid_file.exists)
                await _wait_until(lambda: manager._tasks[info.task_id].stopping)
                await manager.aclose()
                assert not _group_alive(info_pid)
                assert manager.list_tasks()[0].status == "timed_out"
            finally:
                await manager.aclose()
                _kill_group_quietly(info_pid)

        asyncio.run(_run())

    def test_partial_line_secret_total_chars_and_overflow_boundary(self, tmp_path: Path) -> None:
        async def _run() -> None:
            secret = "very-long-sensitive-token-1234567890"
            manager = BackgroundTaskManager(get_secrets=lambda: (secret,), max_buffer_chars=80)
            try:
                partial_cmd = (
                    f"{sys.executable} -c "
                    f"\"import sys, time; sys.stdout.write('tok={secret}'); "
                    'sys.stdout.flush(); time.sleep(10)"'
                )
                info = await manager.start(partial_cmd, tmp_path)
                await _wait_until(
                    lambda: "[REDACTED]" in manager.read_output(info.task_id, offset=0).output
                )
                log = manager.read_output(info.task_id)
                assert secret not in log.output
                assert log.next_offset == log.info.total_chars
                assert log.has_more is False
                await manager.stop(info.task_id)

                overflow_payload = ("x" * 60) + secret + ("y" * 20)
                overflow_cmd = (
                    f"{sys.executable} -c "
                    f'"import sys; sys.stdout.write({overflow_payload!r}); sys.stdout.flush()"'
                )
                info2 = await manager.start(overflow_cmd, tmp_path)
                await _wait_until(
                    lambda: any(
                        t.task_id == info2.task_id and t.status == "completed"
                        for t in manager.list_tasks()
                    )
                )
                log2 = manager.read_output(info2.task_id, offset=0, limit=500)
                assert secret not in log2.output
                assert "1234567890" not in log2.output
                assert "[REDACTED]" in log2.output
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_sync_close_under_running_loop_returns_promptly(self, tmp_path: Path) -> None:
        async def _run() -> None:
            pid_file = tmp_path / "sync_loop.pid"
            child_code = (
                "import os, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            manager = BackgroundTaskManager(kill_grace_seconds=2.0)
            info_pid: int | None = None
            try:
                info = await manager.start(f"{sys.executable} -c {child_code!r}", tmp_path)
                info_pid = info.pid
                assert info_pid is not None
                await _wait_until(pid_file.exists)
                start = time.monotonic()
                manager.close()
                elapsed = time.monotonic() - start
                assert elapsed < 0.5
                await _wait_until(lambda: not _group_alive(info_pid))
            finally:
                await manager.aclose()
                _kill_group_quietly(info_pid)

        asyncio.run(_run())


class TestBackgroundTools:
    def test_bash_task_output_and_task_stop_end_to_end(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager(kill_grace_seconds=0.2)
            ctx = ToolContext(workspace_root=tmp_path, background_tasks=manager)
            bash = BashTool()
            task_output = TaskOutputTool()
            task_stop = TaskStopTool()
            try:
                assert await task_output.execute({}, ctx) == "No background tasks."

                cmd = (
                    f"{sys.executable} -c "
                    "\"import time; print('READY-42', flush=True); time.sleep(30)\""
                )
                started = await bash.execute({"command": cmd, "run_in_background": True}, ctx)
                task_id = _extract_task_id(started)
                assert classify_execution_result("Bash", started) == (False, "success")

                listing = await task_output.execute({}, ctx)
                assert task_id in listing
                assert "status=running" in listing

                await _wait_until(
                    lambda: "READY-42" in manager.read_output(task_id, offset=0).output
                )
                logs = await task_output.execute({"task_id": task_id}, ctx)
                assert "READY-42" in logs
                assert classify_execution_result("TaskOutput", logs) == (False, "success")

                stopped = await task_stop.execute({"task_id": task_id}, ctx)
                assert f"Stopped task {task_id}" in stopped
                assert classify_execution_result("TaskStop", stopped) == (False, "success")

                stopped_again = await task_stop.execute({"task_id": task_id}, ctx)
                assert "was already killed" in stopped_again
            finally:
                await manager.aclose()

        asyncio.run(_run())

    def test_validation_and_missing_manager_errors(self, tmp_path: Path) -> None:
        async def _run() -> None:
            ctx_no_mgr = ToolContext(workspace_root=tmp_path)
            bash = BashTool()
            task_output = TaskOutputTool()
            task_stop = TaskStopTool()

            assert "not available" in await bash.execute(
                {"command": "echo hi", "run_in_background": True}, ctx_no_mgr
            )
            assert "not available" in await task_output.execute({}, ctx_no_mgr)
            assert "not available" in await task_stop.execute({"task_id": "bg-1"}, ctx_no_mgr)

            manager = BackgroundTaskManager()
            ctx = ToolContext(workspace_root=tmp_path, background_tasks=manager)
            assert "boolean" in await bash.execute(
                {"command": "echo hi", "run_in_background": "yes"}, ctx
            )
            assert "Unknown background task ID" in await task_output.execute(
                {"task_id": "bg-99"}, ctx
            )
            assert "Unknown background task ID" in await task_stop.execute(
                {"task_id": "bg-99"}, ctx
            )
            assert "non-negative" in await task_output.execute(
                {"task_id": "bg-1", "offset": -1}, ctx
            )
            assert "positive integer" in await task_output.execute(
                {"task_id": "bg-1", "limit": 0}, ctx
            )
            assert "must not be empty" in await task_output.execute({"task_id": "   "}, ctx)
            assert "is required" in await task_stop.execute({"task_id": "   "}, ctx)

        asyncio.run(_run())

    def test_task_list_collapses_and_truncates_multiline_command(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager(kill_grace_seconds=0.2)
            ctx = ToolContext(workspace_root=tmp_path, background_tasks=manager)
            task_output = TaskOutputTool()
            try:
                long_body = "a" * 220
                cmd = f"{sys.executable} -c \"print('ok')\n# {long_body}\""
                info = await manager.start(cmd, tmp_path)
                listing = await task_output.execute({}, ctx)
                lines = listing.splitlines()
                assert len(lines) == 2
                assert info.task_id in lines[1]
                assert "cmd=" in lines[1]
                assert lines[1].endswith("…")
            finally:
                await manager.aclose()

        asyncio.run(_run())


class TestBackgroundPermissionsAndCleanup:
    def test_permission_policy_enforces_rules_and_tiers(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)
        bash = BashTool()
        task_output = TaskOutputTool()
        task_stop = TaskStopTool()
        bg_args = {"command": "python3 -m http.server", "run_in_background": True}

        plan = PermissionPolicy(mode=PermissionMode.plan)
        assert plan.evaluate(bash, bg_args, ctx).action == "deny"
        assert plan.evaluate(task_stop, {"task_id": "bg-1"}, ctx).action == "deny"
        assert plan.evaluate(task_output, {}, ctx).action == "allow"

        ask = PermissionPolicy(
            mode=PermissionMode.ask,
            rules=PermissionRules(allow_commands=("git status",), deny_commands=("rm -rf",)),
        )
        assert ask.evaluate(bash, bg_args, ctx).action == "ask"
        assert "background shell command" in ask.evaluate(bash, bg_args, ctx).reason
        assert (
            ask.evaluate(bash, {"command": "git status", "run_in_background": True}, ctx).action
            == "allow"
        )
        assert ask.evaluate(task_output, {}, ctx).action == "allow"
        stop_eval = ask.evaluate(task_stop, {"task_id": "bg-1"}, ctx)
        assert stop_eval.action == "ask"
        assert "terminates a background shell task" in stop_eval.reason

        auto_with_deny = PermissionPolicy(
            mode=PermissionMode.auto,
            rules=PermissionRules(deny_commands=("rm -rf",), deny_tools=("TaskStop",)),
        )
        assert auto_with_deny.evaluate(bash, bg_args, ctx).action == "allow"
        assert (
            auto_with_deny.evaluate(
                bash, {"command": "rm -rf /", "run_in_background": True}, ctx
            ).action
            == "deny"
        )
        assert auto_with_deny.evaluate(task_stop, {"task_id": "bg-1"}, ctx).action == "deny"

    def test_headless_ask_mode_fails_closed_for_background_launch(self, tmp_path: Path) -> None:
        async def _run() -> None:
            manager = BackgroundTaskManager()
            ctx = ToolContext(workspace_root=tmp_path, background_tasks=manager)
            bash = BashTool()
            args = {
                "command": f"{sys.executable} -c 'import time; time.sleep(60)'",
                "run_in_background": True,
            }
            policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=None)
            evaluation = policy.evaluate(bash, args, ctx)
            assert evaluation.action == "ask"
            assert "background shell command" in evaluation.reason
            tool_call = ToolCallRecord(id="call-bg-1", name="Bash", arguments=json.dumps(args))
            denial = await request_tool_approval(policy, tool_call, bash, args, evaluation)
            assert denial is not None
            assert "no approval handler is configured" in denial
            assert manager.list_tasks() == []

        asyncio.run(_run())

    def test_harness_aclose_and_sync_close_cleanup_survivors(self, tmp_path: Path) -> None:
        async def _run_aclose() -> int:
            harness = Harness(config=_test_config(), workspace_root=tmp_path)
            info = await harness.background_tasks.start(
                f'{sys.executable} -c "import time; time.sleep(60)"', tmp_path
            )
            assert info.pid is not None
            assert _group_alive(info.pid)
            await harness.aclose()
            return info.pid

        pid_async = asyncio.run(_run_aclose())
        assert not _group_alive(pid_async)

        started_pids: list[int] = []

        async def _start_orphan(harness: Harness) -> None:
            info = await harness.background_tasks.start(
                f'{sys.executable} -c "import time; time.sleep(60)"', tmp_path
            )
            assert info.pid is not None
            started_pids.append(info.pid)

        harness = Harness(config=_test_config(), workspace_root=tmp_path)
        asyncio.run(_start_orphan(harness))
        try:
            assert len(started_pids) == 1
            harness.close()
            assert not _group_alive(started_pids[0])
        finally:
            if started_pids and _group_alive(started_pids[0]):
                os.killpg(started_pids[0], signal.SIGKILL)

    def test_prompt_guidance_and_tui_formatting(self) -> None:
        prefix = build_static_prefix(["Bash", "TaskOutput", "TaskStop"])
        assert "run_in_background: true" in prefix
        assert "`TaskOutput`" in prefix
        assert "`TaskStop`" in prefix

        assert extract_tool_target("TaskOutput", '{"task_id": "bg-3"}') == "bg-3"
        assert extract_tool_target("TaskStop", '{"task_id": "bg-3"}') == "bg-3"
        assert format_tool_activity("TaskOutput", "{}") == "Checking task..."
        assert format_tool_activity("TaskOutput", '{"task_id": "bg-3"}') == "Checking task bg-3"
        assert format_tool_activity("TaskStop", '{"task_id": "bg-3"}') == "Stopping task bg-3"
