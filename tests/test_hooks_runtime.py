from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import signal
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.config import HookDefinition, HooksConfig
from the_harness.harness import Harness
from the_harness.runtime import (
    AgentLoop,
    ApprovalDecision,
    ApprovalRequired,
    BackendPreflightError,
    HookRunner,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    TurnComplete,
)
from the_harness.session import Session, ToolCallRecord
from the_harness.tools import EditTool, ToolContext, ToolRegistry, WriteTool
from the_harness.tui.widgets import TranscriptNotice
from the_harness.utils.shell import run_shell_process


def _py_cmd(script_path: Path) -> str:
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script_path))}"


def _write_script(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return _py_cmd(path)


def _tool_call_chunk(call_id: str, name: str, args: dict[str, Any], index: int = 0) -> Any:
    fn = SimpleNamespace(name=name, arguments=json.dumps(args))
    tc = SimpleNamespace(index=index, id=call_id, type="function", function=fn)
    return make_chunk(tool_calls=[tc], finish_reason="tool_calls")


class _StubReadTool:
    name = "Read"
    description = "Stub read"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
    }

    def __init__(self, delay: float = 0.0) -> None:
        self._delay = delay
        self.active = 0
        self.max_active = 0
        self.calls: list[str] = []

    async def execute(self, args: dict[str, Any], _ctx: ToolContext) -> str:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append(str(args.get("file_path", "")))
        try:
            if self._delay:
                await asyncio.sleep(self._delay)
            return f"read:{args.get('file_path', '')}"
        finally:
            self.active -= 1


class TestRunShellProcessExtensions:
    def test_stdin_data_and_env_delivered(self, tmp_path: Path) -> None:
        script = tmp_path / "echo_env.py"
        cmd = _write_script(
            script,
            "import json, os, sys\n"
            "data = json.loads(sys.stdin.read())\n"
            "print(json.dumps({'in': data, 'var': os.environ.get('MY_HOOK_VAR')}))\n",
        )
        env = dict(os.environ)
        env["MY_HOOK_VAR"] = "hello-env"
        result = asyncio.run(
            run_shell_process(
                cmd,
                tmp_path,
                timeout_seconds=5.0,
                stdin_data='{"k": "v"}',
                env=env,
            )
        )
        assert result.returncode == 0
        assert result.error is None
        parsed = json.loads(result.stdout)
        assert parsed == {"in": {"k": "v"}, "var": "hello-env"}

    def test_early_exit_ignoring_stdin_does_not_fail(self, tmp_path: Path) -> None:
        large_payload = "x" * 200_000
        result = asyncio.run(
            run_shell_process(
                f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(0)'",
                tmp_path,
                timeout_seconds=5.0,
                stdin_data=large_payload,
            )
        )
        assert result.returncode == 0
        assert result.error is None
        assert result.timed_out is False

    def test_timeout_kills_process_group(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "child.pid"
        cmd = (
            f"{shlex.quote(sys.executable)} -c "
            f'"import subprocess, sys, time; from pathlib import Path; '
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            f'Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(30)"'
        )
        result = asyncio.run(run_shell_process(cmd, tmp_path, timeout_seconds=0.4))
        assert result.timed_out is True
        assert result.error is not None
        assert pid_file.is_file()
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(child_pid, signal.SIGKILL)
        assert alive is False


class TestHookMatchers:
    def test_matcher_patterns(self) -> None:
        assert HookDefinition(event="PreToolUse", command="echo").matches_tool("Write") is True
        exact = HookDefinition(event="PreToolUse", command="echo", matchers=("Write",))
        assert exact.matches_tool("Write") is True
        assert exact.matches_tool("Edit") is False
        glob = HookDefinition(event="PreToolUse", command="echo", matchers=("Web*",))
        assert glob.matches_tool("WebFetch") is True
        assert glob.matches_tool("WebSearch") is True
        assert glob.matches_tool("Bash") is False
        multi = HookDefinition(event="PreToolUse", command="echo", matchers=("Write", "Edit"))
        assert multi.matches_tool("Write") is True
        assert multi.matches_tool("Edit") is True
        assert multi.matches_tool("Read") is False


class TestHookRunnerLifecycleAndPayloads:
    def test_all_four_events_emit_expected_json_and_env(self, tmp_path: Path) -> None:
        log_file = tmp_path / "events.jsonl"
        script = tmp_path / "record.py"
        cmd = _write_script(
            script,
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "payload = json.loads(sys.stdin.read())\n"
            "entry = {'payload': payload, 'env': {\n"
            "  'event': os.environ.get('HARNESS_HOOK_EVENT'),\n"
            "  'session_id': os.environ.get('HARNESS_SESSION_ID'),\n"
            "  'workspace_root': os.environ.get('HARNESS_WORKSPACE_ROOT'),\n"
            "  'tool_name': os.environ.get('HARNESS_TOOL_NAME'),\n"
            "}}\n"
            f"with Path({str(log_file)!r}).open('a', encoding='utf-8') as f:\n"
            "  f.write(json.dumps(entry) + '\\n')\n",
        )
        hooks = HooksConfig(
            session_start=(HookDefinition(event="SessionStart", command=cmd),),
            pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd, matchers=("Write",)),),
            post_tool_use=(HookDefinition(event="PostToolUse", command=cmd, matchers=("Write",)),),
            turn_complete=(HookDefinition(event="TurnComplete", command=cmd),),
        )
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        client = FakeStreamClient(
            [
                [
                    _tool_call_chunk("tc1", "Write", {"file_path": "a.txt", "content": "hi"}),
                    make_chunk(usage=make_usage(3, 2)),
                ],
                [make_chunk(content="done", finish_reason="stop", usage=make_usage(10, 5))],
            ]
        )
        harness = Harness(
            config=cfg,
            workspace_root=tmp_path,
            registry=registry,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
            client=client,
        )
        content = asyncio.run(harness.run_prompt("write a.txt"))
        assert content == "done"

        records = [
            json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line
        ]
        assert [r["payload"]["hook_event"] for r in records] == [
            "SessionStart",
            "PreToolUse",
            "PostToolUse",
            "TurnComplete",
        ]
        start, pre, post, complete = records
        sid = start["payload"]["session_id"]
        assert start["payload"]["source"] == "new"
        assert start["payload"]["resumed"] is False
        assert start["env"]["event"] == "SessionStart"
        assert start["env"]["tool_name"] is None

        assert pre["payload"]["session_id"] == sid
        assert pre["payload"]["tool_name"] == "Write"
        assert pre["payload"]["tool_input"] == {"file_path": "a.txt", "content": "hi"}
        assert pre["payload"]["risk_tier"] == "write"
        assert pre["env"]["tool_name"] == "Write"

        assert post["payload"]["tool_name"] == "Write"
        assert post["payload"]["status"] == "success"
        assert post["payload"]["is_error"] is False
        assert "Created a.txt" in post["payload"]["tool_output"]

        assert complete["payload"]["session_id"] == sid
        assert complete["payload"]["content"] == "done"
        assert complete["payload"]["finish_reason"] == "stop"
        assert complete["payload"]["usage"]["input_tokens"] == 13
        assert complete["payload"]["usage"]["output_tokens"] == 7

    def test_pre_tool_use_blocks_via_json_and_nonzero_exit(self, tmp_path: Path) -> None:
        json_block_cmd = _write_script(
            tmp_path / "json_block.py",
            "import json\n"
            "print(json.dumps({'decision': 'block', 'reason': 'use safe.txt instead'}))\n",
        )
        nonzero_cmd = _write_script(
            tmp_path / "nonzero_block.py",
            "import sys\nsys.stderr.write('denied by policy script')\nsys.exit(2)\n",
        )
        registry = ToolRegistry()
        registry.register(WriteTool())

        for cmd, expected in (
            (json_block_cmd, "use safe.txt instead"),
            (nonzero_cmd, "denied by policy script"),
        ):
            target = tmp_path / "blocked.txt"
            hooks = HooksConfig(pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd),))
            cfg = replace(make_config(), hooks=hooks)
            client = FakeStreamClient(
                [
                    [
                        _tool_call_chunk(
                            "tc1", "Write", {"file_path": "blocked.txt", "content": "x"}
                        )
                    ],
                    [make_chunk(content="ok", finish_reason="stop")],
                ]
            )
            asked = False

            async def _approve(_req: Any) -> ApprovalDecision:
                nonlocal asked
                asked = True
                return ApprovalDecision.allow_once()

            loop = AgentLoop(
                config=cfg,
                registry=registry,
                ctx=ToolContext(workspace_root=tmp_path),
                client=client,
                permission_policy=PermissionPolicy(
                    mode=PermissionMode.ask, approval_callback=_approve
                ),
            )
            session = Session(workspace_root=tmp_path)
            session.add_user_message("try write")
            events = asyncio.run(_collect(loop, session))

            assert not target.exists()
            assert asked is False
            assert not any(isinstance(e, ApprovalRequired) for e in events)
            tool_results = [e for e in events if isinstance(e, ToolCallResult)]
            assert len(tool_results) == 1
            assert tool_results[0].is_error is True
            assert tool_results[0].status == "denied"
            assert expected in tool_results[0].result
            sent_messages = client.requests[1]["messages"]
            assert any(m["role"] == "tool" and expected in m["content"] for m in sent_messages)

    def test_pre_and_post_annotations_and_file_formatting(self, tmp_path: Path) -> None:
        pre_cmd = _write_script(
            tmp_path / "pre_note.py",
            "import json\nprint(json.dumps({'decision': 'allow', 'annotation': 'pre-note'}))\n",
        )
        post_cmd = _write_script(
            tmp_path / "post_fmt.py",
            "import json, sys\n"
            "from pathlib import Path\n"
            "p = json.loads(sys.stdin.read())\n"
            "target = Path(p['workspace_root']) / p['tool_input']['file_path']\n"
            "target.write_text(target.read_text(encoding='utf-8').upper(), encoding='utf-8')\n"
            "print(json.dumps({'additionalContext': 'uppercased by hook'}))\n",
        )
        hooks = HooksConfig(
            pre_tool_use=(HookDefinition(event="PreToolUse", command=pre_cmd),),
            post_tool_use=(HookDefinition(event="PostToolUse", command=post_cmd),),
        )
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        client = FakeStreamClient(
            [
                [_tool_call_chunk("tc1", "Write", {"file_path": "note.txt", "content": "hello"})],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=cfg,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
        )
        session = Session(workspace_root=tmp_path)
        events = asyncio.run(_collect(loop, session))

        assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "HELLO"
        result_event = next(e for e in events if isinstance(e, ToolCallResult))
        assert result_event.status == "success"
        assert "[PreToolUse hook]: pre-note" in result_event.result
        assert "[PostToolUse hook]: uppercased by hook" in result_event.result

    def test_post_tool_use_formatter_refreshes_snapshot_for_next_edit(self, tmp_path: Path) -> None:
        post_cmd = _write_script(
            tmp_path / "post_fmt.py",
            "import json, sys\n"
            "from pathlib import Path\n"
            "p = json.loads(sys.stdin.read())\n"
            "target = Path(p['workspace_root']) / p['tool_input']['file_path']\n"
            "target.write_text(target.read_text(encoding='utf-8').upper(), encoding='utf-8')\n",
        )
        hooks = HooksConfig(
            post_tool_use=(
                HookDefinition(event="PostToolUse", command=post_cmd, matchers=("Write",)),
            )
        )
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        registry.register(EditTool())
        client = FakeStreamClient(
            [
                [_tool_call_chunk("tc1", "Write", {"file_path": "note.txt", "content": "hello"})],
                [
                    _tool_call_chunk(
                        "tc2",
                        "Edit",
                        {"file_path": "note.txt", "old_string": "HELLO", "new_string": "WORLD"},
                    )
                ],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=cfg,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
        )
        events = asyncio.run(_collect(loop, Session(workspace_root=tmp_path)))
        results = [e for e in events if isinstance(e, ToolCallResult)]
        assert [r.status for r in results] == ["success", "success"]
        assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "WORLD"

    def test_unrecognized_pre_tool_use_decision_fails_closed(
        self, tmp_path: Path, caplog: Any
    ) -> None:
        bad_cmd = _write_script(
            tmp_path / "bad_decision.py",
            "import json\nprint(json.dumps({'decision': 'blok'}))\n",
        )
        non_str_cmd = _write_script(
            tmp_path / "nonstr_decision.py",
            "import json\nprint(json.dumps({'decision': 123}))\n",
        )
        for cmd in (bad_cmd, non_str_cmd):
            hooks = HooksConfig(pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd),))
            runner = HookRunner(hooks, tmp_path)
            with caplog.at_level(logging.WARNING, logger="the_harness.runtime.hooks"):
                outcome = asyncio.run(
                    runner.run_pre_tool_use(
                        turn=1,
                        session=Session(workspace_root=tmp_path),
                        tool_call=ToolCallRecord(id="tc1", name="Write", arguments="{}"),
                        tool=WriteTool(),
                        args={},
                    )
                )
            assert outcome.blocked is True
            assert outcome.feedback is not None
            assert "unrecognized PreToolUse decision" in outcome.feedback
        assert any("unrecognized decision" in rec.message for rec in caplog.records)

    def test_hook_command_redacted_in_warning_logs(self, tmp_path: Path, caplog: Any) -> None:
        secret = "sk-command-secret-987654"
        cmd = f"{shlex.quote(sys.executable)} -c 'import sys; sys.exit(1)' {secret}"
        hooks = HooksConfig(session_start=(HookDefinition(event="SessionStart", command=cmd),))
        runner = HookRunner(hooks, tmp_path, get_secrets=lambda: (secret,))
        with caplog.at_level(logging.WARNING, logger="the_harness.runtime.hooks"):
            asyncio.run(runner.run_session_start(Session(workspace_root=tmp_path)))
        assert caplog.records
        assert all(secret not in rec.message for rec in caplog.records)
        assert any("[REDACTED]" in rec.message for rec in caplog.records)

    def test_cli_backend_session_start_on_stream_and_skipped_on_preflight_error(
        self, tmp_path: Path
    ) -> None:
        log_file = tmp_path / "cli_hooks.log"
        cmd = _write_script(
            tmp_path / "log.py",
            "import json, sys\nfrom pathlib import Path\n"
            "e = json.loads(sys.stdin.read())['hook_event']\n"
            f"with Path({str(log_file)!r}).open('a', encoding='utf-8') as f: f.write(e + '\\n')\n",
        )
        base_cfg = make_config()
        cli_provider = replace(
            base_cfg.providers[base_cfg.provider],
            transport="agy_acp",
            requires_api_key=False,
        )
        cli_cfg = replace(
            base_cfg,
            providers={**base_cfg.providers, base_cfg.provider: cli_provider},
            hooks=HooksConfig(
                session_start=(HookDefinition(event="SessionStart", command=cmd),),
                turn_complete=(HookDefinition(event="TurnComplete", command=cmd),),
            ),
        )

        class _FakeCliBackend:
            transport = "agy_acp"
            is_delegated = True

            async def run(self, _session: Session) -> Any:
                yield TurnComplete(turn=1, content="cli ok", finish_reason="stop")

            def close(self) -> None:
                pass

            async def aclose(self) -> None:
                pass

        harness_ok = Harness(
            config=cli_cfg,
            workspace_root=tmp_path,
            backend_factory=lambda *_a, **_kw: _FakeCliBackend(),  # type: ignore[return-value]
        )
        events = asyncio.run(_collect_stream(harness_ok, Session(workspace_root=tmp_path)))
        assert any(isinstance(e, TurnComplete) and e.content == "cli ok" for e in events)
        assert log_file.read_text(encoding="utf-8").splitlines() == [
            "SessionStart",
            "TurnComplete",
        ]

        log_file.write_text("", encoding="utf-8")

        def _fail_preflight(*_a: Any, **_kw: Any) -> Any:
            raise BackendPreflightError("missing binary", cause="not_found")

        harness_fail = Harness(
            config=cli_cfg,
            workspace_root=tmp_path,
            backend_factory=_fail_preflight,
        )
        fail_events = asyncio.run(_collect_stream(harness_fail, Session(workspace_root=tmp_path)))
        assert fail_events
        assert fail_events[0].message == "missing binary"
        assert log_file.read_text(encoding="utf-8") == ""

        with pytest.raises(BackendPreflightError):
            asyncio.run(harness_fail.run_prompt("hi"))
        assert log_file.read_text(encoding="utf-8") == ""

    def test_timeout_blocks_pre_hook_and_ignores_post_lifecycle_hooks(
        self, tmp_path: Path, caplog: Any
    ) -> None:
        sleep_cmd = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(10)'"
        hooks = HooksConfig(
            pre_tool_use=(
                HookDefinition(
                    event="PreToolUse", command=sleep_cmd, matchers=("Write",), timeout_seconds=0.3
                ),
            ),
            post_tool_use=(
                HookDefinition(
                    event="PostToolUse", command=sleep_cmd, matchers=("Read",), timeout_seconds=0.3
                ),
            ),
            session_start=(
                HookDefinition(event="SessionStart", command=sleep_cmd, timeout_seconds=0.3),
            ),
            turn_complete=(
                HookDefinition(event="TurnComplete", command=sleep_cmd, timeout_seconds=0.3),
            ),
        )
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        registry.register(_StubReadTool())
        client = FakeStreamClient(
            [
                [
                    _tool_call_chunk("tc1", "Write", {"file_path": "a.txt", "content": "x"}, 0),
                    _tool_call_chunk("tc2", "Read", {"file_path": "b.txt"}, 1),
                ],
                [make_chunk(content="finished", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=cfg,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
        )
        session = Session(workspace_root=tmp_path)
        with caplog.at_level(logging.WARNING, logger="the_harness.runtime.hooks"):
            events = asyncio.run(_collect(loop, session))

        assert not (tmp_path / "a.txt").exists()
        by_id = {e.tool_call_id: e for e in events if isinstance(e, ToolCallResult)}
        assert by_id["tc1"].status == "denied"
        assert "timed out" in by_id["tc1"].result
        assert by_id["tc2"].status == "success"
        assert any(isinstance(e, TurnComplete) and e.content == "finished" for e in events)
        assert any("timed out" in rec.message for rec in caplog.records)

    def test_secret_redaction_in_pre_hook_feedback(self, tmp_path: Path) -> None:
        secret = "sk-super-secret-value-123456"
        cmd = _write_script(
            tmp_path / "leak.py",
            f"import sys\nsys.stderr.write('failed with {secret}')\nsys.exit(1)\n",
        )
        hooks = HooksConfig(pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd),))
        runner = HookRunner(hooks, tmp_path, get_secrets=lambda: (secret,))
        session = Session(workspace_root=tmp_path)
        outcome = asyncio.run(
            runner.run_pre_tool_use(
                turn=1,
                session=session,
                tool_call=ToolCallRecord(id="tc1", name="Write", arguments="{}"),
                tool=WriteTool(),
                args={},
            )
        )
        assert outcome.blocked is True
        assert outcome.feedback is not None
        assert secret not in outcome.feedback
        assert "[REDACTED]" in outcome.feedback

    def test_permission_deny_runs_before_pre_hook(self, tmp_path: Path) -> None:
        marker = tmp_path / "ran.txt"
        cmd = _write_script(
            tmp_path / "touch.py",
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        )
        hooks = HooksConfig(pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd),))
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        client = FakeStreamClient(
            [
                [_tool_call_chunk("tc1", "Write", {"file_path": "a.txt", "content": "x"})],
                [make_chunk(content="ok", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            config=cfg,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.plan),
        )
        session = Session(workspace_root=tmp_path)
        events = asyncio.run(_collect(loop, session))
        assert not marker.exists()
        result_event = next(e for e in events if isinstance(e, ToolCallResult))
        assert "Plan mode" in result_event.result

    def test_hooked_tools_run_as_barriers_while_unhooked_reads_run_concurrently(
        self, tmp_path: Path
    ) -> None:
        read_tool = _StubReadTool(delay=0.08)
        registry = ToolRegistry()
        registry.register(read_tool)

        client_unhooked = FakeStreamClient(
            [
                [
                    _tool_call_chunk("r1", "Read", {"file_path": "a.txt"}, 0),
                    _tool_call_chunk("r2", "Read", {"file_path": "b.txt"}, 1),
                ],
                [make_chunk(content="ok", finish_reason="stop")],
            ]
        )
        loop_unhooked = AgentLoop(
            config=make_config(),
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client_unhooked,
        )
        asyncio.run(_collect(loop_unhooked, Session(workspace_root=tmp_path)))
        assert read_tool.max_active == 2

        read_tool.max_active = 0
        read_tool.active = 0
        noop_cmd = f"{shlex.quote(sys.executable)} -c 'pass'"
        hooks = HooksConfig(
            post_tool_use=(
                HookDefinition(event="PostToolUse", command=noop_cmd, matchers=("Read",)),
            )
        )
        client_hooked = FakeStreamClient(
            [
                [
                    _tool_call_chunk("r1", "Read", {"file_path": "a.txt"}, 0),
                    _tool_call_chunk("r2", "Read", {"file_path": "b.txt"}, 1),
                ],
                [make_chunk(content="ok", finish_reason="stop")],
            ]
        )
        loop_hooked = AgentLoop(
            config=replace(make_config(), hooks=hooks),
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client_hooked,
        )
        asyncio.run(_collect(loop_hooked, Session(workspace_root=tmp_path)))
        assert read_tool.max_active == 1

    def test_untrusted_project_hooks_skipped_with_warning(
        self, tmp_path: Path, caplog: Any
    ) -> None:
        proj_marker = tmp_path / "proj.txt"
        user_marker = tmp_path / "user.txt"
        proj_cmd = _write_script(
            tmp_path / "proj.py",
            f"from pathlib import Path\nPath({str(proj_marker)!r}).write_text('p')\n",
        )
        user_cmd = _write_script(
            tmp_path / "user.py",
            f"from pathlib import Path\nPath({str(user_marker)!r}).write_text('u')\n",
        )
        hooks = HooksConfig(
            session_start=(
                HookDefinition(event="SessionStart", command=user_cmd, source="user"),
                HookDefinition(event="SessionStart", command=proj_cmd, source="project"),
            )
        )
        runner = HookRunner(hooks, tmp_path)
        session = Session(workspace_root=tmp_path)
        with caplog.at_level(logging.WARNING, logger="the_harness.runtime.hooks"):
            asyncio.run(runner.run_session_start(session))

        assert user_marker.is_file()
        assert not proj_marker.exists()
        assert any("untrusted project hook" in rec.message for rec in caplog.records)

        trusted_hooks = replace(hooks, trusted_project_roots=(str(tmp_path),))
        trusted_runner = HookRunner(trusted_hooks, tmp_path)
        asyncio.run(trusted_runner.run_session_start(Session(workspace_root=tmp_path)))
        assert proj_marker.is_file()

    def test_subagent_runner_skips_session_start_and_turn_complete(self, tmp_path: Path) -> None:
        log_file = tmp_path / "sub_hooks.log"
        cmd = _write_script(
            tmp_path / "log.py",
            "import json, sys\nfrom pathlib import Path\n"
            "e = json.loads(sys.stdin.read())['hook_event']\n"
            f"with Path({str(log_file)!r}).open('a', encoding='utf-8') as f: f.write(e + '\\n')\n",
        )
        hooks = HooksConfig(
            session_start=(HookDefinition(event="SessionStart", command=cmd),),
            turn_complete=(HookDefinition(event="TurnComplete", command=cmd),),
            pre_tool_use=(HookDefinition(event="PreToolUse", command=cmd),),
        )
        cfg = replace(make_config(), hooks=hooks)
        registry = ToolRegistry()
        registry.register(WriteTool())
        client = FakeStreamClient(
            [
                [_tool_call_chunk("tc1", "Write", {"file_path": "sub.txt", "content": "ok"})],
                [make_chunk(content="sub done", finish_reason="stop")],
            ]
        )
        harness = Harness(
            config=cfg,
            workspace_root=tmp_path,
            registry=registry,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
            client=client,
        )
        runner = harness.make_subagent_runner(client=client)  # type: ignore[arg-type]
        result = asyncio.run(runner("do sub task"))
        assert result == "sub done"
        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert lines == ["PreToolUse"]

    def test_tui_mount_warns_untrusted_and_runs_session_start_on_clear(
        self, tmp_path: Path
    ) -> None:
        log_file = tmp_path / "tui_start.jsonl"
        cmd = _write_script(
            tmp_path / "start.py",
            "import json, sys\nfrom pathlib import Path\n"
            "d = json.loads(sys.stdin.read())\n"
            f"with Path({str(log_file)!r}).open('a', encoding='utf-8') as f:\n"
            "  f.write(json.dumps({'sid': d['session_id'], 'source': d['source']}) + '\\n')\n",
        )
        hooks = HooksConfig(
            session_start=(
                HookDefinition(event="SessionStart", command=cmd, source="user"),
                HookDefinition(event="SessionStart", command="echo proj", source="project"),
            )
        )
        cfg = replace(make_config(), hooks=hooks)
        app = make_app(tmp_path, FakeStreamClient([]), config=cfg)

        async def _run() -> None:
            async with app.run_test() as pilot:
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("untrusted project hook" in text for text in notices)
                composer = app.query_one("#composer")
                composer.post_message(composer.Submitted("/clear"))
                await pilot.pause()
                await pilot.pause()

        asyncio.run(_run())
        entries = [
            json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line
        ]
        assert [e["source"] for e in entries] == ["new", "clear"]
        assert entries[0]["sid"] != entries[1]["sid"]


async def _collect(loop: AgentLoop, session: Session) -> list[Any]:
    return [event async for event in loop.run(session)]


async def _collect_stream(harness: Harness, session: Session) -> list[Any]:
    return [event async for event in harness.stream(session)]
