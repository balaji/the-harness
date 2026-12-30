from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from evals import harness as eval_harness
from the_harness import _build_parser, app
from the_harness import harness as harness_module
from the_harness.config import Config, PermissionRules, load_config
from the_harness.headless import EXIT_PERMISSION_DENIED, HeadlessEventTracker
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequired,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
)
from the_harness.session import Session
from the_harness.tools import ToolContext, ToolRegistry, build_default_registry
from the_harness.tools.bash import BashTool
from the_harness.tools.read import ReadTool


class _FakeCompletions:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)

    async def create(self, **kwargs: Any) -> Any:
        chunks = self._responses.pop(0)

        async def _gen() -> Any:
            for chunk in chunks:
                yield chunk

        return _gen()


class _FakeAsyncClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


class _RecordingTool:
    def __init__(self, name: str, risk_tier: str, result: str = "ok") -> None:
        self.name = name
        self.description = f"Recording {name}"
        self.risk_tier = risk_tier
        self.parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "path": {"type": "string"},
                "filePath": {"type": "string"},
                "command": {"type": "string"},
                "cwd": {"type": "string"},
                "name": {"type": "string"},
                "url": {"type": "string"},
                "query": {"type": "string"},
            },
        }
        self._result = result
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        self.calls.append(dict(args))
        return self._result


def _tool_stream(call_id: str, name: str, args: dict[str, Any] | str) -> list[Any]:
    raw_args = args if isinstance(args, str) else json.dumps(args)
    tc = SimpleNamespace(
        index=0,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=raw_args),
        model_extra=None,
    )
    delta = SimpleNamespace(content=None, tool_calls=[tc], refusal=None, model_extra=None)
    return [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")], usage=None
        )
    ]


def _text_stream(content: str) -> list[Any]:
    delta = SimpleNamespace(content=content, tool_calls=None, refusal=None, model_extra=None)
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")], usage=None)
    ]


def _config():
    return load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


def _run_loop(
    client: Any,
    registry: ToolRegistry,
    ctx: ToolContext,
    policy: PermissionPolicy | None = None,
) -> tuple[list[AgentEvent], Session]:
    session = Session(workspace_root=ctx.workspace_root)
    loop = AgentLoop(_config(), registry, ctx, client=client, permission_policy=policy)

    async def _collect() -> list[AgentEvent]:
        return [event async for event in loop.run(session, "go")]

    return asyncio.run(_collect()), session


class TestDecisionMatrix:
    @pytest.mark.parametrize(
        ("mode", "tool_name", "risk_tier", "args_fn", "expected"),
        [
            # Workspace read_only tools allowed in plan, ask, auto_edit, auto
            (
                PermissionMode.plan,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (
                PermissionMode.ask,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (
                PermissionMode.auto_edit,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (
                PermissionMode.auto,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (PermissionMode.plan, "Glob", "read_only", lambda ws, ext: {}, "allow"),
            (PermissionMode.plan, "Grep", "read_only", lambda ws, ext: {}, "allow"),
            (
                PermissionMode.plan,
                "LSP",
                "read_only",
                lambda ws, ext: {"filePath": "a.py"},
                "allow",
            ),
            (PermissionMode.plan, "Skill", "read_only", lambda ws, ext: {"name": "demo"}, "allow"),
            # External read_only tools
            (
                PermissionMode.plan,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "deny",
            ),
            (
                PermissionMode.ask,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "ask",
            ),
            (
                PermissionMode.auto_edit,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "ask",
            ),
            (
                PermissionMode.auto,
                "Read",
                "read_only",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "allow",
            ),
            (PermissionMode.plan, "Glob", "read_only", lambda ws, ext: {"path": str(ext)}, "deny"),
            (PermissionMode.plan, "Grep", "read_only", lambda ws, ext: {"path": str(ext)}, "deny"),
            (
                PermissionMode.plan,
                "LSP",
                "read_only",
                lambda ws, ext: {"filePath": str(ext / "o.py")},
                "deny",
            ),
            # Workspace write tools
            (PermissionMode.plan, "Write", "write", lambda ws, ext: {"file_path": "a.txt"}, "deny"),
            (PermissionMode.ask, "Write", "write", lambda ws, ext: {"file_path": "a.txt"}, "ask"),
            (
                PermissionMode.auto_edit,
                "Write",
                "write",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (
                PermissionMode.auto,
                "Write",
                "write",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (PermissionMode.plan, "Edit", "write", lambda ws, ext: {"file_path": "a.txt"}, "deny"),
            (PermissionMode.ask, "Edit", "write", lambda ws, ext: {"file_path": "a.txt"}, "ask"),
            (
                PermissionMode.auto_edit,
                "Edit",
                "write",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            (
                PermissionMode.auto,
                "Edit",
                "write",
                lambda ws, ext: {"file_path": "a.txt"},
                "allow",
            ),
            # External write tools
            (
                PermissionMode.plan,
                "Write",
                "write",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "deny",
            ),
            (
                PermissionMode.ask,
                "Write",
                "write",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "ask",
            ),
            (
                PermissionMode.auto_edit,
                "Write",
                "write",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "ask",
            ),
            (
                PermissionMode.auto,
                "Write",
                "write",
                lambda ws, ext: {"file_path": str(ext / "o.txt")},
                "allow",
            ),
            # Execute tools
            (
                PermissionMode.plan,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "echo hi"},
                "deny",
            ),
            (PermissionMode.ask, "Bash", "execute", lambda ws, ext: {"command": "echo hi"}, "ask"),
            (
                PermissionMode.auto_edit,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "echo hi"},
                "ask",
            ),
            (
                PermissionMode.auto,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "echo hi"},
                "allow",
            ),
            (
                PermissionMode.plan,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "ls", "cwd": str(ext)},
                "deny",
            ),
            (
                PermissionMode.ask,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "ls", "cwd": str(ext)},
                "ask",
            ),
            (
                PermissionMode.auto_edit,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "ls", "cwd": str(ext)},
                "ask",
            ),
            (
                PermissionMode.auto,
                "Bash",
                "execute",
                lambda ws, ext: {"command": "ls", "cwd": str(ext)},
                "allow",
            ),
            # External network tools (WebFetch / WebSearch)
            (
                PermissionMode.plan,
                "WebFetch",
                "read_only",
                lambda ws, ext: {"url": "https://example.com"},
                "deny",
            ),
            (
                PermissionMode.ask,
                "WebFetch",
                "read_only",
                lambda ws, ext: {"url": "https://example.com"},
                "ask",
            ),
            (
                PermissionMode.auto_edit,
                "WebFetch",
                "read_only",
                lambda ws, ext: {"url": "https://example.com"},
                "ask",
            ),
            (
                PermissionMode.auto,
                "WebFetch",
                "read_only",
                lambda ws, ext: {"url": "https://example.com"},
                "allow",
            ),
            (
                PermissionMode.plan,
                "WebSearch",
                "read_only",
                lambda ws, ext: {"query": "python"},
                "deny",
            ),
            (
                PermissionMode.ask,
                "WebSearch",
                "read_only",
                lambda ws, ext: {"query": "python"},
                "ask",
            ),
            (
                PermissionMode.auto_edit,
                "WebSearch",
                "read_only",
                lambda ws, ext: {"query": "python"},
                "ask",
            ),
            (
                PermissionMode.auto,
                "WebSearch",
                "read_only",
                lambda ws, ext: {"query": "python"},
                "allow",
            ),
        ],
    )
    def test_four_mode_matrix(
        self,
        tmp_path: Path,
        mode: PermissionMode,
        tool_name: str,
        risk_tier: str,
        args_fn: Any,
        expected: str,
    ) -> None:
        workspace = tmp_path / "ws"
        external = tmp_path / "ext"
        workspace.mkdir()
        external.mkdir()
        policy = PermissionPolicy(mode=mode)
        tool = _RecordingTool(tool_name, risk_tier)
        ctx = ToolContext(workspace_root=workspace)

        evaluation = policy.evaluate(tool, args_fn(workspace, external), ctx)

        assert evaluation.action == expected


class TestAgentLoopPermissions:
    def test_defaults_to_auto_mode_allows_write_and_execute(self, tmp_path: Path) -> None:
        assert PermissionPolicy().mode is PermissionMode.auto
        assert (
            harness_module.Harness(config=_config(), workspace_root=tmp_path).permission_policy.mode
            is PermissionMode.auto
        )
        assert app._resolve_permission_policy(SimpleNamespace(), None).mode is PermissionMode.auto

        writer = _RecordingTool("Write", "write")
        write_client = _FakeAsyncClient(
            [_tool_stream("c1", "Write", {"file_path": "a.txt"}), _text_stream("done")]
        )
        write_loop = AgentLoop(
            _config(),
            ToolRegistry([writer]),
            ToolContext(workspace_root=tmp_path),
            client=write_client,
        )
        assert write_loop.permission_policy.mode is PermissionMode.auto

        async def _collect(loop: AgentLoop) -> list[AgentEvent]:
            return [event async for event in loop.run(Session(workspace_root=tmp_path), "go")]

        write_events = asyncio.run(_collect(write_loop))
        assert len(writer.calls) == 1
        assert not any(isinstance(e, ApprovalRequired) for e in write_events)

        bash = _RecordingTool("Bash", "execute")
        exec_client = _FakeAsyncClient(
            [_tool_stream("c2", "Bash", {"command": "echo hi"}), _text_stream("done")]
        )
        exec_loop = AgentLoop(
            _config(),
            ToolRegistry([bash]),
            ToolContext(workspace_root=tmp_path),
            client=exec_client,
        )
        assert exec_loop.permission_policy.mode is PermissionMode.auto

        exec_events = asyncio.run(_collect(exec_loop))
        assert len(bash.calls) == 1
        assert not any(isinstance(e, ApprovalRequired) for e in exec_events)

    def test_auto_edit_mode_allows_write_and_fails_closed_on_execute(self, tmp_path: Path) -> None:
        bash = _RecordingTool("Bash", "execute")
        exec_client = _FakeAsyncClient(
            [_tool_stream("c2", "Bash", {"command": "echo hi"}), _text_stream("blocked")]
        )
        exec_loop = AgentLoop(
            _config(),
            ToolRegistry([bash]),
            ToolContext(workspace_root=tmp_path),
            client=exec_client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto_edit),
        )

        async def _collect(loop: AgentLoop) -> list[AgentEvent]:
            return [event async for event in loop.run(Session(workspace_root=tmp_path), "go")]

        exec_events = asyncio.run(_collect(exec_loop))
        assert bash.calls == []
        relevant = [
            e
            for e in exec_events
            if isinstance(e, (ToolCallStart, ApprovalRequired, ToolCallResult))
        ]
        assert [type(e) for e in relevant] == [ToolCallStart, ApprovalRequired, ToolCallResult]
        result = relevant[2]
        assert isinstance(result, ToolCallResult)
        assert result.is_error is True
        assert "no approval handler" in result.result

    def test_plan_mode_hard_denies_without_approval_event(self, tmp_path: Path) -> None:
        writer = _RecordingTool("Write", "write")
        client = _FakeAsyncClient(
            [_tool_stream("c1", "Write", {"file_path": "a.txt"}), _text_stream("ok")]
        )
        events, _ = _run_loop(
            client,
            ToolRegistry([writer]),
            ToolContext(workspace_root=tmp_path),
            PermissionPolicy(mode=PermissionMode.plan),
        )

        assert writer.calls == []
        assert not any(isinstance(e, ApprovalRequired) for e in events)
        results = [e for e in events if isinstance(e, ToolCallResult)]
        assert len(results) == 1
        assert results[0].is_error is True
        assert "read-only Plan mode" in results[0].result

    def test_deny_with_verbatim_feedback_and_event_ordering(self, tmp_path: Path) -> None:
        writer = _RecordingTool("Write", "write")
        seen_requests: list[ApprovalRequest] = []
        feedback = "Use foo.txt instead of bar.txt!"

        async def _deny(req: ApprovalRequest) -> ApprovalDecision:
            seen_requests.append(req)
            return ApprovalDecision.deny(feedback=feedback)

        client = _FakeAsyncClient(
            [_tool_stream("c1", "Write", {"file_path": "bar.txt"}), _text_stream("ok")]
        )
        events, session = _run_loop(
            client,
            ToolRegistry([writer]),
            ToolContext(workspace_root=tmp_path),
            PermissionPolicy(mode=PermissionMode.ask, approval_callback=_deny),
        )

        assert writer.calls == []
        assert len(seen_requests) == 1
        relevant = [
            e for e in events if isinstance(e, (ToolCallStart, ApprovalRequired, ToolCallResult))
        ]
        assert [type(e) for e in relevant] == [ToolCallStart, ApprovalRequired, ToolCallResult]
        result = relevant[2]
        assert isinstance(result, ToolCallResult)
        assert result.is_error is True
        assert feedback in result.result
        assert any(
            msg.role == "tool" and feedback in (msg.content or "") for msg in session.messages
        )

    def test_invalid_calls_fail_before_permission_prompt(self, tmp_path: Path) -> None:
        prompted = False

        async def _callback(req: ApprovalRequest) -> ApprovalDecision:
            nonlocal prompted
            prompted = True
            return ApprovalDecision.allow_once()

        registry = build_default_registry()
        client = _FakeAsyncClient(
            [
                _tool_stream("c1", "NoSuchTool", "{}"),
                _tool_stream("c2", "Write", "{bad json"),
                _tool_stream("c3", "Write", {"file_path": "a.txt"}),
                _text_stream("done"),
            ]
        )
        events, _ = _run_loop(
            client,
            registry,
            ToolContext(workspace_root=tmp_path),
            PermissionPolicy(mode=PermissionMode.ask, approval_callback=_callback),
        )

        assert prompted is False
        assert not any(isinstance(e, ApprovalRequired) for e in events)
        results = [e for e in events if isinstance(e, ToolCallResult)]
        assert len(results) == 3
        assert all(r.is_error for r in results)


class TestBoundariesAndSensitiveGuardrails:
    def test_traversal_tilde_and_symlink_enforcement(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_file = outside / "secret.txt"
        outside_file.write_text("hi", encoding="utf-8")
        (fake_home / "notes.txt").write_text("home", encoding="utf-8")

        link_file = ws / "escape.txt"
        link_file.symlink_to(outside_file)
        link_dir = ws / "escape_dir"
        link_dir.symlink_to(outside)

        policy = PermissionPolicy(mode=PermissionMode.auto_edit)
        ctx = ToolContext(workspace_root=ws)
        read_tool = _RecordingTool("Read", "read_only")
        write_tool = _RecordingTool("Write", "write")

        assert (
            policy.evaluate(read_tool, {"file_path": "../outside/secret.txt"}, ctx).action == "ask"
        )
        assert policy.evaluate(read_tool, {"file_path": "~/notes.txt"}, ctx).action == "ask"
        assert policy.evaluate(read_tool, {"file_path": "escape.txt"}, ctx).action == "ask"
        assert (
            policy.evaluate(write_tool, {"file_path": "escape_dir/new_file.txt"}, ctx).action
            == "ask"
        )

    def test_sensitive_files_exemptions_and_symlink_to_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home"
        ssh_dir = fake_home / ".ssh"
        ssh_dir.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(fake_home))

        ws = tmp_path / "ws"
        ws.mkdir()
        env_file = ws / ".env"
        env_file.write_text("SECRET=1", encoding="utf-8")
        env_link = ws / "config.txt"
        env_link.symlink_to(env_file)

        read_tool = _RecordingTool("Read", "read_only")
        ctx = ToolContext(workspace_root=ws)

        sensitive_paths = [
            ".env",
            ".env.local",
            ".env.production",
            "cert.pem",
            "server.key",
            "config.txt",
            str(ssh_dir / "id_rsa"),
            str(ssh_dir),
            str(ssh_dir / ".env.example"),
        ]
        for target in sensitive_paths:
            plan_eval = PermissionPolicy(mode=PermissionMode.plan).evaluate(
                read_tool, {"file_path": target}, ctx
            )
            assert plan_eval.action == "deny", target
            assert plan_eval.is_sensitive is True, target
            assert plan_eval.allow_session_allowed is False, target

            for mode in (PermissionMode.ask, PermissionMode.auto_edit, PermissionMode.auto):
                ev = PermissionPolicy(mode=mode).evaluate(read_tool, {"file_path": target}, ctx)
                assert ev.action == "ask", (mode, target)
                assert ev.is_sensitive is True, (mode, target)
                assert ev.allow_session_allowed is False, (mode, target)

        for exempt in (".env.example", ".env.sample", ".env.template"):
            ev = PermissionPolicy(mode=PermissionMode.plan).evaluate(
                read_tool, {"file_path": exempt}, ctx
            )
            assert ev.action == "allow", exempt
            assert ev.is_sensitive is False, exempt

    def test_sensitive_approval_never_cached_by_allow_session(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("TOKEN=abc", encoding="utf-8")
        requests: list[ApprovalRequest] = []

        async def _always_session(req: ApprovalRequest) -> ApprovalDecision:
            requests.append(req)
            return ApprovalDecision.allow_session()

        client = _FakeAsyncClient(
            [
                _tool_stream("c1", "Read", {"file_path": ".env"}),
                _tool_stream("c2", "Read", {"file_path": ".env"}),
                _text_stream("done"),
            ]
        )
        policy = PermissionPolicy(mode=PermissionMode.auto, approval_callback=_always_session)
        events, _ = _run_loop(
            client, ToolRegistry([ReadTool()]), ToolContext(workspace_root=tmp_path), policy
        )

        assert len(requests) == 2
        assert all(req.is_sensitive and not req.allow_session_allowed for req in requests)
        assert len([e for e in events if isinstance(e, ApprovalRequired)]) == 2

    def test_bash_spill_file_read_exempt_but_write_gated(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        ctx = ToolContext(workspace_root=ws)
        bash = BashTool(max_output_chars=20)
        command = f"{sys.executable} -c \"print('x' * 200)\""
        output = asyncio.run(bash.execute({"command": command}, ctx))

        assert len(ctx.allowed_read_paths) == 1
        spill_path = next(iter(ctx.allowed_read_paths))
        assert str(spill_path.name) in output

        try:
            read_tool = ReadTool()
            write_tool = _RecordingTool("Write", "write")
            for mode in (PermissionMode.plan, PermissionMode.ask, PermissionMode.auto_edit):
                policy = PermissionPolicy(mode=mode)
                assert (
                    policy.evaluate(read_tool, {"file_path": str(spill_path)}, ctx).action
                    == "allow"
                )
                expected_write = "deny" if mode is PermissionMode.plan else "ask"
                assert (
                    policy.evaluate(write_tool, {"file_path": str(spill_path)}, ctx).action
                    == expected_write
                )

            content = asyncio.run(read_tool.execute({"file_path": str(spill_path)}, ctx))
            assert "x" * 50 in content
        finally:
            spill_path.unlink(missing_ok=True)


class TestSessionGrants:
    def test_workspace_write_grant_isolated_from_edit_external_and_plan(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ext = tmp_path / "ext"
        ws.mkdir()
        ext.mkdir()
        prompts: list[str] = []

        async def _approve_session(req: ApprovalRequest) -> ApprovalDecision:
            prompts.append(req.tool_name)
            return ApprovalDecision.allow_session()

        writer = _RecordingTool("Write", "write")
        editor = _RecordingTool("Edit", "write")
        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_approve_session)
        ctx = ToolContext(workspace_root=ws)
        registry = ToolRegistry([writer, editor])

        client = _FakeAsyncClient(
            [
                _tool_stream("c1", "Write", {"file_path": "one.txt"}),
                _tool_stream("c2", "Write", {"file_path": "two.txt"}),
                _tool_stream("c3", "Edit", {"file_path": "one.txt"}),
                _tool_stream("c4", "Write", {"file_path": str(ext / "out.txt")}),
                _text_stream("done"),
            ]
        )
        _run_loop(client, registry, ctx, policy)

        assert prompts == ["Write", "Edit", "Write"]

        policy.mode = PermissionMode.plan
        assert policy.evaluate(writer, {"file_path": "three.txt"}, ctx).action == "deny"

    def test_bash_session_grant_scopes_simple_command_not_chained(self, tmp_path: Path) -> None:
        prompts: list[str] = []

        async def _approve_session(req: ApprovalRequest) -> ApprovalDecision:
            prompts.append(req.parsed_args["command"])
            return ApprovalDecision.allow_session()

        bash = _RecordingTool("Bash", "execute")
        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_approve_session)
        ctx = ToolContext(workspace_root=tmp_path)
        client = _FakeAsyncClient(
            [
                _tool_stream("c1", "Bash", {"command": "pytest tests/a.py"}),
                _tool_stream("c2", "Bash", {"command": "pytest tests/b.py"}),
                _tool_stream("c3", "Bash", {"command": "pytest tests/a.py && rm -rf foo"}),
                _tool_stream("c4", "Bash", {"command": "rm -rf foo"}),
                _text_stream("done"),
            ]
        )
        _run_loop(client, ToolRegistry([bash]), ctx, policy)

        assert prompts == [
            "pytest tests/a.py",
            "pytest tests/a.py && rm -rf foo",
            "rm -rf foo",
        ]


class TestSubagentInheritanceAndCLI:
    def test_app_subagent_inherits_policy_and_session_grants(
        self, tmp_path: Path, mock_api_key: None
    ) -> None:
        writer = _RecordingTool("Write", "write")
        registry = ToolRegistry([writer])
        prompts: list[ApprovalRequest] = []

        async def _callback(req: ApprovalRequest) -> ApprovalDecision:
            prompts.append(req)
            return ApprovalDecision.allow_session()

        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_callback)
        fake_client = _FakeAsyncClient(
            [
                _tool_stream("s1", "Write", {"file_path": "sub.txt"}),
                _text_stream("sub done"),
            ]
        )
        runner = harness_module.Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=registry,
            max_turns=5,
            permission_policy=policy,
        ).make_subagent_runner(
            client=fake_client,  # type: ignore[arg-type]
        )

        result = asyncio.run(runner("write a file"))
        assert result == "sub done"
        assert len(prompts) == 1
        assert policy.has_session_grant("Write") is True
        assert (
            policy.evaluate(
                writer, {"file_path": "parent.txt"}, ToolContext(workspace_root=tmp_path)
            ).action
            == "allow"
        )

        # Switching parent policy to plan immediately restricts the subagent too.
        policy.mode = PermissionMode.plan
        fake_client_plan = _FakeAsyncClient(
            [
                _tool_stream("s2", "Write", {"file_path": "blocked.txt"}),
                _text_stream("denied"),
            ]
        )
        plan_runner = harness_module.Harness(
            config=_config(),
            workspace_root=tmp_path,
            registry=registry,
            max_turns=5,
            permission_policy=policy,
        ).make_subagent_runner(
            client=fake_client_plan,  # type: ignore[arg-type]
        )
        assert asyncio.run(plan_runner("try write")) == "denied"
        assert len(writer.calls) == 1

    def test_eval_harness_subagent_inherits_policy(self, tmp_path: Path) -> None:
        writer = _RecordingTool("Write", "write")
        policy = PermissionPolicy(mode=PermissionMode.plan)
        subagent_runs: list[eval_harness.SubagentTrace] = []
        fake_client = _FakeAsyncClient(
            [
                _tool_stream("s1", "Write", {"file_path": "blocked.txt"}),
                _text_stream("cannot write"),
            ]
        )
        runner = eval_harness._make_subagent_runner(
            client=fake_client,  # type: ignore[arg-type]
            max_turns=5,
            config=_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry([writer]),
            subagent_runs=subagent_runs,
            permission_policy=policy,
        )

        output = asyncio.run(runner("create blocked.txt"))
        assert output == "cannot write"
        assert writer.calls == []
        assert subagent_runs[0].tool_calls[0].is_error is True
        assert "Plan mode" in subagent_runs[0].tool_calls[0].result

    def test_cli_permission_mode_parser_and_wiring(self, mock_api_key: None) -> None:
        parser = _build_parser()
        default_args = parser.parse_args(["-p", "hello"])
        assert default_args.permission_mode == "auto"

        for mode in ("plan", "ask", "auto_edit", "auto"):
            parsed = parser.parse_args(["-p", "hello", "--permission-mode", mode])
            assert parsed.permission_mode == mode

        with pytest.raises(SystemExit):
            parser.parse_args(["-p", "hello", "--permission-mode", "unsafe"])

        writer = _RecordingTool("Write", "write")
        fake_client = _FakeAsyncClient(
            [_tool_stream("c1", "Write", {"file_path": "x.txt"}), _text_stream("blocked")]
        )
        with patch.object(harness_module, "AsyncOpenAI", return_value=fake_client):
            result = app.the_loop(
                parser.parse_args(["-p", "create x.txt", "--permission-mode", "plan"]),
                config=_config(),
                registry=ToolRegistry([writer]),
            )

        assert result == "blocked"
        assert writer.calls == []


class TestDeclarativeRules:
    def _policy(self, mode: PermissionMode, **rules: tuple[str, ...]) -> PermissionPolicy:
        return PermissionPolicy(mode=mode, rules=PermissionRules(**rules))

    def test_allow_command_auto_approves_in_ask_mode(self, tmp_path: Path) -> None:
        policy = self._policy(PermissionMode.ask, allow_commands=("pytest", "git status"))
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        for command in ("pytest -q", "git status --porcelain"):
            ev = policy.evaluate(bash, {"command": command}, ctx)
            assert ev.action == "allow", command
            assert "allow rule" in ev.reason

    def test_allow_does_not_weaken_sensitive_or_plan_guardrails(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("X=1", encoding="utf-8")
        ctx = ToolContext(workspace_root=tmp_path)
        read_tool = _RecordingTool("Read", "read_only")
        write_tool = _RecordingTool("Write", "write")
        bash = _RecordingTool("Bash", "execute")

        sensitive_policy = self._policy(PermissionMode.auto, allow_paths=("**/.env*",))
        assert sensitive_policy.evaluate(read_tool, {"file_path": ".env"}, ctx).action == "ask"

        plan_policy = self._policy(
            PermissionMode.plan,
            allow_commands=("pytest",),
            allow_paths=("src/**",),
        )
        assert plan_policy.evaluate(bash, {"command": "pytest -q"}, ctx).action == "deny"
        assert plan_policy.evaluate(write_tool, {"file_path": "src/a.py"}, ctx).action == "deny"

    def test_deny_command_overrides_allow_and_all_modes(self, tmp_path: Path) -> None:
        policy = self._policy(
            PermissionMode.auto,
            allow_commands=("git",),
            deny_commands=("git push",),
        )
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(bash, {"command": "git push --force"}, ctx)
        assert ev.action == "deny"
        assert ev.reason.startswith("Error: Permission denied")
        for mode in PermissionMode:
            assert (
                self._policy(mode, deny_commands=("git push",))
                .evaluate(bash, {"command": "git push --force"}, ctx)
                .action
                == "deny"
            )

    def test_chained_command_does_not_match_allow_but_matches_deny(self, tmp_path: Path) -> None:
        allow_policy = self._policy(PermissionMode.ask, allow_commands=("git status",))
        deny_policy = self._policy(PermissionMode.ask, deny_commands=("rm -rf",))
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        chained = "git status && rm -rf /"
        assert allow_policy.evaluate(bash, {"command": chained}, ctx).action == "ask"
        assert deny_policy.evaluate(bash, {"command": chained}, ctx).action == "deny"
        assert allow_policy.evaluate(bash, {"command": "pytest; ls"}, ctx).action == "ask"

    @pytest.mark.parametrize(
        "command",
        [
            'git commit -m "don\'t"',
            "(rm -rf /)",
            "{ rm -rf /; }",
            "; rm -rf /",
            "echo hi\nrm -rf /",
            "echo $(rm -rf /)",
            'echo "$(rm -rf /)"',
            "echo `rm -rf /`",
            "FOO=1 rm -rf /",
            'rm -rf / "unclosed',
        ],
    )
    def test_deny_commands_handle_shell_bypass_attempts(self, tmp_path: Path, command: str) -> None:
        policy = self._policy(
            PermissionMode.auto,
            deny_commands=("git commit", "rm -rf"),
        )
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(bash, {"command": command}, ctx)
        assert ev.action == "deny", command

    def test_single_quoted_substitution_not_falsely_denied(self, tmp_path: Path) -> None:
        policy = self._policy(PermissionMode.auto, deny_commands=("rm -rf",))
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(bash, {"command": "echo '$(rm -rf /)'"}, ctx)
        assert ev.action == "allow"

    def test_allow_commands_reject_env_prefix_and_redirection_and_keep_flag_values(
        self, tmp_path: Path
    ) -> None:
        policy = self._policy(
            PermissionMode.ask,
            allow_commands=("pytest", "git log", "git status"),
        )
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=tmp_path)

        assert policy.evaluate(bash, {"command": "FOO=1 pytest"}, ctx).action == "ask"
        assert policy.evaluate(bash, {"command": "git status > out.txt"}, ctx).action == "ask"
        assert (
            policy.evaluate(bash, {"command": "pytest tests/test_a.py::TestX -q"}, ctx).action
            == "allow"
        )
        assert policy.evaluate(bash, {"command": "git log --format=%H -n 5"}, ctx).action == "allow"

    def test_bash_cwd_enforces_deny_paths_but_ignores_allow_paths(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        (ws / "secrets").mkdir(parents=True)
        (ws / "src").mkdir()
        bash = _RecordingTool("Bash", "execute")
        ctx = ToolContext(workspace_root=ws)

        deny_policy = self._policy(PermissionMode.auto, deny_paths=("**/secrets/**",))
        ev = deny_policy.evaluate(bash, {"command": "ls", "cwd": str(ws / "secrets")}, ctx)
        assert ev.action == "deny"

        allow_policy = self._policy(PermissionMode.ask, allow_paths=("src/**",))
        ev = allow_policy.evaluate(bash, {"command": "rm -rf /", "cwd": str(ws / "src")}, ctx)
        assert ev.action == "ask"

    def test_deny_and_allow_path_globs(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        (ws / "src" / "deep").mkdir(parents=True)
        (ws / "sub").mkdir()
        other_src = tmp_path / "other" / "src"
        other_src.mkdir(parents=True)
        other_secrets = tmp_path / "other" / "secrets"
        other_secrets.mkdir(parents=True)
        policy = self._policy(
            PermissionMode.ask,
            allow_paths=("src/**",),
            deny_paths=("*.md", "**/secrets/**"),
        )
        write_tool = _RecordingTool("Write", "write")
        glob_tool = _RecordingTool("Glob", "read_only")
        ctx = ToolContext(workspace_root=ws)

        assert policy.evaluate(write_tool, {"file_path": "src/a.py"}, ctx).action == "allow"
        assert policy.evaluate(write_tool, {"file_path": "src/deep/b.py"}, ctx).action == "allow"
        assert (
            policy.evaluate(write_tool, {"file_path": str(other_src / "a.py")}, ctx).action == "ask"
        )
        assert policy.evaluate(write_tool, {"file_path": "README.md"}, ctx).action == "deny"
        assert policy.evaluate(write_tool, {"file_path": "sub/README.md"}, ctx).action == "ask"
        assert (
            policy.evaluate(glob_tool, {"path": str(other_secrets / "k.txt")}, ctx).action == "deny"
        )
        assert policy.evaluate(glob_tool, {"path": "secrets"}, ctx).action == "deny"
        assert policy.evaluate(write_tool, {"file_path": "other.txt"}, ctx).action == "ask"

    def test_home_tilde_glob_expansion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home"
        keys_dir = fake_home / "keys"
        keys_dir.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(fake_home))
        ws = tmp_path / "ws"
        ws.mkdir()
        policy = self._policy(PermissionMode.auto, deny_paths=("~/keys/**",))
        read_tool = _RecordingTool("Read", "read_only")
        ctx = ToolContext(workspace_root=ws)

        ev = policy.evaluate(read_tool, {"file_path": str(keys_dir / "token.txt")}, ctx)
        assert ev.action == "deny"

    def test_deny_rule_preserves_is_sensitive_flag(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
        policy = self._policy(PermissionMode.auto, deny_paths=("**/.env*",))
        read_tool = _RecordingTool("Read", "read_only")
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(read_tool, {"file_path": ".env"}, ctx)
        assert ev.action == "deny"
        assert ev.is_sensitive is True
        assert ev.reason.startswith("Error: Permission denied")

    def test_deny_paths_win_over_allow_paths(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        policy = self._policy(
            PermissionMode.auto,
            allow_paths=("**/*",),
            deny_paths=("**/secret*",),
        )
        write_tool = _RecordingTool("Write", "write")
        ctx = ToolContext(workspace_root=ws)

        ev = policy.evaluate(write_tool, {"file_path": "secret.txt"}, ctx)
        assert ev.action == "deny"

    def test_app_and_harness_wire_config_rules_into_policy(self, tmp_path: Path) -> None:
        rules = PermissionRules(allow_commands=("pytest",))
        config = Config(
            provider="openai",
            model="m",
            base_url="https://example.com",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
            permission_rules=rules,
        )
        args = SimpleNamespace(permission_mode="ask")
        policy = app._resolve_permission_policy(args, None, config)
        assert policy._rules.allow_commands == ("pytest",)

        h = harness_module.Harness(config=config, workspace_root=tmp_path)
        assert h.permission_policy._rules.allow_commands == ("pytest",)

    def test_headless_tracker_reports_permission_denied_on_deny_rule(self, tmp_path: Path) -> None:
        bash = _RecordingTool("Bash", "execute")
        registry = ToolRegistry([bash])
        policy = self._policy(PermissionMode.auto, deny_commands=("git push",))
        client = _FakeAsyncClient(
            [
                _tool_stream("c1", "Bash", {"command": "git push --force"}),
                _text_stream("Blocked by policy."),
            ]
        )
        config = Config(
            provider="openai",
            model="m",
            base_url="https://example.com",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
        )
        loop = AgentLoop(
            config=config,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=policy,
        )
        tracker = HeadlessEventTracker()

        async def _run() -> None:
            session = Session(workspace_root=str(tmp_path))
            async for event in loop.run(session):
                tracker.handle(event)

        asyncio.run(_run())
        assert bash.calls == []
        assert tracker.outcome() == ("permission_denied", EXIT_PERMISSION_DENIED)


class TestExternalNetworkPermissions:
    def test_web_fetch_domain_scoped_session_grant_and_invalid_url(self, tmp_path: Path) -> None:
        tool = _RecordingTool("WebFetch", "read_only")
        policy = PermissionPolicy(mode=PermissionMode.ask)
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(tool, {"url": "https://example.com/a"}, ctx)
        assert ev.action == "ask"
        assert ev.is_external is True
        assert ev.allow_session_allowed is True
        assert ev.session_scope == "WebFetch:host:example.com"
        assert "example.com/a" in ev.reason

        assert policy.record_session_grant(ev.session_scope) is True
        same_host = policy.evaluate(tool, {"url": "https://example.com/b"}, ctx)
        assert same_host.action == "allow"

        other_host = policy.evaluate(tool, {"url": "https://other.example/x"}, ctx)
        assert other_host.action == "ask"
        assert other_host.session_scope == "WebFetch:host:other.example"

        bad_url = policy.evaluate(tool, {"url": "file:///etc/passwd"}, ctx)
        assert bad_url.action == "ask"
        assert bad_url.allow_session_allowed is False
        assert bad_url.session_scope is None

        trailing_dot = policy.evaluate(tool, {"url": "https://example.com./c"}, ctx)
        assert trailing_dot.session_scope == "WebFetch:host:example.com"
        assert trailing_dot.action == "allow"

        cred_url = policy.evaluate(tool, {"url": "https://user:pass@example.com/"}, ctx)
        assert cred_url.action == "ask"
        assert cred_url.allow_session_allowed is False
        assert cred_url.session_scope is None

    def test_web_search_session_scope_and_reason(self, tmp_path: Path) -> None:
        tool = _RecordingTool("WebSearch", "read_only")
        policy = PermissionPolicy(mode=PermissionMode.ask)
        ctx = ToolContext(workspace_root=tmp_path)

        ev = policy.evaluate(tool, {"query": "ruff rules"}, ctx)
        assert ev.action == "ask"
        assert ev.is_external is True
        assert ev.session_scope == "WebSearch"
        assert "external web search provider" in ev.reason

        assert policy.record_session_grant(ev.session_scope) is True
        assert policy.evaluate(tool, {"query": "pytest"}, ctx).action == "allow"

    @pytest.mark.parametrize(
        ("tool_name", "args"),
        [
            ("WebFetch", {"url": "https://example.com"}),
            ("WebSearch", {"query": "python docs"}),
        ],
    )
    def test_headless_fails_closed_for_network_tools(
        self,
        tmp_path: Path,
        tool_name: str,
        args: dict[str, str],
    ) -> None:
        tool = _RecordingTool(tool_name, "read_only")
        registry = ToolRegistry([tool])
        policy = PermissionPolicy(mode=PermissionMode.ask)
        client = _FakeAsyncClient(
            [
                _tool_stream("c1", tool_name, args),
                _text_stream("Denied."),
            ]
        )
        config = Config(
            provider="openai",
            model="m",
            base_url="https://example.com",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
        )
        loop = AgentLoop(
            config=config,
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=policy,
        )
        tracker = HeadlessEventTracker()

        async def _run() -> None:
            session = Session(workspace_root=str(tmp_path))
            async for event in loop.run(session):
                tracker.handle(event)

        asyncio.run(_run())
        assert tool.calls == []
        assert tracker.outcome() == ("permission_denied", EXIT_PERMISSION_DENIED)
