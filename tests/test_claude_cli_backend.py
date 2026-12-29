from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

from the_harness.config import Config, PermissionRules, ProviderProfile
from the_harness.harness import Harness
from the_harness.runtime import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequired,
    BackendPreflightError,
    ClaudeCliBackend,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnUsage,
    preflight_cli_backend_sync,
)
from the_harness.runtime.backends.claude_cli import (
    _ClaudeTurnState,
    _resolve_claude_tool_call_id,
)
from the_harness.session import Session, SessionStore

FAKE_CLAUDE = Path(__file__).resolve().parent / "fake_claude_cli.py"


def _make_config(
    tmp_path: Path,
    *,
    command: tuple[str, ...] | None = None,
    inherit_api_key_env: bool = False,
    rules: PermissionRules | None = None,
) -> Config:
    cmd = command if command is not None else (sys.executable, str(FAKE_CLAUDE))
    profile = ProviderProfile(
        name="claude",
        transport="claude_cli",
        requires_api_key=False,
        command=cmd,
        inherit_api_key_env=inherit_api_key_env,
    )
    return Config(
        provider="claude",
        model="default",
        base_url="",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={"claude": profile},
        permission_rules=rules or PermissionRules(),
    )


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pid_file(path: Path, timeout: float = 2.0) -> int:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    return int(path.read_text(encoding="utf-8"))


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


class TestClaudeCliBackend:
    def test_preflight_missing_binary_and_logged_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_cfg = _make_config(tmp_path, command=("nonexistent-claude-bin-xyz",))
        with pytest.raises(BackendPreflightError, match="not found"):
            preflight_cli_backend_sync(missing_cfg.active_provider())

        cfg = _make_config(tmp_path)
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "logged_out")
        with pytest.raises(BackendPreflightError, match="claude auth login"):
            preflight_cli_backend_sync(cfg.active_provider())

        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "unknown_cmd")
        preflight_cli_backend_sync(cfg.active_provider())

    def test_env_stripping_and_persistent_subprocess_reuse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-strip")
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-should-strip")
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = ClaudeCliBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            try:
                events1 = [e async for e in backend.run(session, "CHECK_ENV")]
                done1 = next(e for e in events1 if isinstance(e, TurnComplete))
                data1 = json.loads(done1.content or "{}")
                assert data1["ANTHROPIC_API_KEY"] is None
                assert data1["ANTHROPIC_AUTH_TOKEN"] is None
                assert session.backend_session_id == "claude-sess-123"
                assert session.backend_transport == "claude_cli"
                usage_ev = next(e for e in events1 if isinstance(e, TurnUsage))
                assert usage_ev.usage.estimated_cost is None

                events2 = [e async for e in backend.run(session, "second turn")]
                done2 = next(e for e in events2 if isinstance(e, TurnComplete))
                assert f"ECHO:{data1['pid']}:second turn" == done2.content
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_permission_bridging_modes_and_sensitive_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        rules = PermissionRules(deny_commands=("rm -rf",))
        cfg = _make_config(tmp_path, rules=rules)

        async def _run() -> None:
            approvals: list[ApprovalRequest] = []

            async def _approve(req: ApprovalRequest) -> ApprovalDecision:
                approvals.append(req)
                if req.is_sensitive:
                    return ApprovalDecision.deny("no secrets")
                return ApprovalDecision.allow_once()

            # ask mode prompts and allows Bash
            policy = PermissionPolicy(
                mode=PermissionMode.ask, approval_callback=_approve, rules=rules
            )
            backend = ClaudeCliBackend(cfg, workspace_root=tmp_path, permission_policy=policy)
            session = Session(workspace_root=tmp_path)
            try:
                events = [
                    e async for e in backend.run(session, 'USE_TOOL:Bash {"command":"echo hi"}')
                ]
                assert any(isinstance(e, ApprovalRequired) for e in events)
                assert any(isinstance(e, ToolCallStart) for e in events)
                done = next(e for e in events if isinstance(e, TurnComplete))
                assert done.content == "ALLOWED:Bash"
                assert len(approvals) == 1

                # full_auto still denies deny-rule command
                policy.mode = PermissionMode.full_auto
                events_deny = [
                    e
                    async for e in backend.run(
                        session, 'USE_TOOL:Bash {"command":"rm -rf /"} SUPPRESS_DENY_RESULT'
                    )
                ]
                tc_res = next(e for e in events_deny if isinstance(e, ToolCallResult))
                assert tc_res.status == "denied"
                assert tc_res.is_error is True

                # full_auto still prompts for sensitive .env file
                env_file = str(tmp_path / ".env")
                events_env = [
                    e
                    async for e in backend.run(
                        session, f'USE_TOOL:Read {{"file_path":{json.dumps(env_file)}}}'
                    )
                ]
                assert any(e.is_sensitive for e in events_env if isinstance(e, ApprovalRequired))
                assert any(
                    e.status == "denied" for e in events_env if isinstance(e, ToolCallResult)
                )
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_headless_fail_closed_without_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=None)
            backend = ClaudeCliBackend(cfg, workspace_root=tmp_path, permission_policy=policy)
            session = Session(workspace_root=tmp_path)
            try:
                events = [
                    e
                    async for e in backend.run(
                        session, 'USE_TOOL:Bash {"command":"ls"} SUPPRESS_DENY_RESULT'
                    )
                ]
                result = next(e for e in events if isinstance(e, ToolCallResult))
                assert result.status == "denied"
                assert "no approval handler" in result.result
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_cooperative_cancel_and_hung_process_group_teardown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        child_pid_file = tmp_path / "child.pid"
        monkeypatch.setenv("FAKE_CHILD_PID_FILE", str(child_pid_file))
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = ClaudeCliBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            # Cooperative cancel keeps process alive
            gen = backend.run(session, "CANCEL_COOP")
            first = await anext(gen)
            assert first is not None
            await anext(gen)  # TextDelta
            task = asyncio.create_task(anext(gen))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert backend.process_pid is not None
            await backend.aclose()

            # Hung cancel kills entire process group including child sleeper
            backend2 = ClaudeCliBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            gen2 = backend2.run(session, "CANCEL_HANG")
            await anext(gen2)
            await anext(gen2)
            child_pid = await asyncio.to_thread(_wait_pid_file, child_pid_file)
            task2 = asyncio.create_task(anext(gen2))
            await asyncio.sleep(0.05)
            task2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task2
            assert _wait_pid_dead(child_pid), f"Orphaned child pid {child_pid} still alive"

        asyncio.run(_run())

    def test_native_session_resume_persists_and_reconnects(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        cfg = _make_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            session = harness.create_session()
            session.add_user_message("hello")
            events = [e async for e in harness.stream(session)]
            assert any(isinstance(e, TurnComplete) for e in events)
            await harness.aclose()

            loaded = store.load_session(tmp_path, session.id)
            assert loaded.backend_session_id == "claude-sess-123"
            assert loaded.backend_transport == "claude_cli"

            harness2 = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            loaded.add_user_message("again")
            events2 = [e async for e in harness2.stream(loaded)]
            done2 = next(e for e in events2 if isinstance(e, TurnComplete))
            assert done2.content == "RESUMED:claude-sess-123:again"
            await harness2.aclose()

        asyncio.run(_run())

    def test_eof_redacts_secrets_and_max_turns_cause(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = ClaudeCliBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            events = [e async for e in backend.run(session, "MAX_TURNS_ERR")]
            err = next(e for e in events if isinstance(e, TurnError))
            assert err.cause == "max_turns"

            events_eof = [e async for e in backend.run(session, "EXIT_EOF")]
            eof_err = next(e for e in events_eof if isinstance(e, TurnError))
            assert eof_err.cause == "backend_eof"
            assert "sk-ant-secret1234567890" not in eof_err.message
            await backend.aclose()

        asyncio.run(_run())

    def test_spawn_oserror_yields_turn_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_CLAUDE_AUTH", "ok")
        cfg = _make_config(tmp_path)

        async def _boom(*_args, **_kwargs):
            raise OSError("spawn denied")

        monkeypatch.setattr("the_harness.runtime.backends.claude_cli.StdioJsonProcess.spawn", _boom)

        async def _run() -> None:
            backend = ClaudeCliBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                skip_preflight=True,
            )
            session = Session(workspace_root=tmp_path)
            events = [e async for e in backend.run(session, "hi")]
            err = next(e for e in events if isinstance(e, TurnError))
            assert err.cause == "backend_error"
            assert "spawn denied" in err.message

        asyncio.run(_run())

    def test_preflight_sync_prevents_duplicate_auth_status_spawn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[object] = []

        def _count_preflight(profile) -> None:
            calls.append(profile.name)

        monkeypatch.setattr("the_harness.harness.preflight_cli_backend_sync", _count_preflight)
        monkeypatch.setattr(
            "the_harness.runtime.backends.claude_cli.preflight_cli_backend",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("duplicate preflight!")),
        )
        cfg = _make_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            harness.preflight_sync()
            assert calls == ["claude"]
            session = harness.create_session()
            session.add_user_message("hello")
            events = [e async for e in harness.stream(session)]
            assert any(isinstance(e, TurnComplete) for e in events)
            await harness.aclose()

        asyncio.run(_run())

    def test_missing_tool_use_id_reuses_pending_assistant_call(self, tmp_path: Path) -> None:
        state = _ClaudeTurnState(turn=1)
        state.started_tools["tu-existing"] = "Bash"
        reused = _resolve_claude_tool_call_id({"tool_name": "Bash"}, "req-1", "Bash", state)
        assert reused == "tu-existing"

        synthesized = _resolve_claude_tool_call_id({"tool_name": "Read"}, "req-2", "Read", state)
        assert synthesized == "perm-req-2"
