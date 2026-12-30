from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import pytest

from the_harness.config import Config, PermissionRules, ProviderProfile
from the_harness.harness import Harness
from the_harness.runtime import (
    AgyAcpBackend,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequired,
    BackendPreflightError,
    PermissionMode,
    PermissionPolicy,
    ReasoningDelta,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnUsage,
    preflight_cli_backend_sync,
)
from the_harness.runtime.backends.process import StdioJsonProcess
from the_harness.session import Session, SessionStore

FAKE_AGY = Path(__file__).resolve().parent / "fake_agy_acp.py"


def _make_config(
    tmp_path: Path,
    *,
    command: tuple[str, ...] | None = None,
    rules: PermissionRules | None = None,
) -> Config:
    cmd = command if command is not None else (sys.executable, str(FAKE_AGY))
    profile = ProviderProfile(
        name="agy",
        transport="agy_acp",
        requires_api_key=False,
        command=cmd,
    )
    return Config(
        provider="agy",
        model="default",
        base_url="",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={"agy": profile},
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


class TestAgyAcpBackend:
    def test_preflight_missing_binary_and_logged_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing_cfg = _make_config(tmp_path, command=("nonexistent-agy-bin-xyz",))
        with pytest.raises(BackendPreflightError, match="not found"):
            preflight_cli_backend_sync(missing_cfg.active_provider())

        cfg = _make_config(tmp_path)
        monkeypatch.setenv("FAKE_AGY_AUTH", "logged_out")
        with pytest.raises(BackendPreflightError, match="agy login"):
            preflight_cli_backend_sync(cfg.active_provider())

        monkeypatch.setenv("FAKE_AGY_AUTH", "unknown_cmd")
        preflight_cli_backend_sync(cfg.active_provider())

    def test_streaming_env_stripping_and_persistent_pid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        monkeypatch.setenv("GEMINI_API_KEY", "gem-strip")
        monkeypatch.setenv("GOOGLE_API_KEY", "goog-strip")
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            try:
                events1 = [e async for e in backend.run(session, "CHECK_ENV")]
                done1 = next(e for e in events1 if isinstance(e, TurnComplete))
                data1 = json.loads(done1.content or "{}")
                assert data1["GEMINI_API_KEY"] is None
                assert data1["GOOGLE_API_KEY"] is None
                assert session.backend_session_id == "agy-sess-456"
                assert session.backend_transport == "agy_acp"
                assert any(isinstance(e, ReasoningDelta) for e in events1)
                usage_ev = next(e for e in events1 if isinstance(e, TurnUsage))
                assert usage_ev.usage.estimated_cost is None

                events2 = [e async for e in backend.run(session, "hello again")]
                done2 = next(e for e in events2 if isinstance(e, TurnComplete))
                assert done2.content == f"ECHO:{data1['pid']}:hello again"
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_permission_roundtrip_and_unknown_server_request(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        rules = PermissionRules(deny_commands=("rm -rf",))
        cfg = _make_config(tmp_path, rules=rules)

        async def _run() -> None:
            seen_requests: list[ApprovalRequest] = []

            async def _approve(req: ApprovalRequest) -> ApprovalDecision:
                seen_requests.append(req)
                if len(seen_requests) == 1:
                    return ApprovalDecision.allow_session()
                return ApprovalDecision.deny("blocked")

            policy = PermissionPolicy(
                mode=PermissionMode.ask, approval_callback=_approve, rules=rules
            )
            backend = AgyAcpBackend(cfg, workspace_root=tmp_path, permission_policy=policy)
            session = Session(workspace_root=tmp_path)
            try:
                events = [
                    e
                    async for e in backend.run(
                        session, 'USE_TOOL:run_command execute {"command":"echo ok"}'
                    )
                ]
                assert any(isinstance(e, ApprovalRequired) for e in events)
                assert any(isinstance(e, ToolCallStart) for e in events)
                assert any(isinstance(e, ToolOutputDelta) for e in events)
                done = next(e for e in events if isinstance(e, TurnComplete))
                assert done.content == "ALLOWED:opt-allow-always"

                # Deny rule overrides even session grant / auto
                policy.mode = PermissionMode.auto
                events_deny = [
                    e
                    async for e in backend.run(
                        session,
                        'USE_TOOL:run_command execute {"command":"rm -rf /"} SUPPRESS_DENY_RESULT',
                    )
                ]
                tc_res = next(e for e in events_deny if isinstance(e, ToolCallResult))
                assert tc_res.status == "denied"

                # Unsupported server request receives -32601 without deadlock
                events_unk = [e async for e in backend.run(session, "UNKNOWN_REQ")]
                done_unk = next(e for e in events_unk if isinstance(e, TurnComplete))
                assert done_unk.content == "UNKNOWN_CODE:-32601"
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_human_readable_acp_titles_enforce_deny_and_sensitive_rules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        rules = PermissionRules(deny_commands=("rm -rf",))
        cfg = _make_config(tmp_path, rules=rules)

        async def _run() -> None:
            policy = PermissionPolicy(mode=PermissionMode.auto, rules=rules)
            backend = AgyAcpBackend(cfg, workspace_root=tmp_path, permission_policy=policy)
            session = Session(workspace_root=tmp_path)
            try:
                events_cmd = [
                    e
                    async for e in backend.run(
                        session,
                        'USE_TOOL:"Run command" execute {"command":"rm -rf /"} SUPPRESS_DENY_RESULT',
                    )
                ]
                assert any(
                    e.status == "denied" for e in events_cmd if isinstance(e, ToolCallResult)
                )

                events_env = [
                    e
                    async for e in backend.run(
                        session,
                        'USE_TOOL:"Edit File" edit {"path":".env"} SUPPRESS_DENY_RESULT',
                    )
                ]
                env_results = [e for e in events_env if isinstance(e, ToolCallResult)]
                assert env_results
                assert env_results[0].status == "denied"
                assert "sensitive" in env_results[0].result.lower()

                async def _deny_cb(_req: ApprovalRequest) -> ApprovalDecision:
                    return ApprovalDecision.deny("blocked")

                policy.approval_callback = _deny_cb
                events_cb = [
                    e
                    async for e in backend.run(
                        session,
                        'USE_TOOL:"Edit File" edit {"path":".env"} SUPPRESS_DENY_RESULT',
                    )
                ]
                assert any(e.is_sensitive for e in events_cb if isinstance(e, ApprovalRequired))
                assert any(e.status == "denied" for e in events_cb if isinstance(e, ToolCallResult))
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_cooperative_cancel_and_hung_teardown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        child_pid_file = tmp_path / "agy_child.pid"
        monkeypatch.setenv("FAKE_CHILD_PID_FILE", str(child_pid_file))
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            gen = backend.run(session, "CANCEL_COOP")
            await anext(gen)  # TurnStart
            await anext(gen)  # TextDelta
            task = asyncio.create_task(anext(gen))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert backend.process_pid is not None
            await backend.aclose()

            backend2 = AgyAcpBackend(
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

    def test_native_session_load_resume_and_max_turns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            session = harness.create_session()
            session.add_user_message("first")
            events = [e async for e in harness.stream(session)]
            assert any(isinstance(e, TurnComplete) for e in events)
            await harness.aclose()

            loaded = store.load_session(tmp_path, session.id)
            assert loaded.backend_session_id == "agy-sess-456"
            assert loaded.backend_transport == "agy_acp"

            harness2 = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            loaded.add_user_message("second")
            events2 = [e async for e in harness2.stream(loaded)]
            done2 = next(e for e in events2 if isinstance(e, TurnComplete))
            assert done2.content == "LOADED:agy-sess-456:second"

            loaded.add_user_message("MAX_TURNS_ERR")
            events_err = [e async for e in harness2.stream(loaded)]
            err = next(e for e in events_err if isinstance(e, TurnError))
            assert err.cause == "max_turns"
            await harness2.aclose()

        asyncio.run(_run())

    def test_spawn_oserror_yields_turn_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_config(tmp_path)

        async def _boom(*_args, **_kwargs):
            raise OSError("spawn denied")

        monkeypatch.setattr("the_harness.runtime.backends.agy_acp.StdioJsonProcess.spawn", _boom)

        async def _run() -> None:
            backend = AgyAcpBackend(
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

    def test_preflight_sync_prevents_duplicate_login_status_spawn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[object] = []

        def _count_preflight(profile) -> None:
            calls.append(profile.name)

        monkeypatch.setattr("the_harness.harness.preflight_cli_backend_sync", _count_preflight)
        monkeypatch.setattr(
            "the_harness.runtime.backends.agy_acp.preflight_cli_backend",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("duplicate preflight!")),
        )
        cfg = _make_config(tmp_path)
        store = SessionStore(base_dir=tmp_path / "sessions")

        async def _run() -> None:
            harness = Harness(config=cfg, workspace_root=tmp_path, session_store=store)
            harness.preflight_sync()
            assert calls == ["agy"]
            session = harness.create_session()
            session.add_user_message("hello")
            events = [e async for e in harness.stream(session)]
            assert any(isinstance(e, TurnComplete) for e in events)
            await harness.aclose()

        asyncio.run(_run())

    def test_close_sync_does_not_steal_child_from_asyncio_watcher(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        async def _run() -> int | None:
            proc = await StdioJsonProcess.spawn(
                (sys.executable, "-c", "import time; time.sleep(60)"),
                tmp_path,
                env={},
            )
            proc.close_sync()
            return await asyncio.wait_for(proc._proc.wait(), timeout=2.0)

        with caplog.at_level(logging.WARNING, logger="asyncio"):
            rc = asyncio.run(_run())

        assert rc is not None
        assert not any("Unknown child process pid" in r.getMessage() for r in caplog.records)
