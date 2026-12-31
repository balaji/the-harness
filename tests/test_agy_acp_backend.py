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
    ReasoningEffort,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnUsage,
    preflight_cli_backend_sync,
)
from the_harness.runtime.backends.agy_acp import _AcpTurnState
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

    def test_config_options_model_and_thought_level_sync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = Config(
            provider="agy",
            model="claude-opus-5-5",
            base_url="",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
            providers={
                "agy": ProviderProfile(
                    name="agy",
                    transport="agy_acp",
                    requires_api_key=False,
                    command=(sys.executable, str(FAKE_AGY)),
                )
            },
        )

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            try:
                # Default turn discovers dynamic configOptions for claude-opus-5-5
                events1 = [e async for e in backend.run(session, "CHECK_ENV")]
                done1 = next(e for e in events1 if isinstance(e, TurnComplete))
                data1 = json.loads(done1.content or "{}")
                assert data1["model"] == "claude-opus-5-5"
                assert data1["thought_level"] == "high"
                assert data1["set_model_calls"] == []
                assert data1["set_config_calls"] == [
                    {"configId": "model", "value": "claude-opus-5-5"}
                ]
                assert backend.has_config_options is True
                assert backend.effort_state is not None
                assert backend.effort_state.available == ("low", "medium", "high")
                assert backend.effort_state.current == "high"

                # Unsupported effort (off/none, xhigh) is skipped without triggering -32602
                backend.set_reasoning_effort(ReasoningEffort.off)
                events2 = [e async for e in backend.run(session, "CHECK_ENV")]
                done2 = next(e for e in events2 if isinstance(e, TurnComplete))
                data2 = json.loads(done2.content or "{}")
                assert data2["thought_level"] == "high"
                assert len(data2["set_config_calls"]) == 1

                backend.set_reasoning_effort(ReasoningEffort.xhigh)
                events2b = [e async for e in backend.run(session, "CHECK_ENV")]
                done2b = next(e for e in events2b if isinstance(e, TurnComplete))
                data2b = json.loads(done2b.content or "{}")
                assert data2b["thought_level"] == "high"
                assert len(data2b["set_config_calls"]) == 1

                # Supported effort syncs live before the next prompt
                backend.set_reasoning_effort(ReasoningEffort.medium)
                events3 = [e async for e in backend.run(session, "CHECK_ENV")]
                done3 = next(e for e in events3 if isinstance(e, TurnComplete))
                data3 = json.loads(done3.content or "{}")
                assert data3["thought_level"] == "medium"
                assert data3["set_config_calls"][-1] == {
                    "configId": "thought_level",
                    "value": "medium",
                }
                assert backend.effort_state.current == "medium"
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_pre_spawn_effort_override_and_orchestrator_omits_thought_level(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = Config(
            provider="agy",
            model="gemini-helium",
            base_url="",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
            providers={
                "agy": ProviderProfile(
                    name="agy",
                    transport="agy_acp",
                    requires_api_key=False,
                    command=(sys.executable, str(FAKE_AGY)),
                )
            },
        )

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            backend.set_reasoning_effort(ReasoningEffort.xhigh)
            session = Session(workspace_root=tmp_path)
            try:
                events = [e async for e in backend.run(session, "CHECK_ENV")]
                done = next(e for e in events if isinstance(e, TurnComplete))
                data = json.loads(done.content or "{}")
                assert data["model"] == "gemini-helium"
                assert data["thought_level"] == "xhigh"
                assert backend.effort_state is not None
                assert backend.effort_state.available == ("low", "medium", "high", "xhigh")
            finally:
                await backend.aclose()

            orch_cfg = Config(
                provider="agy",
                model="gemini-pro-orchestrator",
                base_url="",
                api_key_env=None,
                requires_api_key=False,
                request_timeout_seconds=30,
                providers=cfg.providers,
            )
            orch = AgyAcpBackend(
                orch_cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            try:
                events = [e async for e in orch.run(Session(workspace_root=tmp_path), "CHECK_ENV")]
                done = next(e for e in events if isinstance(e, TurnComplete))
                data = json.loads(done.content or "{}")
                assert data["model"] == "gemini-pro-orchestrator"
                assert data["thought_level"] is None
                assert orch.has_config_options is True
                assert orch.effort_state is None
            finally:
                await orch.aclose()

        asyncio.run(_run())

    def test_set_model_fallback_when_config_options_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        monkeypatch.setenv("FAKE_AGY_CONFIG_OPTIONS", "none")
        cfg = Config(
            provider="agy",
            model="gemini-helium",
            base_url="",
            api_key_env=None,
            requires_api_key=False,
            request_timeout_seconds=30,
            providers={
                "agy": ProviderProfile(
                    name="agy",
                    transport="agy_acp",
                    requires_api_key=False,
                    command=(sys.executable, str(FAKE_AGY)),
                )
            },
        )

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            try:
                events = [
                    e async for e in backend.run(Session(workspace_root=tmp_path), "CHECK_ENV")
                ]
                done = next(e for e in events if isinstance(e, TurnComplete))
                data = json.loads(done.content or "{}")
                assert data["set_model_calls"] == ["gemini-helium"]
                assert data["set_config_calls"] == []
                assert backend.has_config_options is False
                assert backend.effort_state is None
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_live_usage_updates_context_window_and_config_option_update(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_AGY_AUTH", "ok")
        cfg = _make_config(tmp_path)

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
            )
            session = Session(workspace_root=tmp_path)
            try:
                events = [e async for e in backend.run(session, "LIVE_USAGE")]
                usage_events = [e for e in events if isinstance(e, TurnUsage)]
                assert len(usage_events) == 4
                # Initial used=0 update publishes window size without resetting context_tokens
                assert usage_events[0].context_tokens is None
                assert usage_events[0].context_window == 1048576
                # Mid-turn updates reflect live used occupancy
                assert usage_events[1].context_tokens == 14095
                assert usage_events[1].context_window == 1048576
                assert usage_events[2].context_tokens == 14223
                # Final TurnUsage records cumulative prompt usage once while preserving live used
                assert usage_events[3].context_tokens == 14223
                assert usage_events[3].context_window == 1048576
                assert session.usage.input_tokens == 16426
                assert session.usage.output_tokens == 127
                # config_option_update refreshes effort_state mid-turn
                assert backend.effort_state is not None
                assert backend.effort_state.current == "low"
            finally:
                await backend.aclose()

        asyncio.run(_run())

    def test_sync_thought_level_edge_cases(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _FakeProc:
            def __init__(self, responses: list[dict[str, object]]) -> None:
                self._responses = responses
                self.sent: list[dict[str, object]] = []

            async def write_json(self, payload: dict[str, object]) -> None:
                self.sent.append(payload)

            async def read_json(self) -> dict[str, object]:
                return self._responses.pop(0)

        cfg = _make_config(tmp_path)
        backend = AgyAcpBackend(
            cfg,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        backend._update_config_options(
            {
                "configOptions": [
                    {
                        "id": "thought_level",
                        "category": "thought_level",
                        "currentValue": "high",
                        "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}],
                    }
                ]
            }
        )

        async def _run() -> None:
            # Matching current clears pending flag without sending a request.
            proc = _FakeProc([])
            backend.set_reasoning_effort(ReasoningEffort.high)
            await backend._sync_thought_level(proc, "sid-1")  # type: ignore[arg-type]
            assert backend.has_pending_effort is False
            assert proc.sent == []

            # Unsupported effort logs warning and clears pending flag.
            backend.set_reasoning_effort(ReasoningEffort.off)
            with caplog.at_level(logging.WARNING, logger="the_harness.runtime.backends.agy_acp"):
                await backend._sync_thought_level(proc, "sid-1")  # type: ignore[arg-type]
            assert backend.has_pending_effort is False
            assert any("unsupported ACP thought_level" in r.getMessage() for r in caplog.records)

            # Response without configOptions still updates effort_state.current.
            proc2 = _FakeProc([{"jsonrpc": "2.0", "id": 1, "result": {}}])
            backend.set_reasoning_effort(ReasoningEffort.low)
            await backend._sync_thought_level(proc2, "sid-1")  # type: ignore[arg-type]
            assert backend.effort_state is not None
            assert backend.effort_state.current == "low"
            assert backend.has_pending_effort is False

            # Sync error is logged at WARNING instead of silently dropped.
            proc3 = _FakeProc(
                [{"jsonrpc": "2.0", "id": 2, "error": {"code": -32602, "message": "bad value"}}]
            )
            backend.set_reasoning_effort(ReasoningEffort.medium)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="the_harness.runtime.backends.agy_acp"):
                await backend._sync_thought_level(proc3, "sid-1")  # type: ignore[arg-type]
            assert any("Failed to set ACP thought_level" in r.getMessage() for r in caplog.records)

        asyncio.run(_run())

    def test_effort_status_normalizes_none_to_off(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        harness = Harness(config=cfg, workspace_root=tmp_path)
        backend = AgyAcpBackend(
            cfg,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        backend._update_config_options(
            {
                "configOptions": [
                    {
                        "id": "thought_level",
                        "category": "thought_level",
                        "currentValue": "none",
                        "options": [{"value": "none"}, {"value": "low"}, {"value": "high"}],
                    }
                ]
            }
        )
        harness._backends._backend = backend

        label, allowed, supported = harness.effort_status()
        assert supported is True
        assert label == "off"
        assert allowed == (ReasoningEffort.off, ReasoningEffort.low, ReasoningEffort.high)

        cycled = harness.cycle_reasoning_effort()
        assert cycled is ReasoningEffort.low

    def test_unknown_acp_updates_and_notifications_log_at_debug(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cfg = _make_config(tmp_path)
        backend = AgyAcpBackend(
            cfg,
            workspace_root=tmp_path,
            permission_policy=PermissionPolicy(mode=PermissionMode.ask),
        )
        backend._active_session_id = "sid-parent"
        session = Session(workspace_root=tmp_path)
        state = _AcpTurnState(turn=1)
        secret = "sk-secret-value-1234567890123456"

        async def _run() -> None:
            with caplog.at_level(logging.DEBUG, logger="the_harness.runtime.backends.agy_acp"):
                events = [
                    event
                    async for event in backend._dispatch_acp_message(
                        None,  # type: ignore[arg-type]
                        {
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": "sid-child",
                                "update": {
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {"type": "text", "text": f"child leak {secret}"},
                                },
                            },
                        },
                        session,
                        state,
                    )
                ]
                assert events == []
                assert state.text_parts == []
                events = [
                    event
                    async for event in backend._dispatch_acp_message(
                        None,  # type: ignore[arg-type]
                        {
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": "sid-parent",
                                "update": {
                                    "sessionUpdate": "subagent_update",
                                    "status": "running",
                                    "token": secret,
                                },
                            },
                        },
                        session,
                        state,
                    )
                ]
                assert events == []
                events = [
                    event
                    async for event in backend._dispatch_acp_message(
                        None,  # type: ignore[arg-type]
                        {
                            "jsonrpc": "2.0",
                            "method": "subagent/progress",
                            "params": {"conversationId": "sub-1", "step": "searching"},
                        },
                        session,
                        state,
                    )
                ]
                assert events == []

        asyncio.run(_run())
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "non-active sessionId='sid-child'" in msg
            and "active='sid-parent'" in msg
            and secret not in msg
            for msg in messages
        )
        assert any(
            "unknown ACP sessionUpdate='subagent_update'" in msg
            and "session_id='sid-parent'" in msg
            and secret not in msg
            for msg in messages
        )
        assert any("unknown ACP notification method='subagent/progress'" in msg for msg in messages)
