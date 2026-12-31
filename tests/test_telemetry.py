from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import AuthenticationError, RateLimitError

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import Config, HooksConfig, PermissionRules, ProviderProfile, load_config
from the_harness.config.hooks_models import HookDefinition
from the_harness.logging import (
    NOISY_THIRD_PARTY_LOGGERS,
    PACKAGE_LOGGER_NAME,
    TRACE_LOGGER_NAME,
    add_logging_secrets,
    configure_logging,
    format_logging_oserror,
    is_trace_logging_configured,
    suppress_stderr_logging,
)
from the_harness.runtime import (
    TELEMETRY_SCHEMA_VERSION,
    AgentLoop,
    ApprovalDecision,
    PermissionMode,
    PermissionPolicy,
    RetryPolicy,
    TurnComplete,
    TurnError,
    is_telemetry_enabled,
)
from the_harness.runtime.telemetry import (
    ApiTurnTelemetry,
    TelemetryError,
    emit_api_turn,
)
from the_harness.session import ImageBlock, Session, TextBlock
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.utils.redaction import redact_value

if TYPE_CHECKING:
    from collections.abc import Iterator

_REQUEST = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


@pytest.fixture(autouse=True)
def _restore_logging_state() -> Iterator[None]:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
    saved_pkg = (
        pkg_logger.level,
        list(pkg_logger.handlers),
        list(pkg_logger.filters),
        pkg_logger.propagate,
    )
    saved_trace = (
        trace_logger.level,
        list(trace_logger.handlers),
        list(trace_logger.filters),
        trace_logger.propagate,
    )
    saved_third_party = {name: logging.getLogger(name).level for name in NOISY_THIRD_PARTY_LOGGERS}
    pkg_logger.handlers.clear()
    pkg_logger.filters.clear()
    pkg_logger.setLevel(logging.NOTSET)
    trace_logger.handlers.clear()
    trace_logger.filters.clear()
    trace_logger.setLevel(logging.NOTSET)
    try:
        yield
    finally:
        for handler in list(trace_logger.handlers):
            if handler not in saved_trace[1]:
                handler.close()
        for handler in list(pkg_logger.handlers):
            if handler not in saved_pkg[1]:
                handler.close()
        pkg_logger.handlers.clear()
        pkg_logger.handlers.extend(saved_pkg[1])
        pkg_logger.filters.clear()
        pkg_logger.filters.extend(saved_pkg[2])
        pkg_logger.setLevel(saved_pkg[0])
        pkg_logger.propagate = saved_pkg[3]
        trace_logger.handlers.clear()
        trace_logger.handlers.extend(saved_trace[1])
        trace_logger.filters.clear()
        trace_logger.filters.extend(saved_trace[2])
        trace_logger.setLevel(saved_trace[0])
        trace_logger.propagate = saved_trace[3]
        for name, level in saved_third_party.items():
            logging.getLogger(name).setLevel(level)


class _FakeClock:
    def __init__(self, times: list[float]) -> None:
        self._times = list(times)
        self._last = times[-1] if times else 0.0

    def __call__(self) -> float:
        if self._times:
            self._last = self._times.pop(0)
        return self._last


class _FakeTool:
    def __init__(
        self,
        name: str = "FakeRead",
        *,
        risk_tier: str = "read_only",
        result: str = "ok",
    ) -> None:
        self.name = name
        self.description = f"Fake {name} tool"
        self.parameters = {
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": [],
        }
        self.risk_tier = risk_tier
        self._result = result

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return self._result


def _config(
    *,
    permission_rules: PermissionRules | None = None,
    hooks: HooksConfig | None = None,
) -> Config:
    base = load_config(
        env={"OPENROUTER_API_KEY": "test-key-123456"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )
    return Config(
        provider=base.provider,
        model=base.model,
        base_url=base.base_url,
        api_key_env=base.api_key_env,
        requires_api_key=base.requires_api_key,
        request_timeout_seconds=base.request_timeout_seconds,
        providers=base.providers,
        models=base.models,
        permission_rules=permission_rules or PermissionRules(),
        hooks=hooks or HooksConfig(),
    )


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
    choices: list[Any] | None = None,
) -> Any:
    if choices is None:
        delta = SimpleNamespace(
            content=content,
            tool_calls=tool_calls,
            refusal=None,
            reasoning_content=reasoning,
            model_extra=None,
        )
        choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    return SimpleNamespace(choices=choices, usage=usage)


def _tool_call_delta(call_id: str, name: str, arguments: str, *, index: int = 0) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
        model_extra=None,
    )


def _async_stream(chunks: list[Any], *, on_chunk: Any = None) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            if on_chunk is not None:
                on_chunk(chunk)
            yield chunk

    return _gen()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def _make_client(items: list[Any], *, api_key: str = "sk-clientsecret1234567890") -> Any:
    async def _create(**_: Any) -> Any:
        item = items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return SimpleNamespace(
        api_key=api_key,
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )


def _run_loop(loop: AgentLoop, session: Session | None = None, prompt: str = "hi") -> list[Any]:
    target = session if session is not None else Session(id="sess-1")

    async def _collect() -> list[Any]:
        return [event async for event in loop.run(target, prompt)]

    return asyncio.run(_collect())


class TestTraceLifecycleAndQuietDefaults:
    def test_default_runtime_is_quiet_and_keeps_propagation(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging()
        assert is_trace_logging_configured() is False
        assert is_telemetry_enabled() is False
        assert logging.getLogger(PACKAGE_LOGGER_NAME).propagate is True
        assert logging.getLogger(TRACE_LOGGER_NAME).propagate is True
        for name in NOISY_THIRD_PARTY_LOGGERS:
            assert logging.getLogger(name).level == logging.WARNING

        client = _make_client([_async_stream([_chunk(content="hello", finish_reason="stop")])])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)
        events = _run_loop(loop)

        assert events[-1] == TurnComplete(turn=1, content="hello", finish_reason="stop")
        assert capsys.readouterr().err == ""

    def test_trace_file_lifecycle_quiet_stderr_and_caplog(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        trace_a = tmp_path / "nested" / "a.jsonl"
        trace_b = tmp_path / "nested" / "b.jsonl"
        configure_logging(trace_file=trace_a)
        assert is_trace_logging_configured() is True
        assert is_telemetry_enabled() is True
        trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
        assert trace_logger.propagate is True

        # Reconfiguring with the same path reuses the handler without duplicating records.
        configure_logging(trace_file=trace_a)
        assert len(trace_logger.handlers) == 1

        with caplog.at_level(logging.DEBUG, logger=TRACE_LOGGER_NAME), suppress_stderr_logging():
            client = _make_client([_async_stream([_chunk(content="hi", finish_reason="stop")])])
            loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)
            _run_loop(loop)

        assert capsys.readouterr().err == ""
        records_a = _read_jsonl(trace_a)
        assert len(records_a) == 1
        assert records_a[0]["event"] == "api_turn"
        assert any(r.name == TRACE_LOGGER_NAME for r in caplog.records)

        # Reconfigure to a new path and confirm old file stops receiving records.
        configure_logging(trace_file=trace_b)
        client = _make_client([_async_stream([_chunk(content="two", finish_reason="stop")])])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)
        _run_loop(loop)
        assert len(_read_jsonl(trace_a)) == 1
        assert len(_read_jsonl(trace_b)) == 1

        # Removing trace_file resets telemetry logger level to NOTSET.
        configure_logging(trace_file=None)
        assert is_trace_logging_configured() is False
        assert logging.getLogger(TRACE_LOGGER_NAME).level == logging.NOTSET
        assert is_telemetry_enabled() is False

    def test_trace_file_does_not_leak_debug_records_to_log_file_at_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        log_path = tmp_path / "plain.log"
        trace_path = tmp_path / "trace.jsonl"
        configure_logging(level=logging.WARNING, log_file=log_path, trace_file=trace_path)

        client = _make_client([_async_stream([_chunk(content="ok", finish_reason="stop")])])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)
        _run_loop(loop)

        assert capsys.readouterr().err == ""
        assert log_path.read_text(encoding="utf-8") == ""
        assert len(_read_jsonl(trace_path)) == 1

    def test_trace_file_does_not_leak_to_log_file_or_stderr_at_debug(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        log_path = tmp_path / "debug.log"
        trace_path = tmp_path / "trace.jsonl"
        configure_logging(level=logging.DEBUG, log_file=log_path, trace_file=trace_path)

        with caplog.at_level(logging.DEBUG, logger=TRACE_LOGGER_NAME):
            client = _make_client([_async_stream([_chunk(content="ok", finish_reason="stop")])])
            loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)
            _run_loop(loop)

        assert "the_harness.telemetry" not in capsys.readouterr().err
        assert "the_harness.telemetry" not in log_path.read_text(encoding="utf-8")
        assert len(_read_jsonl(trace_path)) == 1
        assert any(r.name == TRACE_LOGGER_NAME for r in caplog.records)

    def test_failed_trace_file_open_leaves_telemetry_disabled(self, tmp_path: Path) -> None:
        log_path = tmp_path / "ok.log"
        trace_dir = tmp_path / "not-a-file"
        trace_dir.mkdir()
        pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
        saved_handlers = list(pkg_logger.handlers)

        with pytest.raises(IsADirectoryError):
            configure_logging(level=logging.INFO, log_file=log_path, trace_file=trace_dir)

        assert is_trace_logging_configured() is False
        assert is_telemetry_enabled() is False
        assert logging.getLogger(TRACE_LOGGER_NAME).level == logging.NOTSET
        assert list(pkg_logger.handlers) == saved_handlers

    def test_reconfigure_same_trace_file_preserves_added_secrets(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "trace.jsonl"
        configure_logging(trace_file=trace_path)
        add_logging_secrets(("late-secret-value-1234",))
        configure_logging(trace_file=trace_path)

        emit_api_turn(
            ApiTurnTelemetry(
                session_id="sess-keep",
                turn=1,
                provider="custom",
                model="test-model",
                attempt_count=1,
                latency_ms=5.0,
                ttft_ms=None,
                finish_reason=None,
                status="error",
                error=TelemetryError(cause="Boom", message="leaked late-secret-value-1234"),
            )
        )

        raw = trace_path.read_text(encoding="utf-8")
        assert "late-secret-value-1234" not in raw
        assert "[REDACTED]" in raw

    def test_format_logging_oserror_handles_relative_and_absolute_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        trace_dir = tmp_path / "traces"
        exc = PermissionError(13, "Permission denied", str(trace_dir))
        msg = format_logging_oserror(exc, "logs/run.log", "traces/out.jsonl")
        assert "Unable to open trace file 'traces/out.jsonl'" in msg


class TestApiTurnAndRetryTelemetry:
    def test_api_turn_captures_exact_latency_ttft_and_provider_usage(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "turn.jsonl"
        configure_logging(trace_file=trace_path)
        # Calls: turn_start=10.0, attempt_start=10.0, first_token=10.25, stream_end=10.75
        clock = _FakeClock([10.0, 10.0, 10.25, 10.75])
        usage = SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=45,
            prompt_tokens_details=SimpleNamespace(cached_tokens=30),
        )
        # Initial empty handshake chunk must NOT trigger TTFT.
        chunks = [
            _chunk(content=None),
            _chunk(content="hello"),
            _chunk(content=" world", finish_reason="stop", usage=usage),
        ]
        client = _make_client([_async_stream(chunks)])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client, clock=clock)
        _run_loop(loop, Session(id="sess-usage"))

        records = _read_jsonl(trace_path)
        assert len(records) == 1
        rec = records[0]
        assert rec["schema_version"] == TELEMETRY_SCHEMA_VERSION
        assert rec["event"] == "api_turn"
        assert rec["session_id"] == "sess-usage"
        assert rec["turn"] == 1
        assert rec["provider"] == "openrouter"
        assert rec["attempt_count"] == 1
        assert rec["retries"] == 0
        assert rec["latency_ms"] == 750.0
        assert rec["ttft_ms"] == 250.0
        assert rec["finish_reason"] == "stop"
        assert rec["input_tokens"] == 120
        assert rec["output_tokens"] == 45
        assert rec["cached_tokens"] == 30
        assert rec["usage_estimated"] is False
        assert rec["status"] == "ok"
        assert rec["error"] is None

    def test_api_turn_estimates_usage_and_records_ttft_for_tool_call_stream(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "tool_turn.jsonl"
        configure_logging(trace_file=trace_path)
        # Turn 1: turn_start=1.0, attempt_start=1.0, first_token=1.1, stream_end=1.4
        # Tool exec: exec_start=1.4, exec_end=1.55
        # Turn 2: turn_start=2.0, attempt_start=2.0, first_token=2.2, stream_end=2.6
        clock = _FakeClock([1.0, 1.0, 1.1, 1.4, 1.4, 1.55, 2.0, 2.0, 2.2, 2.6])
        tool = _FakeTool("Lookup", risk_tier="read_only", result="found")
        registry = ToolRegistry([tool])
        turn1 = _async_stream(
            [
                _chunk(content=None),
                _chunk(
                    tool_calls=[_tool_call_delta("call_1", "Lookup", "{}")],
                    finish_reason="tool_calls",
                ),
            ]
        )
        turn2 = _async_stream([_chunk(content="done", finish_reason="stop")])
        client = _make_client([turn1, turn2])
        loop = AgentLoop(_config(), registry, ToolContext(), client=client, clock=clock)
        _run_loop(loop, Session(id="sess-est"))

        records = _read_jsonl(trace_path)
        assert [r["event"] for r in records] == ["api_turn", "tool_call", "api_turn"]
        first_turn, tool_rec, second_turn = records
        assert first_turn["ttft_ms"] == 100.0
        assert first_turn["latency_ms"] == 400.0
        assert first_turn["finish_reason"] == "tool_calls"
        assert first_turn["usage_estimated"] is True
        assert first_turn["input_tokens"] > 0
        assert tool_rec["duration_ms"] == 150.0
        assert tool_rec["permission_decision"] == "allow"
        assert tool_rec["risk_tier"] == "read_only"
        assert second_turn["turn"] == 2
        assert second_turn["ttft_ms"] == 200.0
        assert second_turn["latency_ms"] == 600.0

    def test_retry_then_success_logs_api_retry_and_attempt_count(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "retry.jsonl"
        configure_logging(trace_file=trace_path)
        # turn_start=5.0, a1_start=5.0, a1_end=5.3, a2_start=5.5, a2_first=5.6, a2_end=6.0
        clock = _FakeClock([5.0, 5.0, 5.3, 5.5, 5.6, 6.0])
        response = httpx2.Response(
            429, request=_REQUEST, headers={}, json={"error": {"message": "rate limited"}}
        )
        err = RateLimitError("rate limited", response=response, body={"error": {"message": "slow"}})
        client = _make_client([err, _async_stream([_chunk(content="ok", finish_reason="stop")])])

        async def _noop_sleep(_: float) -> None:
            return None

        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=RetryPolicy(
                max_retries=2, base_delay=0.25, jitter_ratio=0.0, sleep=_noop_sleep
            ),
            clock=clock,
        )
        events = _run_loop(loop, Session(id="sess-retry"))
        assert events[-1] == TurnComplete(turn=1, content="ok", finish_reason="stop")

        records = _read_jsonl(trace_path)
        assert [r["event"] for r in records] == ["api_retry", "api_turn"]
        retry_rec, turn_rec = records
        assert retry_rec["attempt"] == 1
        assert retry_rec["max_retries"] == 2
        assert retry_rec["latency_ms"] == 300.0
        assert retry_rec["retry_delay_ms"] == 250.0
        assert retry_rec["error"]["status_code"] == 429
        assert retry_rec["error"]["cause"] == "RateLimitError"
        assert turn_rec["attempt_count"] == 2
        assert turn_rec["retries"] == 1
        assert turn_rec["latency_ms"] == 1000.0
        assert turn_rec["ttft_ms"] == 100.0
        assert turn_rec["status"] == "ok"

    def test_non_retryable_401_and_retry_exhaustion_log_error_turn(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "errors.jsonl"
        configure_logging(trace_file=trace_path)

        resp_401 = httpx2.Response(
            401, request=_REQUEST, headers={}, json={"error": {"message": "bad key"}}
        )
        err_401 = AuthenticationError(
            "bad key", response=resp_401, body={"error": {"message": "bad key"}}
        )
        loop_401 = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=_make_client([err_401]),
            retry_policy=RetryPolicy(max_retries=3),
        )
        events_401 = _run_loop(loop_401, Session(id="sess-401"))
        assert isinstance(events_401[-1], TurnError)

        resp_429 = httpx2.Response(
            429, request=_REQUEST, headers={}, json={"error": {"message": "busy"}}
        )
        err_429 = RateLimitError("busy", response=resp_429, body={"error": {"message": "busy"}})

        async def _noop_sleep(_: float) -> None:
            return None

        loop_429 = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=_make_client([err_429, err_429]),
            retry_policy=RetryPolicy(
                max_retries=1, base_delay=0.1, jitter_ratio=0.0, sleep=_noop_sleep
            ),
        )
        events_429 = _run_loop(loop_429, Session(id="sess-exhaust"))
        assert isinstance(events_429[-1], TurnError)

        records = _read_jsonl(trace_path)
        assert [r["event"] for r in records] == ["api_turn", "api_retry", "api_turn"]
        assert records[0]["session_id"] == "sess-401"
        assert records[0]["attempt_count"] == 1
        assert records[0]["status"] == "error"
        assert records[0]["error"]["status_code"] == 401
        assert records[2]["session_id"] == "sess-exhaust"
        assert records[2]["attempt_count"] == 2
        assert records[2]["retries"] == 1
        assert records[2]["status"] == "error"
        assert records[2]["error"]["status_code"] == 429

    def test_empty_choices_and_preflight_errors_emit_api_turn(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "preflight.jsonl"
        configure_logging(trace_file=trace_path)

        empty_client = _make_client([_async_stream([_chunk(choices=[])])])
        loop_empty = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=empty_client)
        events_empty = _run_loop(loop_empty, Session(id="sess-empty"))
        assert isinstance(events_empty[-1], TurnError)
        assert events_empty[-1].cause == "empty_choices"

        img_session = Session(id="sess-vision")
        img_session.add_user_message(
            "look",
            content_blocks=(
                TextBlock("look"),
                ImageBlock(mime_type="image/png", data_base64="AAAA"),
            ),
        )
        loop_vision = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=_make_client([]))
        events_vision = _run_loop(loop_vision, img_session)
        assert isinstance(events_vision[-1], TurnError)
        assert events_vision[-1].cause == "unsupported_vision"

        records = _read_jsonl(trace_path)
        assert len(records) == 2
        assert records[0]["error"]["cause"] == "empty_choices"
        assert records[0]["attempt_count"] == 1
        assert records[1]["error"]["cause"] == "unsupported_vision"
        assert records[1]["attempt_count"] == 0
        assert records[1]["status"] == "error"

    def test_encrypted_reasoning_details_triggers_ttft(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "encrypted_reasoning.jsonl"
        configure_logging(trace_file=trace_path)
        clock = _FakeClock([2.0, 2.0, 2.125, 2.5])
        encrypted_delta = SimpleNamespace(
            content=None,
            tool_calls=None,
            refusal=None,
            reasoning_content=None,
            reasoning_details=[{"type": "reasoning.encrypted", "index": 0, "data": "abc"}],
            model_extra=None,
        )
        chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=encrypted_delta, finish_reason=None)], usage=None
            ),
            _chunk(content="ok", finish_reason="stop"),
        ]
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=_make_client([_async_stream(chunks)]),
            clock=clock,
        )
        _run_loop(loop, Session(id="sess-enc"))

        rec = _read_jsonl(trace_path)[0]
        assert rec["ttft_ms"] == 125.0
        assert rec["latency_ms"] == 500.0


class TestToolExecutionTelemetry:
    def test_approval_decisions_and_denial_paths(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "tools.jsonl"
        configure_logging(trace_file=trace_path)

        exec_tool = _FakeTool("RunCmd", risk_tier="execute", result="ran")
        write_tool = _FakeTool("WriteIt", risk_tier="write", result="wrote")
        deny_tool = _FakeTool("Forbidden", risk_tier="execute", result="nope")
        registry = ToolRegistry([exec_tool, write_tool, deny_tool])

        actions = iter(
            [
                ApprovalDecision(action="allow_once"),
                ApprovalDecision(action="allow_session"),
                ApprovalDecision(action="deny", feedback="stop"),
            ]
        )

        async def _approve(_: Any) -> ApprovalDecision:
            return next(actions)

        policy = PermissionPolicy(
            mode=PermissionMode.ask,
            approval_callback=_approve,
            rules=PermissionRules(deny_tools=("Forbidden",)),
        )
        turn1 = _async_stream(
            [
                _chunk(
                    tool_calls=[
                        _tool_call_delta("c1", "RunCmd", "{}", index=0),
                        _tool_call_delta("c2", "WriteIt", "{}", index=1),
                        _tool_call_delta("c3", "RunCmd", "{}", index=2),
                        _tool_call_delta("c4", "Forbidden", "{}", index=3),
                        _tool_call_delta("c5", "NoSuchTool", "{}", index=4),
                    ],
                    finish_reason="tool_calls",
                )
            ]
        )
        turn2 = _async_stream([_chunk(content="done", finish_reason="stop")])
        loop = AgentLoop(
            _config(permission_rules=PermissionRules(deny_tools=("Forbidden",))),
            registry,
            ToolContext(workspace_root=tmp_path),
            client=_make_client([turn1, turn2]),
            permission_policy=policy,
        )
        _run_loop(loop, Session(id="sess-decisions"))

        tool_records = [r for r in _read_jsonl(trace_path) if r["event"] == "tool_call"]
        by_id = {r["tool_call_id"]: r for r in tool_records}
        assert by_id["c1"]["permission_decision"] == "allow_once"
        assert by_id["c1"]["status"] == "success"
        assert by_id["c2"]["permission_decision"] == "allow_session"
        assert by_id["c3"]["permission_decision"] == "user_deny"
        assert by_id["c3"]["status"] == "denied"
        assert by_id["c3"]["is_error"] is True
        assert by_id["c4"]["permission_decision"] == "deny"
        assert by_id["c4"]["status"] == "denied"
        assert by_id["c5"]["permission_decision"] == "skipped"
        assert by_id["c5"]["risk_tier"] is None
        assert by_id["c5"]["status"] == "error"
        assert by_id["c5"]["is_error"] is True

    def test_fail_closed_and_hook_deny_decisions(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "blocks.jsonl"
        configure_logging(trace_file=trace_path)

        # Headless fail-closed denial
        exec_tool = _FakeTool("RunCmd", risk_tier="execute", result="ran")
        turn1 = _async_stream(
            [
                _chunk(
                    tool_calls=[_tool_call_delta("fc1", "RunCmd", "{}")], finish_reason="tool_calls"
                )
            ]
        )
        turn2 = _async_stream([_chunk(content="ok", finish_reason="stop")])
        loop_fc = AgentLoop(
            _config(),
            ToolRegistry([exec_tool]),
            ToolContext(workspace_root=tmp_path),
            client=_make_client([turn1, turn2]),
            permission_policy=PermissionPolicy(mode=PermissionMode.ask, approval_callback=None),
        )
        _run_loop(loop_fc, Session(id="sess-fc"))

        # PreToolUse hook block
        hook_cfg = HooksConfig(
            enabled=True,
            pre_tool_use=(
                HookDefinition(
                    event="PreToolUse",
                    command="exit 1",
                    matchers=("RunCmd",),
                    source="user",
                ),
            ),
        )
        turn1_h = _async_stream(
            [
                _chunk(
                    tool_calls=[_tool_call_delta("hk1", "RunCmd", "{}")], finish_reason="tool_calls"
                )
            ]
        )
        turn2_h = _async_stream([_chunk(content="ok", finish_reason="stop")])
        loop_hk = AgentLoop(
            _config(hooks=hook_cfg),
            ToolRegistry([exec_tool]),
            ToolContext(workspace_root=tmp_path),
            client=_make_client([turn1_h, turn2_h]),
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        _run_loop(loop_hk, Session(id="sess-hk"))

        by_id = {r["tool_call_id"]: r for r in _read_jsonl(trace_path) if r["event"] == "tool_call"}
        assert by_id["fc1"]["permission_decision"] == "fail_closed_deny"
        assert by_id["fc1"]["status"] == "denied"
        assert by_id["hk1"]["permission_decision"] == "hook_deny"
        assert by_id["hk1"]["status"] == "denied"

    def test_error_timeout_and_concurrent_batch_records(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "batch.jsonl"
        configure_logging(trace_file=trace_path)

        registry = ToolRegistry(
            [
                _FakeTool("ReadOk", risk_tier="read_only", result="ok"),
                _FakeTool("ReadErr", risk_tier="read_only", result="Error: missing file"),
                _FakeTool(
                    "ReadTimeout",
                    risk_tier="read_only",
                    result="Error: web fetch timed out after 5s",
                ),
            ]
        )
        turn1 = _async_stream(
            [
                _chunk(
                    tool_calls=[
                        _tool_call_delta("b1", "ReadOk", "{}", index=0),
                        _tool_call_delta("b2", "ReadErr", "{}", index=1),
                        _tool_call_delta("b3", "ReadTimeout", "{}", index=2),
                    ],
                    finish_reason="tool_calls",
                )
            ]
        )
        turn2 = _async_stream([_chunk(content="done", finish_reason="stop")])
        loop = AgentLoop(
            _config(),
            registry,
            ToolContext(workspace_root=tmp_path),
            client=_make_client([turn1, turn2]),
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        _run_loop(loop, Session(id="sess-batch"))

        by_id = {r["tool_call_id"]: r for r in _read_jsonl(trace_path) if r["event"] == "tool_call"}
        assert set(by_id) == {"b1", "b2", "b3"}
        assert by_id["b1"]["status"] == "success"
        assert by_id["b1"]["is_error"] is False
        assert by_id["b2"]["status"] == "error"
        assert by_id["b2"]["is_error"] is True
        assert by_id["b3"]["status"] == "timeout"
        assert by_id["b3"]["is_error"] is True

    def test_unhandled_tool_exception_emits_error_telemetry(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "boom.jsonl"
        configure_logging(trace_file=trace_path)

        class _BoomTool(_FakeTool):
            async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
                raise RuntimeError("tool exploded")

        registry = ToolRegistry([_BoomTool("Explode", risk_tier="read_only")])
        turn1 = _async_stream(
            [
                _chunk(
                    tool_calls=[_tool_call_delta("boom1", "Explode", "{}")],
                    finish_reason="tool_calls",
                )
            ]
        )
        loop = AgentLoop(
            _config(),
            registry,
            ToolContext(workspace_root=tmp_path),
            client=_make_client([turn1]),
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        with pytest.raises(RuntimeError, match="tool exploded"):
            _run_loop(loop, Session(id="sess-boom"))

        tool_records = [r for r in _read_jsonl(trace_path) if r["event"] == "tool_call"]
        assert len(tool_records) == 1
        assert tool_records[0]["tool_call_id"] == "boom1"
        assert tool_records[0]["status"] == "error"
        assert tool_records[0]["is_error"] is True


class TestSecretRedactionAndEndToEnd:
    def test_redact_value_preserves_token_counts_and_scrubs_secrets(self) -> None:
        raw = {
            "input_tokens": 123,
            "output_tokens": 45,
            "cached_tokens": 12,
            "api_key": "plain-secret-value",
            "nested": [
                "Bearer tok_abc123 sk-1234567890 AIzaSyAbCdEfGhIjKlMnOpQrStUv",
                "ghp_123456789012345678901234 AKIA1234567890ABCDEF",
                ("api_key=kv_secret_123", "custom-provider-key"),
            ],
        }
        cleaned = redact_value(raw, secrets=("custom-provider-key",))
        assert cleaned["input_tokens"] == 123
        assert cleaned["output_tokens"] == 45
        assert cleaned["cached_tokens"] == 12
        assert cleaned["api_key"] == "[REDACTED]"
        serialized = json.dumps(cleaned)
        for secret in (
            "plain-secret-value",
            "tok_abc123",
            "sk-1234567890",
            "AIzaSyAbCdEfGhIjKlMnOpQrStUv",
            "ghp_123456789012345678901234",
            "AKIA1234567890ABCDEF",
            "kv_secret_123",
            "custom-provider-key",
        ):
            assert secret not in serialized

    def test_trace_jsonl_redacts_secrets_and_escapes_line_separators(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "redacted.jsonl"
        configure_logging(trace_file=trace_path, secrets=("init-secret-999",))
        add_logging_secrets(("added-secret-888",))

        emit_api_turn(
            ApiTurnTelemetry(
                session_id="sess-sec",
                turn=1,
                provider="custom",
                model="test-model",
                attempt_count=1,
                latency_ms=12.5,
                ttft_ms=None,
                finish_reason=None,
                status="error",
                error=TelemetryError(
                    cause="AuthError",
                    message=(
                        "line1\nline2\u2028line3\u2029 "
                        "sk-1234567890 Bearer bearer_tok_123 init-secret-999 added-secret-888"
                    ),
                    status_code=401,
                ),
            )
        )

        raw = trace_path.read_text(encoding="utf-8")
        raw_lines = raw.splitlines()
        assert len(raw_lines) == 1
        assert "\\u2028" in raw_lines[0]
        assert "\\u2029" in raw_lines[0]
        for secret in ("sk-1234567890", "bearer_tok_123", "init-secret-999", "added-secret-888"):
            assert secret not in raw
        parsed = json.loads(raw_lines[0])
        assert "[REDACTED]" in parsed["error"]["message"]

    def test_the_loop_end_to_end_with_trace_file_and_secret_redaction(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        api_key = "sk-e2e-provider-secret-987654"
        monkeypatch.setenv("CUSTOM_TRACE_KEY", api_key)
        cfg = Config(
            provider="custom",
            model="test-model",
            base_url="https://example.test/v1",
            api_key_env="CUSTOM_TRACE_KEY",
            requires_api_key=True,
            request_timeout_seconds=30,
            providers={
                "custom": ProviderProfile(
                    name="custom",
                    base_url="https://example.test/v1",
                    default_model="test-model",
                    api_key_env="CUSTOM_TRACE_KEY",
                    requires_api_key=True,
                )
            },
        )
        registry = ToolRegistry([_FakeTool("Ping", risk_tier="read_only", result="pong")])
        turn1 = _async_stream(
            [
                _chunk(
                    tool_calls=[_tool_call_delta("e2e1", "Ping", "{}")],
                    finish_reason="tool_calls",
                )
            ]
        )
        turn2 = _async_stream([_chunk(content=f"done with {api_key}", finish_reason="stop")])
        trace_path = tmp_path / "logs" / "trace.jsonl"
        args = argparse.Namespace(
            p="run ping",
            verbose=False,
            debug=False,
            log_file=None,
            trace_file=str(trace_path),
            output_format="text",
            permission_mode="auto",
        )
        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.api_key = api_key
            mock_client.return_value.chat.completions.create = AsyncMock(side_effect=[turn1, turn2])
            result = app.the_loop(args, config=cfg, workspace_root=tmp_path, registry=registry)

        captured = capsys.readouterr()
        assert result is not None
        assert captured.err == ""
        raw_trace = trace_path.read_text(encoding="utf-8")
        assert api_key not in raw_trace
        records = _read_jsonl(trace_path)
        assert [r["event"] for r in records] == ["api_turn", "tool_call", "api_turn"]
        assert records[1]["tool_name"] == "Ping"
