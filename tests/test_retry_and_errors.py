import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from the_harness import app
from the_harness import harness as harness_module
from the_harness.config import load_config
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    RetryPolicy,
    TextDelta,
    ToolCallResult,
    TurnComplete,
    TurnError,
    TurnStart,
)
from the_harness.runtime.errors import extract_retry_after, redact_secrets
from the_harness.session import Session
from the_harness.tools import ToolContext, ToolRegistry

_REQUEST = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


class _FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeAsyncClient:
    def __init__(self, responses: list[Any], api_key: str = "test-key") -> None:
        self.api_key = api_key
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class _EchoTool:
    name = "Echo"
    description = "Echo text"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "required": ["text"],
        "properties": {"text": {"type": "string"}},
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return f"echo:{args['text']}"


def _config():
    return load_config(
        env={"OPENROUTER_API_KEY": "test-key"},
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
    )


def _async_stream(items: list[Any]) -> Any:
    async def _gen() -> Any:
        for item in items:
            if isinstance(item, Exception):
                raise item
            yield item

    return _gen()


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[Any] | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=None, model_extra=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _tc_delta(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
        model_extra=None,
    )


def _status_error(cls: type[Any], status: int, message: str, headers: dict[str, str] | None = None):
    response = httpx2.Response(
        status,
        request=_REQUEST,
        headers=headers or {},
        json={"error": {"message": message}},
    )
    return cls(message, response=response, body={"error": {"message": message}})


def _collect(loop: AgentLoop, session: Session, prompt: str = "hi") -> list[AgentEvent]:
    async def _run() -> list[AgentEvent]:
        return [event async for event in loop.run(session, prompt)]

    return asyncio.run(_run())


def _recording_policy(
    sleeps: list[float],
    *,
    max_retries: int = 3,
    rng_value: float = 1.0,
    now_value: float = 1_700_000_000.0,
    max_delay: float = 30.0,
) -> RetryPolicy:
    async def _sleep(seconds: float) -> None:
        sleeps.append(seconds)

    return RetryPolicy(
        max_retries=max_retries,
        base_delay=0.5,
        max_delay=max_delay,
        jitter_ratio=0.5,
        sleep=_sleep,
        rng=lambda: rng_value,
        now=lambda: now_value,
    )


class TestRetriesAndBackoff:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_retries_transient_status_codes_and_recovers(self, status: int) -> None:
        err = _status_error(
            RateLimitError if status == 429 else InternalServerError,
            status,
            "temporary issue",
        )
        client = _FakeAsyncClient(
            [err, _async_stream([_chunk(content="ok", finish_reason="stop")])]
        )
        sleeps: list[float] = []
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=_recording_policy(sleeps),
        )

        events = _collect(loop, Session())

        assert len(client.completions.calls) == 2
        assert sleeps == [0.5]
        assert events[-1] == TurnComplete(turn=1, content="ok", finish_reason="stop")

    @pytest.mark.parametrize(
        "exc",
        [
            APITimeoutError(request=_REQUEST),
            APIConnectionError(request=_REQUEST),
            httpx2.ReadTimeout("read timed out", request=_REQUEST),
            httpx2.ConnectError("connection refused", request=_REQUEST),
        ],
    )
    def test_retries_timeout_and_connection_errors(self, exc: Exception) -> None:
        client = _FakeAsyncClient(
            [exc, _async_stream([_chunk(content="ok", finish_reason="stop")])]
        )
        sleeps: list[float] = []
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=_recording_policy(sleeps),
        )

        events = _collect(loop, Session())

        assert len(client.completions.calls) == 2
        assert len(sleeps) == 1
        assert events[-1] == TurnComplete(turn=1, content="ok", finish_reason="stop")

    def test_exhausted_retries_emit_normalized_error(self) -> None:
        err = _status_error(RateLimitError, 429, "slow down")
        client = _FakeAsyncClient([err, err, err, err])
        sleeps: list[float] = []
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=_recording_policy(sleeps, max_retries=3, rng_value=1.0),
        )

        events = _collect(loop, Session())

        assert len(client.completions.calls) == 4
        assert sleeps == [0.5, 1.0, 2.0]
        assert isinstance(events[-1], TurnError)
        assert "429" in events[-1].message
        assert "4 attempts" in events[-1].message

    def test_backoff_bounds_and_jitter(self) -> None:
        err = _status_error(InternalServerError, 503, "busy")
        sleeps: list[float] = []
        policy_low = _recording_policy(sleeps, max_delay=1.5, rng_value=0.0)
        policy_high = _recording_policy(sleeps, max_delay=1.5, rng_value=1.0)

        assert policy_low.compute_delay(0, err) == pytest.approx(0.25)
        assert policy_high.compute_delay(0, err) == pytest.approx(0.5)
        assert policy_high.compute_delay(1, err) == pytest.approx(1.0)
        assert policy_high.compute_delay(5, err) == pytest.approx(1.5)
        assert policy_low.compute_delay(5, err) == pytest.approx(0.75)

    def test_retry_after_header_variants(self) -> None:
        now_ts = 1_700_000_000.0
        err_seconds = _status_error(RateLimitError, 429, "wait", headers={"Retry-After": "4"})
        err_ms = _status_error(RateLimitError, 429, "wait", headers={"retry-after-ms": "1250"})
        err_date = _status_error(
            RateLimitError,
            429,
            "wait",
            headers={"Retry-After": "Tue, 14 Nov 2023 22:13:27 GMT"},
        )
        err_invalid = _status_error(RateLimitError, 429, "wait", headers={"Retry-After": "bogus"})
        err_cap = _status_error(RateLimitError, 429, "wait", headers={"Retry-After": "999"})

        policy = _recording_policy([], max_delay=10.0, now_value=now_ts)
        assert extract_retry_after(err_seconds, now=lambda: now_ts) == pytest.approx(4.0)
        assert extract_retry_after(err_ms, now=lambda: now_ts) == pytest.approx(1.25)
        assert extract_retry_after(err_date, now=lambda: now_ts) == pytest.approx(7.0)
        assert extract_retry_after(err_invalid, now=lambda: now_ts) is None
        assert policy.compute_delay(0, err_cap) == pytest.approx(10.0)
        assert policy.compute_delay(0, err_invalid) == pytest.approx(0.5)

    def test_mid_stream_error_retries_only_before_output(self) -> None:
        err = httpx2.ReadTimeout("dropped", request=_REQUEST)
        client_before = _FakeAsyncClient(
            [
                _async_stream([err]),
                _async_stream([_chunk(content="recovered", finish_reason="stop")]),
            ]
        )
        sleeps_before: list[float] = []
        events_before = _collect(
            AgentLoop(
                _config(),
                ToolRegistry(),
                ToolContext(),
                client=client_before,
                retry_policy=_recording_policy(sleeps_before),
            ),
            Session(),
        )
        assert len(client_before.completions.calls) == 2
        assert len(sleeps_before) == 1
        assert events_before[-1] == TurnComplete(turn=1, content="recovered", finish_reason="stop")

        client_after = _FakeAsyncClient([_async_stream([_chunk(content="partial"), err])])
        sleeps_after: list[float] = []
        events_after = _collect(
            AgentLoop(
                _config(),
                ToolRegistry(),
                ToolContext(),
                client=client_after,
                retry_policy=_recording_policy(sleeps_after),
            ),
            Session(),
        )
        assert len(client_after.completions.calls) == 1
        assert sleeps_after == []
        assert any(isinstance(e, TextDelta) and e.delta == "partial" for e in events_after)
        assert isinstance(events_after[-1], TurnError)


class TestNonRetryableErrorsAndRedaction:
    @pytest.mark.parametrize(
        ("cls", "status", "expected"),
        [
            (BadRequestError, 400, "Bad request (400)"),
            (AuthenticationError, 401, "Authentication failed (401)"),
            (PermissionDeniedError, 403, "Access denied (403)"),
            (NotFoundError, 404, "Model or endpoint not found (404)"),
        ],
    )
    def test_fast_fails_without_retry_and_redacts_secrets(
        self, cls: type[Any], status: int, expected: str
    ) -> None:
        secret = "sk-live-secret-987654321"
        err = _status_error(
            cls,
            status,
            f"Rejected key {secret} with Bearer tok_abcdef123456",
        )
        client = _FakeAsyncClient([err], api_key=secret)
        sleeps: list[float] = []
        loop = AgentLoop(
            _config(),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=_recording_policy(sleeps),
        )

        events = _collect(loop, Session())

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert len(client.completions.calls) == 1
        assert sleeps == []
        error = events[1]
        assert isinstance(error, TurnError)
        assert expected in error.message
        assert secret not in error.message
        assert "tok_abcdef123456" not in error.message
        assert "Traceback" not in error.message

    def test_redact_secrets_handles_common_formats(self) -> None:
        raw = (
            "api_key=customval123 AIzaSyAbCdEfGhIjKlMnOpQrStUv sk-1234567890 "
            "ghp_abcdefghijklmnopqrstuvwxyz123456 AKIAIOSFODNN7EXAMPLE "
            "xoxb-1234567890-abcdefghij secret=mysecretvalue password=mypassword1 "
            '{"api_key": "opaque-json-secret", "token": "with spaces tok", '
            '"password": "esc\\"pass", "max_tokens": 512, "secret": null, "api_key_empty": ""}'
        )
        cleaned = redact_secrets(raw, secrets=("customval123",))
        for leaked in (
            "customval123",
            "AIzaSyAbCdEfGhIjKlMnOpQrStUv",
            "sk-1234567890",
            "ghp_abcdefghijklmnopqrstuvwxyz123456",
            "AKIAIOSFODNN7EXAMPLE",
            "xoxb-1234567890-abcdefghij",
            "mysecretvalue",
            "mypassword1",
            "opaque-json-secret",
            "with spaces tok",
            'esc\\"pass',
        ):
            assert leaked not in cleaned
        assert '"max_tokens": 512' in cleaned
        assert '"secret": null' in cleaned
        assert '"api_key_empty": ""' in cleaned
        assert "[REDACTED]" in cleaned


class TestRecoveryAndFinishReasons:
    def test_malformed_tool_json_and_invalid_args_allow_self_correction(self) -> None:
        client = _FakeAsyncClient(
            [
                _async_stream(
                    [
                        _chunk(
                            tool_calls=[
                                _tc_delta(0, call_id="", name="Echo", arguments='{"text": "cut'),
                                _tc_delta(1, call_id="c2", name="Echo", arguments="[1]"),
                                _tc_delta(2, call_id="c3", name="Echo", arguments="{}"),
                                _tc_delta(3, call_id="c4", name="Echo", arguments='{"text": 42}'),
                            ],
                            finish_reason="tool_calls",
                        )
                    ]
                ),
                _async_stream(
                    [
                        _chunk(
                            tool_calls=[
                                _tc_delta(
                                    0, call_id="c5", name="Echo", arguments='{"text": "fixed"}'
                                )
                            ],
                            finish_reason="tool_calls",
                        )
                    ]
                ),
                _async_stream([_chunk(content="recovered", finish_reason="stop")]),
            ]
        )
        session = Session()
        loop = AgentLoop(_config(), ToolRegistry([_EchoTool()]), ToolContext(), client=client)

        events = _collect(loop, session, "echo please")

        tool_results = [e for e in events if isinstance(e, ToolCallResult)]
        assert len(tool_results) == 5
        assert tool_results[0].tool_call_id == "call_1_0"
        assert tool_results[0].is_error
        assert "invalid JSON" in tool_results[0].result
        assert tool_results[1].is_error
        assert "JSON object" in tool_results[1].result
        assert tool_results[2].is_error
        assert "not found" in tool_results[2].result
        assert tool_results[3].is_error
        assert "must be a string" in tool_results[3].result
        assert not tool_results[4].is_error
        assert tool_results[4].result == "echo:fixed"
        assert events[-1] == TurnComplete(turn=3, content="recovered", finish_reason="stop")

    @pytest.mark.parametrize(
        "chunks",
        [
            [],
            [SimpleNamespace(choices=[], usage=None)],
            [SimpleNamespace(choices=[None], usage=None)],
        ],
    )
    def test_empty_choices_emits_turn_error_without_index_error(self, chunks: list[Any]) -> None:
        client = _FakeAsyncClient([_async_stream(chunks)])
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, Session())

        assert [type(e) for e in events] == [TurnStart, TurnError]
        assert isinstance(events[1], TurnError)
        assert events[1].cause == "empty_choices"
        assert "no choices" in events[1].message

    def test_finish_reason_length_preserves_partial_text(
        self,
        mock_api_key: None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        session = Session()
        client = _FakeAsyncClient(
            [
                _async_stream(
                    [_chunk(content="Half "), _chunk(content="answer", finish_reason="length")]
                )
            ]
        )
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _collect(loop, session, "write long")

        assert events[-1] == TurnComplete(
            turn=1,
            content="Half answer",
            finish_reason="length",
            truncated=True,
        )
        assert session.messages[-1].content == "Half answer"

        with patch.object(harness_module, "AsyncOpenAI") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_async_stream([_chunk(content="Partial text", finish_reason="length")])
            )
            result = app.the_loop(argparse.Namespace(p="long"), config=_config())

        captured = capsys.readouterr()
        assert result == "Partial text"
        assert captured.out == "Partial text\n"
        assert "truncated" in captured.err.lower()
