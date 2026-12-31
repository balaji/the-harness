from __future__ import annotations

import io
import json
import logging
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import pytest

import the_harness
from the_harness import _build_parser, app, headless, main
from the_harness import harness as harness_module
from the_harness.config import Config, ConfigError, ModelSpec, ProviderProfile
from the_harness.runtime import (
    ApprovalRequired,
    PermissionMode,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.session.models import TokenUsage
from the_harness.tools import Tool, ToolContext, ToolRegistry


def _config(*, priced: bool = True, model: str = "test-model") -> Config:
    models: dict[str, ModelSpec] = {}
    if priced:
        models[f"test:{model}"] = ModelSpec(
            id=model,
            provider="test",
            input_cost_per_million=10.0,
            output_cost_per_million=20.0,
            cache_read_cost_per_million=1.0,
        )
    else:
        models[f"test:{model}"] = ModelSpec(id=model, provider="test")
    return Config(
        provider="test",
        model=model,
        base_url="https://example.test/v1",
        api_key_env="TEST_API_KEY",
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={
            "test": ProviderProfile(
                name="test",
                base_url="https://example.test/v1",
                default_model=model,
                api_key_env="TEST_API_KEY",
                requires_api_key=False,
            )
        },
        models=models,
    )


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str | None = None,
    usage: object | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, reasoning=reasoning, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _usage(prompt: int = 1000, completion: int = 500, cached: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def _tool_delta(index: int, call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


async def _async_stream(chunks: list[SimpleNamespace]):
    for item in chunks:
        yield item


class _FakeAsyncClient:
    def __init__(self, streams: list[list[SimpleNamespace]]) -> None:
        self._streams = list(streams)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs):
        return _async_stream(self._streams.pop(0))


class _FakeTtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeWriteTool(Tool):
    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, object]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def execute(self, args: dict[str, object], ctx: ToolContext) -> str:
        _ = ctx
        self.calls.append(args)
        return "ok"


class TestHeadlessParserAndStdin:
    def test_parser_accepts_new_flags_and_preserves_existing_flags(self) -> None:
        parser = _build_parser()

        args = parser.parse_args(
            [
                "-p",
                "summarize",
                "--provider",
                "test",
                "--model",
                "m1",
                "--base-url",
                "https://example.test/v1",
                "--permission-mode",
                "plan",
                "--output-format",
                "stream-json",
                "--max-turns",
                "5",
                "--max-budget-usd",
                "0.25",
            ]
        )
        assert args.p == "summarize"
        assert args.provider == "test"
        assert args.model == "m1"
        assert args.base_url == "https://example.test/v1"
        assert args.permission_mode == "plan"
        assert args.output_format == "stream-json"
        assert args.max_turns == 5
        assert args.max_budget_usd == 0.25

    def test_parser_allows_omitted_p_value(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["-p", "--output-format", "json"])
        assert args.p == ""
        assert args.output_format == "json"

    def test_resolve_prompt_combines_flag_and_piped_stdin(self) -> None:
        stdin = io.StringIO("diff --git a/x b/x\n+hello\n")
        combined = headless.resolve_headless_prompt("Summarize this diff", stdin=stdin)
        assert combined == "Summarize this diff\n\ndiff --git a/x b/x\n+hello"

    def test_resolve_prompt_uses_piped_stdin_when_p_empty(self) -> None:
        stdin = io.StringIO("Reply ok\n")
        assert headless.resolve_headless_prompt("", stdin=stdin) == "Reply ok"

    def test_resolve_prompt_ignores_tty_stdin(self) -> None:
        stdin = _FakeTtyStringIO("should not be read")
        assert headless.resolve_headless_prompt("hello", stdin=stdin) == "hello"

    def test_resolve_prompt_empty_raises_usage_error(self) -> None:
        stdin = io.StringIO("   \n")
        with pytest.raises(headless.HeadlessUsageError, match="No prompt"):
            headless.resolve_headless_prompt("", stdin=stdin)

    @pytest.mark.parametrize(
        ("max_turns", "max_budget"),
        [(0, None), (-2, None), (None, -0.01), (None, float("nan")), (None, float("inf"))],
    )
    def test_invalid_limits_exit_code_2(
        self,
        max_turns: int | None,
        max_budget: float | None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi"])
        args.max_turns = max_turns
        args.max_budget_usd = max_budget
        with pytest.raises(SystemExit) as exc_info:
            app.the_loop(args, config=_config(), exit_on_nonzero=True)
        assert exc_info.value.code == 2
        assert capsys.readouterr().err.strip()

    def test_config_error_exits_code_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        args = _build_parser().parse_args(["-p", "hi"])
        with (
            patch.object(app, "load_config", side_effect=ConfigError("bad provider")),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(args, exit_on_nonzero=True)
        assert exc_info.value.code == 2
        assert "bad provider" in capsys.readouterr().err


class TestHeadlessOutputFormats:
    def test_text_format_is_quiet_by_default(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "text"])
        client = _FakeAsyncClient([[_chunk(content="ok", finish_reason="stop", usage=_usage())]])
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            result = app.the_loop(args, config=_config(), exit_on_nonzero=True)

        captured = capsys.readouterr()
        assert result == "ok"
        assert captured.out == "ok\n"
        assert captured.err == ""

    def test_text_format_verbose_streams_usage_to_stderr(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "text", "--verbose"])
        client = _FakeAsyncClient([[_chunk(content="ok", finish_reason="stop", usage=_usage())]])
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            result = app.the_loop(args, config=_config(), exit_on_nonzero=True)

        captured = capsys.readouterr()
        assert result == "ok"
        assert captured.out == "ok\n"
        assert "[usage]" in captured.err

    def test_json_format_keeps_stdout_valid_with_verbose(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "json", "--verbose"])

        class _LoggingClient(_FakeAsyncClient):
            async def _create(self, **kwargs):
                logging.getLogger("the_harness.test_json").info("verbose trace")
                return await super()._create(**kwargs)

        client = _LoggingClient([[_chunk(content="done", finish_reason="stop", usage=_usage())]])
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            app.the_loop(args, config=_config(), exit_on_nonzero=True)

        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["result"] == "done"
        assert "verbose trace" in captured.err
        assert "verbose trace" not in captured.out

    def test_json_format_emits_required_schema(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "json"])
        client = _FakeAsyncClient(
            [[_chunk(content="done", finish_reason="stop", usage=_usage(1000, 500, 200))]]
        )
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            app.the_loop(args, config=_config(priced=True), exit_on_nonzero=True)

        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert set(payload) == {
            "result",
            "session_id",
            "model",
            "turns",
            "usage",
            "cost_usd",
            "stop_reason",
        }
        assert payload["result"] == "done"
        assert isinstance(payload["session_id"], str)
        assert payload["session_id"]
        assert payload["model"] == "test-model"
        assert payload["turns"] == 1
        assert payload["usage"] == {
            "input_tokens": 1000,
            "output_tokens": 500,
            "cached_tokens": 200,
            "cache_hit_ratio": pytest.approx(0.2),
        }
        assert payload["cost_usd"] == pytest.approx(0.0182)
        assert payload["stop_reason"] == "end_turn"

    def test_stream_json_emits_valid_jsonl_per_event(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "stream-json"])
        client = _FakeAsyncClient(
            [[_chunk(content="hello", finish_reason="stop", usage=_usage(10, 5, 0))]]
        )
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            app.the_loop(args, config=_config(), exit_on_nonzero=True)

        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        types = [entry["type"] for entry in lines]
        assert types == ["TurnStart", "TextDelta", "TurnUsage", "TurnComplete"]
        assert lines[1]["delta"] == "hello"
        assert lines[2]["usage"]["input_tokens"] == 10
        assert lines[3]["content"] == "hello"

    def test_serialize_event_supports_all_event_types(self) -> None:
        usage = TokenUsage(input_tokens=1, output_tokens=2, cached_tokens=0, estimated_cost=0.01)
        events = [
            TurnStart(turn=1),
            TextDelta(turn=1, delta="hi"),
            ReasoningDelta(turn=1, delta="think"),
            ToolCallStart(turn=1, tool_call_id="c1", name="Bash", arguments="{}"),
            ToolOutputDelta(turn=1, tool_call_id="c1", stream="stdout", chunk="out"),
            ApprovalRequired(
                turn=1,
                tool_call_id="c1",
                name="Bash",
                arguments="{}",
                reason="needs approval",
                risk_tier="execute",
                mode=PermissionMode.ask,
                target_paths=("/tmp/a",),
            ),
            ToolCallResult(turn=1, tool_call_id="c1", name="Bash", result="ok"),
            TurnUsage(turn=1, usage=usage, cumulative=usage),
            TurnError(turn=1, message="boom", cause="error"),
            TurnComplete(turn=1, content="done", finish_reason="stop"),
        ]
        for event in events:
            encoded = json.dumps(headless.serialize_event(event))
            parsed = json.loads(encoded)
            assert parsed["type"] == type(event).__name__


class TestHeadlessExitCodes:
    def test_max_turns_exits_code_3(self, capsys: pytest.CaptureFixture[str]) -> None:
        writer = _FakeWriteTool()
        tool_stream = [
            _chunk(
                tool_calls=[_tool_delta(0, "c1", "Write", '{"file_path":"a.txt"}')],
                finish_reason="tool_calls",
            )
        ]
        args = _build_parser().parse_args(
            [
                "-p",
                "loop",
                "--permission-mode",
                "auto",
                "--max-turns",
                "1",
                "--output-format",
                "json",
            ]
        )
        client = _FakeAsyncClient([tool_stream])
        with (
            patch.object(harness_module, "AsyncOpenAI", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(
                args,
                config=_config(),
                registry=ToolRegistry([writer]),
                exit_on_nonzero=True,
            )

        assert exc_info.value.code == 3
        payload = json.loads(capsys.readouterr().out)
        assert payload["stop_reason"] == "max_turns"
        assert payload["turns"] == 1

    def test_max_budget_usd_exits_code_4_on_priced_model(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(
            ["-p", "hi", "--max-budget-usd", "0.000001", "--output-format", "json"]
        )
        client = _FakeAsyncClient(
            [[_chunk(content="expensive", finish_reason="stop", usage=_usage(1000, 500, 0))]]
        )
        with (
            patch.object(harness_module, "AsyncOpenAI", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(args, config=_config(priced=True), exit_on_nonzero=True)

        assert exc_info.value.code == 4
        payload = json.loads(capsys.readouterr().out)
        assert payload["stop_reason"] == "max_budget"
        assert payload["cost_usd"] == pytest.approx(0.02)

    def test_max_budget_usd_warns_and_skips_on_unpriced_model(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(
            ["-p", "hi", "--max-budget-usd", "0.000001", "--output-format", "json"]
        )
        client = _FakeAsyncClient(
            [[_chunk(content="ok", finish_reason="stop", usage=_usage(1000, 500, 0))]]
        )
        with patch.object(harness_module, "AsyncOpenAI", return_value=client):
            app.the_loop(args, config=_config(priced=False), exit_on_nonzero=True)

        captured = capsys.readouterr()
        assert "no pricing metadata" in captured.err
        payload = json.loads(captured.out)
        assert payload["stop_reason"] == "end_turn"
        assert payload["cost_usd"] is None

    def test_permission_denied_exits_code_5_without_side_effects(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        writer = _FakeWriteTool()
        client = _FakeAsyncClient(
            [
                [
                    _chunk(
                        tool_calls=[_tool_delta(0, "c1", "Write", '{"file_path":"foo.txt"}')],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="denied", finish_reason="stop")],
            ]
        )
        args = _build_parser().parse_args(
            ["-p", "create foo", "--permission-mode", "plan", "--output-format", "json"]
        )
        with (
            patch.object(harness_module, "AsyncOpenAI", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(
                args,
                config=_config(),
                registry=ToolRegistry([writer]),
                exit_on_nonzero=True,
            )

        assert exc_info.value.code == 5
        assert writer.calls == []
        payload = json.loads(capsys.readouterr().out)
        assert payload["stop_reason"] == "permission_denied"
        assert payload["result"] == "denied"

    def test_fail_closed_ask_mode_exits_code_5_without_hanging(self) -> None:
        writer = _FakeWriteTool()
        client = _FakeAsyncClient(
            [
                [
                    _chunk(
                        tool_calls=[_tool_delta(0, "c1", "Write", '{"file_path":"foo.txt"}')],
                        finish_reason="tool_calls",
                    )
                ],
                [_chunk(content="blocked", finish_reason="stop")],
            ]
        )
        args = _build_parser().parse_args(["-p", "create foo", "--permission-mode", "ask"])
        with (
            patch.object(harness_module, "AsyncOpenAI", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(
                args,
                config=_config(),
                registry=ToolRegistry([writer]),
                exit_on_nonzero=True,
            )

        assert exc_info.value.code == 5
        assert writer.calls == []

    def test_sigint_exits_code_130_with_json_summary(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        args = _build_parser().parse_args(["-p", "hi", "--output-format", "json"])

        def _interrupt(coro):
            coro.close()
            raise KeyboardInterrupt

        with (
            patch.object(app.asyncio, "run", side_effect=_interrupt),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(args, config=_config(), exit_on_nonzero=True)

        assert exc_info.value.code == 130
        payload = json.loads(capsys.readouterr().out)
        assert payload["stop_reason"] == "interrupted"

    def test_main_enables_stdin_and_exit_codes(self) -> None:
        with (
            patch.object(the_harness, "configure_logging"),
            patch.object(the_harness, "the_loop") as mock_loop,
        ):
            main(["-p"])
        mock_loop.assert_called_once()
        assert mock_loop.call_args.kwargs == {"exit_on_nonzero": True, "read_stdin": True}
