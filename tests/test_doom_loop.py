from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from the_harness import _build_parser, app
from the_harness import harness as harness_module
from the_harness.config import Config, ModelSpec, ProviderProfile
from the_harness.headless import EXIT_DOOM_LOOP
from the_harness.runtime import (
    DOOM_LOOP_CAUSE,
    AgentEvent,
    AgentLoop,
    DoomLoopDetector,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    TurnComplete,
    TurnError,
)
from the_harness.runtime.doom_loop import (
    SKIPPED_DOOM_LOOP_RESULT,
    DoomLoopMatch,
    format_doom_loop_message,
)
from the_harness.session import Session
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tui.event_controller import TranscriptEventController


class _FakeCompletions:
    def __init__(self, responses: list[list[Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def create(self, **kwargs: Any) -> Any:
        _ = kwargs
        chunks = self._responses[self.calls]
        self.calls += 1

        async def _gen() -> Any:
            for chunk in chunks:
                yield chunk

        return _gen()


class _FakeAsyncClient:
    def __init__(self, responses: list[list[Any]]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class _ScriptedTool:
    def __init__(
        self,
        name: str,
        outputs: list[str] | str,
        *,
        risk_tier: str = "read_only",
        properties: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = f"Scripted tool {name}"
        self.risk_tier = risk_tier
        self.parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": properties if properties is not None else {"value": {"type": "string"}},
        }
        self._outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        _ = ctx
        self.calls.append(args)
        if isinstance(self._outputs, list):
            return self._outputs[min(len(self.calls) - 1, len(self._outputs) - 1)]
        return self._outputs


def _tool_turn(call_id: str, name: str, arguments: str) -> list[Any]:
    return [_tool_batch_chunk([(call_id, name, arguments)])]


def _tool_batch_chunk(calls: list[tuple[str, str, str]]) -> Any:
    deltas = [
        SimpleNamespace(
            index=idx,
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=arguments),
        )
        for idx, (call_id, name, arguments) in enumerate(calls)
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=None, tool_calls=deltas, refusal=None),
                finish_reason="tool_calls",
            )
        ],
        usage=None,
    )


def _text_turn(text: str) -> list[Any]:
    return [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=text, tool_calls=None, refusal=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )
    ]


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


def _run_loop(
    responses: list[list[Any]],
    registry: ToolRegistry,
    *,
    max_turns: int = 10,
    doom_loop_threshold: int = 3,
    session: Session | None = None,
) -> tuple[list[AgentEvent], Session, _FakeAsyncClient]:
    active_session = session if session is not None else Session(workspace_root=Path("/tmp"))
    client = _FakeAsyncClient(responses)
    loop = AgentLoop(
        config=_test_config(),
        registry=registry,
        ctx=ToolContext(workspace_root=Path("/tmp")),
        client=client,
        max_turns=max_turns,
        doom_loop_threshold=doom_loop_threshold,
        permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
    )

    async def _collect() -> list[AgentEvent]:
        return [event async for event in loop.run(active_session)]

    return asyncio.run(_collect()), active_session, client


class TestDoomLoopDetector:
    @pytest.mark.parametrize("bad_threshold", [0, -1, True, False])
    def test_rejects_invalid_threshold(self, bad_threshold: Any) -> None:
        with pytest.raises(ValueError, match="doom_loop_threshold"):
            DoomLoopDetector(bad_threshold)

    def test_triggers_on_consecutive_identical_failures_with_normalized_json(self) -> None:
        detector = DoomLoopDetector(threshold=3)
        assert detector.record("Read", '{"b": 2, "a": 1}', failed=True) is None
        assert detector.record("Read", '{"a":1,"b":2}', failed=True) is None
        match = detector.record(" Read ", '{\n  "a": 1,\n  "b": 2\n}', failed=True)
        assert match is not None
        assert match.tool_name == "Read"
        assert match.count == 3

    def test_resets_on_success_different_args_or_different_tool(self) -> None:
        detector = DoomLoopDetector(threshold=3)
        assert detector.record("Bash", '{"command": "fail"}', failed=True) is None
        assert detector.record("Bash", '{"command": "fail"}', failed=True) is None
        assert detector.record("Bash", '{"command": "fail"}', failed=False) is None
        assert detector.record("Bash", '{"command": "fail"}', failed=True) is None
        assert detector.record("Bash", '{"command": "other"}', failed=True) is None
        assert detector.record("Read", '{"command": "other"}', failed=True) is None
        assert detector.record("Bash", '{"command": "fail"}', failed=True) is None

    def test_handles_malformed_json_arguments(self) -> None:
        detector = DoomLoopDetector(threshold=2)
        assert detector.record("Bash", "{bad json", failed=True) is None
        match = detector.record("Bash", " {bad json ", failed=True)
        assert match is not None
        assert match.count == 2

    def test_formats_redacted_truncated_message(self) -> None:
        secret = "sk-super-secret-value-1234567890"
        match = DoomLoopMatch(
            tool_name="Bash",
            arguments=f'{{"command": "curl -H {secret} ' + "x" * 200 + '"}',
            count=3,
        )
        msg = format_doom_loop_message(match, secrets=(secret,))
        assert secret not in msg
        assert "[REDACTED]" in msg
        assert "Bash" in msg
        assert "3 consecutive times" in msg


class TestAgentLoopDoomLoop:
    def test_stops_before_max_turns_on_identical_failing_calls(self) -> None:
        tool = _ScriptedTool("Probe", "Error: boom")
        responses = [
            _tool_turn("c1", "Probe", '{"value":"x"}'),
            _tool_turn("c2", "Probe", '{"value":"x"}'),
            _tool_turn("c3", "Probe", '{"value":"x"}'),
            _tool_turn("c4", "Probe", '{"value":"x"}'),
        ]
        events, _, client = _run_loop(responses, ToolRegistry([tool]), max_turns=10)
        assert client.completions.calls == 3
        assert len(tool.calls) == 3
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == DOOM_LOOP_CAUSE
        assert "Probe" in events[-1].message

    @pytest.mark.parametrize(
        ("tool_name", "output", "args_json"),
        [
            ("Bash", "Command exited with code 1:\nboom", '{"command":"false"}'),
            ("Read", "Error reading file foo.py: missing", '{"file_path":"foo.py"}'),
        ],
    )
    def test_detects_non_colon_tool_errors(
        self,
        tool_name: str,
        output: str,
        args_json: str,
    ) -> None:
        props = (
            {"command": {"type": "string"}}
            if tool_name == "Bash"
            else {"file_path": {"type": "string"}}
        )
        tool = _ScriptedTool(tool_name, output, properties=props)
        responses = [_tool_turn(f"c{i}", tool_name, args_json) for i in range(5)]
        events, _, client = _run_loop(responses, ToolRegistry([tool]), max_turns=10)
        assert client.completions.calls == 3
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == DOOM_LOOP_CAUSE

    def test_identical_succeeding_calls_do_not_trigger(self) -> None:
        tool = _ScriptedTool("Probe", "ok")
        responses = [
            _tool_turn("c1", "Probe", '{"value":"x"}'),
            _tool_turn("c2", "Probe", '{"value":"x"}'),
            _tool_turn("c3", "Probe", '{"value":"x"}'),
            _text_turn("done"),
        ]
        events, _, _ = _run_loop(responses, ToolRegistry([tool]))
        assert isinstance(events[-1], TurnComplete)
        assert events[-1].content == "done"

    def test_intervening_success_prevents_false_positive(self) -> None:
        edit = _ScriptedTool("Edit", "updated")
        bash = _ScriptedTool("Bash", "Command exited with code 1: test failed")
        responses = [
            _tool_turn("e1", "Edit", '{"value":"1"}'),
            _tool_turn("b1", "Bash", '{"value":"pytest"}'),
            _tool_turn("e2", "Edit", '{"value":"2"}'),
            _tool_turn("b2", "Bash", '{"value":"pytest"}'),
            _tool_turn("e3", "Edit", '{"value":"3"}'),
            _tool_turn("b3", "Bash", '{"value":"pytest"}'),
            _text_turn("stopping manually"),
        ]
        events, _, _ = _run_loop(responses, ToolRegistry([edit, bash]))
        assert isinstance(events[-1], TurnComplete)

    def test_intra_turn_batch_backfills_skipped_tool_results(self) -> None:
        tool = _ScriptedTool("Probe", "Error: boom", risk_tier="execute")
        batch = [
            _tool_batch_chunk(
                [
                    ("c1", "Probe", '{"value":"x"}'),
                    ("c2", "Probe", '{"value":"x"}'),
                    ("c3", "Probe", '{"value":"x"}'),
                    ("c4", "Probe", '{"value":"x"}'),
                ]
            )
        ]
        events, session, _ = _run_loop([batch], ToolRegistry([tool]))
        assert len(tool.calls) == 3
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == DOOM_LOOP_CAUSE
        skipped = [m for m in session.messages if m.role == "tool" and m.tool_call_id == "c4"]
        assert len(skipped) == 1
        assert skipped[0].content == SKIPPED_DOOM_LOOP_RESULT
        result_events = [e for e in events if isinstance(e, ToolCallResult)]
        assert len(result_events) == 3

    def test_detector_resets_between_separate_runs(self) -> None:
        tool = _ScriptedTool("Probe", "Error: boom")
        session = Session(workspace_root=Path("/tmp"))
        responses_1 = [
            _tool_turn("c1", "Probe", '{"value":"x"}'),
            _tool_turn("c2", "Probe", '{"value":"x"}'),
            _text_turn("paused"),
        ]
        events_1, _, _ = _run_loop(responses_1, ToolRegistry([tool]), session=session)
        assert isinstance(events_1[-1], TurnComplete)

        responses_2 = [
            _tool_turn("c3", "Probe", '{"value":"x"}'),
            _text_turn("still ok"),
        ]
        events_2, _, _ = _run_loop(responses_2, ToolRegistry([tool]), session=session)
        assert isinstance(events_2[-1], TurnComplete)


class TestHeadlessAndTuiDoomLoop:
    def test_headless_json_emits_doom_loop_exit_code_6(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        tool = _ScriptedTool("Probe", "Error: boom")
        responses = [_tool_turn(f"c{i}", "Probe", '{"value":"x"}') for i in range(5)]
        client = _FakeAsyncClient(responses)
        args = _build_parser().parse_args(
            ["-p", "retry forever", "--output-format", "json", "--permission-mode", "full_auto"]
        )
        with (
            patch.object(harness_module, "build_async_client", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(
                args,
                config=_test_config(),
                registry=ToolRegistry([tool]),
                exit_on_nonzero=True,
            )

        assert exc_info.value.code == EXIT_DOOM_LOOP
        payload = json.loads(capsys.readouterr().out)
        assert payload["stop_reason"] == "doom_loop"
        assert payload["turns"] == 3

    def test_headless_text_prints_actionable_doom_loop_error_to_stderr(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        tool = _ScriptedTool("Probe", "Error: boom")
        responses = [_tool_turn(f"c{i}", "Probe", '{"value":"x"}') for i in range(5)]
        client = _FakeAsyncClient(responses)
        args = _build_parser().parse_args(
            ["-p", "retry forever", "--output-format", "text", "--permission-mode", "full_auto"]
        )
        with (
            patch.object(harness_module, "build_async_client", return_value=client),
            pytest.raises(SystemExit) as exc_info,
        ):
            app.the_loop(
                args,
                config=_test_config(),
                registry=ToolRegistry([tool]),
                exit_on_nonzero=True,
            )

        assert exc_info.value.code == EXIT_DOOM_LOOP
        stderr = capsys.readouterr().err
        assert "doom loop" in stderr.lower()
        assert "Probe" in stderr

    def test_tui_controller_mounts_error_notice_without_continuation(self) -> None:
        mounted: list[Any] = []

        class _FakeTranscript:
            async def mount(self, widget: Any) -> None:
                mounted.append(widget)

            def follow_if_enabled(self) -> None:
                return None

        controller = TranscriptEventController(
            workspace_root=Path("/tmp"),
            get_session=lambda: None,
            get_transcript=_FakeTranscript,  # type: ignore[arg-type, return-value]
            get_status_bar=SimpleNamespace,  # type: ignore[arg-type, return-value]
        )
        event = TurnError(
            turn=3,
            message="Stopped due to doom loop: tool 'Probe' failed 3 consecutive times.",
            cause=DOOM_LOOP_CAUSE,
        )
        asyncio.run(controller.handle_event(event))
        assert controller.consume_pending_continuation() is None
        assert len(mounted) == 1
        assert "notice-error" in mounted[0].classes
        assert "doom loop" in str(mounted[0].content).lower()
