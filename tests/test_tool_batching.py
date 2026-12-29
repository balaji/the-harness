from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from textual.app import App, ComposeResult

from the_harness.config import Config, ModelSpec, ProviderProfile
from the_harness.runtime import (
    DEFAULT_MAX_TOOL_CONCURRENCY,
    DOOM_LOOP_CAUSE,
    AgentEvent,
    AgentLoop,
    ApprovalDecision,
    ApprovalRequest,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
    ToolOutputDelta,
    TurnComplete,
    TurnError,
)
from the_harness.runtime.doom_loop import SKIPPED_DOOM_LOOP_RESULT
from the_harness.runtime.loop import CANCELLED_TOOL_RESULT
from the_harness.runtime.tool_batching import (
    _BatchState,
    _CallCompleted,
    _drain_completed_from_queue,
    backfill_tool_results,
)
from the_harness.runtime.tool_conflicts import BatchItem, CallAccess
from the_harness.session import Session, ToolCallRecord, to_openai_messages
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tui.event_controller import TranscriptEventController
from the_harness.tui.status import StatusBar, StatusSnapshot
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import TranscriptView

if TYPE_CHECKING:
    from pathlib import Path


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


class _ConcurrencyProbeTool:
    def __init__(
        self,
        name: str,
        *,
        risk_tier: str = "read_only",
        handler: Any = None,
        properties: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = f"Probe {name}"
        self.risk_tier = risk_tier
        self.parameters: ClassVar[dict[str, Any]] = {
            "type": "object",
            "properties": properties
            if properties is not None
            else {"file_path": {"type": "string"}, "id": {"type": "string"}},
        }
        self._handler = handler
        self.active = 0
        self.max_active = 0
        self.events: list[str] = []

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        label = str(args.get("id") or args.get("file_path") or self.name)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.events.append(f"start:{label}")
        try:
            if self._handler is not None:
                return await self._handler(args, ctx)
            return f"ok:{label}"
        finally:
            self.events.append(f"end:{label}")
            self.active -= 1


def _tool_batch(calls: list[tuple[str, str, dict[str, Any]]]) -> list[Any]:
    deltas = [
        SimpleNamespace(
            index=idx,
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for idx, (call_id, name, args) in enumerate(calls)
    ]
    return [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=deltas, refusal=None),
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        )
    ]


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


def _make_loop(
    responses: list[list[Any]],
    registry: ToolRegistry,
    *,
    workspace_root: Path,
    policy: PermissionPolicy | None = None,
    max_tool_concurrency: int = DEFAULT_MAX_TOOL_CONCURRENCY,
    doom_loop_threshold: int = 3,
) -> tuple[AgentLoop, Session]:
    session = Session(workspace_root=workspace_root)
    loop = AgentLoop(
        config=_test_config(),
        registry=registry,
        ctx=ToolContext(workspace_root=workspace_root),
        client=_FakeAsyncClient(responses),
        permission_policy=policy or PermissionPolicy(mode=PermissionMode.full_auto),
        max_tool_concurrency=max_tool_concurrency,
        doom_loop_threshold=doom_loop_threshold,
    )
    return loop, session


def _run_events(loop: AgentLoop, session: Session) -> list[AgentEvent]:
    async def _collect() -> list[AgentEvent]:
        return [event async for event in loop.run(session)]

    return asyncio.run(_collect())


def _tool_msgs(session: Session) -> list[tuple[str | None, str | None]]:
    return [
        (m.get("tool_call_id"), m.get("content"))
        for m in to_openai_messages(session)
        if m["role"] == "tool"
    ]


class _ControllerHostApp(App[None]):
    def __init__(self, workspace_root: Path) -> None:
        super().__init__()
        self._workspace_root = workspace_root
        self.controller = TranscriptEventController(
            workspace_root=workspace_root,
            get_session=lambda: None,
            get_transcript=lambda: self.query_one("#transcript", TranscriptView),
            get_status_bar=lambda: self.query_one("#status", StatusBar),
        )

    def compose(self) -> ComposeResult:
        yield TranscriptView(id="transcript")
        yield StatusBar(
            StatusSnapshot(
                model="test-model",
                provider="test",
                workspace_root=self._workspace_root,
                permission_mode=PermissionMode.ask,
            ),
            id="status",
        )


class TestConcurrencyAndSemaphore:
    @pytest.mark.parametrize("bad_value", [0, -1, True, False])
    def test_rejects_invalid_max_tool_concurrency(self, tmp_path: Path, bad_value: Any) -> None:
        with pytest.raises(ValueError, match="max_tool_concurrency"):
            _make_loop([], ToolRegistry(), workspace_root=tmp_path, max_tool_concurrency=bad_value)

    def test_read_only_calls_run_concurrently(self, tmp_path: Path) -> None:
        arrived = 0
        barrier = asyncio.Event()

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 3:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            return f"read:{args['id']}"

        tool = _ConcurrencyProbeTool("ProbeRead", risk_tier="read_only", handler=_handler)
        batch = _tool_batch(
            [
                ("c1", "ProbeRead", {"id": "1"}),
                ("c2", "ProbeRead", {"id": "2"}),
                ("c3", "ProbeRead", {"id": "3"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")], ToolRegistry([tool]), workspace_root=tmp_path
        )
        events = _run_events(loop, session)

        assert tool.max_active == 3
        assert isinstance(events[-1], TurnComplete)
        assert _tool_msgs(session) == [("c1", "read:1"), ("c2", "read:2"), ("c3", "read:3")]

    def test_semaphore_caps_concurrency(self, tmp_path: Path) -> None:
        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            await asyncio.sleep(0.03)
            return f"ok:{args['id']}"

        tool = _ConcurrencyProbeTool("ProbeRead", risk_tier="read_only", handler=_handler)
        batch = _tool_batch([(f"c{i}", "ProbeRead", {"id": str(i)}) for i in range(5)])
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([tool]),
            workspace_root=tmp_path,
            max_tool_concurrency=2,
        )
        events = _run_events(loop, session)

        assert tool.max_active == 2
        assert isinstance(events[-1], TurnComplete)
        assert [cid for cid, _ in _tool_msgs(session)] == [f"c{i}" for i in range(5)]


class TestBarriersAndOrdering:
    def test_bash_acts_as_full_sequential_barrier(self, tmp_path: Path) -> None:
        timeline: list[str] = []

        async def _read_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            timeline.append(f"start:{args['id']}")
            await asyncio.sleep(0.01)
            timeline.append(f"end:{args['id']}")
            return f"ok:{args['id']}"

        async def _bash_handler(_args: dict[str, Any], _ctx: ToolContext) -> str:
            timeline.append("start:bash")
            await asyncio.sleep(0.01)
            timeline.append("end:bash")
            return "bash-ok"

        reader = _ConcurrencyProbeTool("ProbeRead", risk_tier="read_only", handler=_read_handler)
        bash = _ConcurrencyProbeTool(
            "Bash",
            risk_tier="execute",
            handler=_bash_handler,
            properties={"command": {"type": "string"}},
        )
        batch = _tool_batch(
            [
                ("c1", "ProbeRead", {"id": "a"}),
                ("c2", "Bash", {"command": "echo hi"}),
                ("c3", "ProbeRead", {"id": "b"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")], ToolRegistry([reader, bash]), workspace_root=tmp_path
        )
        _run_events(loop, session)
        assert timeline == ["start:a", "end:a", "start:bash", "end:bash", "start:b", "end:b"]

    def test_session_records_tool_messages_in_original_order(self, tmp_path: Path) -> None:
        release_first = asyncio.Event()

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            if args["id"] == "first":
                await asyncio.wait_for(release_first.wait(), timeout=2.0)
            else:
                release_first.set()
            return f"result:{args['id']}"

        tool = _ConcurrencyProbeTool("ProbeRead", risk_tier="read_only", handler=_handler)
        batch = _tool_batch(
            [
                ("tc-1", "ProbeRead", {"id": "first"}),
                ("tc-2", "ProbeRead", {"id": "second"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")], ToolRegistry([tool]), workspace_root=tmp_path
        )
        events = _run_events(loop, session)

        result_order = [e.tool_call_id for e in events if isinstance(e, ToolCallResult)]
        assert result_order == ["tc-2", "tc-1"]
        assert _tool_msgs(session) == [("tc-1", "result:first"), ("tc-2", "result:second")]


class TestApprovalSerialization:
    def test_approvals_run_serially_before_concurrent_execution(self, tmp_path: Path) -> None:
        active_approvals = 0
        max_active_approvals = 0
        approval_order: list[str] = []

        async def _approve(req: ApprovalRequest) -> ApprovalDecision:
            nonlocal active_approvals, max_active_approvals
            active_approvals += 1
            max_active_approvals = max(max_active_approvals, active_approvals)
            approval_order.append(req.tool_call_id)
            await asyncio.sleep(0.02)
            active_approvals -= 1
            return ApprovalDecision.allow_once()

        arrived = 0
        barrier = asyncio.Event()

        async def _write_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            return f"wrote:{args['file_path']}"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_write_handler)
        batch = _tool_batch(
            [
                ("tc-1", "Write", {"file_path": "a.txt"}),
                ("tc-2", "Write", {"file_path": "b.txt"}),
            ]
        )
        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_approve)
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([writer]),
            workspace_root=tmp_path,
            policy=policy,
        )
        events = _run_events(loop, session)

        assert max_active_approvals == 1
        assert approval_order == ["tc-1", "tc-2"]
        assert writer.max_active == 2
        assert isinstance(events[-1], TurnComplete)
        assert _tool_msgs(session) == [("tc-1", "wrote:a.txt"), ("tc-2", "wrote:b.txt")]

    def test_allow_session_applies_to_later_calls_in_same_batch(self, tmp_path: Path) -> None:
        prompts: list[str] = []

        async def _approve(req: ApprovalRequest) -> ApprovalDecision:
            prompts.append(req.tool_call_id)
            return ApprovalDecision.allow_session()

        arrived = 0
        barrier = asyncio.Event()

        async def _write_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            return f"wrote:{args['file_path']}"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_write_handler)
        batch = _tool_batch(
            [
                ("tc-1", "Write", {"file_path": "a.txt"}),
                ("tc-2", "Write", {"file_path": "b.txt"}),
            ]
        )
        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_approve)
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([writer]),
            workspace_root=tmp_path,
            policy=policy,
        )
        _run_events(loop, session)
        assert prompts == ["tc-1"]
        assert writer.max_active == 2

    def test_mixed_approve_and_deny_preserves_order(self, tmp_path: Path) -> None:
        async def _approve(req: ApprovalRequest) -> ApprovalDecision:
            if req.tool_call_id == "tc-1":
                return ApprovalDecision.allow_once()
            return ApprovalDecision.deny(feedback="nope")

        writer = _ConcurrencyProbeTool("Write", risk_tier="write")
        batch = _tool_batch(
            [
                ("tc-1", "Write", {"file_path": "a.txt"}),
                ("tc-2", "Write", {"file_path": "b.txt"}),
            ]
        )
        policy = PermissionPolicy(mode=PermissionMode.ask, approval_callback=_approve)
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([writer]),
            workspace_root=tmp_path,
            policy=policy,
        )
        _run_events(loop, session)

        msgs = _tool_msgs(session)
        assert msgs[0] == ("tc-1", "ok:a.txt")
        assert msgs[1][0] == "tc-2"
        assert "nope" in (msgs[1][1] or "")


class TestCancellationAndDoomLoop:
    def test_cancel_mid_concurrent_batch_drains_and_backfills(self, tmp_path: Path) -> None:
        both_started = asyncio.Event()
        fast_done = asyncio.Event()
        started_slow: set[str] = set()
        drained_slow: set[str] = set()
        hold = asyncio.Event()

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            label = str(args["id"])
            if label == "fast2":
                fast_done.set()
                return "fast2-ok"
            started_slow.add(label)
            if started_slow == {"slow1", "slow3"}:
                both_started.set()
            try:
                await hold.wait()
            except asyncio.CancelledError:
                drained_slow.add(label)
                raise
            return f"{label}-ok"

        reader = _ConcurrencyProbeTool("ProbeRead", risk_tier="read_only", handler=_handler)
        bash = _ConcurrencyProbeTool(
            "Bash", risk_tier="execute", properties={"command": {"type": "string"}}
        )
        batch = _tool_batch(
            [
                ("tc-1", "ProbeRead", {"id": "slow1"}),
                ("tc-2", "ProbeRead", {"id": "fast2"}),
                ("tc-3", "ProbeRead", {"id": "slow3"}),
                ("tc-4", "Bash", {"command": "echo later"}),
            ]
        )
        loop, session = _make_loop([batch], ToolRegistry([reader, bash]), workspace_root=tmp_path)

        async def _run() -> None:
            async def _consume() -> None:
                async for _ in loop.run(session):
                    pass

            task = asyncio.create_task(_consume())
            await asyncio.wait_for(both_started.wait(), timeout=2.0)
            await asyncio.wait_for(fast_done.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert drained_slow == {"slow1", "slow3"}
        assert _tool_msgs(session) == [
            ("tc-1", CANCELLED_TOOL_RESULT),
            ("tc-2", "fast2-ok"),
            ("tc-3", CANCELLED_TOOL_RESULT),
            ("tc-4", CANCELLED_TOOL_RESULT),
        ]

    def test_drain_completed_from_queue_preserves_undequeued_result(self, tmp_path: Path) -> None:
        tc1 = ToolCallRecord(id="tc-1", name="Read", arguments='{"file_path": "a.txt"}')
        tc2 = ToolCallRecord(id="tc-2", name="Read", arguments='{"file_path": "b.txt"}')
        session = Session(workspace_root=tmp_path)
        session.add_assistant_message(None, tool_calls=[tc1, tc2])
        state = _BatchState(
            batch=[
                BatchItem(tool_call=tc1, access=CallAccess("read")),
                BatchItem(tool_call=tc2, access=CallAccess("read")),
            ]
        )
        done_event = ToolCallResult(
            turn=1, tool_call_id="tc-2", name="Read", result="real-b-content"
        )
        state.queue.put_nowait(_CallCompleted(1, done_event))
        state.queue.put_nowait(
            ToolOutputDelta(turn=1, tool_call_id="tc-1", stream="stdout", chunk="partial")
        )

        _drain_completed_from_queue(state)
        backfill_tool_results(
            session, [tc1, tc2], CANCELLED_TOOL_RESULT, completed_results=state.completed_by_id
        )
        assert _tool_msgs(session) == [
            ("tc-1", CANCELLED_TOOL_RESULT),
            ("tc-2", "real-b-content"),
        ]

    def test_doom_loop_in_concurrent_batch_cancels_peer_and_backfills(self, tmp_path: Path) -> None:
        peer_started = asyncio.Event()
        peer_drained = False
        hold = asyncio.Event()

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal peer_drained
            if args["id"] == "fail":
                return "Error: boom"
            peer_started.set()
            try:
                await hold.wait()
            except asyncio.CancelledError:
                peer_drained = True
                raise
            return "peer-ok"

        reader = _ConcurrencyProbeTool("Probe", risk_tier="read_only", handler=_handler)
        bash = _ConcurrencyProbeTool(
            "Bash", risk_tier="execute", properties={"command": {"type": "string"}}
        )
        responses = [
            _tool_batch([("p1", "Probe", {"id": "fail"})]),
            _tool_batch([("p2", "Probe", {"id": "fail"})]),
            _tool_batch(
                [
                    ("p3", "Probe", {"id": "fail"}),
                    ("peer", "Probe", {"id": "peer"}),
                    ("later", "Bash", {"command": "echo nope"}),
                ]
            ),
        ]
        loop, session = _make_loop(
            responses,
            ToolRegistry([reader, bash]),
            workspace_root=tmp_path,
            doom_loop_threshold=3,
        )
        orig_handler = reader._handler

        async def _coordinated(args: dict[str, Any], ctx: ToolContext) -> str:
            # Wait for the peer to start before p3 returns so doom-loop cancellation is exercised.
            if args["id"] == "fail" and len(reader.events) >= 5:
                await asyncio.wait_for(peer_started.wait(), timeout=2.0)
            return await orig_handler(args, ctx)

        reader._handler = _coordinated
        events = _run_events(loop, session)

        assert peer_drained is True
        assert isinstance(events[-1], TurnError)
        assert events[-1].cause == DOOM_LOOP_CAUSE
        assert _tool_msgs(session)[-3:] == [
            ("p3", "Error: boom"),
            ("peer", SKIPPED_DOOM_LOOP_RESULT),
            ("later", SKIPPED_DOOM_LOOP_RESULT),
        ]


class TestTranscriptControllerInterleaved:
    def test_interleaved_events_and_cancel_update_correct_cards(self, tmp_path: Path) -> None:
        async def _run() -> None:
            app = _ControllerHostApp(tmp_path)
            async with app.run_test() as pilot:
                ctrl = app.controller
                await ctrl.handle_event(
                    ToolCallStart(
                        turn=1,
                        tool_call_id="tc-1",
                        name="Read",
                        arguments='{"file_path": "a.py"}',
                    )
                )
                await ctrl.handle_event(
                    ToolCallStart(
                        turn=1,
                        tool_call_id="tc-2",
                        name="Write",
                        arguments='{"file_path": "new.py", "content": "x = 1\\n"}',
                    )
                )
                await ctrl.handle_event(
                    ToolOutputDelta(turn=1, tool_call_id="tc-2", stream="stdout", chunk="out-2\n")
                )
                await ctrl.handle_event(
                    ToolOutputDelta(turn=1, tool_call_id="tc-1", stream="stdout", chunk="out-1\n")
                )
                await ctrl.handle_event(
                    ToolCallResult(
                        turn=1,
                        tool_call_id="tc-2",
                        name="Write",
                        result="Created new.py (6 characters, 1 line)",
                        status="success",
                    )
                )
                await pilot.pause()

                cards = {card.tool_call_id: card for card in app.query(ToolCard)}
                assert cards["tc-1"].state == "running"
                assert cards["tc-2"].state == "success"
                assert ctrl.created_files == (tmp_path / "new.py",)

                transcript = app.query_one("#transcript", TranscriptView)
                await ctrl.handle_turn_cancelled(transcript)
                await pilot.pause()
                assert cards["tc-2"].state == "success"
                assert cards["tc-1"].state == "denied"

        asyncio.run(_run())
