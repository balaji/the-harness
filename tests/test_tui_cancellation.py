from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from contextlib import aclosing
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from textual.widgets import Button, Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness.runtime import (
    AgentLoop,
    PermissionMode,
    PermissionPolicy,
    TextDelta,
    ToolCallStart,
)
from the_harness.runtime.loop import CANCELLED_TOOL_RESULT
from the_harness.session import Session, to_openai_messages
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tools.bash import BashTool
from the_harness.tui import ApprovalPrompt, HarnessTuiApp, ToolCard
from the_harness.tui.app import EXIT_CONFIRM_WINDOW_SECONDS, EXIT_HINT_MESSAGE
from the_harness.tui.composer import PromptComposer
from the_harness.tui.widgets import INTERRUPTED_NOTICE, TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path


def _tool_call(call_id: str, name: str, args: dict[str, Any], *, index: int = 0) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class _BlockingStream:
    def __init__(self, first_chunk: Any, gate: asyncio.Event) -> None:
        self._first_chunk = first_chunk
        self._gate = gate
        self._yielded = False
        self.closed = False

    def __aiter__(self) -> _BlockingStream:
        return self

    async def __anext__(self) -> Any:
        if not self._yielded:
            self._yielded = True
            return self._first_chunk
        await self._gate.wait()
        raise StopAsyncIteration

    async def close(self) -> None:
        self.closed = True


class _BlockingStreamClient:
    def __init__(self, stream: _BlockingStream) -> None:
        self._stream = stream
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs: Any) -> Any:
        return self._stream


class _SlowTool:
    name = "Slow"
    description = "Wait until cancelled"
    risk_tier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }

    def __init__(self, started: asyncio.Event, gate: asyncio.Event) -> None:
        self._started = started
        self._gate = gate
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        if args.get("id") == "fast":
            return "fast-ok"
        self._started.set()
        await self._gate.wait()
        return "slow-ok"


class _FakeWriteTool:
    name = "Write"
    description = "Write a file"
    risk_tier = "write"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, args: dict[str, Any], _ctx: Any) -> str:
        self.calls.append(args)
        return f"Created {args['file_path']} (1 character, 1 line)"


class TestAgentLoopCancellation:
    def test_mid_stream_cancel_discards_partial_text_and_closes_stream(self) -> None:
        gate = asyncio.Event()
        stream = _BlockingStream(make_chunk(content="partial assistant "), gate)
        client = _BlockingStreamClient(stream)
        session = Session()
        loop = AgentLoop(make_config(), ToolRegistry(), ToolContext(), client=client)

        async def _run() -> list[str]:
            deltas: list[str] = []

            async def _consume() -> None:
                async with aclosing(loop.run(session, "say something long")) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            deltas.append(event.delta)
                            raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await _consume()
            return deltas

        deltas = asyncio.run(_run())
        assert deltas == ["partial assistant "]
        assert stream.closed is True
        assert [m.role for m in session.messages] == ["user"]
        assert to_openai_messages(session) == [{"role": "user", "content": "say something long"}]

    def test_mid_tool_call_cancel_backfills_unresolved_tool_results(self) -> None:
        started = asyncio.Event()
        gate = asyncio.Event()
        slow = _SlowTool(started, gate)
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Slow", {"id": "fast"}, index=0),
                            _tool_call("tc-2", "Slow", {"id": "slow"}, index=1),
                            _tool_call("tc-3", "Slow", {"id": "pending"}, index=2),
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ]
        )
        session = Session()
        loop = AgentLoop(
            make_config(),
            ToolRegistry([slow]),
            ToolContext(),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
        )

        async def _run() -> None:
            async def _consume() -> None:
                async with aclosing(loop.run(session, "run tools")) as events:
                    async for _event in events:
                        pass

            task = asyncio.create_task(_consume())
            await asyncio.wait_for(started.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert [c["id"] for c in slow.calls] == ["fast", "slow"]

        projected = to_openai_messages(session)
        assert [m["role"] for m in projected] == ["user", "assistant", "tool", "tool", "tool"]
        tool_msgs = [m for m in projected if m["role"] == "tool"]
        assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
            ("tc-1", "fast-ok"),
            ("tc-2", CANCELLED_TOOL_RESULT),
            ("tc-3", CANCELLED_TOOL_RESULT),
        ]

    def test_aclosing_after_tool_start_backfills_tool_results(self) -> None:
        started = asyncio.Event()
        gate = asyncio.Event()
        slow = _SlowTool(started, gate)
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[_tool_call("tc-1", "Slow", {"id": "slow"})],
                        finish_reason="tool_calls",
                    )
                ]
            ]
        )
        session = Session()
        loop = AgentLoop(
            make_config(),
            ToolRegistry([slow]),
            ToolContext(),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
        )

        async def _run() -> None:
            async with aclosing(loop.run(session, "run tool")) as events:
                async for event in events:
                    if isinstance(event, ToolCallStart):
                        break

        asyncio.run(_run())
        projected = to_openai_messages(session)
        assert [m["role"] for m in projected] == ["user", "assistant", "tool"]
        assert projected[2]["tool_call_id"] == "tc-1"
        assert projected[2]["content"] == CANCELLED_TOOL_RESULT


class TestTuiCancellationPilot:
    @pytest.mark.parametrize("key", ["escape", "ctrl+c"])
    def test_approval_prompt_denied_without_cancelling_turn(self, tmp_path: Path, key: str) -> None:
        writer = _FakeWriteTool()
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[
                            _tool_call("tc-1", "Write", {"file_path": "a.txt", "content": "x"})
                        ],
                        finish_reason="tool_calls",
                    )
                ],
                [make_chunk(content="okay, skipped", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(tmp_path, client, registry=ToolRegistry([writer]))
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("write a.txt"))
                await _wait_for_prompt(app)

                await pilot.press(key)
                await _wait_for_idle(app)
                await pilot.pause()

                assert app.is_running is True
                assert writer.calls == []
                assert len(app.query(ApprovalPrompt)) == 0
                assert app.query_one(ToolCard).state == "denied"
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE not in notices
                assert len(client.requests) == 2
                indicator = app.query_one("#busy-indicator", Static)
                assert not indicator.has_class("visible")

        asyncio.run(_run())

    def test_escape_mid_stream_cancels_turn_and_discards_partial_text(self, tmp_path: Path) -> None:
        gate = asyncio.Event()

        class _MixedClient:
            def __init__(self) -> None:
                self.calls = 0
                self.requests: list[dict[str, Any]] = []
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> Any:
                self.calls += 1
                self.requests.append(kwargs)
                if self.calls == 1:
                    return _BlockingStream(make_chunk(content="halfway answer"), gate)

                async def _second() -> Any:
                    yield make_chunk(content="hello back", finish_reason="stop")

                return _second()

        client = _MixedClient()

        async def _run() -> None:
            app = make_app(tmp_path, client)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("long answer"))
                await _wait_for_busy(app)
                await asyncio.sleep(0.05)
                await pilot.pause()

                await pilot.press("escape")
                await _wait_for_idle(app)
                await pilot.pause()

                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE in notices
                assert app.session is not None
                assert not any(m.role == "assistant" for m in app.session.messages)

                composer.post_message(PromptComposer.Submitted("hello"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert len(client.requests) == 2
                second_roles = [m["role"] for m in client.requests[1]["messages"]]
                assert "assistant" not in second_roles

        asyncio.run(_run())

    def test_ctrl_c_cancels_running_bash_tool_and_kills_process_group(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "child.pid"
        command = f"sleep 30 & echo $! > {shlex.quote(str(pid_file))}; wait"
        client = FakeStreamClient(
            [
                [
                    make_chunk(
                        tool_calls=[_tool_call("tc-bash", "Bash", {"command": command})],
                        finish_reason="tool_calls",
                    )
                ]
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=ToolRegistry([BashTool()]),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("sleep now"))

                deadline = time.monotonic() + 5.0
                while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
                    if time.monotonic() > deadline:
                        raise TimeoutError("Timed out waiting for child PID file")
                    await asyncio.sleep(0.02)

                await pilot.press("ctrl+c")
                await _wait_for_idle(app)
                await pilot.pause()

                assert app.is_running is True
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert INTERRUPTED_NOTICE in notices
                assert app.query_one(ToolCard).state == "denied"
                assert app.session is not None
                projected = to_openai_messages(app.session)
                tool_msgs = [m for m in projected if m["role"] == "tool"]
                assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
                    ("tc-bash", CANCELLED_TOOL_RESULT)
                ]

        asyncio.run(_run())
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        _assert_pid_gone(child_pid)

    def test_idle_single_ctrl_c_shows_hint_and_double_ctrl_c_exits(self, tmp_path: Path) -> None:
        now = [100.0]

        async def _run() -> None:
            harness_app = make_app(tmp_path, FakeStreamClient([]))
            harness_app._clock = lambda: now[0]
            async with harness_app.run_test() as pilot:
                await pilot.pause()

                # Escape while idle is a no-op.
                await pilot.press("escape")
                await pilot.pause()
                assert harness_app.is_running is True
                indicator = harness_app.query_one("#busy-indicator", Static)
                assert not indicator.has_class("visible")

                # First Ctrl+C shows hint and stays running.
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert harness_app.is_running is True
                assert indicator.has_class("visible")
                assert str(indicator.render()) == EXIT_HINT_MESSAGE

                # After the confirmation window expires, Ctrl+C re-arms without exiting.
                now[0] += EXIT_CONFIRM_WINDOW_SECONDS + 0.5
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert harness_app.is_running is True
                assert indicator.has_class("visible")

                # Second Ctrl+C inside the window exits cleanly.
                now[0] += 0.5
                await pilot.press("ctrl+c")
                await pilot.pause()
                assert harness_app.is_running is False

        asyncio.run(_run())


def _assert_pid_gone(pid: int) -> None:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def _wait_for_busy(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while not composer.is_busy:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for turn to become busy")


async def _wait_for_prompt(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    elapsed = 0.0
    while not app.query("#approval-allow-once"):
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for ApprovalPrompt")
    btn = app.query_one("#approval-allow-once", Button)
    btn.scroll_visible(animate=False)
    await asyncio.sleep(0.05)


async def _wait_for_idle(app: HarnessTuiApp, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI turn to finish")
