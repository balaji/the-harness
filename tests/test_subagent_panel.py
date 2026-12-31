from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from textual.app import App, ComposeResult
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness.harness import Harness
from the_harness.harness.execution import PERSIST_EVENTS
from the_harness.harness.subagents import _SubagentProgressReporter
from the_harness.headless import serialize_event
from the_harness.runtime import (
    ActiveSubagentEmitter,
    AgentEvent,
    ApprovalRequired,
    ReasoningDelta,
    SubagentStatus,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    UserInputRequired,
)
from the_harness.runtime.permissions import PermissionMode
from the_harness.session import Session, SessionStore
from the_harness.tui.subagent_panel import (
    SubagentPanel,
    _SubagentRowState,
    format_subagent_row_text,
)

if TYPE_CHECKING:
    from pathlib import Path


def _tool_call_chunk(index: int, call_id: str, name: str, args: dict[str, Any]) -> Any:
    return make_chunk(
        tool_calls=[
            SimpleNamespace(
                index=index,
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
        ]
    )


class _ManualClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class TestSubagentStatusEventAndReporter:
    def test_subagent_status_is_ephemeral_and_json_serializable(self) -> None:
        event = SubagentStatus(
            turn=1,
            subagent_id="sub-1234",
            label="Read BBC page",
            status="running",
            step="Reading notes.md",
            parent_id=None,
            step_turn=2,
        )
        assert not isinstance(event, PERSIST_EVENTS)
        assert serialize_event(event) == {
            "type": "SubagentStatus",
            "turn": 1,
            "subagent_id": "sub-1234",
            "label": "Read BBC page",
            "status": "running",
            "step": "Reading notes.md",
            "parent_id": None,
            "step_turn": 2,
        }

    def test_reporter_deduplicates_deltas_and_redacts_secrets(self) -> None:
        emitted: list[AgentEvent] = []
        secret = "sk-super-secret-value-123456"
        reporter = _SubagentProgressReporter(
            ActiveSubagentEmitter(turn=3, emit=emitted.append),
            subagent_id="sub-a",
            parent_id=None,
            label="Inspect repo",
            secrets=(secret,),
        )

        reporter.on_event(TurnStart(turn=1))
        reporter.on_event(ReasoningDelta(turn=1, delta="analyzing "))
        reporter.on_event(ReasoningDelta(turn=1, delta="more"))
        reporter.on_event(
            ToolCallStart(
                turn=1,
                tool_call_id="tc-1",
                name="Bash",
                arguments=json.dumps({"command": f"echo {secret}"}),
            )
        )
        reporter.on_event(
            ApprovalRequired(
                turn=1,
                tool_call_id="tc-1",
                name="Bash",
                arguments="{}",
                reason="needs approval",
                risk_tier="execute",
                mode=PermissionMode.ask,
            )
        )
        reporter.on_event(
            UserInputRequired(turn=1, request_id="req-1", message="pick one", question_count=1)
        )
        reporter.on_event(ToolCallResult(turn=1, tool_call_id="tc-1", name="Bash", result="ok"))
        reporter.on_event(TextDelta(turn=1, delta="Hello "))
        reporter.on_event(TextDelta(turn=1, delta="world"))
        reporter.on_event(TurnComplete(turn=1, content="Hello world", finish_reason="stop"))

        assert isinstance(emitted[0], SubagentStatus)
        statuses = [e for e in emitted if isinstance(e, SubagentStatus)]
        assert [(s.status, s.step, s.step_turn) for s in statuses] == [
            ("running", "Thinking...", 1),
            ("running", "Running echo [REDACTED]", 1),
            ("waiting", "Awaiting approval: Bash", 1),
            ("waiting", "Awaiting user input", 1),
            ("running", "Thinking...", 1),
            ("running", "Responding...", 1),
            ("completed", "Done", 1),
        ]
        assert all(secret not in s.step for s in statuses)

    def test_reporter_emits_error_on_turn_error_without_duplicate_finish(self) -> None:
        emitted: list[AgentEvent] = []
        reporter = _SubagentProgressReporter(
            ActiveSubagentEmitter(turn=2, emit=emitted.append),
            subagent_id="sub-err",
            parent_id=None,
            label="Failing task",
            secrets=(),
        )
        reporter.on_event(TurnError(turn=1, message="boom"))
        reporter.finish("Error: boom")

        assert len(emitted) == 1
        assert isinstance(emitted[0], SubagentStatus)
        assert emitted[0].status == "error"
        assert emitted[0].step == "Error: boom"


class TestSubagentRunnerLiveEmission:
    def test_subagent_tool_emits_live_status_events_through_parent_stream(
        self, tmp_path: Path
    ) -> None:
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "tc-sub", "Subagent", {"prompt": "Summarize README"})],
                [
                    _tool_call_chunk(0, "tc-read", "Read", {"file_path": "README.md"}),
                ],
                [make_chunk(content="Summary from subagent.")],
                [make_chunk(content="Final parent answer.")],
            ]
        )
        (tmp_path / "README.md").write_text("hello world\n", encoding="utf-8")
        harness = Harness(
            config=make_config(model="test-model"),
            workspace_root=tmp_path,
            client=client,
            session_store=SessionStore(base_dir=tmp_path / "sessions"),
        )
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Delegate reading README")

        async def _collect() -> list[AgentEvent]:
            return [event async for event in harness.stream(session, include_user_global=False)]

        events = asyncio.run(_collect())
        statuses = [e for e in events if isinstance(e, SubagentStatus)]
        assert statuses
        sub_ids = {s.subagent_id for s in statuses}
        assert len(sub_ids) == 1
        assert statuses[0].label == "Summarize README"
        assert statuses[0].status == "running"
        assert any("Reading README.md" in s.step for s in statuses)
        assert statuses[-1].status == "completed"
        assert statuses[-1].step == "Done"

    def test_nested_subagent_forwards_to_root_stream_with_parent_id(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "tc-outer", "Subagent", {"prompt": "Outer task"})],
                [_tool_call_chunk(0, "tc-inner", "Subagent", {"prompt": "Inner task"})],
                [make_chunk(content="Inner result.")],
                [make_chunk(content="Outer result.")],
                [make_chunk(content="Parent done.")],
            ]
        )
        harness = Harness(
            config=make_config(model="test-model"),
            workspace_root=tmp_path,
            client=client,
            session_store=SessionStore(base_dir=tmp_path / "sessions"),
        )
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Run nested subagents")

        async def _collect() -> list[AgentEvent]:
            return [event async for event in harness.stream(session, include_user_global=False)]

        events = asyncio.run(_collect())
        statuses = [e for e in events if isinstance(e, SubagentStatus)]
        outer_id = next(s.subagent_id for s in statuses if s.label == "Outer task")
        inner_events = [s for s in statuses if s.label == "Inner task"]
        assert inner_events
        assert all(s.parent_id == outer_id for s in inner_events)
        assert inner_events[-1].status == "completed"


class TestSubagentPanelWidget:
    def test_format_subagent_row_text_redacts_and_indents(self) -> None:
        secret = "sk-top-secret-99999999"
        row = _SubagentRowState(
            subagent_id="sub-2",
            parent_id="sub-1",
            label=f"Check {secret}",
            status="running",
            step=f"Reading {secret}.txt",
            step_turn=2,
            started_at=10.0,
        )
        text = format_subagent_row_text(
            row,
            spinner_frame="⠋",
            now=22.4,
            max_width=100,
            has_parent=True,
            secrets=(secret,),
        )
        plain = text.plain
        assert plain.startswith("↳ ⠋ ")
        assert "T2" in plain
        assert "[REDACTED]" in plain
        assert secret not in plain
        assert plain.endswith(" 12s")

    def test_panel_renders_one_row_per_parallel_subagent_and_clears(self) -> None:
        clock = _ManualClock(5.0)

        async def _run() -> None:
            class _Host(App[None]):
                def compose(self) -> ComposeResult:
                    yield SubagentPanel(id="subagent-panel", clock=clock)

            app = _Host()
            async with app.run_test() as pilot:
                panel = app.query_one("#subagent-panel", SubagentPanel)
                assert panel.has_class("hidden")
                assert not panel.has_active

                panel.update_status(
                    SubagentStatus(
                        turn=1,
                        subagent_id="sub-1",
                        label="Read BBC page",
                        status="running",
                        step="Fetching https://bbc.com",
                        step_turn=1,
                    )
                )
                panel.update_status(
                    SubagentStatus(
                        turn=1,
                        subagent_id="sub-2",
                        label="Check local docs",
                        status="running",
                        step="Reading docs/ARCHITECTURE.md",
                        step_turn=1,
                    )
                )
                await pilot.pause()

                assert not panel.has_class("hidden")
                assert panel.has_active
                row_widgets = list(panel.query(".subagent-row").results(Static))
                assert len(row_widgets) == 2
                assert "Read BBC page" in str(row_widgets[0].content)
                assert "Check local docs" in str(row_widgets[1].content)

                clock.now = 11.0
                panel.update_status(
                    SubagentStatus(
                        turn=1,
                        subagent_id="sub-1",
                        label="Read BBC page",
                        status="completed",
                        step="Done",
                        step_turn=1,
                    )
                )
                await pilot.pause()
                assert len(list(panel.query(".subagent-row"))) == 2
                assert panel.has_active
                updated_first = str(
                    next(iter(panel.query(".subagent-row").results(Static))).content
                )
                assert updated_first.startswith("✓ ")
                assert "Done" in updated_first
                assert updated_first.endswith(" 6s")

                panel.update_status(
                    SubagentStatus(
                        turn=1,
                        subagent_id="sub-2",
                        label="Check local docs",
                        status="error",
                        step="Error: failed",
                        step_turn=1,
                    )
                )
                await pilot.pause()
                assert not panel.has_active
                updated_second = str(list(panel.query(".subagent-row").results(Static))[1].content)
                assert updated_second.startswith("✗ ")

                panel.clear()
                await pilot.pause()
                assert panel.has_class("hidden")
                assert panel.rows == ()
                assert len(list(panel.query(".subagent-row"))) == 0

        asyncio.run(_run())

    def test_tui_app_mounts_subagent_panel_above_composer_and_updates_via_controller(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            app = make_app(tmp_path, FakeStreamClient([]))
            async with app.run_test() as pilot:
                await pilot.pause()
                child_ids = [child.id for child in app.screen.children]
                assert "subagent-panel" in child_ids
                assert child_ids.index("subagent-panel") == child_ids.index("composer") - 1

                panel = app.query_one("#subagent-panel", SubagentPanel)
                assert panel.has_class("hidden")
                await app._event_controller.handle_event(
                    SubagentStatus(
                        turn=1,
                        subagent_id="sub-ui",
                        label="Research task",
                        status="running",
                        step="Searching src/",
                        step_turn=2,
                    )
                )
                await pilot.pause()
                assert not panel.has_class("hidden")
                assert len(panel.rows) == 1
                assert panel.rows[0].step == "Searching src/"

                app._clear_subagent_panel()
                await pilot.pause()
                assert panel.has_class("hidden")

        asyncio.run(_run())
