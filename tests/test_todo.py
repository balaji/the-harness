from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from textual.widgets import Static

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.config import Config, ModelSpec
from the_harness.harness import Harness
from the_harness.harness.subagents import _drain_subagent_events, drain_events
from the_harness.headless import serialize_event
from the_harness.runtime import (
    AgentLoop,
    AutoCompactor,
    CompactionComplete,
    Compactor,
    PermissionMode,
    PermissionPolicy,
    TodoUpdated,
    ToolCallResult,
    TurnComplete,
    fork_session,
)
from the_harness.runtime.compaction_prompt import (
    build_compaction_request,
    merge_summary_with_todos,
)
from the_harness.runtime.tool_conflicts import build_next_batch
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, SessionStore, ToolCallRecord
from the_harness.tools import TodoTool, ToolContext, build_default_registry
from the_harness.tui import HarnessTuiApp
from the_harness.tui.activity import format_tool_activity
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.todo_panel import (
    TodoPanel,
    TodoPanelHeader,
    format_todo_panel_header,
    render_todo_panel_body,
)
from the_harness.tui.tool_format import extract_tool_target
from the_harness.utils.todos import (
    MAX_TODO_ITEMS,
    TODO_COMPACTION_HEADER,
    TodoItem,
    format_todo_compaction_block,
    format_todo_summary,
    parse_todo_items,
)

if TYPE_CHECKING:
    from pathlib import Path


def _tool_call_chunk(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return make_chunk(
        tool_calls=[
            SimpleNamespace(
                index=0,
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
        ]
    )


def _config_with_window(context_window: int, *, safety_reserve: int = 100) -> Config:
    base = make_config(model="test-model")
    spec = ModelSpec(
        id="test-model",
        provider=base.provider,
        context_window=context_window,
        context_safety_reserve=safety_reserve,
    )
    return replace(
        base,
        context_safety_reserve=safety_reserve,
        models={f"{base.provider}:test-model": spec},
    )


class TestTodoModelAndTool:
    def test_todo_tool_is_registered_and_read_only(self) -> None:
        registry = build_default_registry()
        tool = registry.get("Todo")
        assert isinstance(tool, TodoTool)
        assert tool.risk_tier == "read_only"

    def test_todo_item_validation_and_roundtrip(self) -> None:
        item = TodoItem(id=" 1 ", content=" Run tests ", status="in_progress")
        assert item.id == "1"
        assert item.content == "Run tests"
        assert TodoItem.from_dict(item.to_dict()) == item

        with pytest.raises(ValueError, match="id"):
            TodoItem(id="   ", content="Valid")
        with pytest.raises(ValueError, match="content"):
            TodoItem(id="1", content="")
        with pytest.raises(ValueError, match="Invalid todo status"):
            TodoItem(id="1", content="Valid", status="blocked")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid todo status"):
            TodoItem.from_dict({"id": "1", "content": "Valid", "status": []})
        with pytest.raises(TypeError, match="mapping"):
            TodoItem.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("raw_items", "expected_fragment"),
        [
            ("not-a-list", "requires a 'todos' array"),
            ([{}], "non-empty 'id'"),
            ([{"id": "1", "content": " ", "status": "pending"}], "non-empty 'content'"),
            ([{"id": "1", "content": "Step", "status": "completed"}], "invalid status"),
            (
                [
                    {"id": "dup", "content": "First", "status": "pending"},
                    {"id": "dup", "content": "Second", "status": "done"},
                ],
                "Duplicate todo item id",
            ),
            (
                [
                    {"id": str(i), "content": f"Item {i}", "status": "pending"}
                    for i in range(MAX_TODO_ITEMS + 1)
                ],
                "exceeds maximum",
            ),
        ],
    )
    def test_parse_todo_items_rejects_invalid_inputs(
        self, raw_items: Any, expected_fragment: str
    ) -> None:
        result = parse_todo_items(raw_items)
        assert isinstance(result, str)
        assert result.startswith("Error:")
        assert expected_fragment in result

    def test_execute_updates_context_and_reports_transitions(self) -> None:
        tool = TodoTool()
        seen: list[tuple[TodoItem, ...]] = []
        ctx = ToolContext(on_todo_update=seen.append)

        first = asyncio.run(
            tool.execute(
                {
                    "todos": [
                        {"id": "1", "content": "Read code", "status": "in_progress"},
                        {"id": "2", "content": "Edit code", "status": "pending"},
                    ]
                },
                ctx,
            )
        )
        assert "0/2 done, 1 in progress, 1 pending" in first
        assert "- [~] 1: Read code" in first
        assert len(seen) == 1

        second = asyncio.run(
            tool.execute(
                {
                    "todos": [
                        {"id": "1", "content": "Read code", "status": "done"},
                        {"id": "2", "content": "Edit code", "status": "in_progress"},
                    ]
                },
                ctx,
            )
        )
        assert "(in_progress -> done)" in second
        assert "(pending -> in_progress)" in second
        assert "1/2 done, 1 in progress" in second
        assert [item.status for item in ctx.todos] == ["done", "in_progress"]

        bad = asyncio.run(
            tool.execute(
                {"todos": [{"id": "1", "content": "Bad", "status": "invalid"}]},
                ctx,
            )
        )
        assert bad.startswith("Error:")
        assert [item.status for item in ctx.todos] == ["done", "in_progress"]
        assert len(seen) == 2

        cleared = asyncio.run(tool.execute({"todos": []}, ctx))
        assert "cleared" in cleared.lower()
        assert ctx.todos == []
        assert seen[-1] == ()

    def test_todo_allowed_in_plan_mode_and_runs_as_barrier(self, tmp_path: Path) -> None:
        registry = build_default_registry()
        todo_tool = registry.get("Todo")
        assert todo_tool is not None
        policy = PermissionPolicy(mode=PermissionMode.plan)
        evaluation = policy.evaluate(todo_tool, {"todos": []}, ToolContext(workspace_root=tmp_path))
        assert evaluation.action == "allow"

        session = Session(workspace_root=tmp_path)
        exec_ctx = ToolExecutionContext(
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            policy=policy,
            session=session,
        )
        calls = (
            ToolCallRecord(id="c1", name="Todo", arguments='{"todos": []}'),
            ToolCallRecord(
                id="c2",
                name="Todo",
                arguments='{"todos": [{"id":"1","content":"A","status":"pending"}]}',
            ),
        )
        batch = build_next_batch(1, calls, 0, exec_ctx)
        assert len(batch) == 1
        assert batch[0].access.mode == "barrier"


class TestTodoSessionPersistence:
    def test_session_to_dict_omits_empty_todos_and_roundtrips_nonempty(
        self, tmp_path: Path
    ) -> None:
        empty = Session(workspace_root=tmp_path)
        assert "todos" not in empty.to_dict()
        assert Session.from_dict(empty.to_dict()).todos == []

        items = [
            TodoItem(id="1", content="Inspect module", status="done"),
            TodoItem(id="2", content="Add tests", status="in_progress"),
        ]
        session = Session(workspace_root=tmp_path, todos=items)
        restored = Session.from_dict(session.to_dict())
        assert restored.todos == items

    def test_store_persists_todo_updates_and_survives_compaction_and_resume(
        self, tmp_path: Path
    ) -> None:
        store = SessionStore(base_dir=tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()
        session = Session(workspace_root=workspace)
        session.add_user_message("Refactor parser")
        store.save_session(session)

        initial_todos = [
            TodoItem(id="1", content="Read parser.py", status="done"),
            TodoItem(id="2", content="Extract helper", status="in_progress"),
            TodoItem(id="3", content="Run pytest", status="pending"),
        ]
        session.set_todos(initial_todos)
        store.save_session(session)
        assert store.load_session(workspace, session.id).todos == initial_todos

        compacted_view = [session.messages[0]]
        store.record_compaction(session, compacted_view, summary="Compacted summary")
        reloaded = store.load_session(workspace, session.id)
        assert reloaded.todos == initial_todos

        updated_todos = [
            TodoItem(id="1", content="Read parser.py", status="done"),
            TodoItem(id="2", content="Extract helper", status="done"),
        ]
        reloaded.set_todos(updated_todos)
        store.save_session(reloaded)
        assert store.load_session(workspace, session.id).todos == updated_todos

        reloaded.set_todos([])
        store.save_session(reloaded)
        assert store.load_session(workspace, session.id).todos == []

    def test_fork_session_copies_todos_independently(self, tmp_path: Path) -> None:
        session = Session(
            workspace_root=tmp_path,
            todos=[TodoItem(id="1", content="Step one", status="in_progress")],
        )
        session.add_user_message("Start")
        forked = fork_session(session)
        assert forked.todos == session.todos
        forked.set_todos([TodoItem(id="1", content="Step one", status="done")])
        assert session.todos[0].status == "in_progress"


class TestTodoAgentLoopAndCompaction:
    def test_agent_loop_emits_serializable_todo_updated_event(self, tmp_path: Path) -> None:
        todos_payload = [
            {"id": "t1", "content": "Audit routes", "status": "in_progress"},
            {"id": "t2", "content": "Patch auth", "status": "pending"},
        ]
        client = FakeStreamClient(
            [
                [
                    _tool_call_chunk("call-1", "Todo", {"todos": todos_payload}),
                    make_chunk(finish_reason="tool_calls", usage=make_usage(10, 5)),
                ],
                [
                    make_chunk(content="Checklist ready."),
                    make_chunk(finish_reason="stop", usage=make_usage(20, 4)),
                ],
            ]
        )
        loop = AgentLoop(
            config=make_config(),
            registry=build_default_registry(),
            ctx=ToolContext(workspace_root=tmp_path),
            client=client,
            permission_policy=PermissionPolicy(mode=PermissionMode.auto),
        )
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Plan the fix")

        async def _run() -> list[Any]:
            return [event async for event in loop.run(session)]

        events = asyncio.run(_run())
        todo_events = [e for e in events if isinstance(e, TodoUpdated)]
        assert len(todo_events) == 1
        assert [item.id for item in todo_events[0].todos] == ["t1", "t2"]
        assert [item.status for item in session.todos] == ["in_progress", "pending"]
        assert any(
            isinstance(e, ToolCallResult) and e.name == "Todo" and not e.is_error for e in events
        )

        encoded = json.dumps(serialize_event(todo_events[0]))
        assert '"type": "TodoUpdated"' in encoded
        assert '"Audit routes"' in encoded

    def test_manual_compaction_preserves_active_todos_verbatim(self, tmp_path: Path) -> None:
        items = [
            TodoItem(id="a1", content="Rename `old_fn` -> `new_fn` in core.py", status="done"),
            TodoItem(
                id="a2",
                content="Preserve exact exit code 5 on fail-closed denial",
                status="in_progress",
            ),
            TodoItem(id="a3", content="Run `uv run ruff check src tests`", status="pending"),
        ]
        session = Session(workspace_root=tmp_path, todos=list(items))
        session.add_system_message("System prompt")
        session.add_user_message("First task")
        session.add_assistant_message("Done first step.")

        summary_without_todos = "## 1. Active User Goal & Constraints\nKeep behavior identical."
        client = FakeStreamClient(
            [[make_chunk(content=summary_without_todos), make_chunk(finish_reason="stop")]]
        )
        compactor = Compactor(make_config(), client)
        result = asyncio.run(compactor.compact(session))

        assert TODO_COMPACTION_HEADER in result.summary
        for item in items:
            assert item.content in result.summary
            assert f"`{item.id}` ({item.status})" in result.summary
        assert any(item.content in (m.content or "") for m in session.messages)
        assert session.todos == items

        req = build_compaction_request(session.messages, todos=items, max_chars=10_000)
        assert TODO_COMPACTION_HEADER in req[1]["content"]
        assert merge_summary_with_todos(result.summary, items) == result.summary

    def test_auto_compaction_preserves_active_todos_verbatim(self, tmp_path: Path) -> None:
        items = [
            TodoItem(id="x1", content="Keep sentinel token VERBATIM-42", status="in_progress"),
        ]
        session = Session(workspace_root=tmp_path, todos=list(items))
        session.add_system_message("System prompt")
        session.add_user_message("Long task " * 80)
        session.add_assistant_message("Working on it " * 80)
        session.add_user_message("Continue")

        client = FakeStreamClient(
            [[make_chunk(content="Summary omitting todos."), make_chunk(finish_reason="stop")]]
        )
        auto = AutoCompactor(
            _config_with_window(500, safety_reserve=50),
            client,
            threshold=0.5,
        )

        async def _run() -> list[Any]:
            return [e async for e in auto.maybe_compact(2, session, tools=None)]

        events = asyncio.run(_run())
        assert any(isinstance(e, CompactionComplete) for e in events)
        assert any("VERBATIM-42" in (m.content or "") for m in session.messages)
        assert session.todos == items

    def test_done_only_todos_omit_compaction_block(self) -> None:
        done_items = [TodoItem(id="1", content="Finished task", status="done")]
        assert format_todo_compaction_block(done_items) == ""
        assert format_todo_summary(done_items) == "1/1 done"


class TestTodoTuiPanel:
    def test_tool_target_and_activity_formatting(self) -> None:
        raw = json.dumps(
            {
                "todos": [
                    {"id": "1", "content": "One", "status": "done"},
                    {"id": "2", "content": "Two", "status": "in_progress"},
                ]
            }
        )
        assert extract_tool_target("Todo", raw) == "2 items · 1 done · 1 active"
        single = json.dumps({"todos": [{"id": "1", "content": "Only", "status": "in_progress"}]})
        assert extract_tool_target("Todo", single) == "1 item · 1 active"
        assert extract_tool_target("Todo", '{"todos": []}') == "clear"
        assert format_tool_activity("Todo", raw) == "Updating tasks 2 items · 1 done · 1 active"

    def test_panel_header_and_secret_redaction(self) -> None:
        items = [
            TodoItem(id="1", content="Check sk-secret-123", status="done"),
            TodoItem(id="2", content="Ship patch", status="in_progress"),
            TodoItem(id="3", content="Verify", status="pending"),
        ]
        assert format_todo_panel_header(items, expanded=True) == (
            "▾ Tasks (1/3 done, 1 in progress, 1 pending)"
        )
        assert format_todo_panel_header(items, expanded=False).startswith("▸ Tasks")
        rendered = render_todo_panel_body(items, secrets=("sk-secret-123",))
        plain = rendered.plain
        assert "sk-secret-123" not in plain
        assert "✓" in plain
        assert "●" in plain
        assert "○" in plain

    def test_live_updates_toggle_and_clear_preserve_composer_focus(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [
                    _tool_call_chunk(
                        "call-todo",
                        "Todo",
                        {
                            "todos": [
                                {"id": "1", "content": "Inspect", "status": "done"},
                                {"id": "2", "content": "Implement", "status": "in_progress"},
                            ]
                        },
                    ),
                    make_chunk(finish_reason="tool_calls", usage=make_usage(12, 6)),
                ],
                [
                    make_chunk(content="Updated checklist."),
                    make_chunk(finish_reason="stop", usage=make_usage(18, 4)),
                ],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                registry=build_default_registry(),
                permission_mode=PermissionMode.auto,
            )
            async with app.run_test(size=(100, 32)) as pilot:
                panel = app.query_one("#todo-panel", TodoPanel)
                assert panel.has_class("hidden")

                composer = app.query_one("#composer", PromptComposer)
                await pilot.press(*"Track my steps", "enter")
                for _ in range(50):
                    if not composer.is_busy and len(panel.todos) == 2:
                        break
                    await pilot.pause(0.05)

                assert not panel.has_class("hidden")
                assert len(panel.todos) == 2
                header = panel.query_one(TodoPanelHeader)
                body = panel.query_one(".todo-panel-body", Static)
                assert not body.has_class("hidden")
                assert app.focused is app.query_one("#prompt-input", PromptInput)

                await pilot.click(header)
                await pilot.pause(0.05)
                assert not panel.expanded
                assert body.has_class("hidden")
                assert app.focused is app.query_one("#prompt-input", PromptInput)

                await pilot.press(*"/clear", "enter")
                for _ in range(30):
                    if panel.has_class("hidden"):
                        break
                    await pilot.pause(0.05)
                assert panel.has_class("hidden")
                assert panel.todos == ()
                assert panel.expanded

        asyncio.run(_run())

    def test_resumed_session_hydrates_todo_panel(self, tmp_path: Path) -> None:
        items = [TodoItem(id="1", content="Resume task", status="in_progress")]
        session = Session(workspace_root=tmp_path, todos=items)
        session.add_user_message("Earlier work")
        session.add_assistant_message("In progress.")
        client = FakeStreamClient([])

        async def _run() -> None:
            harness = Harness(
                config=make_config(),
                workspace_root=tmp_path,
                registry=build_default_registry(),
                permission_policy=PermissionPolicy(mode=PermissionMode.auto),
                client=client,
            )
            app = HarnessTuiApp(
                harness,
                session=session,
                include_user_global=False,
                history_path=tmp_path / "history.jsonl",
            )
            async with app.run_test(size=(100, 32)) as pilot:
                await pilot.pause(0.05)
                panel = app.query_one("#todo-panel", TodoPanel)
                assert not panel.has_class("hidden")
                assert panel.todos == tuple(items)

        asyncio.run(_run())

    def test_subagent_event_drain_suppresses_todo_updated(self) -> None:
        todo_event = TodoUpdated(turn=1, todos=(TodoItem(id="s1", content="Subtask"),))
        done_event = TurnComplete(turn=1, content="ok")

        async def _stream() -> Any:
            yield todo_event
            yield done_event

        sub_seen: list[Any] = []
        main_seen: list[Any] = []
        assert (
            asyncio.run(
                _drain_subagent_events(
                    _stream(),
                    on_event=sub_seen.append,
                    forward_todo_updates=False,
                )
            )
            == "ok"
        )
        assert sub_seen == [done_event]

        assert asyncio.run(drain_events(_stream(), on_event=main_seen.append)) == "ok"
        assert main_seen == [todo_event, done_event]
