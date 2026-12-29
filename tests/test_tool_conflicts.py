from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from the_harness.config import Config, ModelSpec, ProviderProfile
from the_harness.runtime import (
    AgentEvent,
    AgentLoop,
    CheckpointStore,
    PermissionMode,
    PermissionPolicy,
    TurnComplete,
)
from the_harness.runtime.tool_conflicts import build_next_batch
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, ToolCallRecord, to_openai_messages
from the_harness.tools import (
    BashTool,
    EditTool,
    GlobTool,
    GrepTool,
    ReadTool,
    SkillTool,
    ToolContext,
    ToolRegistry,
    WriteTool,
)
from the_harness.tools.lsp import LSPDispatchTool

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

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        label = str(args.get("id") or args.get("file_path") or self.name)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._handler is not None:
                return await self._handler(args, ctx)
            return f"ok:{label}"
        finally:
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


def _make_exec_ctx(workspace_root: Path, registry: ToolRegistry) -> ToolExecutionContext:
    return ToolExecutionContext(
        registry=registry,
        ctx=ToolContext(workspace_root=workspace_root),
        policy=PermissionPolicy(mode=PermissionMode.full_auto),
        session=Session(workspace_root=workspace_root),
    )


def _make_loop(
    responses: list[list[Any]],
    registry: ToolRegistry,
    *,
    workspace_root: Path,
    checkpoint_store: CheckpointStore | None = None,
) -> tuple[AgentLoop, Session]:
    session = Session(workspace_root=workspace_root)
    loop = AgentLoop(
        config=_test_config(),
        registry=registry,
        ctx=ToolContext(workspace_root=workspace_root),
        client=_FakeAsyncClient(responses),
        permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
        checkpoint_store=checkpoint_store,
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


class TestBuildNextBatchClassification:
    def test_batches_read_only_and_disjoint_write_edit_together(self, tmp_path: Path) -> None:
        registry = ToolRegistry([ReadTool(), WriteTool(), EditTool(), GlobTool(), GrepTool()])
        exec_ctx = _make_exec_ctx(tmp_path, registry)
        calls = [
            ToolCallRecord(id="1", name="Read", arguments='{"file_path": "c.txt"}'),
            ToolCallRecord(
                id="2", name="Write", arguments='{"file_path": "a.txt", "content": "1"}'
            ),
            ToolCallRecord(
                id="3",
                name="Edit",
                arguments='{"file_path": "b.txt", "old_string": "x", "new_string": "y"}',
            ),
            ToolCallRecord(id="4", name="Grep", arguments='{"pattern": "foo", "path": "src"}'),
        ]
        batch = build_next_batch(1, calls, 0, exec_ctx)
        assert [item.tool_call.id for item in batch] == ["1", "2", "3", "4"]

    def test_barriers_for_bash_skill_unknown_write_invalid_and_nul(self, tmp_path: Path) -> None:
        custom_write = _ConcurrencyProbeTool("CustomWrite", risk_tier="write")
        registry = ToolRegistry([BashTool(), SkillTool(), ReadTool(), WriteTool(), custom_write])
        exec_ctx = _make_exec_ctx(tmp_path, registry)
        barrier_calls = [
            ToolCallRecord(id="bash", name="Bash", arguments='{"command": "echo hi"}'),
            ToolCallRecord(id="skill", name="Skill", arguments='{"name": "demo"}'),
            ToolCallRecord(id="cw", name="CustomWrite", arguments='{"id": "x"}'),
            ToolCallRecord(id="nul", name="Read", arguments='{"file_path": "a\\u0000b.txt"}'),
            ToolCallRecord(id="bad", name="Write", arguments="{bad json"),
            ToolCallRecord(id="nonfn", name="custom", arguments="", type="custom"),
        ]
        for tc in barrier_calls:
            batch = build_next_batch(1, [tc], 0, exec_ctx)
            assert len(batch) == 1
            assert batch[0].access.mode == "barrier"

    def test_lsp_hover_vs_find_references_conflict_rules(self, tmp_path: Path) -> None:
        registry = ToolRegistry([LSPDispatchTool(), EditTool()])
        exec_ctx = _make_exec_ctx(tmp_path, registry)
        hover_and_other_edit = [
            ToolCallRecord(
                id="lsp-hover",
                name="LSP",
                arguments='{"operation": "hover", "filePath": "a.py", "line": 1, "character": 1}',
            ),
            ToolCallRecord(
                id="edit-b",
                name="Edit",
                arguments='{"file_path": "b.py", "old_string": "1", "new_string": "2"}',
            ),
        ]
        assert [i.tool_call.id for i in build_next_batch(1, hover_and_other_edit, 0, exec_ctx)] == [
            "lsp-hover",
            "edit-b",
        ]

        refs_and_other_edit = [
            ToolCallRecord(
                id="lsp-refs",
                name="LSP",
                arguments=(
                    '{"operation": "findReferences", "filePath": "a.py", "line": 1, "character": 1}'
                ),
            ),
            ToolCallRecord(
                id="edit-b",
                name="Edit",
                arguments='{"file_path": "b.py", "old_string": "1", "new_string": "2"}',
            ),
        ]
        assert [i.tool_call.id for i in build_next_batch(1, refs_and_other_edit, 0, exec_ctx)] == [
            "lsp-refs"
        ]

    def test_glob_grep_root_overlaps_workspace_write(self, tmp_path: Path) -> None:
        registry = ToolRegistry([GlobTool(), GrepTool(), EditTool()])
        exec_ctx = _make_exec_ctx(tmp_path, registry)
        calls = [
            ToolCallRecord(id="glob", name="Glob", arguments='{"pattern": "*.py"}'),
            ToolCallRecord(
                id="edit",
                name="Edit",
                arguments='{"file_path": "app.py", "old_string": "a", "new_string": "b"}',
            ),
        ]
        assert [i.tool_call.id for i in build_next_batch(1, calls, 0, exec_ctx)] == ["glob"]


class TestDisjointWriteAndConflicts:
    def test_disjoint_write_edit_read_run_concurrently(self, tmp_path: Path) -> None:
        arrived = 0
        barrier = asyncio.Event()

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 3:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            return f"ok:{args['file_path']}"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_handler)
        editor = _ConcurrencyProbeTool("Edit", risk_tier="write", handler=_handler)
        reader = _ConcurrencyProbeTool("Read", risk_tier="read_only", handler=_handler)
        batch = _tool_batch(
            [
                ("c1", "Write", {"file_path": "a.txt"}),
                ("c2", "Edit", {"file_path": "b.txt"}),
                ("c3", "Read", {"file_path": "c.txt"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([writer, editor, reader]),
            workspace_root=tmp_path,
        )
        events = _run_events(loop, session)

        assert isinstance(events[-1], TurnComplete)
        assert _tool_msgs(session) == [("c1", "ok:a.txt"), ("c2", "ok:b.txt"), ("c3", "ok:c.txt")]

    def test_real_disjoint_writes_and_edits_checkpoint_and_undo(self, tmp_path: Path) -> None:
        (tmp_path / "b.txt").write_text("old-b\n", encoding="utf-8")
        store = CheckpointStore()
        registry = ToolRegistry([WriteTool(), EditTool(), ReadTool()])
        batch = _tool_batch(
            [
                ("c1", "Write", {"file_path": "a.txt", "content": "new-a\n"}),
                (
                    "c2",
                    "Edit",
                    {"file_path": "b.txt", "old_string": "old-b", "new_string": "new-b"},
                ),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            registry,
            workspace_root=tmp_path,
            checkpoint_store=store,
        )
        with store.turn():
            events = _run_events(loop, session)

        assert isinstance(events[-1], TurnComplete)
        assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new-a\n"
        assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "new-b\n"
        assert store.undo() is not None
        assert not (tmp_path / "a.txt").exists()
        assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "old-b\n"

    @pytest.mark.parametrize(("first_tool", "second_tool"), [("Write", "Write"), ("Edit", "Edit")])
    def test_same_path_writes_serialize(
        self, tmp_path: Path, first_tool: str, second_tool: str
    ) -> None:
        timeline: list[str] = []

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            timeline.append(f"start:{args['id']}")
            await asyncio.sleep(0.02)
            timeline.append(f"end:{args['id']}")
            return f"ok:{args['id']}"

        tools = {
            name: _ConcurrencyProbeTool(name, risk_tier="write", handler=_handler)
            for name in (first_tool, second_tool)
        }
        batch = _tool_batch(
            [
                ("c1", first_tool, {"file_path": "same.txt", "id": "1"}),
                ("c2", second_tool, {"file_path": "same.txt", "id": "2"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry(list(tools.values())),
            workspace_root=tmp_path,
        )
        _run_events(loop, session)
        assert timeline == ["start:1", "end:1", "start:2", "end:2"]

    def test_read_then_edit_and_edit_then_read_serialize_same_path(self, tmp_path: Path) -> None:
        (tmp_path / "item.txt").write_text("v1\n", encoding="utf-8")
        registry = ToolRegistry([ReadTool(), EditTool()])
        batch = _tool_batch(
            [
                ("c1", "Read", {"file_path": "item.txt"}),
                ("c2", "Edit", {"file_path": "item.txt", "old_string": "v1", "new_string": "v2"}),
                ("c3", "Read", {"file_path": "item.txt"}),
            ]
        )
        loop, session = _make_loop([batch, _text_turn("done")], registry, workspace_root=tmp_path)
        _run_events(loop, session)

        msgs = _tool_msgs(session)
        assert "1\tv1" in (msgs[0][1] or "")
        assert "Edited item.txt" in (msgs[1][1] or "")
        assert "1\tv2" in (msgs[2][1] or "")

    def test_symlink_dir_symlink_and_relative_aliasing_serialize(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        real_file = real_dir / "real.txt"
        real_file.write_text("x", encoding="utf-8")
        (tmp_path / "link.txt").symlink_to(real_file)
        (tmp_path / "dir_link").symlink_to(real_dir)
        (tmp_path / "sub").mkdir()

        timeline: list[str] = []

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            timeline.append(f"start:{args['id']}")
            await asyncio.sleep(0.01)
            timeline.append(f"end:{args['id']}")
            return f"ok:{args['id']}"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_handler)
        batch = _tool_batch(
            [
                ("c1", "Write", {"file_path": "real_dir/real.txt", "id": "1"}),
                ("c2", "Write", {"file_path": "./real_dir/real.txt", "id": "2"}),
                ("c3", "Write", {"file_path": "sub/../real_dir/real.txt", "id": "3"}),
                ("c4", "Write", {"file_path": str(real_file), "id": "4"}),
                ("c5", "Write", {"file_path": "link.txt", "id": "5"}),
                ("c6", "Write", {"file_path": "dir_link/real.txt", "id": "6"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")], ToolRegistry([writer]), workspace_root=tmp_path
        )
        _run_events(loop, session)

        assert writer.max_active == 1
        assert timeline == [
            "start:1",
            "end:1",
            "start:2",
            "end:2",
            "start:3",
            "end:3",
            "start:4",
            "end:4",
            "start:5",
            "end:5",
            "start:6",
            "end:6",
        ]

    def test_symlink_loop_and_unknown_write_act_as_barriers(self, tmp_path: Path) -> None:
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        timeline: list[str] = []

        async def _handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            label = str(args.get("id"))
            timeline.append(f"start:{label}")
            await asyncio.sleep(0.01)
            timeline.append(f"end:{label}")
            return f"ok:{label}"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_handler)
        custom_write = _ConcurrencyProbeTool("CustomWrite", risk_tier="write", handler=_handler)
        batch = _tool_batch(
            [
                ("c1", "Write", {"file_path": "ok1.txt", "id": "1"}),
                ("c2", "Write", {"file_path": "loop_a", "id": "2"}),
                ("c3", "CustomWrite", {"id": "3"}),
                ("c4", "Write", {"file_path": "ok2.txt", "id": "4"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([writer, custom_write]),
            workspace_root=tmp_path,
        )
        _run_events(loop, session)
        assert timeline == [
            "start:1",
            "end:1",
            "start:2",
            "end:2",
            "start:3",
            "end:3",
            "start:4",
            "end:4",
        ]

    def test_search_dir_overlap_and_disjointness(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "tests").mkdir()
        (tmp_path / "src" / "a.py").write_text("hello = 1\n", encoding="utf-8")

        overlap_timeline: list[str] = []

        async def _edit_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            overlap_timeline.append(f"start:{args['file_path']}")
            await asyncio.sleep(0.02)
            overlap_timeline.append(f"end:{args['file_path']}")
            return "edited"

        async def _grep_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            overlap_timeline.append(f"start:grep:{args.get('path')}")
            await asyncio.sleep(0.02)
            overlap_timeline.append(f"end:grep:{args.get('path')}")
            return "matched"

        editor = _ConcurrencyProbeTool("Edit", risk_tier="write", handler=_edit_handler)
        grep = _ConcurrencyProbeTool(
            "Grep",
            risk_tier="read_only",
            handler=_grep_handler,
            properties={"pattern": {"type": "string"}, "path": {"type": "string"}},
        )
        overlap_batch = _tool_batch(
            [
                ("c1", "Grep", {"pattern": "hello", "path": "src"}),
                ("c2", "Edit", {"file_path": "src/a.py"}),
            ]
        )
        loop1, session1 = _make_loop(
            [overlap_batch, _text_turn("done")],
            ToolRegistry([grep, editor]),
            workspace_root=tmp_path,
        )
        _run_events(loop1, session1)
        assert overlap_timeline == [
            "start:grep:src",
            "end:grep:src",
            "start:src/a.py",
            "end:src/a.py",
        ]

        arrived = 0
        barrier = asyncio.Event()

        async def _barrier_handler(_args: dict[str, Any], _ctx: ToolContext) -> str:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            return "ok"

        grep2 = _ConcurrencyProbeTool(
            "Grep",
            risk_tier="read_only",
            handler=_barrier_handler,
            properties={"pattern": {"type": "string"}, "path": {"type": "string"}},
        )
        editor2 = _ConcurrencyProbeTool("Edit", risk_tier="write", handler=_barrier_handler)
        disjoint_batch = _tool_batch(
            [
                ("d1", "Grep", {"pattern": "hello", "path": "src"}),
                ("d2", "Edit", {"file_path": "tests/a.py"}),
            ]
        )
        loop2, session2 = _make_loop(
            [disjoint_batch, _text_turn("done")],
            ToolRegistry([grep2, editor2]),
            workspace_root=tmp_path,
        )
        assert isinstance(_run_events(loop2, session2)[-1], TurnComplete)

    def test_glob_default_root_and_real_grep_glob_read_run_safely(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
        (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")
        batch = _tool_batch(
            [
                ("c1", "Glob", {"pattern": "*.txt"}),
                ("c2", "Grep", {"pattern": "alpha"}),
                ("c3", "Read", {"file_path": "b.txt"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")],
            ToolRegistry([GlobTool(), GrepTool(), ReadTool()]),
            workspace_root=tmp_path,
        )
        assert isinstance(_run_events(loop, session)[-1], TurnComplete)
        assert [cid for cid, _ in _tool_msgs(session)] == ["c1", "c2", "c3"]

    def test_lazy_batching_sees_symlink_created_by_bash_barrier(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
        timeline: list[str] = []

        async def _write_handler(args: dict[str, Any], _ctx: ToolContext) -> str:
            timeline.append(f"start:{args['file_path']}")
            await asyncio.sleep(0.02)
            timeline.append(f"end:{args['file_path']}")
            return "ok"

        writer = _ConcurrencyProbeTool("Write", risk_tier="write", handler=_write_handler)
        batch = _tool_batch(
            [
                ("c1", "Bash", {"command": "ln -s a.txt link.txt"}),
                ("c2", "Write", {"file_path": "a.txt"}),
                ("c3", "Write", {"file_path": "link.txt"}),
            ]
        )
        loop, session = _make_loop(
            [batch, _text_turn("done")], ToolRegistry([BashTool(), writer]), workspace_root=tmp_path
        )
        _run_events(loop, session)
        assert timeline == ["start:a.txt", "end:a.txt", "start:link.txt", "end:link.txt"]
