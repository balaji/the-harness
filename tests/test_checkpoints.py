from __future__ import annotations

import asyncio
import json
import stat
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config
from the_harness.harness import Harness
from the_harness.lsp import LSPManager, LSPServerSpec
from the_harness.runtime import (
    AgentLoop,
    CheckpointStore,
    PermissionMode,
    PermissionPolicy,
    TurnError,
)
from the_harness.session import Session
from the_harness.tools import ToolContext, build_default_registry
from the_harness.tools.lsp import LSPTool
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, SlashAutocomplete
from the_harness.tui.commands import parse_builtin_command
from the_harness.tui.composer import PromptComposer
from the_harness.tui.widgets import TranscriptNotice

if TYPE_CHECKING:
    from pathlib import Path


class _FakeLspTool:
    def __init__(self) -> None:
        self.notified: list[str] = []
        self.closed: list[str] = []

    def notify_document_change(self, file_name: str) -> None:
        self.notified.append(file_name)

    def notify_document_close(self, file_name: str) -> None:
        self.closed.append(file_name)

    def poll_diagnostics(self) -> str:
        return ""


class _FakeLspClient:
    def __init__(self) -> None:
        self.notifications: list[tuple[str, dict[str, Any]]] = []

    @property
    def is_alive(self) -> bool:
        return True

    def request(self, method: str, params: dict[str, Any], *, timeout: float | None = None) -> Any:
        return None

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.notifications.append((method, params))

    def drain_notifications(self) -> list[dict[str, Any]]:
        return []

    def wait_for_notifications(self, timeout: float) -> bool:
        return False

    def close(self) -> None:
        pass


def _tool_call_chunk(index: int, call_id: str, name: str, arguments: dict[str, Any]) -> Any:
    fn = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    tc = SimpleNamespace(index=index, id=call_id, type="function", function=fn)
    return make_chunk(tool_calls=[tc], finish_reason="tool_calls")


async def _wait_until_idle(app: Any, pilot: Any) -> None:
    composer = app.query_one("#composer", PromptComposer)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 3.0
    while loop.time() < deadline:
        await pilot.pause()
        if not composer.is_busy and app._turn_worker is None:
            return
        await asyncio.sleep(0.01)


async def _submit_and_wait(app: Any, pilot: Any, text: str) -> None:
    composer = app.query_one("#composer", PromptComposer)
    composer.post_message(PromptComposer.Submitted(text))
    await pilot.pause()
    await _wait_until_idle(app, pilot)
    await asyncio.sleep(0.05)
    await pilot.pause()


class TestCheckpointStore:
    def test_single_and_multi_file_restore_bytes_and_mode(self, tmp_path: Path) -> None:
        backup_dir = tmp_path.parent / f"{tmp_path.name}-backups"
        script = tmp_path / "run.sh"
        script.write_bytes(b"#!/bin/sh\necho v1\r\n")
        script.chmod(0o755)
        created = tmp_path / "new.txt"

        store = CheckpointStore(storage_dir=backup_dir)
        with store.turn():
            store.capture(script)
            script.write_bytes(b"#!/bin/sh\necho v2\n")
            script.chmod(0o644)
            store.capture(created)
            created.write_text("hello", encoding="utf-8")

        assert store.depth == 1
        result = store.undo()
        assert result is not None
        assert result.errors == ()
        assert script.read_bytes() == b"#!/bin/sh\necho v1\r\n"
        assert stat.S_IMODE(script.stat().st_mode) == 0o755
        assert not created.exists()
        assert store.undo() is None

    def test_repeated_same_file_capture_restores_pre_turn_state(self, tmp_path: Path) -> None:
        target = tmp_path / "note.txt"
        target.write_text("initial\n", encoding="utf-8")
        store = CheckpointStore()
        try:
            with store.turn():
                store.capture(target)
                target.write_text("step 1\n", encoding="utf-8")
                store.capture(target)
                target.write_text("step 2\n", encoding="utf-8")

            assert store.depth == 1
            store.undo()
            assert target.read_text(encoding="utf-8") == "initial\n"
        finally:
            store.clear()

    def test_read_only_and_noop_turns_do_not_push_checkpoints(self, tmp_path: Path) -> None:
        target = tmp_path / "unchanged.txt"
        target.write_text("same\n", encoding="utf-8")
        store = CheckpointStore()
        with store.turn():
            pass
        with store.turn():
            store.capture(target)
        assert store.depth == 0
        assert store.undo() is None

    def test_lifo_multi_turn_rollback_and_clear(self, tmp_path: Path) -> None:
        target = tmp_path / "data.txt"
        target.write_text("v0", encoding="utf-8")
        store = CheckpointStore()

        with store.turn():
            store.capture(target)
            target.write_text("v1", encoding="utf-8")
        with store.turn():
            store.capture(target)
            target.write_text("v2", encoding="utf-8")

        assert store.depth == 2
        store.undo()
        assert target.read_text(encoding="utf-8") == "v1"
        assert store.depth == 1

        store.undo()
        assert target.read_text(encoding="utf-8") == "v0"
        assert store.depth == 0

        with store.turn():
            store.capture(target)
            target.write_text("v3", encoding="utf-8")
        store.clear()
        assert store.depth == 0
        assert store.undo() is None

    def test_temp_storage_dir_cleaned_by_clear(self, tmp_path: Path) -> None:
        target = tmp_path / "temp.txt"
        target.write_text("data", encoding="utf-8")
        store = CheckpointStore()
        with store.turn():
            store.capture(target)
            target.write_text("changed", encoding="utf-8")
        storage_dir = store._storage_dir
        assert storage_dir is not None
        assert storage_dir.exists()
        store.clear()
        assert not storage_dir.exists()

    def test_errored_and_cancelled_turns_still_record_checkpoint(self, tmp_path: Path) -> None:
        target = tmp_path / "partial.txt"
        target.write_text("before", encoding="utf-8")
        store = CheckpointStore()

        def _mutate_and_raise(text: str, exc: BaseException) -> None:
            with store.turn():
                store.capture(target)
                target.write_text(text, encoding="utf-8")
                raise exc

        with pytest.raises(RuntimeError, match="boom"):
            _mutate_and_raise("after-error", RuntimeError("boom"))
        assert store.depth == 1
        store.undo()
        assert target.read_text(encoding="utf-8") == "before"

        with pytest.raises(asyncio.CancelledError):
            _mutate_and_raise("after-cancel", asyncio.CancelledError())
        assert store.depth == 1
        store.undo()
        assert target.read_text(encoding="utf-8") == "before"
        store.clear()

    def test_undo_syncs_file_snapshots_and_notifies_lsp(self, tmp_path: Path) -> None:
        edited = tmp_path / "app.py"
        edited.write_text("x = 1\n", encoding="utf-8")
        created = tmp_path / "extra.py"
        lsp = _FakeLspTool()
        store = CheckpointStore()
        registry = build_default_registry()
        snapshots: dict[Path, Any] = {}
        ctx = ToolContext(workspace_root=tmp_path, file_snapshots=snapshots, lsp_tool=lsp)  # type: ignore[arg-type]

        async def _run() -> None:
            client = FakeStreamClient(
                [
                    [_tool_call_chunk(0, "c1", "Read", {"file_path": "app.py"})],
                    [
                        _tool_call_chunk(
                            0,
                            "c2",
                            "Edit",
                            {"file_path": "app.py", "old_string": "x = 1", "new_string": "x = 2"},
                        ),
                        _tool_call_chunk(
                            1,
                            "c3",
                            "Write",
                            {"file_path": "extra.py", "content": "y = 3\n"},
                        ),
                    ],
                    [make_chunk(content="done", finish_reason="stop")],
                ]
            )
            loop = AgentLoop(
                config=make_config(),
                registry=registry,
                ctx=ctx,
                client=client,
                permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
                checkpoint_store=store,
            )
            session = Session()
            with store.turn():
                async for _ in loop.run(session, "update files"):
                    pass

            assert edited.read_text(encoding="utf-8") == "x = 2\n"
            assert created.exists()
            assert edited.resolve() in snapshots
            assert created.resolve() in snapshots

            lsp.notified.clear()
            lsp.closed.clear()
            result = store.undo(file_snapshots=snapshots, lsp_tool=lsp)
            assert result is not None
            assert edited.read_text(encoding="utf-8") == "x = 1\n"
            assert not created.exists()
            assert created.resolve() not in snapshots
            assert str(edited.resolve()) in lsp.notified
            assert str(created.resolve()) not in lsp.notified
            assert str(created.resolve()) in lsp.closed

            edit_tool = registry.get("Edit")
            assert edit_tool is not None
            edit_result = await edit_tool.execute(
                {"file_path": "app.py", "old_string": "x = 1", "new_string": "x = 9"},
                ctx,
            )
            assert not edit_result.startswith("Error:")
            assert edited.read_text(encoding="utf-8") == "x = 9\n"

        asyncio.run(_run())
        store.clear()

    def test_real_lsp_tool_closes_opened_deleted_file_and_skips_unopened(
        self, tmp_path: Path
    ) -> None:
        opened_new = tmp_path / "opened.py"
        unopened_new = tmp_path / "unopened.py"
        fake_client = _FakeLspClient()
        spec = LSPServerSpec(
            name="python", commands=(("fake",),), extension_to_language={".py": "python"}
        )
        manager = LSPManager(
            tmp_path, servers={"python": spec}, client_factory=lambda *_: fake_client
        )
        lsp_tool = LSPTool(manager, workspace_root=tmp_path)
        store = CheckpointStore()
        try:
            with store.turn():
                store.capture(opened_new)
                store.capture(unopened_new)
                opened_new.write_text("a = 1\n", encoding="utf-8")
                unopened_new.write_text("b = 2\n", encoding="utf-8")
            lsp_tool.notify_document_change(str(opened_new))
            assert opened_new.resolve().as_uri() in lsp_tool.opened
            assert unopened_new.resolve().as_uri() not in lsp_tool.opened
            fake_client.notifications.clear()

            result = store.undo(lsp_tool=lsp_tool)
            assert result is not None
            assert not opened_new.exists()
            assert not unopened_new.exists()
            assert opened_new.resolve().as_uri() not in lsp_tool.opened
            assert fake_client.notifications == [
                (
                    "textDocument/didClose",
                    {"textDocument": {"uri": opened_new.resolve().as_uri()}},
                )
            ]
        finally:
            store.clear()

    def test_repeated_edit_tool_calls_in_one_turn_rollback_to_initial(self, tmp_path: Path) -> None:
        target = tmp_path / "multi.txt"
        target.write_text("v0\n", encoding="utf-8")
        store = CheckpointStore()
        registry = build_default_registry()
        ctx = ToolContext(workspace_root=tmp_path)
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "multi.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {"file_path": "multi.txt", "old_string": "v0", "new_string": "v1"},
                    )
                ],
                [
                    _tool_call_chunk(
                        0,
                        "c3",
                        "Edit",
                        {"file_path": "multi.txt", "old_string": "v1", "new_string": "v2"},
                    )
                ],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            loop = AgentLoop(
                config=make_config(),
                registry=registry,
                ctx=ctx,
                client=client,
                permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
                checkpoint_store=store,
            )
            session = Session()
            with store.turn():
                async for _ in loop.run(session, "edit twice"):
                    pass
            assert target.read_text(encoding="utf-8") == "v2\n"
            assert store.depth == 1
            store.undo(file_snapshots=ctx.file_snapshots)
            assert target.read_text(encoding="utf-8") == "v0\n"

        asyncio.run(_run())
        store.clear()

    def test_turn_error_after_edit_records_checkpoint_in_harness(self, tmp_path: Path) -> None:
        target = tmp_path / "fail.txt"
        target.write_text("original\n", encoding="utf-8")
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "fail.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {
                            "file_path": "fail.txt",
                            "old_string": "original",
                            "new_string": "mutated",
                        },
                    )
                ],
                [ConnectionError("provider failed")],
                [ConnectionError("provider failed")],
                [ConnectionError("provider failed")],
                [ConnectionError("provider failed")],
            ]
        )
        harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            registry=build_default_registry(),
            permission_policy=PermissionPolicy(mode=PermissionMode.full_auto),
            client=client,
        )

        async def _run() -> list[Any]:
            session = harness.create_session(include_user_global=False)
            session.add_user_message("edit then fail")
            return [event async for event in harness.stream(session)]

        events = asyncio.run(_run())
        assert any(isinstance(e, TurnError) for e in events)
        assert target.read_text(encoding="utf-8") == "mutated\n"
        assert harness.checkpoint_depth == 1
        harness.undo_last_turn()
        assert target.read_text(encoding="utf-8") == "original\n"
        harness.reset_turn_state()


class TestTuiUndoCommand:
    def test_undo_registered_in_builtin_commands_and_parser(self) -> None:
        assert any(cmd.name == "undo" for cmd in BUILTIN_SLASH_COMMANDS)
        assert parse_builtin_command("/undo") == ("undo", "")
        assert parse_builtin_command("/undo extra") is None

    def test_undo_in_tui_non_git_workspace(self, tmp_path: Path) -> None:
        target = tmp_path / "hello.txt"
        target.write_text("before\n", encoding="utf-8")
        created = tmp_path / "created.txt"
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "hello.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {"file_path": "hello.txt", "old_string": "before", "new_string": "after"},
                    ),
                    _tool_call_chunk(
                        1,
                        "c3",
                        "Write",
                        {"file_path": "created.txt", "content": "new file\n"},
                    ),
                ],
                [make_chunk(content="updated both", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=build_default_registry(),
                git_branch_detector=lambda _root: None,
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                await pilot.press("/", "u", "n")
                await pilot.pause()
                autocomplete = app.query_one(SlashAutocomplete)
                assert any(cmd.name == "undo" for cmd in autocomplete.matches)
                await pilot.press("escape")
                app.query_one("#composer", PromptComposer).query_one("TextArea").load_text("")
                await pilot.pause()

                await _submit_and_wait(app, pilot, "edit and create")
                assert target.read_text(encoding="utf-8") == "after\n"
                assert created.exists()
                requests_after_turn = len(client.requests)

                await _submit_and_wait(app, pilot, "/undo")
                assert target.read_text(encoding="utf-8") == "before\n"
                assert not created.exists()
                assert len(client.requests) == requests_after_turn
                notices = list(app.query(TranscriptNotice))
                assert notices
                last_text = str(notices[-1].content)
                assert "Restored: hello.txt" in last_text
                assert "Deleted: created.txt" in last_text
                assert not notices[-1].has_class("notice-error")

                await _submit_and_wait(app, pilot, "/undo")
                notices = list(app.query(TranscriptNotice))
                assert "Nothing to undo." in str(notices[-1].content)
                assert not notices[-1].has_class("notice-error")

        asyncio.run(_run())
        assert sorted(p.name for p in tmp_path.iterdir()) == ["hello.txt"]

    def test_undo_leaves_git_status_and_log_untouched(self, tmp_path: Path) -> None:
        subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test User"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        tracked = tmp_path / "tracked.txt"
        tracked.write_text("v1\n", encoding="utf-8")
        subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True
        )
        initial_log = subprocess.run(
            ["git", "log", "--oneline"], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "tracked.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {"file_path": "tracked.txt", "old_string": "v1", "new_string": "v2"},
                    ),
                    _tool_call_chunk(
                        1,
                        "c3",
                        "Write",
                        {"file_path": "temp.txt", "content": "tmp\n"},
                    ),
                ],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=build_default_registry(),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                await _submit_and_wait(app, pilot, "edit tracked")
                assert tracked.read_text(encoding="utf-8") == "v2\n"
                assert (tmp_path / "temp.txt").exists()
                await _submit_and_wait(app, pilot, "/undo")
                assert tracked.read_text(encoding="utf-8") == "v1\n"
                assert not (tmp_path / "temp.txt").exists()

        asyncio.run(_run())
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        final_log = subprocess.run(
            ["git", "log", "--oneline"], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout
        assert status == ""
        assert final_log == initial_log

    def test_clear_resets_checkpoint_stack(self, tmp_path: Path) -> None:
        target = tmp_path / "a.txt"
        target.write_text("v1\n", encoding="utf-8")
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "a.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {"file_path": "a.txt", "old_string": "v1", "new_string": "v2"},
                    )
                ],
                [make_chunk(content="done", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=build_default_registry(),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                await _submit_and_wait(app, pilot, "edit a")
                assert app._harness.checkpoint_depth == 1
                await _submit_and_wait(app, pilot, "/clear")
                assert app._harness.checkpoint_depth == 0
                await _submit_and_wait(app, pilot, "/undo")
                notices = list(app.query(TranscriptNotice))
                assert "Nothing to undo." in str(notices[-1].content)
                assert target.read_text(encoding="utf-8") == "v2\n"

        asyncio.run(_run())

    def test_multi_turn_lifo_undo_in_tui_prunes_created_files(self, tmp_path: Path) -> None:
        target = tmp_path / "doc.txt"
        target.write_text("v0\n", encoding="utf-8")
        created = tmp_path / "created.txt"
        client = FakeStreamClient(
            [
                [_tool_call_chunk(0, "c1", "Read", {"file_path": "doc.txt"})],
                [
                    _tool_call_chunk(
                        0,
                        "c2",
                        "Edit",
                        {"file_path": "doc.txt", "old_string": "v0", "new_string": "v1"},
                    )
                ],
                [make_chunk(content="turn 1", finish_reason="stop")],
                [
                    _tool_call_chunk(
                        0,
                        "c3",
                        "Write",
                        {"file_path": "created.txt", "content": "new\n"},
                    )
                ],
                [make_chunk(content="turn 2", finish_reason="stop")],
            ]
        )

        async def _run() -> None:
            app = make_app(
                tmp_path,
                client,
                permission_mode=PermissionMode.full_auto,
                registry=build_default_registry(),
            )
            async with app.run_test() as pilot:
                await pilot.pause()
                await _submit_and_wait(app, pilot, "first edit")
                assert target.read_text(encoding="utf-8") == "v1\n"
                await _submit_and_wait(app, pilot, "create file")
                assert created.exists()
                assert created.resolve() in app.session_created_files

                await _submit_and_wait(app, pilot, "/undo")
                assert not created.exists()
                assert created.resolve() not in app.session_created_files
                assert target.read_text(encoding="utf-8") == "v1\n"

                await _submit_and_wait(app, pilot, "/undo")
                assert target.read_text(encoding="utf-8") == "v0\n"

        asyncio.run(_run())
