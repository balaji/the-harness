from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from textual.widgets import OptionList, Static

from tests.tui_support import FakeStreamClient, make_config
from the_harness.harness import Harness
from the_harness.runtime import (
    CheckpointStore,
    build_continuation_message,
    fork_session,
    list_user_turns,
    parse_turn_argument,
    rewind_session,
    slice_messages_through_turn,
)
from the_harness.runtime.compaction_prompt import build_summary_messages
from the_harness.session import (
    Session,
    SessionStorageError,
    SessionStore,
    TokenUsage,
    ToolCallRecord,
)
from the_harness.tui import HarnessTuiApp
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, filter_slash_commands
from the_harness.tui.composer import PromptComposer
from the_harness.tui.fork_rewind import NO_TURNS_TO_REWIND_NOTICE, parse_rewind_args
from the_harness.tui.help import render_help_content
from the_harness.tui.rewind_picker import RewindPicker
from the_harness.tui.widgets import AssistantMessage, TranscriptNotice, TranscriptView, UserMessage

if TYPE_CHECKING:
    from pathlib import Path


def _build_multi_turn_session(workspace: Path, session_id: str = "orig-session") -> Session:
    session = Session(id=session_id, workspace_root=workspace)
    session.add_system_message("System prompt")
    session.add_user_message("First prompt")
    tc = ToolCallRecord(id="call-1", name="Write", arguments='{"file_path":"a.txt","content":"v1"}')
    session.add_assistant_message(tool_calls=(tc,))
    session.add_tool_message("call-1", "Wrote a.txt")
    session.add_assistant_message("Done turn 1")
    session.record_usage(TokenUsage(input_tokens=100, output_tokens=20, estimated_cost=0.01))
    session.add_user_message("Second prompt")
    session.add_assistant_message("Done turn 2")
    session.record_usage(TokenUsage(input_tokens=150, output_tokens=30, estimated_cost=0.02))
    session.add_user_message("Third prompt")
    session.add_assistant_message("Done turn 3")
    session.record_usage(TokenUsage(input_tokens=200, output_tokens=40, estimated_cost=0.03))
    return session


def _make_app(
    workspace: Path,
    store: SessionStore,
    *,
    session: Session | None = None,
    checkpoint_store: CheckpointStore | None = None,
) -> HarnessTuiApp:
    harness = Harness(
        config=make_config(),
        workspace_root=workspace,
        client=FakeStreamClient([]),
        session_store=store,
        checkpoint_store=checkpoint_store,
    )
    return HarnessTuiApp(
        harness,
        session=session,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
    )


class TestTurnHelpers:
    def test_list_user_turns_skips_compaction_records(self, tmp_path: Path) -> None:
        session = Session(id="compacted", workspace_root=tmp_path)
        session.add_system_message("System")
        session.messages.extend(build_summary_messages("Summary text"))
        session.messages.append(build_continuation_message())
        session.add_user_message("Real turn 1")
        session.add_assistant_message("Reply 1")
        session.add_user_message("Real turn 2")
        turns = list_user_turns(session.messages)
        assert [t.number for t in turns] == [1, 2]
        assert [t.preview for t in turns] == ["Real turn 1", "Real turn 2"]
        assert turns[0].has_assistant_reply is True
        assert turns[1].has_assistant_reply is False

    def test_slice_and_fork_full_and_partial_without_mutating_original(
        self, tmp_path: Path
    ) -> None:
        original = _build_multi_turn_session(tmp_path)
        original_messages = [m.to_dict() for m in original.messages]

        full_fork = fork_session(original)
        assert full_fork.id != original.id
        assert len(full_fork.messages) == len(original.messages)
        assert full_fork.usage == original.usage
        full_fork.messages[1].content = "Mutated in fork"
        assert original.messages[1].content == "First prompt"

        partial_fork = fork_session(original, up_to_turn=1)
        assert partial_fork.id != original.id
        assert [m.role for m in partial_fork.messages] == [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert [m.to_dict() for m in original.messages] == original_messages
        assert partial_fork.usage == TokenUsage()

        with pytest.raises(ValueError, match="out of range"):
            slice_messages_through_turn(original.messages, 4)

    def test_parse_arguments(self) -> None:
        assert parse_turn_argument("", command="fork") is None
        assert parse_turn_argument("2", command="fork") == 2
        with pytest.raises(ValueError, match="positive integer"):
            parse_turn_argument("abc", command="fork")
        with pytest.raises(ValueError, match=">= 1"):
            parse_turn_argument("0", command="fork")

        assert parse_rewind_args("") == (None, False)
        assert parse_rewind_args("2") == (2, False)
        assert parse_rewind_args("2 --rollback") == (2, True)
        assert parse_rewind_args("--rollback 1") == (1, True)
        with pytest.raises(ValueError, match="Usage: /rewind"):
            parse_rewind_args("1 2")

    def test_rewind_session_truncates_through_target_turn(self, tmp_path: Path) -> None:
        session = _build_multi_turn_session(tmp_path)
        outcome = rewind_session(session, to_turn=2)
        assert outcome.target_turn == 2
        assert outcome.previous_turns == 3
        assert outcome.removed_turns == 1
        assert [t.preview for t in list_user_turns(session.messages)] == [
            "First prompt",
            "Second prompt",
        ]


class TestCheckpointTurnRollback:
    def test_rollback_after_turn_restores_and_deletes_in_lifo_order(self, tmp_path: Path) -> None:
        store = CheckpointStore(storage_dir=tmp_path / "ckpts")
        target = tmp_path / "a.txt"
        created = tmp_path / "b.txt"
        target.write_text("v0", encoding="utf-8")

        with store.turn(user_turn=1):
            store.capture(target)
            target.write_text("v1", encoding="utf-8")

        with store.turn(user_turn=2):
            store.capture(target)
            target.write_text("v2", encoding="utf-8")

        with store.turn(user_turn=3):
            store.capture(created)
            created.write_text("new", encoding="utf-8")

        assert store.count_after_turn(1) == 2
        assert store.count_after_turn(2) == 1
        assert store.count_after_turn(3) == 0

        result = store.rollback_after_turn(1)
        assert target.read_text(encoding="utf-8") == "v1"
        assert not created.exists()
        assert result.restored == (target.resolve(),)
        assert result.deleted == (created.resolve(),)
        assert not result.errors
        assert store.depth == 1


class TestForkAndRewindRegistration:
    def test_commands_registered_in_autocomplete_and_help(self) -> None:
        names = {cmd.name for cmd in BUILTIN_SLASH_COMMANDS}
        assert "fork" in names
        assert "rewind" in names
        assert [c.name for c in filter_slash_commands("fo", BUILTIN_SLASH_COMMANDS)] == ["fork"]
        assert [c.name for c in filter_slash_commands("rew", BUILTIN_SLASH_COMMANDS)] == ["rewind"]
        help_text = str(render_help_content(BUILTIN_SLASH_COMMANDS, ()))
        assert "/fork" in help_text
        assert "/rewind" in help_text


class TestTuiForkAndRewind:
    def test_fork_full_and_partial_persists_without_mutating_original(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            original = _build_multi_turn_session(tmp_path)
            store.save_session(original)
            app = _make_app(tmp_path, store, session=original)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/fork"))
                await pilot.pause()
                await pilot.pause()

                assert app.session is not None
                full_fork_id = app.session.id
                assert full_fork_id != original.id
                reloaded_orig = store.load_session(tmp_path, original.id)
                assert len(list_user_turns(reloaded_orig.messages)) == 3
                reloaded_full = store.load_session(tmp_path, full_fork_id)
                assert len(list_user_turns(reloaded_full.messages)) == 3

                composer.post_message(PromptComposer.Submitted("/fork 1"))
                await pilot.pause()
                await pilot.pause()

                partial_fork_id = app.session.id
                assert partial_fork_id not in {original.id, full_fork_id}
                reloaded_partial = store.load_session(tmp_path, partial_fork_id)
                assert [t.preview for t in list_user_turns(reloaded_partial.messages)] == [
                    "First prompt"
                ]
                assert len(list_user_turns(store.load_session(tmp_path, original.id).messages)) == 3
                transcript = app.query_one("#transcript", TranscriptView)
                assert len(transcript.query(UserMessage)) == 1
                notices = [str(n.render()) for n in transcript.query(TranscriptNotice)]
                assert any("through turn 1" in text for text in notices)

                listed_ids = {s.id for s in store.list_sessions(tmp_path)}
                assert {original.id, full_fork_id, partial_fork_id}.issubset(listed_ids)

        asyncio.run(_run())

    def test_fork_invalid_turn_shows_error_and_keeps_session(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            original = _build_multi_turn_session(tmp_path)
            store.save_session(original)
            app = _make_app(tmp_path, store, session=original)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/fork 99"))
                await pilot.pause()
                await pilot.pause()

                assert app.session is not None
                assert app.session.id == original.id
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("out of range" in text for text in notices)

        asyncio.run(_run())

    def test_rewind_picker_select_with_checkpoint_rollback_and_reload(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            ckpts = CheckpointStore(storage_dir=tmp_path / "ckpts")
            target = tmp_path / "notes.txt"
            target.write_text("turn1-state", encoding="utf-8")
            with ckpts.turn(user_turn=2):
                ckpts.capture(target)
                target.write_text("turn2-state", encoding="utf-8")
            with ckpts.turn(user_turn=3):
                ckpts.capture(target)
                target.write_text("turn3-state", encoding="utf-8")

            session = _build_multi_turn_session(tmp_path)
            store.save_session(session)
            app = _make_app(tmp_path, store, session=session, checkpoint_store=ckpts)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/rewind"))
                await pilot.pause()
                await pilot.pause()

                picker = app.query_one("#rewind-picker", RewindPicker)
                option_list = picker.query_one("#rewind-picker-list", OptionList)
                option_list.highlighted = 0
                await pilot.press("r")
                await pilot.pause()
                hint = str(picker.query_one("#rewind-picker-hint", Static).render())
                assert "ON" in hint

                await pilot.press("enter")
                await pilot.pause()
                await pilot.pause()

                assert target.read_text(encoding="utf-8") == "turn1-state"
                assert app.session is not None
                assert [t.preview for t in list_user_turns(app.session.messages)] == [
                    "First prompt"
                ]
                reloaded = store.load_session(tmp_path, session.id)
                assert [t.preview for t in list_user_turns(reloaded.messages)] == ["First prompt"]
                transcript = app.query_one("#transcript", TranscriptView)
                assert len(transcript.query(UserMessage)) == 1
                assert len(transcript.query(AssistantMessage)) == 1
                notices = [str(n.render()) for n in transcript.query(TranscriptNotice)]
                assert any("Rewound to turn 1" in text for text in notices)
                assert any("Restored:" in text for text in notices)

        asyncio.run(_run())

    def test_rewind_session_restores_memory_on_save_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SessionStore(base_dir=tmp_path / "sessions")
        session = _build_multi_turn_session(tmp_path)
        store.save_session(session)
        before_messages = list(session.messages)
        before_updated_at = session.updated_at

        harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            client=FakeStreamClient([]),
            session_store=store,
        )

        def _fail_save(_session: Session) -> None:
            raise SessionStorageError("disk full")

        monkeypatch.setattr(store, "save_session", _fail_save)

        with pytest.raises(SessionStorageError, match="disk full"):
            harness.rewind_session(session, to_turn=1)

        assert session.messages == before_messages
        assert session.updated_at == before_updated_at

    def test_rewind_picker_respects_rollback_flag_and_escape_cancel(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            ckpts = CheckpointStore(storage_dir=tmp_path / "ckpts")
            target = tmp_path / "notes.txt"
            target.write_text("turn1-state", encoding="utf-8")
            with ckpts.turn(user_turn=2):
                ckpts.capture(target)
                target.write_text("turn2-state", encoding="utf-8")

            session = _build_multi_turn_session(tmp_path)
            store.save_session(session)
            app = _make_app(tmp_path, store, session=session, checkpoint_store=ckpts)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/rewind --rollback"))
                await pilot.pause()
                await pilot.pause()

                picker = app.query_one("#rewind-picker", RewindPicker)
                assert picker.rollback_files is True
                hint = str(picker.query_one("#rewind-picker-hint", Static).render())
                assert "ON" in hint

                await pilot.press("escape")
                await pilot.pause()
                await pilot.pause()

                assert not app.query("#rewind-picker")
                assert target.read_text(encoding="utf-8") == "turn2-state"
                assert app.session is not None
                assert len(list_user_turns(app.session.messages)) == 3

        asyncio.run(_run())

    def test_rewind_direct_command_with_rollback_restores_files(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            ckpts = CheckpointStore(storage_dir=tmp_path / "ckpts")
            target = tmp_path / "notes.txt"
            target.write_text("before", encoding="utf-8")
            with ckpts.turn(user_turn=2):
                ckpts.capture(target)
                target.write_text("after", encoding="utf-8")

            session = _build_multi_turn_session(tmp_path)
            store.save_session(session)
            app = _make_app(tmp_path, store, session=session, checkpoint_store=ckpts)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/rewind 1 --rollback"))
                await pilot.pause()
                await pilot.pause()

                assert target.read_text(encoding="utf-8") == "before"
                assert ckpts.depth == 0
                assert app.session is not None
                assert [t.preview for t in list_user_turns(app.session.messages)] == [
                    "First prompt"
                ]

        asyncio.run(_run())

    def test_rewind_with_no_turns_shows_notice(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            session = Session(id="empty-session", workspace_root=tmp_path)
            session.add_system_message("System prompt")
            store.save_session(session)
            app = _make_app(tmp_path, store, session=session)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/rewind"))
                await pilot.pause()
                await pilot.pause()

                assert not app.query("#rewind-picker")
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any(NO_TURNS_TO_REWIND_NOTICE in text for text in notices)

        asyncio.run(_run())

    def test_rewind_direct_command_without_rollback_keeps_files(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = SessionStore(base_dir=tmp_path / "sessions")
            ckpts = CheckpointStore(storage_dir=tmp_path / "ckpts")
            target = tmp_path / "notes.txt"
            target.write_text("before", encoding="utf-8")
            with ckpts.turn(user_turn=2):
                ckpts.capture(target)
                target.write_text("after", encoding="utf-8")

            session = _build_multi_turn_session(tmp_path)
            store.save_session(session)
            app = _make_app(tmp_path, store, session=session, checkpoint_store=ckpts)

            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/rewind 1"))
                await pilot.pause()
                await pilot.pause()

                assert target.read_text(encoding="utf-8") == "after"
                assert ckpts.depth == 1
                assert app.session is not None
                assert [t.preview for t in list_user_turns(app.session.messages)] == [
                    "First prompt"
                ]

        asyncio.run(_run())
