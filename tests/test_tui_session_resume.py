from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from textual.widgets import OptionList

from tests.tui_support import FakeStreamClient, make_config
from the_harness.harness import Harness
from the_harness.session import (
    Session,
    SessionStorageError,
    SessionStore,
    SessionSummary,
    TokenUsage,
    ToolCallRecord,
)
from the_harness.tui import HarnessTuiApp, SessionPicker, SessionPickerApp
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, SlashAutocomplete
from the_harness.tui.composer import PromptComposer, PromptInput
from the_harness.tui.session_picker import format_session_label
from the_harness.tui.status import StatusBar
from the_harness.tui.tool_card import ToolCard
from the_harness.tui.widgets import (
    AssistantMessage,
    TranscriptNotice,
    TranscriptView,
    UserMessage,
)

if TYPE_CHECKING:
    from pathlib import Path


def _build_session(
    workspace: Path,
    session_id: str,
    *,
    prompt: str,
    answer: str,
    updated_at: str,
    input_tokens: int = 100,
    estimated_cost: float | None = 0.0125,
    reasoning: str | None = None,
    with_tool_call: bool = False,
) -> Session:
    session = Session(
        id=session_id,
        workspace_root=workspace,
        created_at=updated_at,
        updated_at=updated_at,
    )
    session.add_system_message("System prompt should stay hidden", timestamp=updated_at)
    session.add_user_message(prompt, timestamp=updated_at)
    if with_tool_call:
        tc = ToolCallRecord(
            id="call-1",
            name="Read",
            arguments='{"file_path": "README.md"}',
        )
        session.add_assistant_message(tool_calls=(tc,), timestamp=updated_at)
        session.add_tool_message("call-1", "1 | hello world", timestamp=updated_at)
    session.add_assistant_message(answer, reasoning=reasoning, timestamp=updated_at)
    session.record_usage(
        TokenUsage(
            input_tokens=input_tokens,
            output_tokens=25,
            estimated_cost=estimated_cost,
        )
    )
    session.updated_at = updated_at
    return session


def _make_app(
    workspace: Path,
    store: SessionStore,
    *,
    session: Session | None = None,
) -> HarnessTuiApp:
    harness = Harness(
        config=make_config(),
        workspace_root=workspace,
        client=FakeStreamClient([]),
        session_store=store,
    )
    return HarnessTuiApp(
        harness,
        session=session,
        include_user_global=False,
        git_branch_detector=lambda _root: "main",
    )


class TestSessionPickerFormattingAndApp:
    def test_format_session_label_shows_title_time_turns_and_cost(self, tmp_path: Path) -> None:
        summary = SessionSummary(
            id="abc",
            workspace_root=tmp_path,
            title="Fix failing parser tests",
            created_at="2026-03-01T10:00:00+00:00",
            updated_at="2026-03-01T14:30:00+00:00",
            turn_count=3,
            usage=TokenUsage(input_tokens=500, output_tokens=100, estimated_cost=0.0123),
        )
        label = format_session_label(summary, is_active=True)
        assert label.startswith("*")
        assert "Fix failing parser tests" in label
        assert "3 turns" in label
        assert "$0.0123" in label

        empty = SessionSummary(
            id="empty",
            workspace_root=tmp_path,
            title="   ",
            created_at="2026-03-01T10:00:00+00:00",
            updated_at="invalid-timestamp",
            turn_count=1,
            usage=TokenUsage(estimated_cost=None),
        )
        empty_label = format_session_label(empty, is_active=False)
        assert "(empty session)" in empty_label
        assert "1 turn" in empty_label
        assert "1 turns" not in empty_label
        assert "—" in empty_label

    def test_session_picker_app_selects_and_cancels(self, tmp_path: Path) -> None:
        summaries = [
            SessionSummary(
                id="newest",
                workspace_root=tmp_path,
                title="Newest conversation",
                created_at="2026-03-02T12:00:00+00:00",
                updated_at="2026-03-02T12:00:00+00:00",
                turn_count=2,
                usage=TokenUsage(estimated_cost=0.025),
            ),
            SessionSummary(
                id="older",
                workspace_root=tmp_path,
                title="Older conversation",
                created_at="2026-03-01T08:00:00+00:00",
                updated_at="2026-03-01T08:00:00+00:00",
                turn_count=1,
                usage=TokenUsage(estimated_cost=None),
            ),
        ]

        async def _select() -> str | None:
            picker_app = SessionPickerApp(summaries, workspace_root=tmp_path)
            async with picker_app.run_test() as pilot:
                await pilot.pause()
                option_list = picker_app.query_one("#session-picker-list", OptionList)
                first_prompt = str(option_list.get_option_at_index(0).prompt)
                second_prompt = str(option_list.get_option_at_index(1).prompt)
                assert "Newest conversation" in first_prompt
                assert "2 turns" in first_prompt
                assert "$0.025" in first_prompt
                assert "Older conversation" in second_prompt
                assert "1 turn" in second_prompt
                assert "—" in second_prompt

                await pilot.press("down")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
            return picker_app.return_value

        assert asyncio.run(_select()) == "older"

        async def _cancel() -> str | None:
            picker_app = SessionPickerApp(summaries, workspace_root=tmp_path)
            async with picker_app.run_test() as pilot:
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()
            return picker_app.return_value

        assert asyncio.run(_cancel()) is None


class TestResumeHydrationAndSlashCommand:
    def test_resume_in_builtin_slash_commands_and_autocomplete(self, tmp_path: Path) -> None:
        assert any(cmd.name == "resume" for cmd in BUILTIN_SLASH_COMMANDS)
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()

        async def _run() -> None:
            app = _make_app(workspace, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                prompt_input = app.query_one("#prompt-input", PromptInput)
                popup = app.query_one("#slash-autocomplete", SlashAutocomplete)
                prompt_input.insert("/res")
                await pilot.pause()
                assert popup.is_visible
                assert [c.name for c in popup.matches] == ["resume"]

        asyncio.run(_run())

    def test_startup_hydrates_transcript_and_status_bar(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()
        saved = _build_session(
            workspace,
            "s-initial",
            prompt="Inspect README",
            answer="Here is what README says.",
            updated_at="2026-03-02T10:00:00+00:00",
            input_tokens=420,
            estimated_cost=0.0321,
            reasoning="Let me read the file first.",
            with_tool_call=True,
        )
        store.save_session(saved)

        async def _run() -> None:
            app = _make_app(workspace, store, session=saved)
            async with app.run_test() as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                users = list(transcript.query(UserMessage))
                assistants = list(transcript.query(AssistantMessage))
                cards = list(transcript.query(ToolCard))
                assert [u.text for u in users] == ["Inspect README"]
                assert len(assistants) == 1
                assert assistants[0].text == "Here is what README says."
                assert assistants[0].reasoning_block is not None
                assert assistants[0].reasoning_block.content == "Let me read the file first."
                assert len(cards) == 1
                assert cards[0].tool_name == "Read"
                assert cards[0].state == "success"
                assert cards[0].elapsed_seconds is None
                assert cards[0].result_text == "1 | hello world"

                status_bar = app.query_one("#status-bar", StatusBar)
                assert status_bar.snapshot.context_tokens == 420
                assert status_bar.snapshot.estimated_cost == pytest.approx(0.0321)

        asyncio.run(_run())

    def test_resume_command_switches_session_hydrates_and_cancels(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()
        first = _build_session(
            workspace,
            "session-one",
            prompt="First prompt",
            answer="First answer",
            updated_at="2026-03-01T10:00:00+00:00",
            input_tokens=111,
            estimated_cost=0.01,
        )
        second = _build_session(
            workspace,
            "session-two",
            prompt="Second prompt",
            answer="Second answer",
            updated_at="2026-03-02T10:00:00+00:00",
            input_tokens=222,
            estimated_cost=0.02,
        )
        store.save_session(first)
        store.save_session(second)

        async def _run() -> None:
            app = _make_app(workspace, store, session=second)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)

                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                picker = app.query_one("#session-picker", SessionPicker)
                assert picker.highlighted_summary is not None
                assert picker.highlighted_summary.id == "session-two"

                await pilot.press("escape")
                await pilot.pause()
                assert not app.query("#session-picker")
                assert app.session is not None
                assert app.session.id == "session-two"

                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                await pilot.press("enter")
                await asyncio.sleep(0.05)
                await pilot.pause()

                assert app.session is not None
                assert app.session.id == "session-one"
                transcript = app.query_one("#transcript", TranscriptView)
                assert [u.text for u in transcript.query(UserMessage)] == ["First prompt"]
                assert [a.text for a in transcript.query(AssistantMessage)] == ["First answer"]
                assert app.status_snapshot.context_tokens == 111
                assert app.status_snapshot.estimated_cost == pytest.approx(0.01)

        asyncio.run(_run())

    def test_resume_command_shows_notice_when_no_sessions(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()

        async def _run() -> None:
            app = _make_app(workspace, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                # Clear the newly created session so store has zero entries.
                assert app.session is not None
                store.delete_session(workspace, app.session.id)

                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()

                assert not app.query("#session-picker")
                notices = list(app.query(TranscriptNotice))
                assert len(notices) == 1
                assert "No saved sessions" in str(notices[0].render())

        asyncio.run(_run())

    def test_resume_command_ignored_while_busy(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()
        saved = _build_session(
            workspace,
            "s-busy",
            prompt="Hi",
            answer="Hello",
            updated_at="2026-03-02T10:00:00+00:00",
        )
        store.save_session(saved)

        async def _run() -> None:
            app = _make_app(workspace, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.set_busy(busy=True)
                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()
                assert not app.query("#session-picker")

        asyncio.run(_run())

    def test_resume_handles_load_failure_with_error_notice(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()
        saved = _build_session(
            workspace,
            "s-corrupt",
            prompt="Broken",
            answer="Boom",
            updated_at="2026-03-02T10:00:00+00:00",
        )
        store.save_session(saved)

        def _boom(_workspace: Path, _session_id: str) -> Session:
            raise SessionStorageError("corrupt transcript")

        async def _run() -> None:
            app = _make_app(workspace, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()

                monkeypatch.setattr(store, "load_session", _boom)
                await pilot.press("enter")
                await asyncio.sleep(0.05)
                await pilot.pause()

                notices = list(app.query(TranscriptNotice))
                assert len(notices) == 1
                assert "Failed to load session" in str(notices[0].render())

        asyncio.run(_run())

    def test_resume_handles_list_failure_with_error_notice(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        workspace = tmp_path / "repo"
        workspace.mkdir()

        def _boom(_workspace: Path) -> list[SessionSummary]:
            raise SessionStorageError("unreadable index")

        async def _run() -> None:
            app = _make_app(workspace, store)
            async with app.run_test() as pilot:
                await pilot.pause()
                monkeypatch.setattr(store, "list_sessions", _boom)
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/resume"))
                await asyncio.sleep(0.05)
                await pilot.pause()

                assert not app.query("#session-picker")
                notices = list(app.query(TranscriptNotice))
                assert len(notices) == 1
                assert "Failed to list saved sessions" in str(notices[0].render())

        asyncio.run(_run())
