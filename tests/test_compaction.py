from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx2
import pytest
from openai import BadRequestError

from tests.tui_support import FakeStreamClient, make_app, make_chunk, make_config, make_usage
from the_harness.config import Config, ModelSpec
from the_harness.harness import Harness
from the_harness.headless import CliEventRenderer, serialize_event
from the_harness.runtime import (
    COMPACTION_SECTIONS,
    NOTHING_TO_COMPACT,
    AgentEvent,
    AgentLoop,
    AutoCompactor,
    CompactionComplete,
    CompactionError,
    CompactionFailed,
    CompactionStart,
    Compactor,
    ContextBudget,
    RetryPolicy,
    TurnComplete,
    TurnError,
    auto_compact_limit,
    build_continuation_message,
    has_stale_turn_usage,
    is_compaction_ack,
    is_compaction_continuation,
    is_compaction_summary,
    plan_compaction,
)
from the_harness.runtime.compaction_prompt import (
    TRUNCATION_MARKER,
    build_compaction_request,
    build_summary_messages,
    render_transcript,
)
from the_harness.runtime.context_budget import STALE_TOOL_STUB_PREFIX
from the_harness.session import Message, Session, SessionStore, TokenUsage, ToolCallRecord
from the_harness.tools import ToolContext, ToolRegistry
from the_harness.tui.autocomplete import BUILTIN_SLASH_COMMANDS, filter_slash_commands
from the_harness.tui.commands import parse_builtin_command
from the_harness.tui.compaction import COMPACTED_HISTORY_NOTICE, run_manual_compaction
from the_harness.tui.composer import PromptComposer
from the_harness.tui.hydration import hydrate_transcript, status_updates_for_session
from the_harness.tui.status import StatusBar
from the_harness.tui.widgets import TranscriptNotice, TranscriptView

if TYPE_CHECKING:
    from pathlib import Path

_STRUCTURED_SUMMARY = """## 1. Active User Goal & Constraints
Keep auth strict and return exit code 0.

## 2. Architectural & Design Decisions
Use append-only JSONL storage.

## 3. Files Modified or Inspected
- src/app.py (modified)
- tests/test_app.py (inspected)

## 4. Verification Status
uv run pytest passed (42 passed).

## 5. Active Tasks & Next Steps
Open PR after review."""


def _config_with_window(
    context_window: int,
    *,
    safety_reserve: int = 200,
    model: str = "test-model",
    priced: bool = False,
) -> Config:
    base = make_config(model=model)
    spec = ModelSpec(
        id=model,
        provider=base.provider,
        context_window=context_window,
        context_safety_reserve=safety_reserve,
        input_cost_per_million=1.0 if priced else None,
        output_cost_per_million=2.0 if priced else None,
    )
    return replace(
        base,
        context_safety_reserve=safety_reserve,
        models={f"{base.provider}:{model}": spec},
    )


async def _noop_sleep(_delay: float) -> None:
    return None


def _sample_session(workspace: Path | None = None) -> Session:
    session = Session(workspace_root=workspace) if workspace else Session()
    session.add_system_message("System instructions.")
    session.add_user_message("Refactor auth module and keep tests green.")
    tc = ToolCallRecord(id="c1", name="Read", arguments='{"file_path": "src/auth.py"}')
    session.add_assistant_message("Reading file.", tool_calls=(tc,))
    session.add_tool_message("c1", "def verify(): return True\n" + ("# pad\n" * 120))
    session.add_assistant_message("Done inspecting auth.py.")
    return session


async def _wait_for_idle(app: Any, *, timeout_seconds: float = 5.0) -> None:
    composer = app.query_one("#composer", PromptComposer)
    elapsed = 0.0
    while composer.is_busy or elapsed < 0.05:
        await asyncio.sleep(0.02)
        elapsed += 0.02
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for TUI action to finish")


class _PayloadTool:
    name = "BigRead"
    description = "Return a large payload"
    risk_tier = "read_only"
    parameters: dict[str, Any] = {"type": "object", "properties": {}}  # noqa: RUF012

    def __init__(self, payload: str) -> None:
        self._payload = payload

    async def execute(self, _args: dict[str, Any], _ctx: ToolContext) -> str:
        return self._payload


class TestCompactionPromptAndPlan:
    def test_request_includes_all_five_sections_and_optional_focus(self) -> None:
        session = _sample_session()
        without_focus = build_compaction_request(session.messages, focus=None, max_chars=10_000)
        system_text = without_focus[0]["content"]
        for section in COMPACTION_SECTIONS:
            assert section in system_text
        assert "emphasize the following" not in without_focus[1]["content"]

        with_focus = build_compaction_request(
            session.messages,
            focus="preserve modified paths",
            max_chars=10_000,
        )
        assert "preserve modified paths" in with_focus[1]["content"]

    def test_render_transcript_formats_tools_previous_summary_and_truncates(self) -> None:
        summary_msgs = build_summary_messages("Earlier goal: ship v1.")
        session = Session()
        session.add_system_message("hidden system")
        session.messages.extend(summary_msgs)
        session.add_user_message("next")
        tc = ToolCallRecord(id="t1", name="Read", arguments='{"file_path": "a.py"}')
        session.add_assistant_message(tool_calls=(tc,))
        session.add_tool_message("t1", "x" * 3_000)

        rendered = render_transcript(session.messages, max_chars=20_000)
        assert "hidden system" not in rendered
        assert "PREVIOUS COMPACTION SUMMARY" in rendered
        assert "Earlier goal: ship v1." in rendered
        assert "TOOL RESULT (Read):" in rendered
        assert "more chars omitted" in rendered

        bounded = render_transcript(session.messages, max_chars=400)
        assert TRUNCATION_MARKER in bounded
        assert len(bounded) <= 400

    def test_plan_compaction_splits_manual_auto_single_and_summary(self) -> None:
        session = _sample_session()
        session.add_user_message("Latest request.")
        session.add_assistant_message("Working.")

        manual = plan_compaction(session.messages, retain_tail=False, tail_token_limit=500)
        assert [m.role for m in manual.system] == ["system"]
        assert manual.tail == []
        assert len(manual.head) == len(session.messages) - 1

        auto = plan_compaction(session.messages, retain_tail=True, tail_token_limit=500)
        assert [m.content for m in auto.tail] == ["Latest request.", "Working."]
        assert all(m.role != "system" for m in auto.head)

        single = Session()
        single.add_system_message("sys")
        single.add_user_message("only question")
        assert plan_compaction(single.messages, retain_tail=True, tail_token_limit=500).head == []

        single_with_tools = Session()
        single_with_tools.add_system_message("sys")
        single_with_tools.add_user_message("inspect")
        single_with_tools.add_assistant_message(
            tool_calls=(ToolCallRecord(id="t1", name="Read", arguments="{}"),)
        )
        single_with_tools.add_tool_message("t1", "huge output")
        plan = plan_compaction(single_with_tools.messages, retain_tail=True, tail_token_limit=500)
        assert [m.role for m in plan.head] == ["user", "assistant", "tool"]
        assert len(plan.tail) == 1
        assert is_compaction_continuation(plan.tail[0])

        large_unanswered = _sample_session()
        large_unanswered.add_user_message("huge new request " * 200)
        unanswered_plan = plan_compaction(
            large_unanswered.messages, retain_tail=True, tail_token_limit=50
        )
        assert unanswered_plan.tail == [large_unanswered.messages[-1]]
        assert unanswered_plan.head == large_unanswered.messages[1:-1]

        summary_only = Session()
        summary_only.add_system_message("sys")
        summary_only.messages.extend(build_summary_messages("old summary"))
        summary_plan = plan_compaction(
            summary_only.messages, retain_tail=True, tail_token_limit=500
        )
        assert len(summary_plan.tail) == 1
        assert is_compaction_continuation(summary_plan.tail[0])
        assert len(summary_plan.head) == 2

        repeated = Session()
        repeated.add_system_message("sys")
        repeated.messages.extend(build_summary_messages("first summary"))
        repeated.append_message(build_continuation_message())
        repeated.add_assistant_message(
            tool_calls=(ToolCallRecord(id="t2", name="Read", arguments="{}"),)
        )
        repeated.add_tool_message("t2", "more output")
        repeated_plan = plan_compaction(repeated.messages, retain_tail=True, tail_token_limit=500)
        assert len(repeated_plan.tail) == 1
        assert is_compaction_continuation(repeated_plan.tail[0])
        assert repeated_plan.head == repeated.messages[1:]
        assert repeated_plan.tail[-1].role == "user"


class TestCompactorAndPersistence:
    def test_manual_compact_persists_raw_transcript_and_reduces_tokens(
        self, tmp_path: Path
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        session = _sample_session(tmp_path)
        raw_snapshot = [m.to_dict() for m in session.messages]
        store.save_session(session)
        client = FakeStreamClient([[make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")]])
        harness = Harness(
            config=_config_with_window(200_000),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            client=client,
            session_store=store,
        )

        result = asyncio.run(harness.compact_session(session, focus="keep auth path"))

        assert result.tokens_after < result.tokens_before
        assert result.summarized_messages == len(raw_snapshot) - 1
        assert is_compaction_summary(session.messages[1])
        assert is_compaction_ack(session.messages[2])
        assert "keep auth path" in client.requests[0]["messages"][1]["content"]

        loaded_active = store.load_session(tmp_path, session.id)
        loaded_raw = store.load_raw_messages(tmp_path, session.id)
        assert len(loaded_active.messages) == 3
        assert [m.to_dict() for m in loaded_raw] == raw_snapshot

    def test_empty_session_and_failures_leave_session_unchanged(self, tmp_path: Path) -> None:
        no_retry = RetryPolicy(max_retries=0)
        empty = Session(workspace_root=tmp_path)
        empty.add_system_message("sys")
        compactor = Compactor(
            _config_with_window(200_000), FakeStreamClient([]), retry_policy=no_retry
        )
        with pytest.raises(CompactionError, match=NOTHING_TO_COMPACT):
            asyncio.run(compactor.compact(empty))

        session = _sample_session(tmp_path)
        before = [m.to_dict() for m in session.messages]
        updated_at = session.updated_at

        failing_client = FakeStreamClient([[ConnectionError("boom secret-token-123")]])
        err_compactor = Compactor(
            _config_with_window(200_000),
            failing_client,
            retry_policy=no_retry,
            secrets=("secret-token-123",),
        )
        with pytest.raises(CompactionError) as exc_info:
            asyncio.run(err_compactor.compact(session))
        assert "secret-token-123" not in str(exc_info.value)
        assert [m.to_dict() for m in session.messages] == before
        assert session.updated_at == updated_at
        assert session.usage == TokenUsage()

        empty_reply_compactor = Compactor(
            _config_with_window(200_000),
            FakeStreamClient([[make_chunk(content="   ", finish_reason="stop")]]),
            retry_policy=no_retry,
        )
        with pytest.raises(CompactionError, match="empty summary"):
            asyncio.run(empty_reply_compactor.compact(session))
        assert [m.to_dict() for m in session.messages] == before

        def _failing_applier(_s: Session, _m: list[Message], _summary: str) -> None:
            raise OSError("disk full")

        disk_compactor = Compactor(
            _config_with_window(200_000, priced=True),
            FakeStreamClient(
                [
                    [
                        make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop"),
                        make_chunk(usage=make_usage(400, 100)),
                    ]
                ]
            ),
            applier=_failing_applier,
            retry_policy=no_retry,
        )
        with pytest.raises(CompactionError, match="disk full"):
            asyncio.run(disk_compactor.compact(session))
        assert [m.to_dict() for m in session.messages] == before
        assert session.updated_at == updated_at
        assert session.usage == TokenUsage()
        assert session.turn_usage == []
        assert session.model_usage == {}
        assert session.model_turns == {}

    def test_retry_stream_options_fallback_and_usage_accounting(self, tmp_path: Path) -> None:
        session = _sample_session(tmp_path)
        request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
        response = httpx2.Response(
            400,
            request=request,
            json={"error": {"message": "Unknown parameter: stream_options.include_usage"}},
        )
        rejection = BadRequestError(
            "Unknown parameter: stream_options.include_usage",
            response=response,
            body={"error": {"message": "Unknown parameter: stream_options.include_usage"}},
        )
        client = FakeStreamClient(
            [
                [ConnectionError("transient blip")],
                [
                    make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop"),
                    make_chunk(usage=make_usage(500, 80)),
                ],
            ]
        )
        compactor = Compactor(
            _config_with_window(200_000, priced=True),
            client,
            retry_policy=RetryPolicy(max_retries=1, base_delay=0.0, sleep=_noop_sleep),
        )
        result = asyncio.run(compactor.compact(session))
        assert result.usage is not None
        assert result.usage.input_tokens == 500
        assert result.usage.output_tokens == 80
        assert result.usage.estimated_cost is not None
        assert session.usage == result.usage
        assert "openrouter:test-model" in session.model_usage
        assert "stream_options" in client.requests[0]
        assert len(client.requests) == 2

        class _RejectingClient:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []
                self.chat = type(
                    "_Chat", (), {"completions": type("_Comp", (), {"create": self._create})()}
                )()

            async def _create(self, **kwargs: Any) -> Any:
                self.calls.append(kwargs)
                if len(self.calls) == 1:
                    raise rejection

                async def _gen() -> Any:
                    yield make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")

                return _gen()

        rejecting = _RejectingClient()
        fallback_compactor = Compactor(
            _config_with_window(200_000, priced=True),
            rejecting,
            retry_policy=RetryPolicy(max_retries=0),
        )
        fallback_session = _sample_session(tmp_path)
        fallback_result = asyncio.run(fallback_compactor.compact(fallback_session))
        assert "stream_options" in rejecting.calls[0]
        assert "stream_options" not in rejecting.calls[1]
        assert fallback_result.usage is not None
        assert fallback_result.usage.input_tokens > 0
        assert fallback_result.usage.estimated_cost is not None

    def test_record_compaction_keeps_memory_synced_if_index_update_fails(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        session = _sample_session(tmp_path)
        store.save_session(session)
        compacted = [session.messages[0], *build_summary_messages(_STRUCTURED_SUMMARY)]

        with (
            patch.object(store, "_upsert_index", side_effect=OSError("index locked")),
            caplog.at_level(logging.WARNING, logger="the_harness"),
        ):
            summary = store.record_compaction(session, compacted, summary=_STRUCTURED_SUMMARY)

        assert summary.id == session.id
        assert len(session.messages) == 3
        assert len(store.load_session(tmp_path, session.id).messages) == 3
        assert any("failed to update index" in rec.getMessage() for rec in caplog.records)


class TestAutoCompactionInAgentLoop:
    def test_triggers_at_threshold_emits_events_and_invokes_applier(self, tmp_path: Path) -> None:
        session = _sample_session(tmp_path)
        session.add_user_message("Continue work.")
        # Make the session exceed 85% of a 1000-token window (850 tokens) without failing.
        session.messages[4].content = "x" * 3_200
        raw_count = len(session.messages)
        applied: list[tuple[int, str]] = []
        client = FakeStreamClient(
            [
                [make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")],
                [make_chunk(content="continued", finish_reason="stop")],
            ]
        )
        config = _config_with_window(1_000, safety_reserve=100)
        assert auto_compact_limit(ContextBudget(1_000, 100), 0.85) == 850
        loop = AgentLoop(
            config,
            ToolRegistry(),
            ToolContext(),
            client=client,
            compaction_applier=lambda s, msgs, summary: (
                applied.append((len(s.messages), summary)),
                setattr(s, "messages", msgs),
            ),
        )

        events = asyncio.run(_collect_async(loop, session))

        assert any(isinstance(e, CompactionStart) and e.trigger == "auto" for e in events)
        complete = next(e for e in events if isinstance(e, CompactionComplete))
        assert complete.trigger == "auto"
        assert complete.tokens_after < complete.tokens_before
        assert isinstance(events[-1], TurnComplete)
        assert applied
        assert applied[0][0] == raw_count
        assert any(is_compaction_summary(m) for m in session.messages)

    def test_triggers_from_observed_session_turn_usage(self, tmp_path: Path) -> None:
        session = _sample_session(tmp_path)
        session.record_usage(TokenUsage(input_tokens=900, output_tokens=50))
        client = FakeStreamClient(
            [
                [make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")],
                [make_chunk(content="ok", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            _config_with_window(1_000, safety_reserve=100),
            ToolRegistry(),
            ToolContext(),
            client=client,
        )

        async def _collect() -> list[AgentEvent]:
            return [e async for e in loop.run(session, "next")]

        events = asyncio.run(_collect())
        assert any(isinstance(e, CompactionComplete) for e in events)
        assert isinstance(events[-1], TurnComplete)

    def test_unknown_context_window_disables_auto_compaction_quietly(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        session = _sample_session()
        before = [m.to_dict() for m in session.messages]
        config = make_config(model="unlisted/model", models={})
        client = FakeStreamClient([[make_chunk(content="hi", finish_reason="stop")]])
        loop = AgentLoop(config, ToolRegistry(), ToolContext(), client=client)

        with caplog.at_level(logging.INFO, logger="the_harness"):
            events = asyncio.run(_collect_async(loop, session, "follow up"))

        assert isinstance(events[-1], TurnComplete)
        assert not any(isinstance(e, (CompactionStart, CompactionFailed)) for e in events)
        assert any("unknown context window" in rec.getMessage() for rec in caplog.records)
        assert [m.to_dict() for m in session.messages[:-2]] == before

    def test_api_failure_emits_compaction_failed_and_proceeds(self) -> None:
        session = _sample_session()
        session.record_usage(TokenUsage(input_tokens=900, output_tokens=10))
        client = FakeStreamClient(
            [
                [ConnectionError("temporary outage")],
                [make_chunk(content="still works", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            _config_with_window(1_000, safety_reserve=100),
            ToolRegistry(),
            ToolContext(),
            client=client,
            retry_policy=RetryPolicy(max_retries=0),
        )

        events = asyncio.run(_collect_async(loop, session, "next"))

        failed = next(e for e in events if isinstance(e, CompactionFailed))
        assert failed.trigger == "auto"
        assert isinstance(events[-1], TurnComplete)
        assert events[-1].content == "still works"
        assert not any(is_compaction_summary(m) for m in session.messages)

    def test_stale_turn_usage_ignored_with_retained_assistant_tail(self, tmp_path: Path) -> None:
        session = Session(workspace_root=tmp_path)
        session.add_system_message("sys")
        session.record_usage(TokenUsage(input_tokens=950, output_tokens=20))
        session.messages.extend(
            build_summary_messages(_STRUCTURED_SUMMARY, turn_usage_count=len(session.turn_usage))
        )
        session.add_user_message("latest")
        session.add_assistant_message("partial reply")

        assert has_stale_turn_usage(session)
        updates = status_updates_for_session(session)
        assert updates["context_tokens"] is not None
        assert updates["context_tokens"] < 950

        auto = AutoCompactor(
            _config_with_window(1_000, safety_reserve=100), FakeStreamClient([]), threshold=0.85
        )
        assert auto._session_observed_tokens(session) == 0

        session.record_usage(TokenUsage(input_tokens=210, output_tokens=15))
        assert not has_stale_turn_usage(session)
        assert auto._session_observed_tokens(session) == 210
        assert status_updates_for_session(session)["context_tokens"] == 210

    def test_pruning_below_threshold_skips_auto_compaction(self) -> None:
        # Stale tool output is ~500 tokens, base is ~100 tokens; after pruning total is < 850.
        payload = "Z" * 2_000
        registry = ToolRegistry([_PayloadTool(payload)])
        session = Session()
        session.add_system_message("sys")
        session.add_user_message("go")
        session.add_assistant_message(tool_calls=(ToolCallRecord("t1", "BigRead", "{}"),))
        session.add_tool_message("t1", payload)
        session.add_assistant_message("got first")
        session.add_user_message("second")
        session.add_assistant_message(tool_calls=(ToolCallRecord("t2", "BigRead", "{}"),))
        session.add_tool_message("t2", "small")
        client = FakeStreamClient([[make_chunk(content="done", finish_reason="stop")]])
        loop = AgentLoop(
            _config_with_window(700, safety_reserve=100),
            registry,
            ToolContext(),
            client=client,
        )

        events = asyncio.run(_collect_async(loop, session))

        assert isinstance(events[-1], TurnComplete)
        assert not any(isinstance(e, CompactionStart) for e in events)
        req_tools = [m for m in client.requests[0]["messages"] if m.get("role") == "tool"]
        assert req_tools[0]["content"].startswith(STALE_TOOL_STUB_PREFIX)

    def test_unprunable_overflow_triggers_auto_compaction(self, tmp_path: Path) -> None:
        # Unprunable large assistant/user history exceeds effective_limit; compaction rescues it.
        session = Session(workspace_root=tmp_path)
        session.add_system_message("sys")
        session.add_user_message("start")
        session.add_assistant_message("big summary " * 250)
        session.add_user_message("continue")
        client = FakeStreamClient(
            [
                [make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")],
                [make_chunk(content="rescued", finish_reason="stop")],
            ]
        )
        loop = AgentLoop(
            _config_with_window(600, safety_reserve=100),
            ToolRegistry(),
            ToolContext(),
            client=client,
        )

        events = asyncio.run(_collect_async(loop, session))

        assert any(isinstance(e, CompactionComplete) and e.trigger == "auto" for e in events)
        assert isinstance(events[-1], TurnComplete)
        assert events[-1].content == "rescued"
        assert not any(isinstance(e, TurnError) for e in events)

    def test_headless_serializes_and_renders_compaction_events(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        start = CompactionStart(2, "auto", 900, 1000)
        done = CompactionComplete(2, "auto", 900, 300, 5)
        failed = CompactionFailed(2, "auto", "boom")

        assert serialize_event(start)["type"] == "CompactionStart"
        assert serialize_event(done)["tokens_after"] == 300
        assert serialize_event(failed)["message"] == "boom"

        renderer = CliEventRenderer(stream_text=True, verbose=True)
        renderer.handle(done)
        renderer.handle(failed)
        err = capsys.readouterr().err
        assert "[compacted] 5 message(s)" in err
        assert "[compaction failed] boom" in err


class TestTuiCompaction:
    def test_autocomplete_and_parse_builtin_command(self) -> None:
        assert any(cmd.name == "compact" for cmd in BUILTIN_SLASH_COMMANDS)
        matches = filter_slash_commands("comp", BUILTIN_SLASH_COMMANDS)
        assert [cmd.token for cmd in matches] == ["/compact"]
        assert parse_builtin_command("/compact") == ("compact", "")
        assert parse_builtin_command("/compact preserve modified paths") == (
            "compact",
            "preserve modified paths",
        )

    def test_manual_compact_command_updates_transcript_status_and_raw_store(
        self, tmp_path: Path
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        client = FakeStreamClient(
            [
                [
                    make_chunk(content="Initial reply " * 40, finish_reason="stop"),
                    make_chunk(usage=make_usage(1_200, 120)),
                ],
                [make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")],
                [make_chunk(content="Follow-up reply", finish_reason="stop")],
            ]
        )
        harness = Harness(
            config=_config_with_window(200_000),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            client=client,
            session_store=store,
        )
        app = make_app(tmp_path, client)
        app._harness = harness

        async def _run() -> None:
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("inspect auth module"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert app.session is not None
                tokens_before = app.status_snapshot.context_tokens
                raw_len = len(app.session.messages)

                composer.post_message(PromptComposer.Submitted("/compact preserve modified paths"))
                await _wait_for_idle(app)
                await pilot.pause()

                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any(
                    "Compacting conversation (focus: preserve modified paths)" in t for t in notices
                )
                assert any("Compacted conversation:" in t for t in notices)
                assert app.status_snapshot.context_tokens < tokens_before
                assert "preserve modified paths" in client.requests[1]["messages"][1]["content"]
                assert len(store.load_raw_messages(tmp_path, app.session.id)) == raw_len

                composer.post_message(PromptComposer.Submitted("what next?"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert any(is_compaction_summary(m) for m in app.session.messages)

        asyncio.run(_run())

    def test_manual_compact_empty_and_failure_notices(self, tmp_path: Path) -> None:
        client = FakeStreamClient(
            [
                [make_chunk(content="hi", finish_reason="stop")],
                [ConnectionError("upstream down")],
            ]
        )
        app = make_app(tmp_path, client)
        app._harness = Harness(
            config=make_config(),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            client=client,
            retry_policy=RetryPolicy(max_retries=0),
        )

        async def _run() -> None:
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("/compact"))
                await _wait_for_idle(app)
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any(NOTHING_TO_COMPACT in t for t in notices)

                composer.post_message(PromptComposer.Submitted("hello"))
                await _wait_for_idle(app)
                await pilot.pause()
                assert app.session is not None
                before = [m.to_dict() for m in app.session.messages]

                composer.post_message(PromptComposer.Submitted("/compact"))
                await _wait_for_idle(app)
                await pilot.pause()
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("Compaction failed" in t for t in notices)
                assert [m.to_dict() for m in app.session.messages] == before

        asyncio.run(_run())

    def test_tui_handles_auto_compaction_events(self, tmp_path: Path) -> None:
        session = _sample_session(tmp_path)
        session.record_usage(TokenUsage(input_tokens=900, output_tokens=20))
        client = FakeStreamClient(
            [
                [make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")],
                [
                    make_chunk(content="continued", finish_reason="stop"),
                    make_chunk(usage=make_usage(180, 10)),
                ],
            ]
        )
        harness = Harness(
            config=_config_with_window(1_000, safety_reserve=100),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            client=client,
            session_store=SessionStore(tmp_path / "sessions"),
        )
        app = make_app(tmp_path, client)
        app._harness = harness
        app._session = session

        async def _run() -> None:
            async with app.run_test() as pilot:
                await pilot.pause()
                composer = app.query_one("#composer", PromptComposer)
                composer.post_message(PromptComposer.Submitted("keep going"))
                await _wait_for_idle(app)
                await pilot.pause()

                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert any("auto-compacting" in t for t in notices)
                assert any("Auto-compacted conversation:" in t for t in notices)
                assert app.status_snapshot.context_tokens == 180

        asyncio.run(_run())

    def test_hydration_and_status_for_compacted_session(self, tmp_path: Path) -> None:
        session = Session(workspace_root=tmp_path)
        session.add_system_message("sys")
        session.messages.extend(build_summary_messages(_STRUCTURED_SUMMARY))
        session.record_usage(TokenUsage(input_tokens=50_000, output_tokens=500))
        updates = status_updates_for_session(session)
        assert updates["context_tokens"] is not None
        assert updates["context_tokens"] < 50_000

        app = make_app(tmp_path, FakeStreamClient([]))

        async def _run() -> None:
            async with app.run_test() as pilot:
                await pilot.pause()
                transcript = app.query_one("#transcript", TranscriptView)
                await hydrate_transcript(transcript, session)
                notices = [str(n.render()) for n in app.query(TranscriptNotice)]
                assert COMPACTED_HISTORY_NOTICE in notices
                assert app.query_one("#status-bar", StatusBar) is not None

        asyncio.run(_run())

    def test_run_manual_compaction_skips_ui_updates_when_unmounted(self, tmp_path: Path) -> None:
        session = _sample_session(tmp_path)
        client = FakeStreamClient([[make_chunk(content=_STRUCTURED_SUMMARY, finish_reason="stop")]])
        harness = Harness(
            config=_config_with_window(200_000),
            workspace_root=tmp_path,
            registry=ToolRegistry(),
            client=client,
            session_store=SessionStore(tmp_path / "sessions"),
        )
        mounted = True

        class _FakeTranscript:
            def __init__(self) -> None:
                self.notices: list[str] = []

            async def mount(self, widget: TranscriptNotice) -> None:
                nonlocal mounted
                self.notices.append(str(widget.render()))
                mounted = False

            def follow_if_enabled(self, *, force: bool = False) -> None:
                _ = force

        class _FakeStatusBar:
            def __init__(self) -> None:
                self.snapshot = type("_Snap", (), {"context_window": 200_000})()
                self.updates: list[dict[str, object]] = []

            def update_fields(self, **kwargs: object) -> None:
                self.updates.append(kwargs)

        transcript = _FakeTranscript()
        status_bar = _FakeStatusBar()
        asyncio.run(
            run_manual_compaction(
                harness,
                session,
                None,
                transcript=transcript,  # type: ignore[arg-type]
                status_bar=status_bar,  # type: ignore[arg-type]
                is_mounted=lambda: mounted,
            )
        )
        assert len(transcript.notices) == 1
        assert status_bar.updates == []


async def _collect_async(
    loop: AgentLoop,
    session: Session,
    prompt: str | None = None,
) -> list[AgentEvent]:
    return [event async for event in loop.run(session, prompt)]
