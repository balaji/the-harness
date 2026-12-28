import json
import logging
from pathlib import Path

import pytest

from the_harness.session import (
    Message,
    Session,
    SessionStorageError,
    SessionStore,
    TokenUsage,
    ToolCallRecord,
    canonical_workspace_root,
    default_sessions_dir,
    to_openai_messages,
    workspace_key,
)


class TestSessionModels:
    def test_append_helpers_and_usage_accumulation(self) -> None:
        session = Session(id="sess-1", workspace_root=Path("/tmp/work"))
        sys_msg = session.add_system_message("base system", timestamp="2026-01-01T00:00:00+00:00")
        user_msg = session.add_user_message("hello", timestamp="2026-01-01T00:00:01+00:00")
        asst_msg = session.add_assistant_message(
            "hi there",
            reasoning="greet concisely",
            timestamp="2026-01-01T00:00:02+00:00",
        )
        tool_msg = session.add_tool_message(
            "call_1",
            "ok",
            timestamp="2026-01-01T00:00:03+00:00",
        )

        assert session.messages == [sys_msg, user_msg, asst_msg, tool_msg]
        assert session.updated_at == "2026-01-01T00:00:03+00:00"

        session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.01)
        )
        session.record_usage(
            TokenUsage(input_tokens=50, output_tokens=30, cached_tokens=5, estimated_cost=0.02)
        )
        assert session.usage == TokenUsage(
            input_tokens=150,
            output_tokens=50,
            cached_tokens=15,
            estimated_cost=pytest.approx(0.03),
        )
        assert session.turn_usage == [
            TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.01),
            TokenUsage(input_tokens=50, output_tokens=30, cached_tokens=5, estimated_cost=0.02),
        ]

    def test_unpriced_and_mixed_usage_accumulation(self) -> None:
        session = Session()
        first = TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=0, estimated_cost=None)
        session.record_usage(first)
        assert session.usage == first
        assert session.turn_usage == [first]

        second = TokenUsage(input_tokens=50, output_tokens=10, cached_tokens=0, estimated_cost=0.01)
        session.record_usage(second)
        assert session.usage == TokenUsage(
            input_tokens=150,
            output_tokens=30,
            cached_tokens=0,
            estimated_cost=None,
        )
        assert session.turn_usage == [first, second]

        priced_session = Session()
        priced_first = TokenUsage(input_tokens=50, output_tokens=10, estimated_cost=0.01)
        priced_session.record_usage(priced_first)
        priced_session.record_usage(
            TokenUsage(input_tokens=25, output_tokens=5, estimated_cost=None)
        )
        assert priced_session.usage.estimated_cost is None

    def test_round_trip_with_turn_usage_and_none_cost(self) -> None:
        session = Session(
            id="sess-unpriced",
            workspace_root=Path("/tmp/project"),
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )
        session.record_usage(TokenUsage(input_tokens=10, output_tokens=5, estimated_cost=None))
        restored = Session.from_dict(json.loads(json.dumps(session.to_dict())))
        assert restored.usage == session.usage
        assert restored.turn_usage == session.turn_usage
        assert restored.usage.estimated_cost is None

        legacy_dict = session.to_dict()
        legacy_dict.pop("turn_usage")
        legacy_dict.pop("model_usage")
        legacy_dict.pop("model_turns")
        restored_legacy = Session.from_dict(legacy_dict)
        assert restored_legacy.turn_usage == []
        assert restored_legacy.model_usage == {}
        assert restored_legacy.model_turns == {}

    def test_model_usage_accumulation_and_round_trip(self) -> None:
        session = Session(
            id="sess-models",
            workspace_root=Path("/tmp/project"),
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )
        session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.01),
            model_key="openrouter:anthropic/claude-haiku-4.5",
        )
        session.record_usage(
            TokenUsage(input_tokens=50, output_tokens=10, estimated_cost=0.02),
            model_key="openrouter:anthropic/claude-haiku-4.5",
        )
        session.record_usage(
            TokenUsage(input_tokens=200, output_tokens=40, estimated_cost=None),
            model_key="openai:unlisted",
        )
        assert session.model_turns == {
            "openrouter:anthropic/claude-haiku-4.5": 2,
            "openai:unlisted": 1,
        }
        assert session.model_usage["openrouter:anthropic/claude-haiku-4.5"] == TokenUsage(
            input_tokens=150,
            output_tokens=30,
            cached_tokens=10,
            estimated_cost=pytest.approx(0.03),
        )
        restored = Session.from_dict(json.loads(json.dumps(session.to_dict())))
        assert restored.model_usage == session.model_usage
        assert restored.model_turns == session.model_turns

    def test_lossless_json_round_trip(self) -> None:
        session = Session(
            id="sess-roundtrip",
            workspace_root=Path("/tmp/project"),
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            usage=TokenUsage(
                input_tokens=250,
                output_tokens=75,
                cached_tokens=40,
                estimated_cost=0.0042,
            ),
        )
        session.add_system_message("System prompt", timestamp="2026-01-01T00:00:01+00:00")
        session.add_user_message("Inspect repo", timestamp="2026-01-01T00:00:02+00:00")
        session.add_assistant_message(
            None,
            reasoning="Let's read the file and check status.",
            tool_calls=(
                ToolCallRecord(id="tc_1", name="Read", arguments='{"file_path": "a.py"}'),
                ToolCallRecord(id="tc_2", name="Bash", arguments='{"command": "git status"}'),
            ),
            timestamp="2026-01-01T00:00:03+00:00",
            provider_extras={
                "reasoning_content": "Let's read the file and check status.",
                "reasoning_details": [{"type": "thinking", "text": "step 1"}],
            },
        )
        session.add_tool_message("tc_1", "print(1)", timestamp="2026-01-01T00:00:04+00:00")
        session.add_tool_message("tc_2", "clean", timestamp="2026-01-01T00:00:05+00:00")

        serialized = session.to_dict()
        assert Session.from_dict(serialized) == session

        via_json = json.loads(json.dumps(serialized))
        assert Session.from_dict(via_json) == session

    def test_from_dict_rejects_invalid_role(self) -> None:
        with pytest.raises(ValueError, match="Invalid message role"):
            Message.from_dict({"role": "developer", "content": "nope"})

    def test_provider_extras_are_copied(self) -> None:
        extras = {"reasoning_details": [{"step": 1}]}
        session = Session()
        msg = session.add_assistant_message("done", provider_extras=extras)
        extras["reasoning_details"].append({"step": 2})

        assert msg.provider_extras == {"reasoning_details": [{"step": 1}]}

        projected = to_openai_messages(session)
        projected[0]["reasoning_details"].append({"step": 3})  # type: ignore[typeddict-item]
        assert msg.provider_extras == {"reasoning_details": [{"step": 1}]}


class TestOpenAIProjection:
    def test_text_turns_projection(self) -> None:
        messages = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
            Message(role="assistant", content=None),
        ]

        projected = to_openai_messages(messages)

        assert projected == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "assistant", "content": ""},
        ]

    def test_merges_leading_and_mid_conversation_system_messages(self) -> None:
        session = Session()
        session.add_system_message("First system rule.")
        session.add_system_message("")
        session.add_system_message("Skills catalog.")
        session.add_user_message("hi")
        session.add_system_message("Late instruction.")
        session.add_assistant_message("ok")

        projected = to_openai_messages(session)

        assert [m["role"] for m in projected] == ["system", "user", "assistant"]
        assert projected[0]["content"] == (
            "First system rule.\n\nSkills catalog.\n\nLate instruction."
        )

    def test_multi_tool_turn_normalizes_none_content(self) -> None:
        session = Session()
        session.add_user_message("check files")
        session.add_assistant_message(
            None,
            tool_calls=(
                ToolCallRecord(id="call_1", name="Read", arguments='{"file_path": "x.py"}'),
                ToolCallRecord(id="call_2", name="Bash", arguments='{"command": "ls"}'),
            ),
        )
        session.add_tool_message("call_1", "x = 1")
        session.add_tool_message("call_2", "x.py")

        projected = to_openai_messages(session)

        assert projected[1] == {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "x.py"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
                },
            ],
        }
        assert projected[2] == {"role": "tool", "tool_call_id": "call_1", "content": "x = 1"}
        assert projected[3] == {"role": "tool", "tool_call_id": "call_2", "content": "x.py"}

    def test_preserves_reasoning_and_provider_extras_on_round_trip(self) -> None:
        session = Session()
        session.add_assistant_message(
            None,
            reasoning="need to inspect foo",
            tool_calls=(ToolCallRecord(id="c1", name="Read", arguments='{"file_path": "foo"}'),),
            provider_extras={
                "reasoning_details": [{"type": "summary", "text": "inspect"}],
                "refusal": None,
                "role": "ignored_override",
                "content": "ignored_override",
                "tool_calls": [],
            },
        )

        projected = to_openai_messages(session)

        assert len(projected) == 1
        msg = projected[0]
        assert msg["role"] == "assistant"
        assert msg["content"] is None
        assert msg["tool_calls"][0]["id"] == "c1"  # type: ignore[typeddict-item]
        assert msg["reasoning_content"] == "need to inspect foo"  # type: ignore[typeddict-item]
        assert msg["reasoning_details"] == [  # type: ignore[typeddict-item]
            {"type": "summary", "text": "inspect"}
        ]
        assert "refusal" in msg
        assert msg["refusal"] is None  # type: ignore[typeddict-item]

    def test_preserves_tool_call_provider_extras_on_round_trip(self) -> None:
        session = Session()
        session.add_assistant_message(
            None,
            tool_calls=(
                ToolCallRecord(
                    id="c1",
                    name="Read",
                    arguments='{"file_path": "README.md"}',
                    provider_extras={
                        "extra_content": {"google": {"thought_signature": "sig-123"}},
                        "id": "ignored_override",
                    },
                ),
            ),
        )

        restored = Session.from_dict(session.to_dict())
        projected = to_openai_messages(restored)

        tc = projected[0]["tool_calls"][0]  # type: ignore[typeddict-item]
        assert tc["id"] == "c1"
        assert tc["extra_content"] == {"google": {"thought_signature": "sig-123"}}


class TestSessionStorage:
    def test_default_sessions_dir(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        assert default_sessions_dir() == tmp_path / ".local" / "share" / "the-harness" / "sessions"

    def test_workspace_keying_symlinks_and_collision_safety(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        real_ws = tmp_path / "workspace"
        real_ws.mkdir()
        link_ws = tmp_path / "workspace-link"
        link_ws.symlink_to(real_ws)

        assert canonical_workspace_root(link_ws) == real_ws.resolve()
        assert workspace_key(link_ws) == workspace_key(real_ws)
        assert store.workspace_dir(link_ws) == store.workspace_dir(real_ws)

        ws_a = tmp_path / "a_b" / "c"
        ws_b = tmp_path / "a" / "b_c"
        ws_c = tmp_path / "a-b" / "c"
        ws_d = tmp_path / "a" / "b-c"
        keys = {workspace_key(path) for path in (ws_a, ws_b, ws_c, ws_d)}
        assert len(keys) == 4

        session = Session(id="s-link", workspace_root=link_ws)
        session.add_user_message("hello from symlink")
        store.save_session(session)

        assert [s.id for s in store.list_sessions(real_ws)] == ["s-link"]
        assert store.load_session(real_ws, "s-link").workspace_root == real_ws.resolve()
        assert store.list_sessions(ws_a) == []

    @pytest.mark.parametrize(
        "bad_id",
        ["", ".", "..", "../escape", "a/b", ".hidden"],
    )
    def test_rejects_invalid_session_ids(self, tmp_path: Path, bad_id: str) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        with pytest.raises(ValueError, match="Invalid session id"):
            store.session_path(ws, bad_id)
        with pytest.raises(ValueError, match="Invalid session id"):
            store.save_session(Session(id=bad_id, workspace_root=ws))

    def test_full_round_trip_fidelity_and_incremental_saves(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "project"
        ws.mkdir()

        session = Session(
            id="s-full",
            workspace_root=ws,
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )
        session.add_system_message("sys rules", timestamp="2026-01-01T00:00:01+00:00")
        session.add_user_message("  Inspect\n  repo  ", timestamp="2026-01-01T00:00:02+00:00")
        store.save_session(session)

        session.add_assistant_message(
            None,
            reasoning="check files",
            tool_calls=(
                ToolCallRecord(
                    id="tc_1",
                    name="Read",
                    arguments='{"file_path": "a.py"}',
                    provider_extras={"extra_content": {"google": {"sig": "abc"}}},
                ),
            ),
            timestamp="2026-01-01T00:00:03+00:00",
            provider_extras={
                "reasoning_content": "check files",
                "reasoning_details": [{"type": "thinking", "text": "step 1"}],
            },
        )
        session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.01)
        )
        store.save_session(session)

        session.add_tool_message("tc_1", "print(1)", timestamp="2026-01-01T00:00:04+00:00")
        store.save_session(session)

        session.messages[-1].content = "print(1)\n\n<new-diagnostics>ok</new-diagnostics>"
        session.add_assistant_message("All good.", timestamp="2026-01-01T00:00:05+00:00")
        session.record_usage(
            TokenUsage(input_tokens=50, output_tokens=10, cached_tokens=5, estimated_cost=None)
        )
        store.save_session(session)

        loaded = store.load_session(ws, "s-full")
        assert loaded.id == session.id
        assert loaded.workspace_root == ws.resolve()
        assert loaded.created_at == session.created_at
        assert loaded.updated_at == session.updated_at
        assert loaded.messages == session.messages
        assert loaded.usage == session.usage
        assert loaded.usage.estimated_cost is None
        assert loaded.turn_usage == session.turn_usage

        transcript_lines = store.session_path(ws, "s-full").read_text(encoding="utf-8").splitlines()
        record_types = [json.loads(line)["type"] for line in transcript_lines]
        assert "session_meta" in record_types
        assert "message_update" in record_types
        assert record_types.count("usage") == 2

    def test_prepopulated_usage_without_turn_usage_round_trips(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "project"
        session = Session(
            id="s-usage-only",
            workspace_root=ws,
            usage=TokenUsage(input_tokens=42, output_tokens=8, cached_tokens=4, estimated_cost=0.5),
            model_usage={
                "openrouter:model-a": TokenUsage(
                    input_tokens=42, output_tokens=8, cached_tokens=4, estimated_cost=0.5
                )
            },
            model_turns={"openrouter:model-a": 1},
        )
        session.add_user_message("hi")
        store.save_session(session)

        loaded = store.load_session(ws, "s-usage-only")
        assert loaded.usage == session.usage
        assert loaded.turn_usage == []
        assert loaded.model_usage == session.model_usage
        assert loaded.model_turns == session.model_turns

    def test_model_usage_and_turns_round_trip_and_recover_after_crash(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "project"
        session = Session(id="s-model-stats", workspace_root=ws)
        session.add_user_message("turn one", timestamp="2026-01-01T00:00:01+00:00")
        session.record_usage(
            TokenUsage(input_tokens=100, output_tokens=20, cached_tokens=10, estimated_cost=0.01),
            model_key="openrouter:model-a",
        )
        store.save_session(session)

        session.add_user_message("turn two", timestamp="2026-01-01T00:00:02+00:00")
        session.record_usage(
            TokenUsage(input_tokens=50, output_tokens=10, estimated_cost=None),
            model_key="openai:model-b",
        )
        store.save_session(session)

        path = store.session_path(ws, "s-model-stats")
        with path.open("ab") as handle:
            handle.write(b'{"type":"usage","usage":{"in')

        loaded = store.load_session(ws, "s-model-stats")
        assert loaded.model_usage == session.model_usage
        assert loaded.model_turns == {"openrouter:model-a": 1, "openai:model-b": 1}
        assert loaded.usage == session.usage
        assert loaded.turn_usage == session.turn_usage

    def test_list_sessions_uses_fast_index_and_orders_by_recency(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        ws.mkdir()

        older = Session(
            id="s-older",
            workspace_root=ws,
            created_at="2026-01-01T10:00:00+00:00",
            updated_at="2026-01-01T10:00:00+00:00",
        )
        older.add_user_message("First older prompt", timestamp="2026-01-01T10:00:00+00:00")
        older.add_assistant_message("reply", timestamp="2026-01-01T10:00:05+00:00")
        older.record_usage(TokenUsage(input_tokens=10, output_tokens=5, estimated_cost=0.01))
        older.updated_at = "2026-01-01T10:00:05+00:00"

        newer = Session(
            id="s-newer",
            workspace_root=ws,
            created_at="2026-01-01T09:00:00+00:00",
            updated_at="2026-01-01T09:00:00+00:00",
        )
        long_prompt = "   ".join(["word"] * 50)
        newer.add_user_message(long_prompt, timestamp="2026-01-01T09:00:00+00:00")
        newer.add_assistant_message("r1", timestamp="2026-01-01T11:00:00+00:00")
        newer.record_usage(TokenUsage(input_tokens=20, output_tokens=10, estimated_cost=0.02))
        newer.updated_at = "2026-01-01T12:00:00+01:00"

        store.save_session(older)
        store.save_session(newer)

        def _forbid_replay(path: Path) -> None:
            raise AssertionError(f"Unexpected transcript replay for {path}")

        monkeypatch.setattr("the_harness.session.storage.replay_transcript", _forbid_replay)
        summaries = store.list_sessions(ws)
        assert [s.id for s in summaries] == ["s-newer", "s-older"]
        assert summaries[0].workspace_root == ws.resolve()
        assert summaries[0].title.endswith("...")
        assert len(summaries[0].title) <= 120
        assert summaries[0].turn_count == 1
        assert summaries[0].usage.input_tokens == 20
        assert summaries[0].estimated_cost == pytest.approx(0.02)
        assert summaries[1].title == "First older prompt"
        assert store.get_summary(ws, "s-older") == summaries[1]
        assert store.get_summary(ws, "missing") is None

        assert store.delete_session(ws, "s-older") is True
        assert store.delete_session(ws, "s-older") is False
        assert [s.id for s in store.list_sessions(ws)] == ["s-newer"]

    def test_pre_compaction_transcript_retention(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        session = Session(id="s-compact", workspace_root=ws)
        sys_msg = session.add_system_message("sys", timestamp="2026-01-01T00:00:01+00:00")
        u1 = session.add_user_message("original goal", timestamp="2026-01-01T00:00:02+00:00")
        a1 = session.add_assistant_message("step one", timestamp="2026-01-01T00:00:03+00:00")
        u2 = session.add_user_message("follow up", timestamp="2026-01-01T00:00:04+00:00")
        a2 = session.add_assistant_message("step two", timestamp="2026-01-01T00:00:05+00:00")
        store.save_session(session)

        summary_msg = Message(
            role="user",
            content="Summary of earlier turns",
            timestamp="2026-01-01T00:00:06+00:00",
        )
        store.record_compaction(session, [sys_msg, summary_msg], summary="condensed")

        u3 = session.add_user_message("post compact ask", timestamp="2026-01-01T00:00:07+00:00")
        a3 = session.add_assistant_message(
            "post compact reply", timestamp="2026-01-01T00:00:08+00:00"
        )
        store.save_session(session)

        loaded = store.load_session(ws, "s-compact")
        assert loaded.messages == [sys_msg, summary_msg, u3, a3]

        raw = store.load_raw_messages(ws, "s-compact")
        assert raw == [sys_msg, u1, a1, u2, a2, u3, a3]

        summary = store.get_summary(ws, "s-compact")
        assert summary is not None
        assert summary.title == "original goal"
        assert summary.turn_count == 3

        replaced_msg = Message(
            role="user",
            content="Second compaction",
            timestamp="2026-01-01T00:00:09+00:00",
        )
        session.messages = [sys_msg, replaced_msg]
        session.updated_at = "2026-01-01T00:00:09+00:00"
        store.save_session(session)
        assert store.load_session(ws, "s-compact").messages == [sys_msg, replaced_msg]
        assert store.load_raw_messages(ws, "s-compact") == [sys_msg, u1, a1, u2, a2, u3, a3]

    def test_recovers_from_truncated_trailing_write_and_repairs_on_append(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        session = Session(id="s-crash", workspace_root=ws)
        session.add_user_message("first", timestamp="2026-01-01T00:00:01+00:00")
        session.add_assistant_message("reply", timestamp="2026-01-01T00:00:02+00:00")
        store.save_session(session)

        path = store.session_path(ws, "s-crash")
        with path.open("ab") as handle:
            handle.write(b'{"type":"message","message":{"role":"user","con')

        with caplog.at_level(logging.WARNING, logger="the_harness.session.transcript"):
            recovered = store.load_session(ws, "s-crash")
        assert [m.content for m in recovered.messages] == ["first", "reply"]
        assert "Ignoring truncated trailing record" in caplog.text

        recovered.add_user_message("after crash", timestamp="2026-01-01T00:00:03+00:00")
        store.save_session(recovered)
        reloaded = store.load_session(ws, "s-crash")
        assert [m.content for m in reloaded.messages] == ["first", "reply", "after crash"]

        with path.open("ab") as handle:
            handle.write(b"\xff\xfe\xfd")
        assert [m.content for m in store.load_session(ws, "s-crash").messages] == [
            "first",
            "reply",
            "after crash",
        ]

    def test_rebuilds_missing_or_corrupt_index_and_skips_broken_transcript(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        session = Session(id="s-valid", workspace_root=ws)
        session.add_user_message("keep me", timestamp="2026-01-01T00:00:01+00:00")
        store.save_session(session)

        broken = store.workspace_dir(ws) / "broken.jsonl"
        broken.write_text('{"type":"message"}\n', encoding="utf-8")

        index_file = store.index_path(ws)
        index_file.unlink()
        with caplog.at_level(logging.WARNING, logger="the_harness.session"):
            summaries = store.list_sessions(ws)
        assert [s.id for s in summaries] == ["s-valid"]
        assert index_file.exists()
        assert "Skipping unreadable session transcript" in caplog.text

        index_file.write_text("{not valid json", encoding="utf-8")
        summaries = store.list_sessions(ws)
        assert [s.id for s in summaries] == ["s-valid"]

    def test_interior_corruption_raises_storage_error(self, tmp_path: Path) -> None:
        store = SessionStore(tmp_path / "sessions")
        ws = tmp_path / "ws"
        session = Session(id="s-corrupt-mid", workspace_root=ws)
        session.add_user_message("ok", timestamp="2026-01-01T00:00:01+00:00")
        store.save_session(session)

        path = store.session_path(ws, "s-corrupt-mid")
        with path.open("ab") as handle:
            handle.write(b"{broken-interior-json\n")
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "message": Message(role="assistant", content="later").to_dict(),
                    }
                ).encode("utf-8")
                + b"\n"
            )

        with pytest.raises(SessionStorageError, match="Corrupted record"):
            store.load_session(ws, "s-corrupt-mid")
