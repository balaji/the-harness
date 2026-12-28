import json
from pathlib import Path

import pytest

from the_harness.session import (
    Message,
    Session,
    TokenUsage,
    ToolCallRecord,
    to_openai_messages,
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
