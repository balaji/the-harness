from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
from openai import BadRequestError

from the_harness.config import ProviderProfile, load_config
from the_harness.runtime import AgentLoop, ContextBudget, TurnComplete, prepare_request_messages
from the_harness.runtime.prompt_cache import (
    CACHE_CONTROL_EPHEMERAL,
    is_cache_control_rejection,
    messages_have_cache_control,
    resolve_prompt_cache_control,
    strip_cache_control,
)
from the_harness.session import (
    ImageBlock,
    Message,
    Session,
    TextBlock,
    ToolCallRecord,
    apply_cache_control,
    to_openai_messages,
)
from the_harness.tools import ToolContext, ToolRegistry


def _async_stream(chunks: list[Any]) -> Any:
    async def _gen() -> Any:
        for chunk in chunks:
            yield chunk

    return _gen()


def _text_chunk(text: str, *, finish_reason: str = "stop") -> Any:
    delta = SimpleNamespace(content=text, tool_calls=None, refusal=None, model_extra=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=None,
    )


def _bad_request(message: str) -> BadRequestError:
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx2.Response(400, request=request, json={"error": {"message": message}})
    return BadRequestError(message, response=response, body={"error": {"message": message}})


def _config(
    *,
    provider: str = "openrouter",
    model: str = "anthropic/claude-haiku-4.5",
    base_url: str | None = None,
):
    env = {
        "OPENROUTER_API_KEY": "test-key",
        "OPENAI_API_KEY": "test-key",
        "GEMINI_API_KEY": "test-key",
    }
    cfg = load_config(
        env=env,
        user_config_path=Path("/nonexistent/user.toml"),
        project_config_path=Path("/nonexistent/project.toml"),
        cli_overrides={"provider": provider, "model": model},
    )
    if base_url is not None:
        return replace(cfg, base_url=base_url)
    return cfg


class _RecordingCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _async_stream(outcome)


class _RecordingClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.completions = _RecordingCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def _run_turn(loop: AgentLoop, session: Session, prompt: str) -> list[Any]:
    async def _run() -> list[Any]:
        return [event async for event in loop.run(session, prompt)]

    return asyncio.run(_run())


class TestResolvePromptCacheControl:
    def test_openrouter_anthropic_enabled(self) -> None:
        cfg = _config(provider="openrouter", model="anthropic/claude-sonnet-4")
        assert resolve_prompt_cache_control(cfg) == {"type": "ephemeral"}

    def test_openrouter_non_anthropic_omitted(self) -> None:
        cfg = _config(provider="openrouter", model="openai/gpt-4o")
        assert resolve_prompt_cache_control(cfg) is None

    def test_direct_anthropic_enabled(self) -> None:
        cfg = _config(
            provider="openrouter",
            model="claude-3-5-sonnet",
            base_url="https://api.anthropic.com/v1",
        )
        assert resolve_prompt_cache_control(cfg) == {"type": "ephemeral"}

    def test_unsupported_providers_omitted(self) -> None:
        for provider, model in (
            ("openai", "gpt-4o"),
            ("google", "gemini-2.5-pro"),
            ("ollama", "qwen3:8b"),
        ):
            assert resolve_prompt_cache_control(_config(provider=provider, model=model)) is None

    def test_cli_backend_omitted(self) -> None:
        base = _config(provider="openrouter", model="anthropic/claude-sonnet-4")
        cli_profile = ProviderProfile(name="agy", transport="agy_acp")
        cfg = replace(base, provider="agy", providers={**base.providers, "agy": cli_profile})
        assert resolve_prompt_cache_control(cfg) is None


class TestCacheControlProjection:
    def test_single_turn_marks_only_leading_system_message(self) -> None:
        session = Session()
        session.append_message(Message(role="system", content="static prefix\n\ndynamic"))
        session.add_user_message("hello")

        projected = to_openai_messages(session, cache_control=CACHE_CONTROL_EPHEMERAL)

        assert projected[0] == {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "static prefix\n\ndynamic",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        assert projected[1] == {"role": "user", "content": "hello"}
        assert session.messages[0].content == "static prefix\n\ndynamic"
        assert session.messages[1].content == "hello"

    def test_multi_turn_marks_system_and_last_stable_history_message(self) -> None:
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        session.add_user_message("turn 1")
        session.append_message(Message(role="assistant", content="reply 1"))
        session.add_user_message("turn 2")

        projected = to_openai_messages(session, cache_control=CACHE_CONTROL_EPHEMERAL)

        assert projected[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert projected[1] == {"role": "user", "content": "turn 1"}
        assert projected[2] == {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "reply 1", "cache_control": {"type": "ephemeral"}}
            ],
        }
        assert projected[3] == {"role": "user", "content": "turn 2"}

    def test_skips_empty_assistant_tool_call_message_for_history_breakpoint(self) -> None:
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        session.add_user_message("inspect")
        session.append_message(
            Message(
                role="assistant",
                content=None,
                tool_calls=(ToolCallRecord(id="tc1", name="Read", arguments="{}"),),
            )
        )
        session.add_tool_message("tc1", "file contents")

        projected = to_openai_messages(session, cache_control=CACHE_CONTROL_EPHEMERAL)

        assert projected[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert projected[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert projected[2]["content"] is None
        assert projected[3] == {
            "role": "tool",
            "tool_call_id": "tc1",
            "content": "file contents",
        }

    def test_multimodal_user_part_gets_breakpoint_without_mutation(self) -> None:
        image = ImageBlock(mime_type="image/png", data_base64="AAAA", label="shot.png")
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        session.append_message(
            Message(role="user", content="look", content_blocks=(TextBlock("look"), image))
        )
        session.append_message(Message(role="assistant", content="next"))

        projected = to_openai_messages(session, cache_control=CACHE_CONTROL_EPHEMERAL)

        assert projected[1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in projected[1]["content"][0]

    def test_prepare_request_messages_prunes_before_applying_cache_control(self) -> None:
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        session.add_user_message("start")
        session.append_message(
            Message(
                role="assistant",
                content=None,
                tool_calls=(ToolCallRecord(id="old", name="Read", arguments="{}"),),
            )
        )
        session.add_tool_message("old", "x" * 2_000)
        session.add_user_message("follow up")

        prepared = prepare_request_messages(
            session,
            budget=ContextBudget(context_window=600, safety_reserve=100),
            cache_control=CACHE_CONTROL_EPHEMERAL,
        )

        assert prepared.pruned_tool_call_ids == ("old",)
        assert messages_have_cache_control(prepared.messages)
        tool_msg = prepared.messages[3]
        assert tool_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert "Pruned stale tool output" in tool_msg["content"][0]["text"]

    def test_apply_and_strip_cache_control_do_not_mutate_inputs(self) -> None:
        original = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        marked = apply_cache_control(original, CACHE_CONTROL_EPHEMERAL)
        assert original[0]["content"] == "sys"
        assert messages_have_cache_control(marked)

        stripped = strip_cache_control(marked)
        assert not messages_have_cache_control(stripped)
        assert stripped == original


class TestCacheControlFallback:
    def test_http_400_cache_control_rejection_retries_and_disables(self) -> None:
        client = _RecordingClient(
            [
                _bad_request("Unsupported field: cache_control is not supported"),
                [_text_chunk("recovered")],
                [_text_chunk("turn two")],
            ]
        )
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events1 = _run_turn(loop, session, "hi")
        assert any(isinstance(e, TurnComplete) and e.content == "recovered" for e in events1)
        assert len(client.completions.calls) == 2
        assert messages_have_cache_control(client.completions.calls[0]["messages"])
        assert not messages_have_cache_control(client.completions.calls[1]["messages"])

        events2 = _run_turn(loop, session, "again")
        assert any(isinstance(e, TurnComplete) and e.content == "turn two" for e in events2)
        assert len(client.completions.calls) == 3
        assert not messages_have_cache_control(client.completions.calls[2]["messages"])

    def test_sequential_stream_options_and_cache_control_fallbacks(self) -> None:
        client = _RecordingClient(
            [
                _bad_request("Unknown parameter: stream_options"),
                _bad_request("Invalid content part: cache_control ephemeral not allowed"),
                [_text_chunk("ok")],
            ]
        )
        session = Session()
        session.append_message(Message(role="system", content="sys"))
        loop = AgentLoop(_config(), ToolRegistry(), ToolContext(), client=client)

        events = _run_turn(loop, session, "hi")
        assert any(isinstance(e, TurnComplete) and e.content == "ok" for e in events)
        assert len(client.completions.calls) == 3
        assert "stream_options" not in client.completions.calls[2]
        assert not messages_have_cache_control(client.completions.calls[2]["messages"])

    def test_unrelated_http_400_is_not_treated_as_cache_rejection(self) -> None:
        exc = _bad_request("Invalid model identifier")
        assert not is_cache_control_rejection(exc)
