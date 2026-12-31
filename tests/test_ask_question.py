from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from tests.tui_support import make_config
from the_harness.runtime import (
    AgentLoop,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    UserInputRequest,
    UserInputRequired,
    UserInputResponse,
)
from the_harness.runtime.tool_conflicts import build_next_batch
from the_harness.runtime.tool_execution import ToolExecutionContext
from the_harness.session import Session, ToolCallRecord
from the_harness.tools import AskQuestionTool, ToolContext, build_default_registry
from the_harness.tools.ask_question import NO_HANDLER_ERROR
from the_harness.tui.tool_format import extract_tool_target

if TYPE_CHECKING:
    from pathlib import Path


class _StubDelta:
    def __init__(self, *, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class _StubChoice:
    def __init__(self, delta: _StubDelta, finish_reason: str | None = None) -> None:
        self.delta = delta
        self.finish_reason = finish_reason


class _StubChunk:
    def __init__(self, choices: list[_StubChoice]) -> None:
        self.choices = choices
        self.usage = None


class _StubToolCallDelta:
    def __init__(self, index: int, call_id: str, name: str, arguments: str) -> None:
        self.index = index
        self.id = call_id
        self.function = type("Fn", (), {"name": name, "arguments": arguments})()


class _StubStream:
    def __init__(self, chunks: list[_StubChunk]) -> None:
        self._chunks = chunks

    def __aiter__(self) -> _StubStream:
        self._idx = 0
        return self

    async def __anext__(self) -> _StubChunk:
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        item = self._chunks[self._idx]
        self._idx += 1
        return item


class _StubCompletions:
    def __init__(self, responses: list[list[_StubChunk]]) -> None:
        self._responses = responses
        self._idx = 0

    async def create(self, **kwargs: Any) -> _StubStream:
        chunks = self._responses[self._idx]
        self._idx += 1
        return _StubStream(chunks)


class _StubClient:
    def __init__(self, responses: list[list[_StubChunk]]) -> None:
        self.chat = type("Chat", (), {"completions": _StubCompletions(responses)})()


class TestAskQuestionTool:
    def test_validation_and_missing_handler(self, tmp_path: Path) -> None:
        tool = AskQuestionTool()
        no_cb_ctx = ToolContext(workspace_root=tmp_path)
        assert asyncio.run(tool.execute({"questions": [{"question": "Hi?"}]}, no_cb_ctx)) == (
            NO_HANDLER_ERROR
        )

        async def _cb(request: UserInputRequest) -> UserInputResponse:
            return UserInputResponse.accept({})

        ctx = ToolContext(workspace_root=tmp_path, user_input_callback=_cb)
        assert "non-empty" in asyncio.run(tool.execute({"questions": []}, ctx))
        assert "must be an object" in asyncio.run(tool.execute({"questions": ["bad"]}, ctx))
        assert "non-empty 'question'" in asyncio.run(
            tool.execute({"questions": [{"question": " "}]}, ctx)
        )
        assert "requires 'options'" in asyncio.run(
            tool.execute({"questions": [{"question": "Pick?", "is_multi_select": True}]}, ctx)
        )
        assert "must be a boolean" in asyncio.run(
            tool.execute(
                {"questions": [{"question": "Pick?", "is_multi_select": "yes"}]},
                ctx,
            )
        )
        assert "array of strings" in asyncio.run(
            tool.execute({"questions": [{"question": "Pick?", "options": "a"}]}, ctx)
        )

    def test_formats_single_multi_other_and_cancel_responses(self, tmp_path: Path) -> None:
        tool = AskQuestionTool()
        seen: list[UserInputRequest] = []

        async def _accept(request: UserInputRequest) -> UserInputResponse:
            seen.append(request)
            return UserInputResponse.accept(
                {
                    "q1": "2",
                    "q2": ("1", "3"),
                    "q2_other": "Yellow",
                    "q3": "ship it",
                }
            )

        args = {
            "questions": [
                {"question": "Issue type?", "options": ["bug", "feature"]},
                {
                    "question": "Colors?",
                    "options": ["Red", "Green", "Blue"],
                    "is_multi_select": True,
                },
                {"question": "Notes?"},
            ]
        }
        result = asyncio.run(
            tool.execute(args, ToolContext(workspace_root=tmp_path, user_input_callback=_accept))
        )
        assert len(seen) == 1
        assert seen[0].questions[0].allow_other is True
        assert seen[0].questions[1].multi_select is True
        assert seen[0].questions[2].options == ()
        assert result == (
            "User answers:\n"
            "- Issue type?: feature\n"
            "- Colors?: Red, Blue; Other: Yellow\n"
            "- Notes?: ship it"
        )

        async def _cancel(request: UserInputRequest) -> UserInputResponse:
            return UserInputResponse.cancel()

        async def _decline(request: UserInputRequest) -> UserInputResponse:
            return UserInputResponse.decline()

        assert (
            asyncio.run(
                tool.execute(
                    args, ToolContext(workspace_root=tmp_path, user_input_callback=_cancel)
                )
            )
            == "User cancelled the question prompt."
        )
        assert (
            asyncio.run(
                tool.execute(
                    args, ToolContext(workspace_root=tmp_path, user_input_callback=_decline)
                )
            )
            == "User declined to answer the question prompt."
        )

    def test_agent_loop_emits_user_input_required_and_plan_mode_allows(
        self, tmp_path: Path
    ) -> None:
        registry = build_default_registry()
        received: list[UserInputRequest] = []

        async def _answer(request: UserInputRequest) -> UserInputResponse:
            received.append(request)
            return UserInputResponse.accept({"q1": "1"})

        call_args = json.dumps(
            {"questions": [{"question": "Environment?", "options": ["staging", "prod"]}]}
        )
        client = _StubClient(
            [
                [
                    _StubChunk(
                        [
                            _StubChoice(
                                _StubDelta(
                                    tool_calls=[
                                        _StubToolCallDelta(0, "tc-ask", "AskQuestion", call_args)
                                    ]
                                ),
                                finish_reason="tool_calls",
                            )
                        ]
                    )
                ],
                [
                    _StubChunk(
                        [
                            _StubChoice(
                                _StubDelta(content="Targeting staging."),
                                finish_reason="stop",
                            )
                        ]
                    )
                ],
            ]
        )
        loop = AgentLoop(
            config=make_config(),
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path, user_input_callback=_answer),
            client=client,  # type: ignore[arg-type]
            permission_policy=PermissionPolicy(mode=PermissionMode.plan),
        )
        session = Session(workspace_root=tmp_path)
        session.add_user_message("Deploy the app.")

        async def _run() -> list[Any]:
            return [e async for e in loop.run(session)]

        events = asyncio.run(_run())
        assert len(received) == 1
        assert received[0].tool_call_id == "tc-ask"
        req_event = next(e for e in events if isinstance(e, UserInputRequired))
        assert req_event.tool_call_id == "tc-ask"
        assert req_event.question_count == 1
        tool_res = next(e for e in events if isinstance(e, ToolCallResult))
        assert tool_res.status == "success"
        assert "staging" in tool_res.result

    def test_barrier_scheduling_and_target_formatting(self, tmp_path: Path) -> None:
        registry = build_default_registry()
        session = Session(workspace_root=tmp_path)
        exec_ctx = ToolExecutionContext(
            registry=registry,
            ctx=ToolContext(workspace_root=tmp_path),
            policy=PermissionPolicy(mode=PermissionMode.ask),
            session=session,
        )
        calls = [
            ToolCallRecord(id="c1", name="Read", arguments='{"file_path": "a.py"}'),
            ToolCallRecord(
                id="c2",
                name="AskQuestion",
                arguments='{"questions": [{"question": "Pick one?"}]}',
            ),
            ToolCallRecord(id="c3", name="Read", arguments='{"file_path": "b.py"}'),
        ]
        batch = build_next_batch(1, calls, 0, exec_ctx)
        assert [item.tool_call.id for item in batch] == ["c1"]
        batch2 = build_next_batch(1, calls, 1, exec_ctx)
        assert [item.tool_call.id for item in batch2] == ["c2"]
        assert batch2[0].access.mode == "barrier"

        assert (
            extract_tool_target(
                "AskQuestion",
                '{"questions": [{"question": "First?"}, {"question": "Second?"}]}',
            )
            == "First? (+1 more)"
        )
        assert (
            extract_tool_target(
                "ask_question",
                '{"questions": [{"question": "Favorite color?"}]}',
            )
            == "Favorite color?"
        )
