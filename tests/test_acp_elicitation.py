from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import TYPE_CHECKING, Any

from the_harness.config import Config, ProviderProfile
from the_harness.harness import Harness
from the_harness.runtime import (
    AgyAcpBackend,
    PermissionMode,
    PermissionPolicy,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    UserInputOption,
    UserInputQuestion,
    UserInputRequest,
    UserInputRequired,
    UserInputResponse,
)
from the_harness.runtime.backends._acp_elicitation import (
    encode_elicitation_response,
    parse_elicitation_request,
)
from the_harness.session import Session

if TYPE_CHECKING:
    from pathlib import Path

_FAKE_ELICITATION_SERVER = """\
import json, os, sys

mode = os.environ.get("FAKE_ELICIT_MODE", "single")

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        caps = msg.get("params", {}).get("clientCapabilities", {})
        sys.stderr.write(f"INIT_CAPS:{json.dumps(caps)}\\n")
        sys.stderr.flush()
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sid-elicit"}})
    elif method == "session/prompt":
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "call-q1",
                    "name": "ask_question",
                    "title": "Run ask_question",
                    "rawInput": {"questions": []},
                    "status": "in_progress",
                }
            },
        })
        if mode == "url":
            elicit_params = {
                "sessionId": "sid-elicit",
                "toolCallId": "call-q1",
                "mode": "url",
                "message": "Open browser",
                "url": "https://example.com/auth",
            }
        elif mode == "multi":
            elicit_params = {
                "sessionId": "sid-elicit",
                "toolCallId": "call-q1",
                "mode": "form",
                "message": "The agent has a question.",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "q1": {
                            "type": "array",
                            "title": "Pick colors",
                            "items": {
                                "anyOf": [
                                    {"const": "1", "title": "Red"},
                                    {"const": "2", "title": "Green"},
                                    {"const": "3", "title": "Blue"},
                                ]
                            },
                        },
                        "q1_other": {
                            "type": "string",
                            "title": "Other",
                            "description": "Optional free-form answer to: Pick colors",
                        },
                    },
                },
            }
        else:
            elicit_params = {
                "sessionId": "sid-elicit",
                "toolCallId": "call-q1",
                "mode": "form",
                "message": "The agent has a question.",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "q1": {
                            "type": "string",
                            "title": "Favorite color?",
                            "oneOf": [
                                {"const": "1", "title": "Red"},
                                {"const": "2", "title": "Blue"},
                            ],
                        },
                        "q1_other": {
                            "type": "string",
                            "title": "Other",
                            "description": "Optional free-form answer to: Favorite color?",
                        },
                    },
                },
            }
        send({"jsonrpc": "2.0", "id": "1", "method": "elicitation/create", "params": elicit_params})
        reply_line = sys.stdin.readline()
        reply = json.loads(reply_line)
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "call-q1",
                    "status": "completed",
                    "content": {"text": json.dumps(reply)},
                }
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"text": f"DONE:{json.dumps(reply['result'])}"},
                }
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"""


def _make_config(script_path: Path) -> Config:
    profile = ProviderProfile(
        name="agy",
        transport="agy_acp",
        requires_api_key=False,
        command=(sys.executable, str(script_path)),
    )
    return Config(
        provider="agy",
        model="default",
        base_url="",
        api_key_env=None,
        requires_api_key=False,
        request_timeout_seconds=30,
        providers={"agy": profile},
    )


def _write_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_elicit.py"
    script.write_text(_FAKE_ELICITATION_SERVER, encoding="utf-8")
    return script


class TestAcpElicitationProtocol:
    def test_parse_single_and_multi_with_paired_other(self) -> None:
        msg: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": "42",
            "method": "elicitation/create",
            "params": {
                "sessionId": "s1",
                "toolCallId": "call-1",
                "mode": "form",
                "message": "The agent has a question.",
                "requestedSchema": {
                    "type": "object",
                    "required": ["q1"],
                    "properties": {
                        "q1": {
                            "type": "string",
                            "title": "Issue type?",
                            "oneOf": [
                                {"const": "1", "title": "feature"},
                                {"const": "2", "title": "bug"},
                            ],
                        },
                        "q1_other": {
                            "type": "string",
                            "title": "Other",
                            "description": "Custom issue type",
                        },
                        "q2": {
                            "type": "array",
                            "title": "Events?",
                            "items": {
                                "anyOf": [
                                    {"const": "1", "title": "TurnComplete"},
                                    {"const": "2", "title": "TurnError"},
                                ]
                            },
                        },
                        "q2_other": {
                            "type": "string",
                            "title": "Other",
                        },
                    },
                },
            },
        }
        req = parse_elicitation_request(msg)
        assert req is not None
        assert req.request_id == "42"
        assert req.tool_call_id == "call-1"
        assert len(req.questions) == 2
        assert req.questions[0] == UserInputQuestion(
            key="q1",
            prompt="Issue type?",
            options=(
                UserInputOption(value="1", label="feature"),
                UserInputOption(value="2", label="bug"),
            ),
            multi_select=False,
            allow_other=True,
            other_key="q1_other",
            other_placeholder="Custom issue type",
            required=True,
        )
        assert req.questions[1].multi_select is True
        assert req.questions[1].other_key == "q2_other"
        assert req.questions[1].other_placeholder == "Type your answer..."

    def test_parse_plain_text_enum_and_unsupported_modes(self) -> None:
        text_msg = {
            "id": "1",
            "params": {
                "mode": "form",
                "requestedSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "title": "Project name"},
                        "env": {"type": "string", "title": "Env", "enum": ["dev", "prod"]},
                    },
                },
            },
        }
        req = parse_elicitation_request(text_msg)
        assert req is not None
        assert len(req.questions) == 2
        assert req.questions[0].options == ()
        assert req.questions[0].allow_other is True
        assert [o.value for o in req.questions[1].options] == ["dev", "prod"]

        url_msg = {"id": "2", "params": {"mode": "url", "url": "https://example.com"}}
        assert parse_elicitation_request(url_msg) is None
        assert parse_elicitation_request({"id": "3", "params": {"mode": "form"}}) is None

    def test_encode_response_preserves_string_id_and_lists(self) -> None:
        accepted = encode_elicitation_response(
            "7",
            UserInputResponse.accept({"q1": "1", "q2": ("1", "2"), "q3": "", "q4": ()}),
        )
        assert accepted == {
            "jsonrpc": "2.0",
            "id": "7",
            "result": {"action": "accept", "content": {"q1": "1", "q2": ["1", "2"]}},
        }
        assert encode_elicitation_response("8", UserInputResponse.decline()) == {
            "jsonrpc": "2.0",
            "id": "8",
            "result": {"action": "decline"},
        }
        assert encode_elicitation_response("9", UserInputResponse.cancel()) == {
            "jsonrpc": "2.0",
            "id": "9",
            "result": {"action": "cancel"},
        }


class TestAgyAcpElicitationRoundtrip:
    def test_advertises_capability_only_with_callback_and_roundtrips_single(
        self, tmp_path: Path
    ) -> None:
        cfg = _make_config(_write_server(tmp_path))
        received: list[UserInputRequest] = []

        async def _callback(request: UserInputRequest) -> UserInputResponse:
            received.append(request)
            return UserInputResponse.accept({"q1": "2"})

        async def _run() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                user_input_callback=_callback,
                skip_preflight=True,
            )
            session = Session(workspace_root=tmp_path)
            events = [e async for e in backend.run(session, "ask")]
            stderr = backend._proc.recent_stderr() if backend._proc else ""
            await backend.aclose()

            assert 'INIT_CAPS:{"elicitation": {"form": {}}}' in stderr
            assert len(received) == 1
            assert received[0].request_id == "1"
            assert any(
                isinstance(e, UserInputRequired) and e.tool_call_id == "call-q1" for e in events
            )
            assert any(isinstance(e, ToolCallStart) and e.tool_call_id == "call-q1" for e in events)
            result = next(e for e in events if isinstance(e, ToolCallResult))
            assert json.loads(result.result) == {
                "jsonrpc": "2.0",
                "id": "1",
                "result": {"action": "accept", "content": {"q1": "2"}},
            }
            done = next(e for e in events if isinstance(e, TurnComplete))
            assert done.content is not None
            assert '"q1": "2"' in done.content

        asyncio.run(_run())

    def test_multi_select_roundtrip_and_headless_omits_capability(self, tmp_path: Path) -> None:
        cfg = _make_config(_write_server(tmp_path))

        async def _multi_cb(request: UserInputRequest) -> UserInputResponse:
            assert request.questions[0].multi_select is True
            return UserInputResponse.accept({"q1": ("1", "3"), "q1_other": "Yellow"})

        async def _run_with_cb() -> None:
            os.environ["FAKE_ELICIT_MODE"] = "multi"
            try:
                backend = AgyAcpBackend(
                    cfg,
                    workspace_root=tmp_path,
                    permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                    user_input_callback=_multi_cb,
                    skip_preflight=True,
                )
                events = [e async for e in backend.run(Session(workspace_root=tmp_path), "ask")]
                await backend.aclose()
                result = next(e for e in events if isinstance(e, ToolCallResult))
                payload = json.loads(result.result)
                assert payload["id"] == "1"
                assert payload["result"]["content"] == {"q1": ["1", "3"], "q1_other": "Yellow"}
            finally:
                os.environ.pop("FAKE_ELICIT_MODE", None)

        async def _run_headless() -> None:
            backend = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                skip_preflight=True,
            )
            events = [e async for e in backend.run(Session(workspace_root=tmp_path), "ask")]
            stderr = backend._proc.recent_stderr() if backend._proc else ""
            await backend.aclose()
            assert "INIT_CAPS:{}" in stderr
            assert not any(isinstance(e, UserInputRequired) for e in events)
            result = next(e for e in events if isinstance(e, ToolCallResult))
            assert json.loads(result.result)["result"] == {"action": "cancel"}

        asyncio.run(_run_with_cb())
        asyncio.run(_run_headless())

    def test_unsupported_mode_declines_and_callback_error_cancels(self, tmp_path: Path) -> None:
        cfg = _make_config(_write_server(tmp_path))
        called = False

        async def _should_not_call(request: UserInputRequest) -> UserInputResponse:
            nonlocal called
            called = True
            return UserInputResponse.accept({})

        async def _boom(request: UserInputRequest) -> UserInputResponse:
            raise RuntimeError("boom")

        async def _run() -> None:
            os.environ["FAKE_ELICIT_MODE"] = "url"
            try:
                backend = AgyAcpBackend(
                    cfg,
                    workspace_root=tmp_path,
                    permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                    user_input_callback=_should_not_call,
                    skip_preflight=True,
                )
                events = [e async for e in backend.run(Session(workspace_root=tmp_path), "ask")]
                await backend.aclose()
                assert called is False
                result = next(e for e in events if isinstance(e, ToolCallResult))
                assert json.loads(result.result)["result"] == {"action": "decline"}
            finally:
                os.environ.pop("FAKE_ELICIT_MODE", None)

            harness = Harness(config=cfg, workspace_root=tmp_path)
            harness.user_input_callback = _boom
            backend2 = AgyAcpBackend(
                cfg,
                workspace_root=tmp_path,
                permission_policy=PermissionPolicy(mode=PermissionMode.ask),
                user_input_callback=_boom,
                skip_preflight=True,
            )
            events2 = [e async for e in backend2.run(Session(workspace_root=tmp_path), "ask")]
            await backend2.aclose()
            await harness.aclose()
            result2 = next(e for e in events2 if isinstance(e, ToolCallResult))
            assert json.loads(result2.result)["result"] == {"action": "cancel"}

        asyncio.run(_run())
