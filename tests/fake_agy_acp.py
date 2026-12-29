"""Deterministic fake agy CLI speaking ACP JSON-RPC 2.0 NDJSON over stdio."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _read_msg() -> dict[str, Any] | None:
    while True:
        line = sys.stdin.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue
        return json.loads(stripped)


def _handle_login_status() -> int:
    mode = os.environ.get("FAKE_AGY_AUTH", "ok")
    if mode == "logged_out":
        sys.stderr.write("Not signed in. Run agy login.\n")
        return 1
    if mode == "unknown_cmd":
        sys.stderr.write("flag provided but not defined: -status\n")
        return 2
    sys.stdout.write("Signed in\n")
    return 0


def _extract_prompt_text(params: dict[str, Any]) -> str:
    blocks = params.get("prompt") or []
    return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")


def _update(session_id: str, update: dict[str, Any]) -> None:
    _emit(
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        }
    )


def _handle_cancel_hang(session_id: str) -> None:
    child_pid_file = os.environ.get("FAKE_CHILD_PID_FILE")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    if child_pid_file:
        Path(child_pid_file).write_text(str(child.pid), encoding="utf-8")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _update(
        session_id,
        {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hanging..."}},
    )
    time.sleep(60)


def _handle_tool_turn(
    req_id: Any,
    session_id: str,
    title: str,
    kind: str,
    raw_input: dict[str, Any],
    *,
    suppress_result: bool = False,
) -> None:
    call_id = "acp-tc-1"
    _update(
        session_id,
        {
            "sessionUpdate": "tool_call",
            "toolCallId": call_id,
            "title": title,
            "kind": kind,
            "rawInput": raw_input,
        },
    )
    _emit(
        {
            "jsonrpc": "2.0",
            "id": 9001,
            "method": "session/request_permission",
            "params": {
                "sessionId": session_id,
                "toolCall": {
                    "toolCallId": call_id,
                    "title": title,
                    "kind": kind,
                    "rawInput": raw_input,
                },
                "options": [
                    {"optionId": "opt-allow-once", "name": "Allow once", "kind": "allow_once"},
                    {
                        "optionId": "opt-allow-always",
                        "name": "Allow always",
                        "kind": "allow_always",
                    },
                    {"optionId": "opt-reject-once", "name": "Reject", "kind": "reject_once"},
                ],
            },
        }
    )
    resp = _read_msg()
    outcome = ((resp or {}).get("result") or {}).get("outcome") or {}
    option_id = outcome.get("optionId")
    if option_id in {"opt-allow-once", "opt-allow-always"}:
        _update(
            session_id,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": call_id,
                "status": "in_progress",
                "content": "running...",
            },
        )
        _update(
            session_id,
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": call_id,
                "status": "completed",
                "content": f"done:{option_id}",
            },
        )
        text = f"ALLOWED:{option_id}"
    else:
        if not suppress_result:
            _update(
                session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": "failed",
                    "content": "permission denied",
                },
            )
        text = "DENIED"
    _update(
        session_id,
        {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}},
    )
    _emit(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 15, "outputTokens": 7, "cachedReadTokens": 3},
            },
        }
    )


def _run_acp() -> int:  # noqa: C901, PLR0912, PLR0915
    session_id = "agy-sess-456"
    current_mode = "ask"
    current_model = "default"
    loaded_from: str | None = None
    while True:
        msg = _read_msg()
        if msg is None:
            return 0
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            _emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {"loadSession": True},
                    },
                }
            )
        elif method == "session/new":
            _emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": session_id,
                        "modes": {
                            "availableModes": [
                                {"id": "plan", "name": "Plan"},
                                {"id": "ask", "name": "Ask"},
                                {"id": "accept-edits", "name": "Accept edits"},
                                {"id": "auto", "name": "Auto"},
                            ]
                        },
                    },
                }
            )
        elif method == "session/load":
            session_id = str(params.get("sessionId") or session_id)
            loaded_from = session_id
            _update(
                session_id,
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "historical replay"},
                },
            )
            _emit(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "sessionId": session_id,
                        "modes": {"availableModes": [{"id": "ask", "name": "Ask"}]},
                    },
                }
            )
        elif method == "session/set_mode":
            current_mode = str(params.get("modeId") or current_mode)
            _emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "session/set_model":
            current_model = str(params.get("modelId") or current_model)
            _emit({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "session/prompt":
            prompt = _extract_prompt_text(params)
            if "CANCEL_HANG" in prompt:
                _handle_cancel_hang(session_id)
                return 0
            if "CANCEL_COOP" in prompt:
                _update(
                    session_id,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "working..."},
                    },
                )
                nxt = _read_msg()
                if nxt and nxt.get("method") == "session/cancel":
                    _emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                    continue
                continue
            if "UNKNOWN_REQ" in prompt:
                _emit(
                    {
                        "jsonrpc": "2.0",
                        "id": 777,
                        "method": "fs/read_text_file",
                        "params": {"path": "README.md"},
                    }
                )
                err_resp = _read_msg()
                code = ((err_resp or {}).get("error") or {}).get("code")
                _update(
                    session_id,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"UNKNOWN_CODE:{code}"},
                    },
                )
                _emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
                continue
            if "USE_TOOL:" in prompt:
                suppress_result = "SUPPRESS_DENY_RESULT" in prompt
                spec = prompt.split("USE_TOOL:", 1)[1].replace("SUPPRESS_DENY_RESULT", "").strip()
                if spec.startswith('"'):
                    end_quote = spec.index('"', 1)
                    tname = spec[1:end_quote]
                    tkind, raw_json = spec[end_quote + 1 :].strip().split(" ", 1)
                else:
                    tname, tkind, raw_json = spec.split(" ", 2)
                _handle_tool_turn(
                    req_id,
                    session_id,
                    tname,
                    tkind,
                    json.loads(raw_json),
                    suppress_result=suppress_result,
                )
                continue
            if "CHECK_ENV" in prompt:
                text = json.dumps(
                    {
                        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY"),
                        "GOOGLE_API_KEY": os.environ.get("GOOGLE_API_KEY"),
                        "pid": os.getpid(),
                        "mode": current_mode,
                        "model": current_model,
                        "loaded_from": loaded_from,
                    },
                    sort_keys=True,
                )
            elif "MAX_TURNS_ERR" in prompt:
                _emit(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"stopReason": "max_turn_requests"},
                    }
                )
                continue
            elif loaded_from:
                text = f"LOADED:{loaded_from}:{prompt}"
            else:
                text = f"ECHO:{os.getpid()}:{prompt}"
            _update(
                session_id,
                {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "Reasoning..."},
                },
            )
            _update(
                session_id,
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": text},
                },
            )
            _update(
                session_id,
                {
                    "sessionUpdate": "usage_update",
                    "inputTokens": 11,
                    "outputTokens": 6,
                    "cachedReadTokens": 2,
                },
            )
            _emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})


def main() -> int:
    argv = sys.argv[1:]
    if argv[:2] == ["login", "--status"]:
        return _handle_login_status()
    if argv[:1] == ["acp"]:
        return _run_acp()
    sys.stderr.write(f"unexpected args: {argv}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
