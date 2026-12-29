"""Deterministic fake Claude Code CLI speaking bidirectional stream-json NDJSON."""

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


def _handle_auth_status() -> int:
    mode = os.environ.get("FAKE_CLAUDE_AUTH", "ok")
    if mode == "logged_out":
        _emit({"loggedIn": False, "authMethod": "none"})
        return 0
    if mode == "logged_out_exit":
        sys.stderr.write("Not logged in. Please authenticate.\n")
        return 1
    if mode == "unknown_cmd":
        sys.stderr.write("error: unknown command 'auth'\n")
        return 2
    _emit({"loggedIn": True, "authMethod": "claude.ai"})
    return 0


def _extract_prompt_text(msg: dict[str, Any]) -> str:
    message = msg.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) for b in content if b.get("type") == "text")
    return ""


def _parse_arg(argv: list[str], flag: str) -> str | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def _run_tool_turn(
    session_id: str, tool_name: str, tool_input: dict[str, Any], prompt: str
) -> None:
    tool_use_id = "tu-1"
    _emit(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking permission."},
                    {"type": "tool_use", "id": tool_use_id, "name": tool_name, "input": tool_input},
                ],
            },
        }
    )
    _emit(
        {
            "type": "control_request",
            "request_id": "req-perm-1",
            "request": {
                "subtype": "can_use_tool",
                "tool_name": tool_name,
                "tool_use_id": tool_use_id,
                "input": tool_input,
            },
        }
    )
    resp = _read_msg()
    decision = "no_response"
    deny_msg = ""
    if resp and resp.get("type") == "control_response":
        inner = (resp.get("response") or {}).get("response") or {}
        decision = str(inner.get("behavior") or "unknown")
        deny_msg = str(inner.get("message") or "")
    if decision == "allow":
        _emit(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": f"executed {tool_name}",
                            "is_error": False,
                        }
                    ],
                },
            }
        )
        result_text = f"ALLOWED:{tool_name}"
    else:
        if "SUPPRESS_DENY_RESULT" not in prompt:
            _emit(
                {
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": deny_msg or "denied",
                                "is_error": True,
                            }
                        ],
                    },
                }
            )
        result_text = f"DENIED:{deny_msg}"
    _emit(
        {
            "type": "result",
            "subtype": "success",
            "session_id": session_id,
            "is_error": False,
            "result": result_text,
            "usage": {"input_tokens": 12, "output_tokens": 8, "cache_read_input_tokens": 4},
        }
    )


def _handle_cancel_hang() -> None:
    child_pid_file = os.environ.get("FAKE_CHILD_PID_FILE")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    if child_pid_file:
        Path(child_pid_file).write_text(str(child.pid), encoding="utf-8")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _emit(
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "hanging..."},
            },
        }
    )
    time.sleep(60)


def _run_stream_json(argv: list[str]) -> int:  # noqa: C901, PLR0912
    resumed = _parse_arg(argv, "--resume")
    session_id = resumed or "claude-sess-123"
    mode = _parse_arg(argv, "--permission-mode") or "default"
    model = _parse_arg(argv, "--model") or "default"
    _emit(
        {
            "type": "system",
            "subtype": "init",
            "session_id": session_id,
            "model": model,
            "permissionMode": mode,
            "pid": os.getpid(),
        }
    )
    while True:
        msg = _read_msg()
        if msg is None:
            return 0
        if msg.get("type") == "control_request":
            continue
        prompt = _extract_prompt_text(msg)
        if "CANCEL_HANG" in prompt:
            _handle_cancel_hang()
            return 0
        if "CANCEL_COOP" in prompt:
            _emit(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "working..."},
                    },
                }
            )
            nxt = _read_msg()
            if nxt and nxt.get("type") == "control_request":
                req = nxt.get("request") or {}
                if req.get("subtype") == "interrupt":
                    _emit(
                        {
                            "type": "result",
                            "subtype": "error_interrupted",
                            "session_id": session_id,
                            "is_error": True,
                            "result": "Interrupted",
                        }
                    )
                    continue
            continue
        if "USE_TOOL:" in prompt:
            spec = prompt.split("USE_TOOL:", 1)[1].replace("SUPPRESS_DENY_RESULT", "").strip()
            parts = spec.split(" ", 1)
            tname = parts[0]
            tinput = json.loads(parts[1]) if len(parts) > 1 else {}
            _run_tool_turn(session_id, tname, tinput, prompt)
            continue
        if "CHECK_ENV" in prompt:
            keys = {
                "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY"),
                "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN"),
                "pid": os.getpid(),
                "mode": mode,
                "model": model,
                "resumed": resumed,
            }
            text = json.dumps(keys, sort_keys=True)
        elif "MAX_TURNS_ERR" in prompt:
            _emit(
                {
                    "type": "result",
                    "subtype": "error_max_turns",
                    "session_id": session_id,
                    "is_error": True,
                    "result": "Reached max turns",
                }
            )
            continue
        elif "EXIT_EOF" in prompt:
            sys.stderr.write("fatal crash sk-ant-secret1234567890\n")
            sys.stderr.flush()
            return 1
        elif resumed:
            text = f"RESUMED:{resumed}:{prompt}"
        else:
            text = f"ECHO:{os.getpid()}:{prompt}"

        _emit(
            {
                "type": "stream_event",
                "event": {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": "Thinking..."},
                },
            }
        )
        _emit(
            {
                "type": "stream_event",
                "event": {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": text},
                },
            }
        )
        _emit(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Thinking..."},
                        {"type": "text", "text": text},
                    ],
                },
            }
        )
        _emit(
            {
                "type": "result",
                "subtype": "success",
                "session_id": session_id,
                "is_error": False,
                "result": text,
                "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2},
            }
        )


def main() -> int:
    argv = sys.argv[1:]
    if argv[:2] == ["auth", "status"]:
        return _handle_auth_status()
    return _run_stream_json(argv)


if __name__ == "__main__":
    raise SystemExit(main())
