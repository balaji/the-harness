from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from the_harness.runtime.backends._claude_protocol import (
    build_claude_command,
    encode_control_response_allow,
    encode_control_response_deny,
    encode_interrupt_request,
    encode_set_permission_mode,
    encode_user_message,
    extract_tool_result_text,
    parse_claude_usage,
    parse_control_request,
)
from the_harness.runtime.backends.permissions import (
    evaluate_delegated_permission,
    resolve_delegated_approval,
)
from the_harness.runtime.backends.preflight import preflight_cli_backend
from the_harness.runtime.backends.process import StdioJsonProcess, build_subprocess_env
from the_harness.runtime.backends.protocol import (
    BackendError,
    BackendPreflightError,
    latest_user_payload,
)
from the_harness.runtime.errors import redact_secrets
from the_harness.runtime.events import (
    AgentEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallResult,
    ToolCallStart,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.session import Session, ToolCallRecord
from the_harness.tools.protocol import ToolContext

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from the_harness.config import Config, ProviderProfile, TransportKind
    from the_harness.runtime.permissions import PermissionMode, PermissionPolicy

CANCEL_WAIT_TIMEOUT_SECONDS = 2.0

logger = logging.getLogger(__name__)


@dataclass
class _ClaudeTurnState:
    turn: int
    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    streamed_text: bool = False
    streamed_reasoning: bool = False
    tool_calls_recorded: list[ToolCallRecord] = field(default_factory=list)
    started_tools: dict[str, str] = field(default_factory=dict)
    completed_tools: set[str] = field(default_factory=set)
    denied_tools: dict[str, str] = field(default_factory=dict)
    assistant_recorded: bool = False

    def full_text(self) -> str:
        return "".join(self.text_parts)

    def full_reasoning(self) -> str:
        return "".join(self.reasoning_parts)


class ClaudeCliBackend:
    """Zero-SDK stdio NDJSON backend driving the official ``claude`` CLI."""

    def __init__(
        self,
        config: Config,
        *,
        workspace_root: Path,
        permission_policy: PermissionPolicy,
        max_turns: int | None = None,
        skip_preflight: bool = False,
    ) -> None:
        self._config = config
        self._workspace_root = workspace_root.resolve()
        self._permission_policy = permission_policy
        self._max_turns = max_turns
        self._proc: StdioJsonProcess | None = None
        self._active_session_id: str | None = None
        self._last_mode: PermissionMode | None = None
        self._turn_counter = 0
        self._preflight_done = skip_preflight
        self._ctx = ToolContext(workspace_root=self._workspace_root)

    @property
    def transport(self) -> TransportKind:
        """Return ``"claude_cli"``."""
        return "claude_cli"

    @property
    def is_delegated(self) -> bool:
        """Return ``True`` because turns execute inside the ``claude`` subprocess."""
        return True

    @property
    def process_pid(self) -> int | None:
        """Return the active subprocess PID, if spawned and alive."""
        if self._proc is not None and self._proc.is_alive:
            return self._proc.pid
        return None

    async def preflight(self) -> None:
        """Verify ``claude`` binary availability and authentication status."""
        if self._preflight_done:
            return
        await preflight_cli_backend(self._profile())
        self._preflight_done = True

    async def run(
        self,
        session: Session,
        user_prompt: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Execute one user turn over the persistent ``claude`` stdio subprocess."""
        if user_prompt is not None:
            session.add_user_message(user_prompt)
        try:
            proc = await self._ensure_process(session)
        except (BackendPreflightError, BackendError, TimeoutError, OSError) as exc:
            cause = exc.cause if isinstance(exc, BackendPreflightError) else "backend_error"
            yield TurnError(turn=self._turn_counter + 1, message=str(exc), cause=cause)
            return

        self._turn_counter += 1
        state = _ClaudeTurnState(turn=self._turn_counter)
        yield TurnStart(turn=state.turn)
        await self._sync_permission_mode(proc)

        user_text, user_images = latest_user_payload(session)
        try:
            await proc.write_json(encode_user_message(user_text, user_images))
        except OSError as exc:
            await self.aclose()
            yield TurnError(turn=state.turn, message=f"Failed to send prompt to claude CLI: {exc}")
            return

        try:
            async for event in self._drain_turn(proc, session, state):
                yield event
        except asyncio.CancelledError:
            await self._cancel_turn_proc(proc)
            raise

    async def aclose(self) -> None:
        """Terminate the persistent ``claude`` subprocess group cleanly."""
        proc = self._proc
        self._proc = None
        self._active_session_id = None
        self._last_mode = None
        if proc is not None:
            await proc.aclose()

    def close(self) -> None:
        """Synchronously terminate the persistent ``claude`` subprocess group."""
        proc = self._proc
        self._proc = None
        self._active_session_id = None
        self._last_mode = None
        if proc is not None:
            proc.close_sync()

    def _profile(self) -> ProviderProfile:
        return self._config.active_provider()

    async def _ensure_process(self, session: Session) -> StdioJsonProcess:
        desired_resume = (
            session.backend_session_id if session.backend_transport == "claude_cli" else None
        )
        if self._proc is not None and self._proc.is_alive:
            if desired_resume is None or desired_resume == self._active_session_id:
                return self._proc
            await self.aclose()

        await self.preflight()
        profile = self._profile()
        cmd = build_claude_command(
            profile,
            self._config,
            mode=self._permission_policy.mode,
            resume_session_id=desired_resume,
            max_turns=self._max_turns,
        )
        env = build_subprocess_env(profile)
        logger.info("Spawning claude CLI backend (resume=%s)", desired_resume or "none")
        proc = await StdioJsonProcess.spawn(cmd, self._workspace_root, env=env)
        self._proc = proc
        self._active_session_id = desired_resume
        self._last_mode = self._permission_policy.mode
        return proc

    async def _sync_permission_mode(self, proc: StdioJsonProcess) -> None:
        current = self._permission_policy.mode
        if self._last_mode is None or current is self._last_mode:
            self._last_mode = current
            return
        self._last_mode = current
        with contextlib.suppress(OSError):
            await proc.write_json(encode_set_permission_mode(f"mode-{uuid4().hex[:8]}", current))

    async def _drain_turn(
        self,
        proc: StdioJsonProcess,
        session: Session,
        state: _ClaudeTurnState,
    ) -> AsyncIterator[AgentEvent]:
        while True:
            msg = await proc.read_json()
            if msg is None:
                stderr = proc.recent_stderr()
                await self.aclose()
                detail = "claude CLI exited unexpectedly."
                if stderr:
                    detail = f"{detail} {stderr[:400]}"
                yield TurnError(turn=state.turn, message=detail, cause="backend_eof")
                return
            async for event in self._dispatch_message(proc, msg, session, state):
                yield event
            if msg.get("type") == "result":
                return

    async def _dispatch_message(  # noqa: C901
        self,
        proc: StdioJsonProcess,
        msg: Mapping[str, Any],
        session: Session,
        state: _ClaudeTurnState,
    ) -> AsyncIterator[AgentEvent]:
        msg_type = msg.get("type")
        if msg_type == "system":
            self._handle_system(msg, session)
        elif msg_type == "stream_event":
            event = _handle_stream_event(msg, state)
            if event is not None:
                yield event
        elif msg_type == "assistant":
            async for event in self._handle_assistant(msg, session, state):
                yield event
        elif msg_type == "control_request":
            async for event in self._handle_control_request(proc, msg, state):
                yield event
        elif msg_type == "user":
            for event in _handle_user_tool_results(msg, session, state):
                yield event
        elif msg_type == "result":
            for event in _handle_result(msg, session, state, self._config.provider):
                yield event

    def _handle_system(self, msg: Mapping[str, Any], session: Session) -> None:
        if msg.get("subtype") != "init":
            return
        session_id = msg.get("session_id")
        if isinstance(session_id, str) and session_id:
            self._active_session_id = session_id
            session.backend_session_id = session_id
            session.backend_transport = "claude_cli"
            session.backend_provider = self._config.provider

    async def _handle_assistant(
        self,
        msg: Mapping[str, Any],
        session: Session,
        state: _ClaudeTurnState,
    ) -> AsyncIterator[AgentEvent]:
        message = msg.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, list):
            return
        for block in content:
            if not isinstance(block, Mapping):
                continue
            btype = block.get("type")
            if btype == "thinking" and not state.streamed_reasoning:
                delta = str(block.get("thinking") or "")
                if delta:
                    state.reasoning_parts.append(delta)
                    yield ReasoningDelta(turn=state.turn, delta=delta)
            elif btype == "text" and not state.streamed_text:
                delta = str(block.get("text") or "")
                if delta:
                    state.text_parts.append(delta)
                    yield TextDelta(turn=state.turn, delta=delta)
            elif btype == "tool_use":
                call_id = str(block.get("id") or f"call-{uuid4().hex[:8]}")
                name = str(block.get("name") or "tool")
                raw_args = json.dumps(block.get("input") or {}, ensure_ascii=False)
                if call_id not in state.started_tools:
                    state.started_tools[call_id] = name
                    state.tool_calls_recorded.append(
                        ToolCallRecord(id=call_id, name=name, arguments=raw_args)
                    )
                    yield ToolCallStart(
                        turn=state.turn, tool_call_id=call_id, name=name, arguments=raw_args
                    )
        _ensure_assistant_recorded(session, state)

    async def _handle_control_request(
        self,
        proc: StdioJsonProcess,
        msg: Mapping[str, Any],
        state: _ClaudeTurnState,
    ) -> AsyncIterator[AgentEvent]:
        parsed = parse_control_request(msg)
        if parsed is None:
            return
        request_id, subtype, body = parsed
        if subtype != "can_use_tool":
            await proc.write_json(
                encode_control_response_deny(request_id, f"Unsupported: {subtype}")
            )
            return
        raw_name = str(body.get("tool_name") or "tool")
        raw_input = body.get("input") if isinstance(body.get("input"), Mapping) else {}
        tool_call_id = _resolve_claude_tool_call_id(body, request_id, raw_name, state)
        if tool_call_id not in state.started_tools:
            raw_args = json.dumps(dict(raw_input), ensure_ascii=False)
            state.started_tools[tool_call_id] = raw_name
            state.tool_calls_recorded.append(
                ToolCallRecord(id=tool_call_id, name=raw_name, arguments=raw_args)
            )
            yield ToolCallStart(
                turn=state.turn, tool_call_id=tool_call_id, name=raw_name, arguments=raw_args
            )
        decision, pending = await evaluate_delegated_permission(
            turn=state.turn,
            tool_call_id=tool_call_id,
            raw_name=raw_name,
            raw_input=raw_input,
            policy=self._permission_policy,
            ctx=self._ctx,
        )
        if pending is not None:
            yield pending.approval_event
            decision = await resolve_delegated_approval(
                pending,
                policy=self._permission_policy,
            )
        if decision.allowed:
            await proc.write_json(encode_control_response_allow(request_id, raw_input))
        else:
            deny_msg = decision.deny_message or "Error: Permission denied."
            state.denied_tools[tool_call_id] = deny_msg
            await proc.write_json(encode_control_response_deny(request_id, deny_msg))

    async def _cancel_turn_proc(self, proc: StdioJsonProcess) -> None:
        if not proc.is_alive:
            await self.aclose()
            return
        try:
            await proc.write_json(encode_interrupt_request(f"int-{uuid4().hex[:8]}"))
        except OSError:
            await self.aclose()
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CANCEL_WAIT_TIMEOUT_SECONDS
        while loop.time() < deadline:
            remaining = max(0.05, deadline - loop.time())
            try:
                async with asyncio.timeout(remaining):
                    msg = await proc.read_json()
            except TimeoutError, OSError:
                await self.aclose()
                return
            if msg is None:
                await self.aclose()
                return
            if msg.get("type") == "result":
                return
        await self.aclose()


def _handle_stream_event(msg: Mapping[str, Any], state: _ClaudeTurnState) -> AgentEvent | None:
    event = msg.get("event")
    if not isinstance(event, Mapping) or event.get("type") != "content_block_delta":
        return None
    delta = event.get("delta")
    if not isinstance(delta, Mapping):
        return None
    delta_type = delta.get("type")
    if delta_type == "text_delta":
        chunk = delta.get("text")
        if isinstance(chunk, str) and chunk:
            state.streamed_text = True
            state.text_parts.append(chunk)
            return TextDelta(turn=state.turn, delta=chunk)
    elif delta_type == "thinking_delta":
        chunk = delta.get("thinking")
        if isinstance(chunk, str) and chunk:
            state.streamed_reasoning = True
            state.reasoning_parts.append(chunk)
            return ReasoningDelta(turn=state.turn, delta=chunk)
    return None


def _handle_user_tool_results(
    msg: Mapping[str, Any],
    session: Session,
    state: _ClaudeTurnState,
) -> list[AgentEvent]:
    message = msg.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    events: list[AgentEvent] = []
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "tool_result":
            continue
        call_id = str(block.get("tool_use_id") or "")
        if not call_id:
            continue
        text = extract_tool_result_text(block.get("content"))
        was_denied = call_id in state.denied_tools
        is_error = bool(block.get("is_error")) or was_denied
        status = "denied" if was_denied else ("error" if is_error else "success")
        state.completed_tools.add(call_id)
        name = state.started_tools.get(call_id, "tool")
        session.add_tool_message(call_id, text or state.denied_tools.get(call_id, ""))
        events.append(
            ToolCallResult(
                turn=state.turn,
                tool_call_id=call_id,
                name=name,
                result=text or state.denied_tools.get(call_id, ""),
                is_error=is_error,
                status=status,
            )
        )
    return events


def _handle_result(
    msg: Mapping[str, Any],
    session: Session,
    state: _ClaudeTurnState,
    provider: str,
) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    session_id = msg.get("session_id")
    if isinstance(session_id, str) and session_id:
        session.backend_session_id = session_id
        session.backend_transport = "claude_cli"
        session.backend_provider = provider
    for call_id, deny_msg in state.denied_tools.items():
        if call_id in state.completed_tools:
            continue
        state.completed_tools.add(call_id)
        name = state.started_tools.get(call_id, "tool")
        session.add_tool_message(call_id, deny_msg)
        events.append(
            ToolCallResult(
                turn=state.turn,
                tool_call_id=call_id,
                name=name,
                result=deny_msg,
                is_error=True,
                status="denied",
            )
        )
    raw_result = msg.get("result")
    final_text = state.full_text() or (raw_result if isinstance(raw_result, str) else None)
    if final_text and not state.streamed_text and not state.text_parts:
        state.text_parts.append(final_text)
        events.append(TextDelta(turn=state.turn, delta=final_text))
    _ensure_assistant_recorded(session, state, fallback_text=final_text)

    usage = parse_claude_usage(msg.get("usage") if isinstance(msg.get("usage"), Mapping) else None)
    if usage is not None:
        session.record_usage(usage, model_key=f"{provider}:claude_cli")
        events.append(TurnUsage(turn=state.turn, usage=usage, cumulative=session.usage))

    if msg.get("is_error"):
        subtype = str(msg.get("subtype") or "")
        cause = "max_turns" if "max_turns" in subtype else "backend_error"
        error_text = redact_secrets(str(raw_result or subtype or "Claude CLI turn failed."))
        events.append(TurnError(turn=state.turn, message=error_text, cause=cause))
    else:
        events.append(TurnComplete(turn=state.turn, content=final_text, finish_reason="end_turn"))
    return events


def _resolve_claude_tool_call_id(
    body: Mapping[str, Any],
    request_id: str,
    raw_name: str,
    state: _ClaudeTurnState,
) -> str:
    explicit = body.get("tool_use_id")
    if isinstance(explicit, str) and explicit:
        return explicit
    for call_id, started_name in reversed(list(state.started_tools.items())):
        if call_id not in state.completed_tools and started_name == raw_name:
            return call_id
    return f"perm-{request_id}"


def _ensure_assistant_recorded(
    session: Session,
    state: _ClaudeTurnState,
    *,
    fallback_text: str | None = None,
) -> None:
    if state.assistant_recorded:
        return
    content = state.full_text() or fallback_text
    if not content and not state.tool_calls_recorded and not state.reasoning_parts:
        return
    session.add_assistant_message(
        content or None,
        tool_calls=tuple(state.tool_calls_recorded),
        reasoning=state.full_reasoning() or None,
    )
    state.assistant_recorded = True
