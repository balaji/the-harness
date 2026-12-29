from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.runtime.backends._acp_protocol import (
    build_agy_acp_command,
    encode_initialize_request,
    encode_method_not_found_error,
    encode_permission_response,
    encode_session_cancel_notification,
    encode_session_load_request,
    encode_session_new_request,
    encode_session_prompt_request,
    encode_session_set_mode_request,
    encode_session_set_model_request,
    extract_acp_content_text,
    extract_acp_usage,
    select_acp_mode_id,
    select_acp_permission_option,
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
    ToolOutputDelta,
    TurnComplete,
    TurnError,
    TurnStart,
    TurnUsage,
)
from the_harness.session import Session, TokenUsage, ToolCallRecord
from the_harness.tools.protocol import ToolContext

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from the_harness.config import Config, ProviderProfile, TransportKind
    from the_harness.runtime.permissions import PermissionMode, PermissionPolicy

HANDSHAKE_TIMEOUT_SECONDS = 20.0
CANCEL_WAIT_TIMEOUT_SECONDS = 2.0

logger = logging.getLogger(__name__)


@dataclass
class _AcpTurnState:
    turn: int
    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    started_tools: dict[str, str] = field(default_factory=dict)
    tool_calls_recorded: list[ToolCallRecord] = field(default_factory=list)
    completed_tools: set[str] = field(default_factory=set)
    denied_tools: dict[str, str] = field(default_factory=dict)
    usage: TokenUsage | None = None

    def full_text(self) -> str:
        return "".join(self.text_parts)

    def full_reasoning(self) -> str:
        return "".join(self.reasoning_parts)


class AgyAcpBackend:
    """Zero-SDK JSON-RPC 2.0 ACP backend driving ``agy acp`` over stdio."""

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
        self._available_modes: list[dict[str, Any]] = []
        self._supports_load_session = False
        self._last_mode: PermissionMode | None = None
        self._next_id = 1
        self._turn_counter = 0
        self._preflight_done = skip_preflight
        self._ctx = ToolContext(workspace_root=self._workspace_root)

    @property
    def transport(self) -> TransportKind:
        """Return ``"agy_acp"``."""
        return "agy_acp"

    @property
    def is_delegated(self) -> bool:
        """Return ``True`` because turns execute inside the ``agy acp`` subprocess."""
        return True

    @property
    def process_pid(self) -> int | None:
        """Return the active subprocess PID, if spawned and alive."""
        if self._proc is not None and self._proc.is_alive:
            return self._proc.pid
        return None

    async def preflight(self) -> None:
        """Verify ``agy`` binary availability and authentication status."""
        if self._preflight_done:
            return
        await preflight_cli_backend(self._profile())
        self._preflight_done = True

    async def run(
        self,
        session: Session,
        user_prompt: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Execute one user turn over the persistent ``agy acp`` stdio subprocess."""
        if user_prompt is not None:
            session.add_user_message(user_prompt)
        try:
            proc, session_id = await self._ensure_session(session)
        except (BackendPreflightError, BackendError, TimeoutError, OSError) as exc:
            cause = exc.cause if isinstance(exc, BackendPreflightError) else "backend_error"
            yield TurnError(turn=self._turn_counter + 1, message=str(exc), cause=cause)
            return

        self._turn_counter += 1
        state = _AcpTurnState(turn=self._turn_counter)
        yield TurnStart(turn=state.turn)
        await self._sync_mode(proc, session_id)

        prompt_req_id = self._alloc_id()
        user_text, user_images = latest_user_payload(session)
        try:
            await proc.write_json(
                encode_session_prompt_request(prompt_req_id, session_id, user_text, user_images)
            )
        except OSError as exc:
            await self.aclose()
            yield TurnError(turn=state.turn, message=f"Failed to send prompt to agy ACP: {exc}")
            return

        try:
            async for event in self._drain_prompt(proc, prompt_req_id, session, state):
                yield event
        except asyncio.CancelledError:
            await self._cancel_turn_proc(proc, session_id, prompt_req_id)
            raise

    async def aclose(self) -> None:
        """Terminate the persistent ``agy acp`` subprocess group cleanly."""
        proc = self._proc
        self._proc = None
        self._active_session_id = None
        self._last_mode = None
        self._available_modes = []
        if proc is not None:
            await proc.aclose()

    def close(self) -> None:
        """Synchronously terminate the persistent ``agy acp`` subprocess group."""
        proc = self._proc
        self._proc = None
        self._active_session_id = None
        self._last_mode = None
        self._available_modes = []
        if proc is not None:
            proc.close_sync()

    def _profile(self) -> ProviderProfile:
        return self._config.active_provider()

    def _alloc_id(self) -> int:
        req_id = self._next_id
        self._next_id += 1
        return req_id

    async def _ensure_session(self, session: Session) -> tuple[StdioJsonProcess, str]:
        desired_sid = session.backend_session_id if session.backend_transport == "agy_acp" else None
        if self._proc is not None and self._proc.is_alive and self._active_session_id:
            if desired_sid is None or desired_sid == self._active_session_id:
                return self._proc, self._active_session_id
            await self.aclose()

        await self.preflight()
        profile = self._profile()
        cmd = build_agy_acp_command(profile)
        env = build_subprocess_env(profile)
        logger.info("Spawning agy ACP backend (resume=%s)", desired_sid or "none")
        proc = await StdioJsonProcess.spawn(cmd, self._workspace_root, env=env)
        self._proc = proc
        try:
            init_resp = await self._send_request(proc, encode_initialize_request(self._alloc_id()))
            agent_caps = init_resp.get("agentCapabilities")
            self._supports_load_session = bool(
                isinstance(agent_caps, Mapping) and agent_caps.get("loadSession")
            )
            if desired_sid and self._supports_load_session:
                sid, modes = await self._open_session(proc, resume_id=desired_sid)
            else:
                sid, modes = await self._open_session(proc, resume_id=None)
            self._active_session_id = sid
            self._available_modes = modes
            session.backend_session_id = sid
            session.backend_transport = "agy_acp"
            session.backend_provider = self._config.provider
            if self._config.model and self._config.model != "default":
                with contextlib.suppress(BackendError, TimeoutError, OSError):
                    await self._send_request(
                        proc,
                        encode_session_set_model_request(self._alloc_id(), sid, self._config.model),
                    )
        except Exception:
            await self.aclose()
            raise
        return proc, sid

    async def _open_session(
        self,
        proc: StdioJsonProcess,
        *,
        resume_id: str | None,
    ) -> tuple[str, list[dict[str, Any]]]:
        req_id = self._alloc_id()
        payload = (
            encode_session_load_request(req_id, resume_id, self._workspace_root)
            if resume_id
            else encode_session_new_request(req_id, self._workspace_root)
        )
        result = await self._send_request(proc, payload)
        sid = str(result.get("sessionId") or resume_id or "")
        if not sid:
            raise BackendError("agy ACP did not return a sessionId.")
        raw_modes = result.get("modes")
        modes: list[dict[str, Any]] = []
        if isinstance(raw_modes, Mapping) and isinstance(raw_modes.get("availableModes"), list):
            modes = [m for m in raw_modes["availableModes"] if isinstance(m, dict)]
        return sid, modes

    async def _sync_mode(self, proc: StdioJsonProcess, session_id: str) -> None:
        current = self._permission_policy.mode
        if current is self._last_mode:
            return
        self._last_mode = current
        mode_id = select_acp_mode_id(current, self._available_modes)
        if mode_id is None:
            return
        with contextlib.suppress(BackendError, TimeoutError, OSError):
            await self._send_request(
                proc,
                encode_session_set_mode_request(self._alloc_id(), session_id, mode_id),
            )

    async def _send_request(
        self,
        proc: StdioJsonProcess,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        req_id = payload["id"]
        await proc.write_json(payload)
        while True:
            async with asyncio.timeout(HANDSHAKE_TIMEOUT_SECONDS):
                msg = await proc.read_json()
            if msg is None:
                stderr = proc.recent_stderr()
                detail = f"agy ACP exited during handshake. {stderr[:400]}".strip()
                raise BackendError(detail)
            if msg.get("id") == req_id and ("result" in msg or "error" in msg):
                if "error" in msg:
                    err = msg["error"]
                    text = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                    raise BackendError(f"agy ACP error: {redact_secrets(str(text))}")
                result = msg.get("result")
                return dict(result) if isinstance(result, Mapping) else {}
            if "method" in msg and "id" in msg:
                await proc.write_json(encode_method_not_found_error(msg["id"], str(msg["method"])))

    async def _drain_prompt(
        self,
        proc: StdioJsonProcess,
        prompt_req_id: int,
        session: Session,
        state: _AcpTurnState,
    ) -> AsyncIterator[AgentEvent]:
        while True:
            msg = await proc.read_json()
            if msg is None:
                stderr = proc.recent_stderr()
                await self.aclose()
                detail = "agy ACP exited unexpectedly."
                if stderr:
                    detail = f"{detail} {stderr[:400]}"
                yield TurnError(turn=state.turn, message=detail, cause="backend_eof")
                return
            if msg.get("id") == prompt_req_id and ("result" in msg or "error" in msg):
                for event in _handle_prompt_response(msg, session, state, self._config.provider):
                    yield event
                return
            async for event in self._dispatch_acp_message(proc, msg, session, state):
                yield event

    async def _dispatch_acp_message(
        self,
        proc: StdioJsonProcess,
        msg: Mapping[str, Any],
        session: Session,
        state: _AcpTurnState,
    ) -> AsyncIterator[AgentEvent]:
        method = msg.get("method")
        if method == "session/update":
            for event in _handle_session_update(msg, session, state):
                yield event
        elif method == "session/request_permission" and "id" in msg:
            async for event in self._handle_permission_request(proc, msg, state):
                yield event
        elif method and "id" in msg:
            await proc.write_json(encode_method_not_found_error(msg["id"], str(method)))

    async def _handle_permission_request(
        self,
        proc: StdioJsonProcess,
        msg: Mapping[str, Any],
        state: _AcpTurnState,
    ) -> AsyncIterator[AgentEvent]:
        req_id = msg["id"]
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), Mapping) else {}
        options = params.get("options") if isinstance(params.get("options"), list) else []
        call_id = str(tool_call.get("toolCallId") or f"perm-{req_id}")
        raw_name = str(
            tool_call.get("title") or tool_call.get("name") or tool_call.get("kind") or "tool"
        )
        raw_input = (
            tool_call.get("rawInput") if isinstance(tool_call.get("rawInput"), Mapping) else {}
        )
        kind = str(tool_call["kind"]) if isinstance(tool_call.get("kind"), str) else None
        locations = (
            [loc for loc in tool_call["locations"] if isinstance(loc, Mapping)]
            if isinstance(tool_call.get("locations"), list)
            else []
        )
        if call_id not in state.started_tools:
            raw_args = json.dumps(dict(raw_input), ensure_ascii=False)
            state.started_tools[call_id] = raw_name
            yield ToolCallStart(
                turn=state.turn, tool_call_id=call_id, name=raw_name, arguments=raw_args
            )
        decision, pending = await evaluate_delegated_permission(
            turn=state.turn,
            tool_call_id=call_id,
            raw_name=raw_name,
            raw_input=raw_input,
            policy=self._permission_policy,
            ctx=self._ctx,
            kind=kind,
            locations=locations,
        )
        if pending is not None:
            yield pending.approval_event
            decision = await resolve_delegated_approval(
                pending,
                policy=self._permission_policy,
            )
        if not decision.allowed:
            state.denied_tools[call_id] = decision.deny_message or "Error: Permission denied."
        option_id = select_acp_permission_option(
            options, allowed=decision.allowed, allow_session=decision.allow_session
        )
        await proc.write_json(encode_permission_response(req_id, option_id=option_id))

    async def _cancel_turn_proc(
        self,
        proc: StdioJsonProcess,
        session_id: str,
        prompt_req_id: int,
    ) -> None:
        if not proc.is_alive:
            await self.aclose()
            return
        try:
            await proc.write_json(encode_session_cancel_notification(session_id))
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
            if msg.get("id") == prompt_req_id and ("result" in msg or "error" in msg):
                return
        await self.aclose()


def _handle_session_update(
    msg: Mapping[str, Any],
    session: Session,
    state: _AcpTurnState,
) -> list[AgentEvent]:
    params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
    update = params.get("update") if isinstance(params.get("update"), Mapping) else {}
    kind = update.get("sessionUpdate")
    if kind == "agent_message_chunk":
        chunk = extract_acp_content_text(update.get("content"))
        if chunk:
            state.text_parts.append(chunk)
            return [TextDelta(turn=state.turn, delta=chunk)]
    elif kind == "agent_thought_chunk":
        chunk = extract_acp_content_text(update.get("content"))
        if chunk:
            state.reasoning_parts.append(chunk)
            return [ReasoningDelta(turn=state.turn, delta=chunk)]
    elif kind == "tool_call":
        return _handle_tool_call_event(update, state)
    elif kind == "tool_call_update":
        return _handle_tool_call_update(update, session, state)
    elif kind == "usage_update":
        parsed = extract_acp_usage(update)
        if parsed is not None:
            state.usage = parsed
    return []


def _handle_tool_call_event(update: Mapping[str, Any], state: _AcpTurnState) -> list[AgentEvent]:
    call_id = str(update.get("toolCallId") or "")
    if not call_id or call_id in state.started_tools:
        return []
    name = str(update.get("title") or update.get("name") or update.get("kind") or "tool")
    raw_input = update.get("rawInput") if isinstance(update.get("rawInput"), Mapping) else {}
    raw_args = json.dumps(dict(raw_input), ensure_ascii=False)
    state.started_tools[call_id] = name
    state.tool_calls_recorded.append(ToolCallRecord(id=call_id, name=name, arguments=raw_args))
    return [ToolCallStart(turn=state.turn, tool_call_id=call_id, name=name, arguments=raw_args)]


def _handle_tool_call_update(
    update: Mapping[str, Any],
    session: Session,
    state: _AcpTurnState,
) -> list[AgentEvent]:
    call_id = str(update.get("toolCallId") or "")
    if not call_id:
        return []
    status_raw = str(update.get("status") or "").lower()
    text = extract_acp_content_text(update.get("content") or update.get("rawOutput"))
    name = state.started_tools.get(call_id, str(update.get("title") or "tool"))
    if status_raw == "in_progress":
        return (
            [ToolOutputDelta(turn=state.turn, tool_call_id=call_id, stream="stdout", chunk=text)]
            if text
            else []
        )
    if status_raw not in {"completed", "failed", "cancelled"}:
        return []
    state.completed_tools.add(call_id)
    was_denied = call_id in state.denied_tools
    is_error = was_denied or status_raw in {"failed", "cancelled"}
    status = "denied" if was_denied else ("error" if is_error else "success")
    result_text = text or state.denied_tools.get(call_id, "")
    session.add_tool_message(call_id, result_text)
    return [
        ToolCallResult(
            turn=state.turn,
            tool_call_id=call_id,
            name=name,
            result=result_text,
            is_error=is_error,
            status=status,
        )
    ]


def _handle_prompt_response(
    msg: Mapping[str, Any],
    session: Session,
    state: _AcpTurnState,
    provider: str,
) -> list[AgentEvent]:
    events: list[AgentEvent] = []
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
    content = state.full_text() or None
    if content or state.tool_calls_recorded or state.reasoning_parts:
        session.add_assistant_message(
            content,
            tool_calls=tuple(state.tool_calls_recorded),
            reasoning=state.full_reasoning() or None,
        )
    if "error" in msg:
        err = msg["error"]
        text = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
        events.append(
            TurnError(turn=state.turn, message=redact_secrets(str(text)), cause="backend_error")
        )
        return events

    result = msg.get("result") if isinstance(msg.get("result"), Mapping) else {}
    usage = extract_acp_usage(
        result.get("usage") if isinstance(result.get("usage"), Mapping) else None
    )
    final_usage = usage or state.usage
    if final_usage is not None:
        session.record_usage(final_usage, model_key=f"{provider}:agy_acp")
        events.append(TurnUsage(turn=state.turn, usage=final_usage, cumulative=session.usage))

    stop_reason = str(result.get("stopReason") or "end_turn")
    if stop_reason == "max_turn_requests":
        events.append(
            TurnError(
                turn=state.turn,
                message="Reached max turns inside agy ACP backend.",
                cause="max_turns",
            )
        )
    else:
        events.append(
            TurnComplete(
                turn=state.turn,
                content=content,
                finish_reason=stop_reason,
                truncated=stop_reason == "max_tokens",
            )
        )
    return events
