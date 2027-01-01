from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from the_harness.runtime.errors import redact_secrets
from the_harness.utils.shell import run_shell_process

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from the_harness.config.hooks_models import HookDefinition, HooksConfig
    from the_harness.config.mcp_models import MCPConfig
    from the_harness.runtime.events import ToolCallStatus, TurnComplete
    from the_harness.session import Session, ToolCallRecord
    from the_harness.tools.protocol import Tool

SessionStartSource = Literal["new", "resume", "clear"]

MAX_HOOK_TOOL_OUTPUT_CHARS = 65_536
MAX_HOOK_FEEDBACK_CHARS = 4_096

_ALLOW_DECISIONS = frozenset({"allow"})
_BLOCK_DECISIONS = frozenset({"block", "deny"})
_ANNOTATION_KEYS = ("annotation", "message", "additionalContext")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HookRunResult:
    """Outcome captured from executing a single lifecycle shell hook."""

    hook: HookDefinition
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str | None = None
    blocked: bool = False
    feedback: str | None = None
    annotation: str | None = None


@dataclass(frozen=True)
class PreToolHookOutcome:
    """Aggregated outcome from running all matching ``PreToolUse`` hooks."""

    blocked: bool
    feedback: str | None = None
    annotations: tuple[str, ...] = ()
    results: tuple[HookRunResult, ...] = ()


@dataclass(frozen=True)
class PostToolHookOutcome:
    """Aggregated outcome from running all matching ``PostToolUse`` hooks."""

    annotations: tuple[str, ...] = ()
    results: tuple[HookRunResult, ...] = ()


def _display_source_path(path: Path | None, workspace_root: Path, fallback: str) -> str:
    if path is None:
        return fallback
    try:
        return path.resolve().relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def collect_untrusted_source_paths(
    hooks_config: HooksConfig,
    mcp_config: MCPConfig | None,
    workspace_root: Path,
) -> tuple[str, ...]:
    """Return sorted relative source paths for untrusted project hooks and stdio MCP servers."""
    trusted = hooks_config.is_project_trusted(workspace_root)
    if trusted:
        return ()
    paths = [
        _display_source_path(hook.source_path, workspace_root, ".agents/hooks.json")
        for hook in hooks_config.skipped_project_hooks(workspace_root)
    ]
    if mcp_config is not None:
        paths.extend(
            _display_source_path(server.source_path, workspace_root, ".agents/mcp_config.json")
            for server in mcp_config.skipped_untrusted_servers(trust_project_stdio=False).values()
        )
    return tuple(sorted(set(paths)))


def format_untrusted_project_hooks_warning(
    hooks_config: HooksConfig,
    workspace_root: Path,
) -> str | None:
    """Return an actionable warning when project hooks are skipped for untrusted workspaces."""
    skipped = hooks_config.skipped_project_hooks(workspace_root)
    if not skipped:
        return None
    sources = sorted(
        {
            _display_source_path(hook.source_path, workspace_root, ".agents/hooks.json")
            for hook in skipped
        }
    )
    count = len(skipped)
    noun = "hook" if count == 1 else "hooks"
    source_list = ", ".join(sources)
    return (
        f"Skipped {count} untrusted project {noun} from {source_list} for "
        f"'{workspace_root}'. Restart in the TUI to approve workspace trust, add this path "
        "to ~/.config/the-harness/trusted_workspaces.json, or export HARNESS_ALLOW_PROJECT_HOOKS=1."
    )


def format_untrusted_project_mcp_warning(
    mcp_config: MCPConfig,
    workspace_root: Path,
    *,
    trusted: bool,
) -> str | None:
    """Return an actionable warning when project/plugin stdio MCP servers are skipped."""
    skipped = mcp_config.skipped_untrusted_servers(trust_project_stdio=trusted)
    if not skipped:
        return None
    sources = sorted(
        {
            _display_source_path(server.source_path, workspace_root, ".agents/mcp_config.json")
            for server in skipped.values()
        }
    )
    count = len(skipped)
    noun = "server" if count == 1 else "servers"
    names = ", ".join(sorted(skipped))
    source_list = ", ".join(sources)
    return (
        f"Skipped {count} untrusted project stdio MCP {noun} ({names}) from {source_list} for "
        f"'{workspace_root}'. Restart in the TUI to approve workspace trust, add this path "
        "to ~/.config/the-harness/trusted_workspaces.json, or export HARNESS_ALLOW_PROJECT_HOOKS=1."
    )


def append_hook_annotations(
    result: str,
    *,
    pre_annotations: Sequence[str] = (),
    post_annotations: Sequence[str] = (),
) -> str:
    """Append non-empty ``PreToolUse``/``PostToolUse`` hook annotations to ``result``."""
    parts = [
        *(f"[PreToolUse hook]: {note}" for note in pre_annotations if note),
        *(f"[PostToolUse hook]: {note}" for note in post_annotations if note),
    ]
    if not parts:
        return result
    suffix = "\n".join(parts)
    if not result:
        return suffix
    return f"{result}\n\n{suffix}"


class HookRunner:
    """Executes configured lifecycle shell hooks with bounded timeouts and JSON stdin payloads."""

    def __init__(
        self,
        hooks_config: HooksConfig,
        workspace_root: Path,
        *,
        get_provider_model: Callable[[], tuple[str, str]] | None = None,
        get_permission_mode: Callable[[], str] | None = None,
        get_secrets: Callable[[], tuple[str, ...]] = tuple,
    ) -> None:
        self._hooks_config = hooks_config
        self._workspace_root = workspace_root
        self._get_provider_model = get_provider_model
        self._get_permission_mode = get_permission_mode
        self._get_secrets = get_secrets
        self._started_sessions: set[str] = set()
        self._warned_untrusted = False

    def has_tool_hooks(self, tool_name: str) -> bool:
        """Return ``True`` when any active ``PreToolUse`` or ``PostToolUse`` hook matches."""
        return bool(
            self._hooks_config.active_hooks_for(
                "PreToolUse",
                workspace_root=self._workspace_root,
                tool_name=tool_name,
            )
            or self._hooks_config.active_hooks_for(
                "PostToolUse",
                workspace_root=self._workspace_root,
                tool_name=tool_name,
            )
        )

    def untrusted_project_hooks_warning(self) -> str | None:
        """Return an actionable warning if untrusted project hooks exist for this workspace."""
        return format_untrusted_project_hooks_warning(self._hooks_config, self._workspace_root)

    async def run_session_start(
        self,
        session: Session,
        *,
        resumed: bool = False,
        source: SessionStartSource = "new",
        force: bool = False,
    ) -> tuple[HookRunResult, ...]:
        """Run active ``SessionStart`` hooks once per session (unless ``force=True``)."""
        if not force and session.id in self._started_sessions:
            return ()
        self._started_sessions.add(session.id)
        self._warn_if_untrusted()
        hooks = self._hooks_config.active_hooks_for(
            "SessionStart",
            workspace_root=self._workspace_root,
        )
        if not hooks:
            return ()
        payload = self._base_payload("SessionStart", session)
        payload["resumed"] = resumed
        payload["source"] = source
        return await self._run_non_blocking_hooks(hooks, payload, tool_name=None)

    async def run_pre_tool_use(
        self,
        *,
        turn: int,
        session: Session,
        tool_call: ToolCallRecord,
        tool: Tool,
        args: dict[str, Any],
    ) -> PreToolHookOutcome:
        """Run matching ``PreToolUse`` hooks sequentially; fail closed on errors or blocks."""
        self._warn_if_untrusted()
        hooks = self._hooks_config.active_hooks_for(
            "PreToolUse",
            workspace_root=self._workspace_root,
            tool_name=tool.name,
        )
        if not hooks:
            return PreToolHookOutcome(blocked=False)

        payload = self._tool_payload(
            "PreToolUse",
            turn=turn,
            session=session,
            tool_call=tool_call,
            tool=tool,
            args=args,
        )
        encoded = json.dumps(payload)
        env = self._build_env("PreToolUse", session.id, tool.name)
        annotations: list[str] = []
        results: list[HookRunResult] = []
        for hook in hooks:
            outcome = await self._execute_pre_hook(hook, encoded, env)
            results.append(outcome)
            if outcome.blocked:
                return PreToolHookOutcome(
                    blocked=True,
                    feedback=outcome.feedback,
                    annotations=tuple(annotations),
                    results=tuple(results),
                )
            if outcome.annotation:
                annotations.append(outcome.annotation)
        return PreToolHookOutcome(
            blocked=False,
            annotations=tuple(annotations),
            results=tuple(results),
        )

    async def run_post_tool_use(  # noqa: PLR0913
        self,
        *,
        turn: int,
        session: Session,
        tool_call: ToolCallRecord,
        tool: Tool,
        args: dict[str, Any],
        tool_output: str,
        status: ToolCallStatus,
        is_error: bool,
    ) -> PostToolHookOutcome:
        """Run matching ``PostToolUse`` hooks sequentially; failures are logged and non-fatal."""
        self._warn_if_untrusted()
        hooks = self._hooks_config.active_hooks_for(
            "PostToolUse",
            workspace_root=self._workspace_root,
            tool_name=tool.name,
        )
        if not hooks:
            return PostToolHookOutcome()

        payload = self._tool_payload(
            "PostToolUse",
            turn=turn,
            session=session,
            tool_call=tool_call,
            tool=tool,
            args=args,
        )
        payload["tool_output"] = _truncate(tool_output, MAX_HOOK_TOOL_OUTPUT_CHARS)
        payload["status"] = status
        payload["is_error"] = is_error
        results = await self._run_non_blocking_hooks(hooks, payload, tool_name=tool.name)
        annotations = tuple(item.annotation for item in results if item.annotation)
        return PostToolHookOutcome(annotations=annotations, results=results)

    async def run_turn_complete(
        self,
        session: Session,
        event: TurnComplete,
    ) -> tuple[HookRunResult, ...]:
        """Run active ``TurnComplete`` hooks sequentially; failures are logged and non-fatal."""
        self._warn_if_untrusted()
        hooks = self._hooks_config.active_hooks_for(
            "TurnComplete",
            workspace_root=self._workspace_root,
        )
        if not hooks:
            return ()
        payload = self._base_payload("TurnComplete", session)
        payload["turn"] = event.turn
        payload["content"] = event.content
        payload["finish_reason"] = event.finish_reason
        payload["truncated"] = event.truncated
        payload["usage"] = session.usage.to_dict()
        return await self._run_non_blocking_hooks(hooks, payload, tool_name=None)

    def _warn_if_untrusted(self) -> None:
        if self._warned_untrusted:
            return
        warning = self.untrusted_project_hooks_warning()
        if warning is not None:
            self._warned_untrusted = True
            logger.warning("%s", warning)

    def _base_payload(self, event_name: str, session: Session) -> dict[str, Any]:
        provider, model = self._get_provider_model() if self._get_provider_model else ("", "")
        permission_mode = self._get_permission_mode() if self._get_permission_mode else ""
        root_str = str(self._workspace_root)
        return {
            "hook_event": event_name,
            "session_id": session.id,
            "workspace_root": root_str,
            "cwd": root_str,
            "provider": provider,
            "model": model,
            "permission_mode": permission_mode,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def _tool_payload(  # noqa: PLR0913
        self,
        event_name: str,
        *,
        turn: int,
        session: Session,
        tool_call: ToolCallRecord,
        tool: Tool,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        payload = self._base_payload(event_name, session)
        payload["turn"] = turn
        payload["tool_call_id"] = tool_call.id
        payload["tool_name"] = tool.name
        payload["tool_input"] = args
        payload["raw_arguments"] = tool_call.arguments
        payload["risk_tier"] = tool.risk_tier
        return payload

    def _build_env(
        self,
        event_name: str,
        session_id: str,
        tool_name: str | None,
        extra_env: tuple[tuple[str, str], ...] = (),
    ) -> dict[str, str]:
        env = dict(os.environ)
        env["HARNESS_HOOK_EVENT"] = event_name
        env["HARNESS_SESSION_ID"] = session_id
        env["HARNESS_WORKSPACE_ROOT"] = str(self._workspace_root)
        if tool_name is not None:
            env["HARNESS_TOOL_NAME"] = tool_name
        if extra_env:
            env.update(extra_env)
        return env

    async def _run_non_blocking_hooks(
        self,
        hooks: Sequence[HookDefinition],
        payload: dict[str, Any],
        *,
        tool_name: str | None,
    ) -> tuple[HookRunResult, ...]:
        encoded = json.dumps(payload)
        secrets = self._get_secrets()
        results: list[HookRunResult] = []
        for hook in hooks:
            hook_cwd = hook.cwd if hook.cwd is not None else self._workspace_root
            env = self._build_env(
                payload["hook_event"], payload["session_id"], tool_name, hook.extra_env
            )
            proc = await run_shell_process(
                hook.command,
                hook_cwd,
                hook.timeout_seconds,
                stdin_data=encoded,
                env=env,
            )
            annotation: str | None = None
            if proc.timed_out or proc.error:
                logger.warning(
                    "%s hook failed (%s): %s",
                    hook.event,
                    redact_secrets(hook.command, secrets),
                    redact_secrets(proc.error or "timed out", secrets),
                )
            elif proc.returncode != 0:
                detail = _extract_text_detail(proc.stdout, proc.stderr, proc.returncode)
                logger.warning(
                    "%s hook exited with code %s (%s): %s",
                    hook.event,
                    proc.returncode,
                    redact_secrets(hook.command, secrets),
                    redact_secrets(detail, secrets),
                )
            else:
                annotation = _extract_annotation(proc.stdout, secrets)
            results.append(
                HookRunResult(
                    hook=hook,
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    timed_out=proc.timed_out,
                    error=proc.error,
                    annotation=annotation,
                )
            )
        return tuple(results)

    async def _execute_pre_hook(
        self,
        hook: HookDefinition,
        encoded_payload: str,
        env: dict[str, str],
    ) -> HookRunResult:
        secrets = self._get_secrets()
        hook_cwd = hook.cwd if hook.cwd is not None else self._workspace_root
        hook_env = {**env, **dict(hook.extra_env)} if hook.extra_env else env
        proc = await run_shell_process(
            hook.command,
            hook_cwd,
            hook.timeout_seconds,
            stdin_data=encoded_payload,
            env=hook_env,
        )
        if proc.timed_out or proc.error:
            reason = _sanitize(proc.error or f"timed out after {hook.timeout_seconds}s", secrets)
            logger.warning(
                "PreToolUse hook failed (%s): %s",
                redact_secrets(hook.command, secrets),
                reason,
            )
            return HookRunResult(
                hook=hook,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=proc.timed_out,
                error=proc.error,
                blocked=True,
                feedback=f"Error: Tool call blocked by PreToolUse hook: {reason}",
            )

        parsed = _parse_json_object(proc.stdout)
        if proc.returncode == 0:
            decision = parsed.get("decision") if parsed is not None else None
            if decision is not None:
                normalized = decision.strip().lower() if isinstance(decision, str) else ""
                if normalized in _BLOCK_DECISIONS:
                    raw_reason = _first_str(parsed, ("reason", "message")) or (
                        proc.stderr.strip() or "Blocked by PreToolUse hook"
                    )
                    reason = _sanitize(raw_reason, secrets)
                    return HookRunResult(
                        hook=hook,
                        returncode=0,
                        stdout=proc.stdout,
                        stderr=proc.stderr,
                        blocked=True,
                        feedback=f"Error: Tool call blocked by PreToolUse hook: {reason}",
                    )
                if normalized not in _ALLOW_DECISIONS:
                    reason = _sanitize(
                        f"unrecognized PreToolUse decision {decision!r}",
                        secrets,
                    )
                    logger.warning(
                        "PreToolUse hook returned unrecognized decision (%s): %s",
                        redact_secrets(hook.command, secrets),
                        reason,
                    )
                    return HookRunResult(
                        hook=hook,
                        returncode=0,
                        stdout=proc.stdout,
                        stderr=proc.stderr,
                        blocked=True,
                        feedback=f"Error: Tool call blocked by PreToolUse hook: {reason}",
                    )
            return HookRunResult(
                hook=hook,
                returncode=0,
                stdout=proc.stdout,
                stderr=proc.stderr,
                annotation=_annotation_from_parsed(parsed, secrets),
            )

        raw_reason = _extract_text_detail(proc.stdout, proc.stderr, proc.returncode, parsed=parsed)
        reason = _sanitize(raw_reason, secrets)
        logger.info(
            "PreToolUse hook blocked tool call (exit %s, %s): %s",
            proc.returncode,
            redact_secrets(hook.command, secrets),
            reason,
        )
        return HookRunResult(
            hook=hook,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            blocked=True,
            feedback=f"Error: Tool call blocked by PreToolUse hook: {reason}",
        )


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _first_str(mapping: dict[str, Any] | None, keys: Sequence[str]) -> str | None:
    if mapping is None:
        return None
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _annotation_from_parsed(
    parsed: dict[str, Any] | None,
    secrets: tuple[str, ...],
) -> str | None:
    note = _first_str(parsed, _ANNOTATION_KEYS)
    return _sanitize(note, secrets) if note else None


def _extract_annotation(stdout: str, secrets: tuple[str, ...]) -> str | None:
    return _annotation_from_parsed(_parse_json_object(stdout), secrets)


def _extract_text_detail(
    stdout: str,
    stderr: str,
    returncode: int | None,
    *,
    parsed: dict[str, Any] | None = None,
) -> str:
    data = parsed if parsed is not None else _parse_json_object(stdout)
    from_json = _first_str(data, ("reason", "message"))
    if from_json:
        return from_json
    if stderr.strip():
        return stderr.strip()
    if stdout.strip():
        return stdout.strip()
    return f"hook exited with code {returncode}"


def _sanitize(text: str, secrets: tuple[str, ...]) -> str:
    return _truncate(redact_secrets(text, secrets), MAX_HOOK_FEEDBACK_CHARS)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...[truncated]"
