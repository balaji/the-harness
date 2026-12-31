from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from the_harness.config.models import PermissionRules
from the_harness.runtime.guardrails import (
    PathInspection,
    compute_session_scope,
    inspect_tool_paths,
    is_external_network_tool,
    is_mcp_tool,
)
from the_harness.runtime.permission_rules import match_allow_rule, match_deny_rule

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.tools.protocol import RiskTier, Tool, ToolContext

PermissionAction = Literal["allow", "ask", "deny"]
ApprovalAction = Literal["allow_once", "allow_session", "deny"]

logger = logging.getLogger(__name__)


class PermissionMode(StrEnum):
    """Execution permission modes controlling automatic tool approval."""

    plan = "plan"
    ask = "ask"
    auto_edit = "auto_edit"
    auto = "auto"


DEFAULT_PERMISSION_MODE: PermissionMode = PermissionMode.auto


PERMISSION_MODE_CYCLE: tuple[PermissionMode, ...] = (
    PermissionMode.plan,
    PermissionMode.ask,
    PermissionMode.auto_edit,
    PermissionMode.auto,
)


def next_permission_mode(mode: PermissionMode) -> PermissionMode:
    """Return the next permission mode in the interactive cycling order."""
    idx = PERMISSION_MODE_CYCLE.index(mode)
    return PERMISSION_MODE_CYCLE[(idx + 1) % len(PERMISSION_MODE_CYCLE)]


@dataclass(frozen=True)
class ApprovalDecision:
    """User or handler decision returned for a gated tool invocation."""

    action: ApprovalAction
    feedback: str | None = None

    @classmethod
    def allow_once(cls) -> ApprovalDecision:
        """Approve this single invocation without caching."""
        return cls(action="allow_once")

    @classmethod
    def allow_session(cls) -> ApprovalDecision:
        """Approve this invocation and cache its scope for the current session."""
        return cls(action="allow_session")

    @classmethod
    def deny(cls, feedback: str | None = None) -> ApprovalDecision:
        """Deny this invocation with optional feedback passed back to the model."""
        return cls(action="deny", feedback=feedback)


@dataclass(frozen=True)
class ApprovalRequest:
    """Payload passed to an approval callback before running a gated tool call."""

    tool_call_id: str
    tool_name: str
    arguments: str
    parsed_args: dict[str, Any]
    risk_tier: RiskTier
    mode: PermissionMode
    reason: str
    is_sensitive: bool = False
    is_external: bool = False
    is_sandbox_escalation: bool = False
    allow_session_allowed: bool = True
    session_scope: str | None = None
    target_paths: tuple[Path, ...] = ()


ApprovalCallback = Callable[[ApprovalRequest], Awaitable[ApprovalDecision]]


@dataclass(frozen=True)
class PermissionEvaluation:
    """Policy verdict produced before executing a validated tool call."""

    action: PermissionAction
    reason: str
    is_sensitive: bool = False
    is_external: bool = False
    is_sandbox_escalation: bool = False
    allow_session_allowed: bool = True
    session_scope: str | None = None
    target_paths: tuple[Path, ...] = ()


class PermissionPolicy:
    """Stateful permission policy enforcing modes, boundaries, and secret guardrails."""

    def __init__(
        self,
        mode: PermissionMode | str = DEFAULT_PERMISSION_MODE,
        approval_callback: ApprovalCallback | None = None,
        rules: PermissionRules | None = None,
    ) -> None:
        self._mode = PermissionMode(mode)
        self._approval_callback = approval_callback
        self._rules = rules or PermissionRules()
        self._session_grants: set[str] = set()

    @property
    def mode(self) -> PermissionMode:
        """Return the active permission mode."""
        return self._mode

    @mode.setter
    def mode(self, value: PermissionMode | str) -> None:
        """Update the active permission mode."""
        self._mode = PermissionMode(value)

    @property
    def approval_callback(self) -> ApprovalCallback | None:
        """Return the configured async approval callback, if any."""
        return self._approval_callback

    @approval_callback.setter
    def approval_callback(self, callback: ApprovalCallback | None) -> None:
        """Attach or clear the async approval callback for gated tool calls."""
        self._approval_callback = callback

    def evaluate(
        self,
        tool: Tool,
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> PermissionEvaluation:
        """Evaluate whether ``tool`` with ``args`` should allow, ask, or deny."""
        inspection = inspect_tool_paths(tool.name, args, ctx)
        is_sensitive = bool(inspection.sensitive_paths)
        is_external = (
            bool(inspection.external_paths)
            or is_external_network_tool(tool.name)
            or is_mcp_tool(tool.name)
        )
        is_spill_exempt = tool.risk_tier == "read_only" and inspection.all_allowed_read_paths
        effective_external = is_external and not is_spill_exempt
        scope = compute_session_scope(tool.name, args, inspection)

        deny_match = match_deny_rule(
            tool.name,
            args,
            inspection,
            self._rules,
            workspace_root=ctx.workspace_root,
        )
        if deny_match is not None:
            return self._evaluate_deny_rule(
                tool,
                deny_match,
                inspection,
                is_sensitive=is_sensitive,
                is_external=is_external,
            )

        is_sandbox_escalation = _is_sandbox_escalation(tool.name, args, ctx)

        if is_sensitive:
            return self._evaluate_sensitive(
                tool,
                inspection,
                is_external=is_external,
                is_sandbox_escalation=is_sandbox_escalation,
            )

        if self._mode is PermissionMode.plan:
            return self._evaluate_plan(tool, inspection, effective_external=effective_external)

        if is_sandbox_escalation:
            return self._evaluate_sandbox_escalation(inspection)

        return self._evaluate_standard(
            tool,
            args,
            ctx,
            inspection,
            effective_external=effective_external,
            is_spill_exempt=is_spill_exempt,
            scope=scope,
        )

    def _evaluate_standard(  # noqa: PLR0913
        self,
        tool: Tool,
        args: dict[str, Any],
        ctx: ToolContext,
        inspection: PathInspection,
        *,
        effective_external: bool,
        is_spill_exempt: bool,
        scope: str | None,
    ) -> PermissionEvaluation:
        allow_reason = self._auto_allow_reason(
            tool, effective_external=effective_external, is_spill_exempt=is_spill_exempt
        )
        if allow_reason is None:
            allow_rule = match_allow_rule(
                tool.name,
                args,
                inspection,
                self._rules,
                workspace_root=ctx.workspace_root,
            )
            if allow_rule is not None:
                allow_reason = f"Allowed by allow rule '{allow_rule}'"
        if allow_reason is not None:
            return self._allow(
                allow_reason, inspection, is_external=effective_external, scope=scope
            )

        if scope is not None and scope in self._session_grants:
            return self._allow(
                f"Allowed by session grant '{scope}'",
                inspection,
                is_external=effective_external,
                scope=scope,
            )

        return PermissionEvaluation(
            action="ask",
            reason=_ask_reason(tool, args, inspection, effective_external=effective_external),
            is_sensitive=False,
            is_external=effective_external,
            allow_session_allowed=scope is not None,
            session_scope=scope,
            target_paths=inspection.resolved_paths,
        )

    def record_session_grant(self, scope: str | None, *, is_sensitive: bool = False) -> bool:
        """Cache ``scope`` for the session unless disabled or sensitive."""
        if is_sensitive or not scope:
            logger.debug(
                "Skipping session grant (scope=%s, is_sensitive=%s)",
                scope,
                is_sensitive,
            )
            return False
        self._session_grants.add(scope)
        return True

    def has_session_grant(self, scope: str) -> bool:
        """Return ``True`` if ``scope`` has been granted for this session."""
        return scope in self._session_grants

    def clear_session_grants(self) -> None:
        """Clear all session-scoped permission grants."""
        self._session_grants.clear()

    def _auto_allow_reason(
        self,
        tool: Tool,
        *,
        effective_external: bool,
        is_spill_exempt: bool,
    ) -> str | None:
        if self._mode is PermissionMode.auto:
            return "Allowed by auto mode"
        if tool.risk_tier == "read_only" and not effective_external:
            return (
                "Allowed session Bash spill file read"
                if is_spill_exempt
                else "Allowed workspace read-only tool"
            )
        if (
            self._mode is PermissionMode.auto_edit
            and tool.risk_tier == "write"
            and not effective_external
        ):
            return "Allowed workspace write in auto_edit mode"
        return None

    def _evaluate_deny_rule(
        self,
        tool: Tool,
        deny_rule: str,
        inspection: PathInspection,
        *,
        is_sensitive: bool,
        is_external: bool,
    ) -> PermissionEvaluation:
        return PermissionEvaluation(
            action="deny",
            reason=format_rule_denial(tool.name, deny_rule),
            is_sensitive=is_sensitive,
            is_external=is_external,
            allow_session_allowed=False,
            session_scope=None,
            target_paths=inspection.resolved_paths,
        )

    def _evaluate_sensitive(
        self,
        tool: Tool,
        inspection: PathInspection,
        *,
        is_external: bool,
        is_sandbox_escalation: bool = False,
    ) -> PermissionEvaluation:
        target_name = inspection.sensitive_paths[0].name
        detail = f"Access to sensitive file '{target_name}' is protected"
        if self._mode is PermissionMode.plan:
            return PermissionEvaluation(
                action="deny",
                reason=format_plan_denial(tool.name, detail),
                is_sensitive=True,
                is_external=is_external,
                is_sandbox_escalation=is_sandbox_escalation,
                allow_session_allowed=False,
                session_scope=None,
                target_paths=inspection.resolved_paths,
            )
        reason = f"{detail} and requires explicit per-call approval"
        if is_sandbox_escalation:
            reason = (
                f"{detail} and Bash requested execution outside the OS sandbox "
                "(unsandboxed=true); explicit per-call approval required"
            )
        return PermissionEvaluation(
            action="ask",
            reason=reason,
            is_sensitive=True,
            is_external=is_external or is_sandbox_escalation,
            is_sandbox_escalation=is_sandbox_escalation,
            allow_session_allowed=False,
            session_scope=None,
            target_paths=inspection.resolved_paths,
        )

    def _evaluate_plan(
        self,
        tool: Tool,
        inspection: PathInspection,
        *,
        effective_external: bool,
    ) -> PermissionEvaluation:
        if tool.risk_tier == "read_only" and not effective_external:
            return self._allow(
                "Allowed workspace read-only tool in plan mode",
                inspection,
                is_external=False,
                scope=tool.name,
            )
        detail = _plan_block_detail(tool, effective_external=effective_external)
        return PermissionEvaluation(
            action="deny",
            reason=format_plan_denial(tool.name, detail),
            is_sensitive=False,
            is_external=effective_external,
            allow_session_allowed=False,
            session_scope=None,
            target_paths=inspection.resolved_paths,
        )

    @staticmethod
    def _evaluate_sandbox_escalation(inspection: PathInspection) -> PermissionEvaluation:
        return PermissionEvaluation(
            action="ask",
            reason="Bash requested execution outside the OS sandbox (unsandboxed=true)",
            is_sensitive=False,
            is_external=True,
            is_sandbox_escalation=True,
            allow_session_allowed=False,
            session_scope=None,
            target_paths=inspection.resolved_paths,
        )

    @staticmethod
    def _allow(
        reason: str,
        inspection: PathInspection,
        *,
        is_external: bool,
        scope: str | None,
    ) -> PermissionEvaluation:
        return PermissionEvaluation(
            action="allow",
            reason=reason,
            is_sensitive=False,
            is_external=is_external,
            allow_session_allowed=scope is not None,
            session_scope=scope,
            target_paths=inspection.resolved_paths,
        )


def format_rule_denial(tool_name: str, rule: str) -> str:
    """Format a hard-denial message for a declarative permission rule."""
    return (
        f"Error: Permission denied — {tool_name} matches denied rule '{rule}' in permission config."
    )


def format_plan_denial(tool_name: str, detail: str) -> str:
    """Format a hard-denial message for read-only Plan mode."""
    return (
        f"Error: Permission denied — currently in read-only Plan mode. "
        f"{tool_name} is not allowed: {detail}."
    )


def format_fail_closed_denial(reason: str) -> str:
    """Format a denial message when approval is required without a handler."""
    return f"Error: Permission denied — {reason}, and no approval handler is configured."


def format_user_denial(feedback: str | None) -> str:
    """Format a denial message preserving any non-empty user feedback verbatim."""
    if feedback is not None and feedback.strip():
        return f"Error: Permission denied by user. Feedback: {feedback}"
    return "Error: Permission denied by user."


def _plan_block_detail(tool: Tool, *, effective_external: bool) -> str:
    if is_mcp_tool(tool.name):
        return "external MCP tool calls are blocked"
    if is_external_network_tool(tool.name):
        return "external network access is blocked"
    if effective_external:
        return "paths outside the workspace root are blocked"
    if tool.risk_tier == "write":
        return "modifying files is blocked"
    return "executing commands is blocked"


def _ask_reason(
    tool: Tool,
    args: dict[str, Any],
    inspection: PathInspection,
    *,
    effective_external: bool,
) -> str:
    network_reason = _network_ask_reason(tool.name, args)
    if network_reason is not None:
        return network_reason
    mcp_reason = _mcp_ask_reason(tool.name)
    if mcp_reason is not None:
        return mcp_reason
    if effective_external:
        target = inspection.external_paths[0]
        return f"{tool.name} targets path outside workspace root ({target})"
    if tool.risk_tier == "write":
        return f"{tool.name} modifies workspace files"
    if tool.risk_tier == "execute":
        return _execute_ask_reason(tool.name, args)
    return f"{tool.name} requires approval"


def _is_sandbox_escalation(tool_name: str, args: dict[str, Any], ctx: ToolContext) -> bool:
    return tool_name == "Bash" and args.get("unsandboxed") is True and ctx.sandbox.enabled


def _execute_ask_reason(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name == "TaskStop":
        return "TaskStop terminates a background shell task"
    if tool_name == "Bash" and args.get("run_in_background") is True:
        return "Bash launches a background shell command"
    return f"{tool_name} executes shell commands"


def _mcp_ask_reason(tool_name: str) -> str | None:
    if not is_mcp_tool(tool_name):
        return None
    parts = tool_name.split("__", 2)
    if len(parts) == 3 and parts[1] and parts[2]:
        return f"{tool_name} invokes external MCP server '{parts[1]}' tool '{parts[2]}'"
    return f"{tool_name} invokes an external MCP server tool"


def _network_ask_reason(tool_name: str, args: dict[str, Any]) -> str | None:
    if tool_name == "WebFetch":
        raw_url = args.get("url")
        if isinstance(raw_url, str) and raw_url.strip():
            return f"WebFetch accesses external URL ({raw_url.strip()})"
        return "WebFetch accesses an external URL"
    if tool_name == "WebSearch":
        return "WebSearch sends a query to an external web search provider"
    return None
