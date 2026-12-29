from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from the_harness.runtime.events import ApprovalRequired
from the_harness.runtime.permissions import (
    ApprovalRequest,
    PermissionPolicy,
    format_fail_closed_denial,
    format_user_denial,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.tools.protocol import RiskTier, ToolContext

_TOOL_NAME_MAP: dict[str, tuple[str, RiskTier]] = {
    "read": ("Read", "read_only"),
    "read_file": ("Read", "read_only"),
    "view_file": ("Read", "read_only"),
    "write": ("Write", "write"),
    "write_file": ("Write", "write"),
    "write_to_file": ("Write", "write"),
    "edit": ("Edit", "write"),
    "edit_file": ("Edit", "write"),
    "multiedit": ("Edit", "write"),
    "replace_file_content": ("Edit", "write"),
    "glob": ("Glob", "read_only"),
    "find_by_name": ("Glob", "read_only"),
    "list_dir": ("Glob", "read_only"),
    "grep": ("Grep", "read_only"),
    "grep_search": ("Grep", "read_only"),
    "bash": ("Bash", "execute"),
    "run_command": ("Bash", "execute"),
    "execute_command": ("Bash", "execute"),
    "shell": ("Bash", "execute"),
    "webfetch": ("WebFetch", "read_only"),
    "read_url_content": ("WebFetch", "read_only"),
    "websearch": ("WebSearch", "read_only"),
    "search_web": ("WebSearch", "read_only"),
    "lsp": ("LSP", "read_only"),
    "skill": ("Skill", "read_only"),
}

_KIND_TO_CANONICAL: dict[str, tuple[str, RiskTier]] = {
    "read": ("Read", "read_only"),
    "search": ("Grep", "read_only"),
    "think": ("Skill", "read_only"),
    "fetch": ("WebFetch", "read_only"),
    "edit": ("Edit", "write"),
    "delete": ("Write", "write"),
    "move": ("Write", "write"),
    "execute": ("Bash", "execute"),
    "other": ("Bash", "execute"),
}

_PATH_ALIASES = ("file_path", "filePath", "TargetFile", "AbsolutePath", "path", "DirectoryPath")
_BASH_DIR_ALIASES = ("cwd", "Cwd", "workdir")
_COMMAND_ALIASES = ("command", "CommandLine", "cmd")
_URL_ALIASES = ("url", "Url", "uri")


@dataclass(frozen=True)
class _DelegatedTool:
    name: str
    risk_tier: RiskTier


@dataclass(frozen=True)
class PendingDelegatedApproval:
    """Prepared approval state avoiding duplicate normalization and policy evaluation."""

    approval_event: ApprovalRequired
    request: ApprovalRequest
    session_scope: str | None
    is_sensitive: bool


@dataclass(frozen=True)
class DelegatedPermissionDecision:
    """Outcome of evaluating a CLI backend's permission callback through ``PermissionPolicy``."""

    allowed: bool
    allow_session: bool = False
    deny_message: str | None = None
    approval_event: ApprovalRequired | None = None


def normalize_delegated_tool(
    raw_name: str,
    raw_input: Mapping[str, Any] | None,
    *,
    kind: str | None = None,
    locations: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, RiskTier, dict[str, Any]]:
    """Map CLI tool names/inputs onto canonical harness tool names, risk tiers, and args."""
    args: dict[str, Any] = dict(raw_input) if isinstance(raw_input, Mapping) else {}
    canonical_name, risk_tier = _resolve_canonical_tool(
        raw_name, args, kind=kind, locations=locations
    )
    _normalize_path_arg(canonical_name, args, locations)
    _normalize_command_arg(canonical_name, args)
    _normalize_url_arg(canonical_name, args)
    return canonical_name, risk_tier, args


def _resolve_canonical_tool(
    raw_name: str,
    args: Mapping[str, Any],
    *,
    kind: str | None,
    locations: Sequence[Mapping[str, Any]],
) -> tuple[str, RiskTier]:
    key = raw_name.strip().lower()
    if key in _TOOL_NAME_MAP:
        return _TOOL_NAME_MAP[key]
    if kind and kind.strip().lower() in _KIND_TO_CANONICAL:
        return _KIND_TO_CANONICAL[kind.strip().lower()]
    if any(isinstance(args.get(alias), str) and args[alias].strip() for alias in _COMMAND_ALIASES):
        return ("Bash", "execute")
    if _has_path_hint(args, locations):
        return ("Edit", "execute")
    return (raw_name.strip() or "tool", "execute")


def _has_path_hint(args: Mapping[str, Any], locations: Sequence[Mapping[str, Any]]) -> bool:
    if any(isinstance(args.get(alias), str) and args[alias].strip() for alias in _PATH_ALIASES):
        return True
    return any(
        isinstance(loc, Mapping) and isinstance(loc.get("path"), str) and loc["path"].strip()
        for loc in locations
    )


async def evaluate_delegated_permission(  # noqa: PLR0913
    *,
    turn: int,
    tool_call_id: str,
    raw_name: str,
    raw_input: Mapping[str, Any] | None,
    policy: PermissionPolicy,
    ctx: ToolContext,
    kind: str | None = None,
    locations: Sequence[Mapping[str, Any]] = (),
) -> tuple[DelegatedPermissionDecision, PendingDelegatedApproval | None]:
    """Evaluate a host-consulted CLI permission request via ``PermissionPolicy``.

    Returns ``(decision, pending_approval)``. When ``pending_approval`` is not ``None``,
    emit ``pending_approval.approval_event`` before calling ``resolve_delegated_approval()``
    so the TUI marks the tool card awaiting approval without re-evaluating policy.
    """
    canonical_name, risk_tier, normalized_args = normalize_delegated_tool(
        raw_name, raw_input, kind=kind, locations=locations
    )
    tool = _DelegatedTool(name=canonical_name, risk_tier=risk_tier)
    evaluation = policy.evaluate(tool, normalized_args, ctx)  # type: ignore[arg-type]
    if evaluation.action == "allow":
        return DelegatedPermissionDecision(allowed=True), None
    if evaluation.action == "deny":
        return DelegatedPermissionDecision(allowed=False, deny_message=evaluation.reason), None
    raw_args_json = json.dumps(normalized_args, ensure_ascii=False)
    approval_event = ApprovalRequired(
        turn=turn,
        tool_call_id=tool_call_id,
        name=canonical_name,
        arguments=raw_args_json,
        reason=evaluation.reason,
        risk_tier=risk_tier,
        mode=policy.mode,
        is_sensitive=evaluation.is_sensitive,
        is_external=evaluation.is_external,
        allow_session_allowed=evaluation.allow_session_allowed,
        session_scope=evaluation.session_scope,
        target_paths=tuple(str(p) for p in evaluation.target_paths),
    )
    if policy.approval_callback is None:
        return (
            DelegatedPermissionDecision(
                allowed=False,
                deny_message=format_fail_closed_denial(evaluation.reason),
                approval_event=approval_event,
            ),
            None,
        )
    request = ApprovalRequest(
        tool_call_id=tool_call_id,
        tool_name=canonical_name,
        arguments=raw_args_json,
        parsed_args=normalized_args,
        risk_tier=risk_tier,
        mode=policy.mode,
        reason=evaluation.reason,
        is_sensitive=evaluation.is_sensitive,
        is_external=evaluation.is_external,
        allow_session_allowed=evaluation.allow_session_allowed,
        session_scope=evaluation.session_scope,
        target_paths=evaluation.target_paths,
    )
    pending = PendingDelegatedApproval(
        approval_event=approval_event,
        request=request,
        session_scope=evaluation.session_scope,
        is_sensitive=evaluation.is_sensitive,
    )
    return DelegatedPermissionDecision(allowed=False, approval_event=approval_event), pending


async def resolve_delegated_approval(
    pending: PendingDelegatedApproval,
    *,
    policy: PermissionPolicy,
) -> DelegatedPermissionDecision:
    """Invoke ``policy.approval_callback`` for an already-evaluated approval request."""
    callback = policy.approval_callback
    if callback is None:
        return DelegatedPermissionDecision(
            allowed=False,
            deny_message=format_fail_closed_denial(pending.approval_event.reason),
            approval_event=pending.approval_event,
        )
    decision = await callback(pending.request)
    if decision.action == "allow_session":
        policy.record_session_grant(pending.session_scope, is_sensitive=pending.is_sensitive)
        return DelegatedPermissionDecision(
            allowed=True, allow_session=True, approval_event=pending.approval_event
        )
    if decision.action == "allow_once":
        return DelegatedPermissionDecision(allowed=True, approval_event=pending.approval_event)
    return DelegatedPermissionDecision(
        allowed=False,
        deny_message=format_user_denial(decision.feedback),
        approval_event=pending.approval_event,
    )


def _normalize_path_arg(
    canonical_name: str,
    args: dict[str, Any],
    locations: Sequence[Mapping[str, Any]],
) -> None:
    if canonical_name == "Bash":
        target_key = "cwd"
        aliases: tuple[str, ...] = _BASH_DIR_ALIASES
    elif canonical_name in {"Read", "Write", "Edit"}:
        target_key = "file_path"
        aliases = _PATH_ALIASES
    elif canonical_name in {"Glob", "Grep"}:
        target_key = "path"
        aliases = _PATH_ALIASES
    else:
        return
    if isinstance(args.get(target_key), str) and args[target_key].strip():
        return
    for alias in aliases:
        value = args.get(alias)
        if isinstance(value, str) and value.strip():
            args[target_key] = value.strip()
            return
    if canonical_name == "Bash":
        return
    for loc in locations:
        raw_loc = loc.get("path") if isinstance(loc, Mapping) else None
        if isinstance(raw_loc, str) and raw_loc.strip():
            args[target_key] = raw_loc.strip()
            return


def _normalize_command_arg(canonical_name: str, args: dict[str, Any]) -> None:
    if canonical_name != "Bash":
        return
    if isinstance(args.get("command"), str) and args["command"].strip():
        return
    for alias in _COMMAND_ALIASES:
        value = args.get(alias)
        if isinstance(value, str) and value.strip():
            args["command"] = value.strip()
            return


def _normalize_url_arg(canonical_name: str, args: dict[str, Any]) -> None:
    if canonical_name != "WebFetch":
        return
    if isinstance(args.get("url"), str) and args["url"].strip():
        return
    for alias in _URL_ALIASES:
        value = args.get(alias)
        if isinstance(value, str) and value.strip():
            args["url"] = value.strip()
            return
