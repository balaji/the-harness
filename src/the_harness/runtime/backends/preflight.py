from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from the_harness.runtime.backends.process import build_subprocess_env, terminate_pid_group
from the_harness.runtime.backends.protocol import BackendPreflightError
from the_harness.runtime.errors import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Mapping

    from the_harness.config import ProviderProfile

DEFAULT_PREFLIGHT_TIMEOUT_SECONDS = 10.0

_DEFAULT_BINARIES: dict[str, tuple[str, ...]] = {
    "claude_cli": ("claude",),
    "agy_acp": ("agy",),
}
_LOGIN_HINTS: dict[str, str] = {
    "claude_cli": "Run 'claude auth login' and try again.",
    "agy_acp": "Run 'agy login' and try again.",
}
_INSTALL_HINTS: dict[str, str] = {
    "claude_cli": "Install Claude Code CLI or set 'command' under [providers.{name}].",
    "agy_acp": "Install Antigravity CLI ('agy') or set 'command' under [providers.{name}].",
}
_UNKNOWN_CMD_MARKERS = (
    "unknown command",
    "unrecognized command",
    "unknown option",
    "flag provided but not defined",
    "no such command",
    "invalid choice",
)

logger = logging.getLogger(__name__)


def resolve_command_binary(profile: ProviderProfile) -> tuple[str, ...]:
    """Resolve and verify the executable command tuple for a CLI backend profile."""
    raw_cmd = profile.command or _DEFAULT_BINARIES.get(profile.transport)
    if not raw_cmd:
        raise BackendPreflightError(
            f"Provider '{profile.name}' ({profile.transport}) has no configured command.",
            cause="missing_binary",
        )
    executable = raw_cmd[0]
    if _executable_exists(executable):
        return raw_cmd
    hint = _INSTALL_HINTS.get(profile.transport, "Configure 'command' under [providers.{name}].")
    formatted_hint = hint.format(name=profile.name)
    raise BackendPreflightError(
        f"CLI binary '{executable}' for provider '{profile.name}' was not found. {formatted_hint}",
        cause="missing_binary",
    )


async def preflight_cli_backend(
    profile: ProviderProfile,
    *,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float = DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
) -> None:
    """Verify CLI binary availability and authentication asynchronously."""
    if not profile.is_cli_backend:
        return
    base_cmd = resolve_command_binary(profile)
    sanitized_env = build_subprocess_env(profile, env)
    if _skip_auth_check_for_api_key(profile, sanitized_env):
        return
    check_cmd = _build_auth_check_command(profile, base_cmd)
    if check_cmd is None:
        return
    returncode, stdout, stderr = await _run_check_async(check_cmd, sanitized_env, timeout_seconds)
    _evaluate_auth_result(profile, returncode, stdout, stderr)


def preflight_cli_backend_sync(
    profile: ProviderProfile,
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
) -> None:
    """Verify CLI binary availability and authentication synchronously."""
    if not profile.is_cli_backend:
        return
    base_cmd = resolve_command_binary(profile)
    sanitized_env = build_subprocess_env(profile, env)
    if _skip_auth_check_for_api_key(profile, sanitized_env):
        return
    check_cmd = _build_auth_check_command(profile, base_cmd)
    if check_cmd is None:
        return
    returncode, stdout, stderr = _run_check_sync(check_cmd, sanitized_env, timeout)
    _evaluate_auth_result(profile, returncode, stdout, stderr)


def _executable_exists(executable: str) -> bool:
    if os.sep in executable or (os.altsep and os.altsep in executable):
        path = Path(executable).expanduser()
        return path.is_file() and os.access(path, os.X_OK)
    return shutil.which(executable) is not None


def _skip_auth_check_for_api_key(profile: ProviderProfile, env: Mapping[str, str]) -> bool:
    if profile.transport == "claude_cli" and profile.inherit_api_key_env:
        return bool(
            env.get("ANTHROPIC_API_KEY", "").strip() or env.get("ANTHROPIC_AUTH_TOKEN", "").strip()
        )
    if profile.transport == "agy_acp" and profile.inherit_api_key_env:
        return bool(env.get("GEMINI_API_KEY", "").strip() or env.get("GOOGLE_API_KEY", "").strip())
    return False


def _build_auth_check_command(
    profile: ProviderProfile,
    base_cmd: tuple[str, ...],
) -> tuple[str, ...] | None:
    if profile.transport == "claude_cli":
        return (*base_cmd, "auth", "status")
    if profile.transport == "agy_acp":
        prefix = base_cmd[:-1] if len(base_cmd) > 1 and base_cmd[-1] == "acp" else base_cmd
        return (*prefix, "login", "--status")
    return None


async def _run_check_async(
    cmd: tuple[str, ...],
    env: dict[str, str],
    timeout_seconds: float,
) -> tuple[int, str, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        raise BackendPreflightError(
            f"Failed to execute preflight command '{cmd[0]}': {exc}",
            cause="missing_binary",
        ) from exc
    try:
        out_bytes, err_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError as exc:
        terminate_pid_group(proc.pid, signal.SIGKILL)
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        raise BackendPreflightError(
            f"Timed out checking authentication status for '{cmd[0]}'.",
            cause="auth_check_timeout",
        ) from exc
    return (
        proc.returncode if proc.returncode is not None else 1,
        out_bytes.decode("utf-8", errors="replace"),
        err_bytes.decode("utf-8", errors="replace"),
    )


def _run_check_sync(
    cmd: tuple[str, ...],
    env: dict[str, str],
    timeout: float,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        raise BackendPreflightError(
            f"Failed to execute preflight command '{cmd[0]}': {exc}",
            cause="missing_binary",
        ) from exc
    try:
        out_bytes, err_bytes = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        terminate_pid_group(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=1.0)
        raise BackendPreflightError(
            f"Timed out checking authentication status for '{cmd[0]}'.",
            cause="auth_check_timeout",
        ) from exc
    return (
        proc.returncode if proc.returncode is not None else 1,
        out_bytes.decode("utf-8", errors="replace"),
        err_bytes.decode("utf-8", errors="replace"),
    )


def _evaluate_auth_result(
    profile: ProviderProfile,
    returncode: int,
    stdout: str,
    stderr: str,
) -> None:
    hint = _LOGIN_HINTS.get(profile.transport, "Authenticate the CLI and try again.")
    if returncode == 0:
        if _json_reports_logged_out(stdout):
            raise BackendPreflightError(
                f"Provider '{profile.name}' ({profile.transport}) is not authenticated. {hint}",
                cause="auth_required",
            )
        return
    combined = f"{stdout}\n{stderr}".lower()
    if any(marker in combined for marker in _UNKNOWN_CMD_MARKERS):
        logger.debug(
            "Skipping auth status check for provider '%s': subcommand unsupported",
            profile.name,
        )
        return
    detail = redact_secrets((stderr or stdout).strip())
    message = f"Provider '{profile.name}' ({profile.transport}) is not authenticated. {hint}"
    if detail:
        message = f"{message} ({detail[:200]})"
    raise BackendPreflightError(
        message,
        cause="auth_required",
    )


def _json_reports_logged_out(stdout: str) -> bool:
    text = stdout.strip()
    if not text.startswith("{"):
        return False
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("loggedIn") is False:
        return True
    return payload.get("authenticated") is False
