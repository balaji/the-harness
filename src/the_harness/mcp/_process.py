from __future__ import annotations

import contextlib
import os
import signal
import subprocess
from typing import TYPE_CHECKING, Any

from the_harness.mcp.protocol import MCPConfigError, MCPConnectionError

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

EXIT_WAIT_TIMEOUT = 1.5
KILL_WAIT_TIMEOUT = 1.0
METHOD_NOT_FOUND_CODE = -32601

_SAFE_BASE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TERM",
        "TMPDIR",
        "TEMP",
        "TMP",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "NODE_PATH",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SYSTEMROOT",
        "COMSPEC",
        "UV_CACHE_DIR",
        "NPM_CONFIG_CACHE",
    }
)
_SAFE_BASE_ENV_PREFIXES: tuple[str, ...] = ("LC_", "XDG_", "DYLD_", "LD_")


def build_mcp_subprocess_env(
    env_vars: Mapping[str, str],
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal subprocess env keeping only safe OS vars and declared ``env_vars``."""
    source = os.environ if base_env is None else base_env
    child_env = {
        key: value
        for key, value in source.items()
        if key in _SAFE_BASE_ENV_KEYS or key.startswith(_SAFE_BASE_ENV_PREFIXES)
    }
    for child_key, host_key in env_vars.items():
        value = source.get(host_key, "").strip()
        if not value:
            raise MCPConfigError(
                f"Missing environment variable '{host_key}' required by MCP server"
            )
        child_env[child_key] = value
    return child_env


def spawn_mcp_process(
    command: tuple[str, ...],
    cwd: Path,
    env: Mapping[str, str],
) -> subprocess.Popen[bytes]:
    """Spawn an MCP server subprocess in its own process group with piped stdio."""
    try:
        return subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=dict(env),
            start_new_session=True,
        )
    except OSError as exc:
        binary = command[0] if command else ""
        raise MCPConnectionError(f"Failed to start MCP server '{binary}': {exc}") from exc


def terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Close stdin for graceful EOF, then terminate the MCP process group if still alive."""
    close_pipe(proc.stdin)
    if proc.poll() is not None:
        return
    try:
        proc.wait(timeout=EXIT_WAIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        pass
    else:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=EXIT_WAIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        pass
    else:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=KILL_WAIT_TIMEOUT)


def close_pipe(pipe: Any) -> None:
    """Close a subprocess pipe, ignoring ``OSError`` if already closed."""
    if pipe is None:
        return
    with contextlib.suppress(OSError):
        pipe.close()


def build_server_request_response(request_id: Any, method: str) -> dict[str, Any]:
    """Build a JSON-RPC response for server-to-client MCP requests."""
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": METHOD_NOT_FOUND_CODE, "message": f"Method not found: {method}"},
    }
