from __future__ import annotations

import contextlib
import os
import signal
import subprocess
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

EXIT_WAIT_TIMEOUT = 1.0
METHOD_NOT_FOUND_CODE = -32601


def spawn_lsp_process(command: tuple[str, ...], workspace_root: Path) -> subprocess.Popen[bytes]:
    """Spawn an LSP server subprocess in its own process group with piped stdio."""
    return subprocess.Popen(  # noqa: S603
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(workspace_root),
        start_new_session=True,
    )


def terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an LSP subprocess group with SIGTERM followed by SIGKILL."""
    if proc.poll() is not None:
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
        proc.wait(timeout=EXIT_WAIT_TIMEOUT)


def close_pipe(pipe: Any) -> None:
    """Close a subprocess pipe, ignoring ``OSError`` if already closed."""
    if pipe is None:
        return
    with contextlib.suppress(OSError):
        pipe.close()


def build_initialize_params(
    workspace_root: Path,
    initialization_options: dict[str, Any],
) -> dict[str, Any]:
    """Build standard LSP ``initialize`` request parameters."""
    root_uri = workspace_root.as_uri()
    return {
        "processId": os.getpid(),
        "clientInfo": {"name": "the-harness"},
        "rootPath": str(workspace_root),
        "rootUri": root_uri,
        "workspaceFolders": [{"uri": root_uri, "name": workspace_root.name}],
        "initializationOptions": initialization_options,
        "capabilities": {
            "general": {"positionEncodings": ["utf-16"]},
            "workspace": {
                "configuration": True,
                "workspaceFolders": True,
                "symbol": {"symbolKind": {"valueSet": list(range(1, 27))}},
            },
            "textDocument": {
                "synchronization": {"didSave": True, "dynamicRegistration": False},
                "definition": {"linkSupport": True},
                "references": {},
                "hover": {"contentFormat": ["markdown", "plaintext"]},
                "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                "publishDiagnostics": {"versionSupport": True},
                "implementation": {"linkSupport": True},
                "typeDefinition": {"linkSupport": True},
                "callHierarchy": {"dynamicRegistration": False},
            },
        },
    }


def build_server_request_response(
    request_id: Any,
    method: str,
    params: Any,
    workspace_root: Path,
) -> dict[str, Any]:
    """Build a JSON-RPC response for common server-to-client LSP requests."""
    response: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
    if method == "workspace/configuration":
        items = params.get("items", []) if isinstance(params, dict) else []
        response["result"] = [{} for _ in items]
    elif method in {
        "client/registerCapability",
        "client/unregisterCapability",
        "window/workDoneProgress/create",
    }:
        response["result"] = None
    elif method == "workspace/workspaceFolders":
        response["result"] = [{"uri": workspace_root.as_uri(), "name": workspace_root.name}]
    else:
        response["error"] = {
            "code": METHOD_NOT_FOUND_CODE,
            "message": f"Method not supported: {method}",
        }
    return response
