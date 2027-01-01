from __future__ import annotations

import contextlib
import logging
import subprocess
import threading
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from the_harness.lsp._process import (
    EXIT_WAIT_TIMEOUT,
    build_initialize_params,
    build_server_request_response,
    close_pipe,
    spawn_lsp_process,
    terminate_process_group,
)
from the_harness.lsp.protocol import (
    LSPError,
    LSPServerCrashError,
    LSPTimeoutError,
    encode_lsp_message,
    read_lsp_message,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)
DEFAULT_REQUEST_TIMEOUT = 15.0
SHUTDOWN_TIMEOUT = 2.0
MAX_QUEUED_NOTIFICATIONS = 500


@dataclass
class _PendingRequest:
    event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: LSPError | None = None


class StdioLSPClient:
    """Thread-safe JSON-RPC 2.0 LSP client communicating over subprocess stdio."""

    def __init__(
        self,
        command: tuple[str, ...],
        workspace_root: Path,
        *,
        name: str | None = None,
        initialization_options: dict[str, Any] | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self._command = command
        self._workspace_root = workspace_root.resolve()
        self._name = name or (command[0] if command else "lsp")
        self._initialization_options = initialization_options or {}
        self._request_timeout = request_timeout
        self._capabilities: dict[str, Any] = {}
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._notif_cond = threading.Condition()
        self._pending: dict[int, _PendingRequest] = {}
        self._notifications: deque[dict[str, Any]] = deque(maxlen=MAX_QUEUED_NOTIFICATIONS)
        self._notif_seq = 0
        self._next_id = 1
        self._closed = False
        self._dead = False
        self._proc = spawn_lsp_process(self._command, self._workspace_root)
        self._finalizer = weakref.finalize(self, terminate_process_group, self._proc)
        self._stdout_thread = threading.Thread(
            target=self._stdout_reader_loop, name=f"lsp-stdout-{self._name}", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_drain_loop, name=f"lsp-stderr-{self._name}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        try:
            self._initialize()
        except Exception:
            self.close()
            raise

    @property
    def is_alive(self) -> bool:
        """Return whether the subprocess is running and the transport is open."""
        return not self._closed and not self._dead and self._proc.poll() is None

    @property
    def capabilities(self) -> dict[str, Any]:
        """Return the server capabilities advertised during ``initialize``."""
        return dict(self._capabilities)

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        """Send a JSON-RPC request and block until the response or timeout."""
        if not self.is_alive:
            raise LSPServerCrashError(f"LSP server '{self._name}' is not running")
        wait_timeout = self._request_timeout if timeout is None else timeout
        request_id, entry = self._register_pending()
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        try:
            self._send_message(payload)
        except OSError as exc:
            self._pop_pending(request_id)
            self._mark_dead(f"write failed: {exc}")
            raise LSPServerCrashError(f"LSP server '{self._name}' write failed: {exc}") from exc
        if not entry.event.wait(timeout=wait_timeout):
            self._pop_pending(request_id)
            raise LSPTimeoutError(
                f"LSP request '{method}' to '{self._name}' timed out after {wait_timeout}s"
            )
        if entry.error is not None:
            raise entry.error
        return entry.result

    def notify(self, method: str, params: dict[str, Any]) -> None:
        """Send a JSON-RPC notification without waiting for a response."""
        if not self.is_alive:
            return
        try:
            self._send_message({"jsonrpc": "2.0", "method": method, "params": params})
        except OSError as exc:
            logger.debug("LSP[%s] notify '%s' failed: %s", self._name, method, exc)
            self._mark_dead(f"write failed: {exc}")

    def drain_notifications(self) -> list[dict[str, Any]]:
        """Atomically drain and return all queued server notifications."""
        with self._notif_cond:
            drained = list(self._notifications)
            self._notifications.clear()
            return drained

    def wait_for_notifications(self, timeout: float) -> bool:
        """Block up to ``timeout`` seconds until a new notification arrives."""
        if timeout <= 0:
            with self._notif_cond:
                return bool(self._notifications)
        with self._notif_cond:
            if self._notifications:
                return True
            if self._dead or self._closed:
                return False
            seen_seq = self._notif_seq
            self._notif_cond.wait_for(
                lambda: self._notif_seq > seen_seq or self._dead or self._closed,
                timeout=timeout,
            )
            return self._notif_seq > seen_seq

    def close(self) -> None:
        """Gracefully shut down the LSP subprocess and clean up resources."""
        if self._closed:
            return
        self._best_effort_shutdown()
        self._closed = True
        self._mark_dead("client closed")
        close_pipe(self._proc.stdin)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._proc.wait(timeout=EXIT_WAIT_TIMEOUT)
        terminate_process_group(self._proc)
        close_pipe(self._proc.stdout)
        close_pipe(self._proc.stderr)
        self._finalizer.detach()
        self._stdout_thread.join(timeout=0.5)
        self._stderr_thread.join(timeout=0.5)

    def _initialize(self) -> None:
        params = build_initialize_params(self._workspace_root, self._initialization_options)
        result = self.request("initialize", params, timeout=self._request_timeout)
        if isinstance(result, dict) and isinstance(result.get("capabilities"), dict):
            self._capabilities = dict(result["capabilities"])
        self.notify("initialized", {})

    def _best_effort_shutdown(self) -> None:
        if self._dead or self._proc.poll() is not None:
            return
        try:
            self.request("shutdown", {}, timeout=SHUTDOWN_TIMEOUT)
            self.notify("exit", {})
        except LSPError:
            pass

    def _register_pending(self) -> tuple[int, _PendingRequest]:
        with self._pending_lock:
            request_id = self._next_id
            self._next_id += 1
            entry = _PendingRequest()
            self._pending[request_id] = entry
            return request_id, entry

    def _pop_pending(self, request_id: int) -> _PendingRequest | None:
        with self._pending_lock:
            return self._pending.pop(request_id, None)

    def _send_message(self, payload: dict[str, Any]) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            raise OSError("LSP subprocess stdin is closed")
        frame = encode_lsp_message(payload)
        with self._write_lock:
            stdin.write(frame)
            stdin.flush()

    def _stdout_reader_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._mark_dead("stdout unavailable")
            return
        try:
            while True:
                message = read_lsp_message(stdout)
                if message is None:
                    self._mark_dead("server closed stdout")
                    return
                self._dispatch_message(message)
        except (LSPError, OSError, ValueError) as exc:
            if not self._closed:
                logger.debug("LSP[%s] reader stopped: %s", self._name, exc)
            self._mark_dead(str(exc))

    def _stderr_drain_loop(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            for raw_line in stderr:
                text = raw_line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.debug("LSP[%s] stderr: %s", self._name, text)
        except OSError, ValueError:
            pass

    def _dispatch_message(self, message: dict[str, Any]) -> None:
        has_id = "id" in message
        method = message.get("method")
        if has_id and method is None:
            self._resolve_response(message)
        elif has_id and isinstance(method, str):
            response = build_server_request_response(
                message["id"], method, message.get("params"), self._workspace_root
            )
            with contextlib.suppress(OSError):
                self._send_message(response)
        elif isinstance(method, str):
            with self._notif_cond:
                self._notifications.append(message)
                self._notif_seq += 1
                self._notif_cond.notify_all()

    def _resolve_response(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        if not isinstance(request_id, int):
            return
        entry = self._pop_pending(request_id)
        if entry is None:
            return
        error = message.get("error")
        if isinstance(error, dict):
            msg = error.get("message", "Unknown LSP error")
            entry.error = LSPError(f"LSP error ({error.get('code')}): {msg}")
        else:
            entry.result = message.get("result")
        entry.event.set()

    def _mark_dead(self, reason: str) -> None:
        self._dead = True
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        crash = LSPServerCrashError(f"LSP server '{self._name}' stopped: {reason}")
        for entry in pending:
            entry.error = crash
            entry.event.set()
        with self._notif_cond:
            self._notif_cond.notify_all()
