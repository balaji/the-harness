from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from the_harness.runtime.errors import redact_secrets

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from the_harness.config import ProviderProfile, TransportKind

DEFAULT_STREAM_LIMIT = 10 * 1024 * 1024
DEFAULT_GRACEFUL_TIMEOUT_SECONDS = 2.0
DEFAULT_KILL_TIMEOUT_SECONDS = 1.0
MAX_STDERR_LINES = 100

_STRIPPED_ENV_VARS: dict[TransportKind, tuple[str, ...]] = {
    "openai_compat": (),
    "agy_acp": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}

logger = logging.getLogger(__name__)


def stripped_env_vars_for_transport(transport: TransportKind) -> tuple[str, ...]:
    """Return metered API-key env var names stripped by default for ``transport``."""
    return _STRIPPED_ENV_VARS.get(transport, ())


def build_subprocess_env(
    profile: ProviderProfile,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a sanitized environment dict for spawning a CLI agent subprocess."""
    env = dict(os.environ if base_env is None else base_env)
    if profile.inherit_api_key_env:
        return env
    for key in stripped_env_vars_for_transport(profile.transport):
        if env.pop(key, None) is not None:
            logger.debug(
                "Stripped metered API-key env var %s for %s backend '%s'",
                key,
                profile.transport,
                profile.name,
            )
    return env


def terminate_pid_group(pid: int, sig: int) -> bool:
    """Send ``sig`` to process group ``pid``, returning ``False`` if unavailable."""
    try:
        os.killpg(pid, sig)
    except OSError, ProcessLookupError:
        return False
    return True


class StdioJsonProcess:
    """Persistent stdio NDJSON subprocess wrapped in its own process group."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self._proc = proc
        self._stderr_lines: deque[str] = deque(maxlen=MAX_STDERR_LINES)
        self._stderr_task: asyncio.Task[None] = asyncio.create_task(self._drain_stderr())
        self._write_lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def spawn(
        cls,
        command: tuple[str, ...],
        workspace_root: Path,
        *,
        env: Mapping[str, str],
        limit: int = DEFAULT_STREAM_LIMIT,
    ) -> StdioJsonProcess:
        """Spawn ``command`` in a new session with piped stdio and large line buffer."""
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(workspace_root),
            env=dict(env),
            start_new_session=True,
            limit=limit,
        )
        return cls(proc)

    @property
    def pid(self) -> int:
        """Return the OS process identifier for the child subprocess."""
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        """Return the subprocess exit code once exited, or ``None`` if running."""
        return self._proc.returncode

    @property
    def is_alive(self) -> bool:
        """Return ``True`` when the subprocess has not exited and is not closed."""
        return not self._closed and self._proc.returncode is None

    def recent_stderr(self, *, secrets: Iterable[str] = ()) -> str:
        """Return recently captured stderr lines with secrets redacted."""
        raw = "\n".join(self._stderr_lines).strip()
        if not raw:
            return ""
        return redact_secrets(raw, tuple(secrets))

    async def write_json(self, payload: Mapping[str, Any]) -> None:
        """Serialize ``payload`` as one NDJSON line and flush it to stdin."""
        stdin = self._proc.stdin
        if stdin is None or stdin.is_closing():
            raise BrokenPipeError("CLI backend stdin is closed")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            stdin.write(encoded)
            await stdin.drain()

    async def read_json(self) -> dict[str, Any] | None:
        """Read the next valid JSON object line from stdout, or ``None`` on EOF."""
        stdout = self._proc.stdout
        if stdout is None:
            return None
        while True:
            raw_line = await stdout.readline()
            if not raw_line:
                return None
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                logger.debug("Ignoring non-JSON stdout line from CLI backend: %s", line[:200])
                continue
            if isinstance(parsed, dict):
                return parsed
            logger.debug("Ignoring non-object JSON stdout line from CLI backend: %s", line[:200])

    async def aclose(
        self,
        *,
        graceful_timeout: float = DEFAULT_GRACEFUL_TIMEOUT_SECONDS,
        kill_timeout: float = DEFAULT_KILL_TIMEOUT_SECONDS,
    ) -> None:
        """Close stdin and terminate the subprocess group with bounded wait."""
        if self._closed:
            return
        self._closed = True
        self._close_stdin()
        if self._proc.returncode is None:
            await self._terminate_async(
                graceful_timeout=graceful_timeout, kill_timeout=kill_timeout
            )
        await self._cancel_stderr_task()

    def close_sync(
        self,
        *,
        graceful_timeout: float = DEFAULT_KILL_TIMEOUT_SECONDS,
        kill_timeout: float = DEFAULT_KILL_TIMEOUT_SECONDS,
    ) -> None:
        """Synchronously terminate the subprocess group when no event loop is running."""
        if self._closed:
            return
        self._closed = True
        self._close_stdin()
        if not self._stderr_task.done():
            self._stderr_task.cancel()
        if self._proc.returncode is not None:
            return
        pid = self._proc.pid
        if not terminate_pid_group(pid, signal.SIGTERM):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
        if self._wait_pid_exit_sync(pid, graceful_timeout):
            return
        if not terminate_pid_group(pid, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.kill()
        self._wait_pid_exit_sync(pid, kill_timeout)

    def _close_stdin(self) -> None:
        stdin = self._proc.stdin
        if stdin is not None and not stdin.is_closing():
            with contextlib.suppress(OSError, RuntimeError):
                stdin.close()

    async def _terminate_async(self, *, graceful_timeout: float, kill_timeout: float) -> None:
        if not terminate_pid_group(self._proc.pid, signal.SIGTERM):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=graceful_timeout)
        except TimeoutError:
            pass
        else:
            return
        if not terminate_pid_group(self._proc.pid, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.kill()
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(self._proc.wait(), timeout=kill_timeout)

    def _wait_pid_exit_sync(self, pid: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        use_waitid = hasattr(os, "waitid")
        while time.monotonic() < deadline:
            if self._proc.returncode is not None:
                return True
            try:
                if use_waitid:
                    res = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                    # Leave reaping to asyncio's child watcher; on macOS, ignore CLD_STOPPED.
                    if res is not None and res.si_code != os.CLD_STOPPED:
                        return True
                else:
                    os.kill(pid, 0)
            except ChildProcessError, ProcessLookupError:
                return True
            except OSError:
                break
            time.sleep(0.02)
        return self._proc.returncode is not None

    async def _drain_stderr(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            while True:
                line = await stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_lines.append(text)
        except asyncio.CancelledError:
            raise
        except OSError:
            return

    async def _cancel_stderr_task(self) -> None:
        if self._stderr_task.done():
            return
        self._stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(self._stderr_task, timeout=0.5)
