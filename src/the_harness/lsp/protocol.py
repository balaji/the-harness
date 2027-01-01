from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

_CONTENT_LENGTH_HEADER = b"content-length"


class LSPError(RuntimeError):
    """Base error raised for LSP transport, protocol, or server failures."""


class LSPTimeoutError(LSPError):
    """Raised when an LSP request exceeds its configured timeout."""


class LSPServerCrashError(LSPError):
    """Raised when an LSP server subprocess exits unexpectedly."""


class LSPUnavailableError(LSPError):
    """Raised when no LSP server can handle a requested file or extension."""


class LSPCapabilityError(LSPError):
    """Raised when an LSP server does not advertise a required capability."""

    def __init__(self, servers: str, provider: str) -> None:
        self.servers = servers
        self.provider = provider
        super().__init__(f"LSP server(s) {servers} do not advertise capability '{provider}'")


class LSPClientProtocol(Protocol):
    """Structural interface implemented by stdio LSP clients and test fakes."""

    @property
    def is_alive(self) -> bool:
        """Return whether the underlying LSP transport is still active."""
        ...

    @property
    def capabilities(self) -> dict[str, Any]:
        """Return the server capabilities advertised during ``initialize``."""
        ...

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        """Send a JSON-RPC request and return its decoded result."""
        ...

    def notify(self, method: str, params: dict[str, Any]) -> None:
        """Send a JSON-RPC notification without waiting for a response."""
        ...

    def drain_notifications(self) -> list[dict[str, Any]]:
        """Drain and return all currently queued server notifications."""
        ...

    def wait_for_notifications(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for a new notification to arrive."""
        ...

    def close(self) -> None:
        """Shut down the client transport and release any child process."""
        ...


def encode_lsp_message(payload: Mapping[str, Any]) -> bytes:
    """Encode a JSON-RPC payload with an LSP ``Content-Length`` frame header."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def read_lsp_message(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one ``Content-Length`` framed JSON-RPC message from ``stream``.

    Returns ``None`` on a clean EOF before any header bytes are read.
    Raises ``LSPError`` on malformed headers, truncated bodies, or invalid JSON.
    """
    content_length = _read_content_length(stream)
    if content_length is None:
        return None
    body = _read_exact(stream, content_length)
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LSPError(f"Invalid JSON in LSP message: {exc}") from exc
    if not isinstance(decoded, dict):
        raise LSPError(f"Expected JSON object in LSP message, got {type(decoded).__name__}")
    return decoded


def _read_content_length(stream: BinaryIO) -> int | None:
    content_length: int | None = None
    saw_header = False
    while True:
        line = stream.readline()
        if not line:
            if not saw_header:
                return None
            raise LSPError("Unexpected EOF while reading LSP message headers")
        if line in (b"\r\n", b"\n"):
            break
        saw_header = True
        name, sep, value = line.partition(b":")
        if not sep:
            raise LSPError(f"Malformed LSP header line: {line!r}")
        if name.strip().lower() == _CONTENT_LENGTH_HEADER:
            try:
                parsed = int(value.strip())
            except ValueError as exc:
                raise LSPError(f"Invalid Content-Length header: {value!r}") from exc
            if parsed < 0:
                raise LSPError(f"Negative Content-Length header: {parsed}")
            content_length = parsed
    if content_length is None:
        raise LSPError("Missing Content-Length header in LSP message")
    return content_length


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise LSPError(f"Unexpected EOF reading LSP body ({remaining} bytes remaining)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
