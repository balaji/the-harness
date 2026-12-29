from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from the_harness.config import TransportKind
    from the_harness.runtime.events import AgentEvent
    from the_harness.session import Session


class BackendError(RuntimeError):
    """Base error raised by delegated CLI agent backends."""


class BackendPreflightError(BackendError):
    """Raised when a CLI backend binary is missing or not authenticated."""

    def __init__(
        self,
        message: str,
        *,
        cause: str = "preflight_error",
    ) -> None:
        super().__init__(message)
        self.cause = cause


@runtime_checkable
class AgentBackend(Protocol):
    """Common runtime interface shared by ``AgentLoop`` and CLI agent adapters."""

    @property
    def transport(self) -> TransportKind:
        """Return the transport kind implemented by this backend."""
        ...

    @property
    def is_delegated(self) -> bool:
        """Return ``True`` when turns execute inside an external CLI subprocess."""
        ...

    async def preflight(self) -> None:
        """Verify binary availability and authentication before starting a session."""
        ...

    def run(
        self,
        session: Session,
        user_prompt: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run turns over ``session`` and yield typed runtime ``AgentEvent`` values."""
        ...

    async def aclose(self) -> None:
        """Asynchronously terminate any persistent backend resources."""
        ...

    def close(self) -> None:
        """Synchronously terminate any persistent backend resources."""
        ...


def latest_user_payload(session: Session) -> tuple[str, tuple[Any, ...]]:
    """Return ``(text, images)`` from the most recent user message in ``session``."""
    for msg in reversed(session.messages):
        if msg.role == "user":
            return msg.text_content, msg.images
    return "", ()
