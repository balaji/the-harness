from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

UserInputAction = Literal["accept", "decline", "cancel"]
UserInputAnswerValue = str | tuple[str, ...]


@dataclass(frozen=True)
class UserInputOption:
    """Single selectable choice rendered inside a structured user-input prompt."""

    value: str
    label: str
    description: str | None = None


@dataclass(frozen=True)
class UserInputQuestion:
    """Single question entry inside a ``UserInputRequest``."""

    key: str
    prompt: str
    options: tuple[UserInputOption, ...] = ()
    multi_select: bool = False
    allow_other: bool = False
    other_key: str | None = None
    other_placeholder: str = "Type your answer..."
    required: bool = False


@dataclass(frozen=True)
class UserInputRequest:
    """Structured prompt payload requesting interactive answers from the user."""

    request_id: str
    questions: tuple[UserInputQuestion, ...]
    tool_call_id: str | None = None
    message: str = ""


@dataclass(frozen=True)
class UserInputResponse:
    """Outcome returned by a user-input callback for a ``UserInputRequest``."""

    action: UserInputAction
    answers: dict[str, UserInputAnswerValue] = field(default_factory=dict)

    @classmethod
    def accept(cls, answers: dict[str, UserInputAnswerValue]) -> UserInputResponse:
        """Accept the request with submitted structured answers."""
        return cls(action="accept", answers=dict(answers))

    @classmethod
    def decline(cls) -> UserInputResponse:
        """Explicitly decline to answer the request."""
        return cls(action="decline")

    @classmethod
    def cancel(cls) -> UserInputResponse:
        """Cancel the request due to dismissal, interruption, or non-interactive mode."""
        return cls(action="cancel")


UserInputCallback = Callable[[UserInputRequest], Awaitable[UserInputResponse]]
