import logging
import re
import shlex
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

from the_harness.utils.text import validate_argument_names

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubagentOptions:
    """Optional overrides applied when executing a subagent run."""

    allowed_tools: tuple[str, ...] | None = None
    model: str | None = None
    max_turns: int | None = None
    require_known_model: bool = False


class SubagentRunner(Protocol):
    """Sync callback executing a forked skill body with optional overrides."""

    def __call__(self, body: str, *, options: SubagentOptions | None = None) -> str | None:
        """Execute ``body`` synchronously and return the subagent output."""
        ...


class AsyncSubagentRunner(Protocol):
    """Async callback executing a forked skill body with optional overrides."""

    def __call__(
        self, body: str, *, options: SubagentOptions | None = None
    ) -> Awaitable[str | None]:
        """Execute ``body`` asynchronously and return the subagent output."""
        ...


def validate_allowed_tools(allowed_tools: tuple[str, ...] | None) -> None:
    """Validate optional ``allowed-tools`` entries as non-empty whitespace-free strings."""
    if allowed_tools is None:
        return
    if not isinstance(allowed_tools, tuple):
        raise TypeError("allowed_tools must be a tuple of strings or None")
    for name in allowed_tools:
        if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
            raise ValueError(f"Invalid allowed-tools entry {name!r}; expected non-empty tool name")


def validate_skill_model(model: str | None) -> None:
    """Validate an optional skill ``model`` override as a non-empty whitespace-free string."""
    if model is None:
        return
    if not isinstance(model, str) or not model or any(ch.isspace() for ch in model):
        raise ValueError(f"Invalid skill model {model!r}; expected non-empty identifier")


@dataclass(frozen=True)
class Skill:
    """Loaded skill definition supporting argument substitution and forked execution."""

    name: str
    description: str
    path: Path
    body: str
    arguments: tuple[str, ...] = ()
    context: str = ""
    allowed_tools: tuple[str, ...] | None = None
    model: str | None = None

    FORK_CONTEXT = "fork"
    _VALID_CONTEXTS = ("", FORK_CONTEXT)
    _ARGUMENT_PATTERN = re.compile(
        r"(?<!\\)(?P<prefix>(?:\\\\)*)"
        r"(?:\$ARGUMENTS\[(?P<bracket_idx>\d+)\]|\$ARGUMENTS\b|\$(?P<pos_idx>\d+)\b)"
    )

    def __post_init__(self) -> None:
        validate_argument_names(self.arguments)
        if self.context not in self._VALID_CONTEXTS:
            raise ValueError(f"Invalid skill context {self.context!r}; expected 'fork' or empty")
        validate_allowed_tools(self.allowed_tools)
        validate_skill_model(self.model)

    def has_arguments(self) -> bool:
        """Return whether the skill body references any argument placeholders."""
        if self.arguments:
            return bool(self._named_argument_pattern().search(self.body))
        return bool(self._ARGUMENT_PATTERN.search(self.body))

    def is_forked(self) -> bool:
        """Return whether the skill runs in a separate subagent context."""
        return self.context == self.FORK_CONTEXT

    def subagent_options(self) -> SubagentOptions | None:
        """Return ``SubagentOptions`` when ``allowed_tools`` or ``model`` is set."""
        if self.allowed_tools is None and self.model is None:
            return None
        return SubagentOptions(allowed_tools=self.allowed_tools, model=self.model)

    def skill_details(
        self,
        phrase: str,
        subagent_runner: SubagentRunner | None = None,
    ) -> str:
        """Return the details of the skill to inject into the conversation.

        Argument placeholders in the skill body are substituted using values from
        ``phrase``. If the skill body has no argument placeholders and ``phrase`` is
        non-empty, the cleaned phrase is appended under an ``ARGUMENTS:`` header.

        When the skill's ``context`` is ``fork``, the rendered body is not returned
        directly. Instead it is passed to ``subagent_runner``, and the subagent's
        final output is returned.

        Args:
            phrase: Raw argument string passed after the slash command.
            subagent_runner: Optional callback that runs a forked skill body in an
                isolated subagent conversation and returns its final message.

        Returns:
            The rendered skill body, or the subagent's output for forked skills.
        """
        rendered = self._render_body(phrase)
        if self.is_forked():
            return self._run_subagent(rendered, subagent_runner)
        return self._format_inline_output(rendered)

    async def resolve(
        self,
        phrase: str,
        subagent_runner: AsyncSubagentRunner | None = None,
    ) -> str:
        """Render the skill body or run a forked skill via an async subagent runner."""
        rendered = self._render_body(phrase)
        if not self.is_forked():
            return self._format_inline_output(rendered)
        if subagent_runner is None:
            return f"Error: subagent runner is not configured for skill '{self.name}'"
        options = self.subagent_options()
        logger.info("[subagent] %s started", self.name)
        if options is None:
            output = await subagent_runner(rendered)
        else:
            output = await subagent_runner(rendered, options=options)
        logger.info("[subagent] %s finished", self.name)
        if output is None:
            return f"Error: subagent for skill '{self.name}' did not complete"
        return output

    def _render_body(self, phrase: str) -> str:
        if not self.has_arguments():
            cleaned = phrase.strip()
            if not cleaned:
                return self.body
            if not self.body.strip():
                return f"ARGUMENTS: {cleaned}"
            return f"{self.body.rstrip()}\n\nARGUMENTS: {cleaned}"

        args = self._split_arguments(phrase)

        if self.arguments:
            arg_indices = {name: idx for idx, name in enumerate(self.arguments)}
            pattern = self._named_argument_pattern()

            def _replace_named(match: re.Match[str]) -> str:
                prefix = match.group("prefix")
                idx = arg_indices[match.group("arg_name")]
                value = args[idx] if idx < len(args) else ""
                return f"{prefix}{value}"

            return pattern.sub(_replace_named, self.body)

        def _replace(match: re.Match[str]) -> str:
            prefix = match.group("prefix")
            idx_str = match.group("bracket_idx") or match.group("pos_idx")
            if idx_str is not None:
                idx = int(idx_str)
                value = args[idx] if idx < len(args) else ""
            else:
                value = phrase
            return f"{prefix}{value}"

        return self._ARGUMENT_PATTERN.sub(_replace, self.body)

    def _format_inline_output(self, rendered: str) -> str:
        if self.allowed_tools is None:
            return rendered
        allowed_label = ", ".join(self.allowed_tools) if self.allowed_tools else "(none)"
        header = f"Allowed tools for this skill: {allowed_label}"
        if not rendered.strip():
            return header
        return f"{header}\n\n{rendered}"

    def _run_subagent(
        self,
        rendered: str,
        subagent_runner: SubagentRunner | None = None,
    ) -> str:
        if subagent_runner is None:
            return f"Error: subagent runner is not configured for skill '{self.name}'"

        options = self.subagent_options()
        logger.info("[subagent] %s started", self.name)
        if options is None:
            output = subagent_runner(rendered)
        else:
            output = subagent_runner(rendered, options=options)
        logger.info("[subagent] %s finished", self.name)
        if output is None:
            return f"Error: subagent for skill '{self.name}' did not complete"
        return output

    def _named_argument_pattern(self) -> re.Pattern[str]:
        return self._compile_named_argument_pattern(self.arguments)

    def _split_arguments(self, phrase: str) -> list[str]:
        if not phrase.strip():
            return []
        try:
            return shlex.split(phrase)
        except ValueError:
            return phrase.split()

    @staticmethod
    @lru_cache(maxsize=128)
    def _compile_named_argument_pattern(arguments: tuple[str, ...]) -> re.Pattern[str]:
        names = "|".join(re.escape(arg) for arg in sorted(arguments, key=len, reverse=True))
        return re.compile(rf"(?<!\\)(?P<prefix>(?:\\\\)*)\$(?P<arg_name>{names})\b")
