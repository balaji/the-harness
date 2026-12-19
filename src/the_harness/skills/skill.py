import re
import shlex
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from the_harness.utils.string_utils import validate_argument_names


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str
    arguments: tuple[str, ...] = ()

    _ARGUMENT_PATTERN = re.compile(
        r"(?<!\\)(?P<prefix>(?:\\\\)*)"
        r"(?:\$ARGUMENTS\[(?P<bracket_idx>\d+)\]|\$ARGUMENTS\b|\$(?P<pos_idx>\d+)\b)"
    )

    def __post_init__(self) -> None:
        validate_argument_names(self.arguments)

    def has_arguments(self) -> bool:
        """Return whether the skill body references any argument placeholders."""
        if self.arguments:
            return bool(self._named_argument_pattern().search(self.body))
        return bool(self._ARGUMENT_PATTERN.search(self.body))

    def substitute_arguments(self, phrase: str) -> str:
        """Substitute argument placeholders in the skill body using values from ``phrase``.

        If the skill body has no argument placeholders and ``phrase`` is non-empty,
        the cleaned phrase is appended under an ``ARGUMENTS:`` header.

        Args:
            phrase: Raw argument string passed after the slash command.

        Returns:
            The rendered skill body with argument substitutions applied.
        """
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
