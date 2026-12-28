from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

_MENTION_TOKEN = re.compile(r"(?<!\S)@(\S+)")
_LINE_RANGE_SUFFIX = re.compile(r"^(?P<path>.+):(?P<start>\d+)-(?P<end>\d+)$")
_TRAILING_PUNCTUATION = ".,;:!?)]}\"'"
DEFAULT_MAX_MENTION_MATCHES = 50


@dataclass(frozen=True)
class LineRange:
    """Inclusive 1-based line range parsed from a ``@file:start-end`` mention."""

    start: int
    end: int

    @property
    def is_valid(self) -> bool:
        """Return whether the range has positive, ordered line numbers."""
        return self.start >= 1 and self.end >= self.start


@dataclass(frozen=True)
class FileMention:
    """A parsed ``@path`` or ``@path:start-end`` token found in a prompt."""

    token: str
    path: str
    line_range: LineRange | None


@dataclass(frozen=True)
class MentionQuery:
    """The active ``@query`` token surrounding the cursor in the composer."""

    query: str
    start: int
    end: int


def parse_mention_token(token: str) -> FileMention:
    """Parse one mention token (without the leading ``@``) into path and range."""
    range_match = _LINE_RANGE_SUFFIX.match(token)
    if range_match is not None:
        path = range_match.group("path")
        if path:
            return FileMention(
                token=token,
                path=path,
                line_range=LineRange(
                    start=int(range_match.group("start")),
                    end=int(range_match.group("end")),
                ),
            )
    return FileMention(token=token, path=token, line_range=None)


def extract_file_mentions(prompt: str) -> tuple[FileMention, ...]:
    """Return all ``@path`` mentions at a line start or after whitespace."""
    mentions: list[FileMention] = []
    for match in _MENTION_TOKEN.finditer(prompt):
        token = match.group(1).rstrip(_TRAILING_PUNCTUATION)
        if token:
            mentions.append(parse_mention_token(token))
    return tuple(mentions)


def extract_mention_query(
    text: str,
    cursor_location: tuple[int, int],
) -> MentionQuery | None:
    """Return the active ``@query`` token around ``cursor_location``, if any."""
    row, col = cursor_location
    lines = text.split("\n")
    if row < 0 or row >= len(lines):
        return None
    line = lines[row]
    col = max(0, min(col, len(line)))
    token_start = col
    while token_start > 0 and not line[token_start - 1].isspace():
        token_start -= 1
    token_end = col
    while token_end < len(line) and not line[token_end].isspace():
        token_end += 1
    token = line[token_start:token_end]
    if not token.startswith("@") or col <= token_start:
        return None
    line_offset = location_to_offset(text, row, 0)
    return MentionQuery(
        query=line[token_start + 1 : col],
        start=line_offset + token_start,
        end=line_offset + token_end,
    )


def replace_mention_token(
    text: str,
    query: MentionQuery,
    replacement: str,
) -> tuple[str, int]:
    """Replace the active mention span with ``replacement`` and return the new cursor."""
    updated = f"{text[: query.start]}{replacement}{text[query.end :]}"
    return updated, query.start + len(replacement)


def location_to_offset(text: str, row: int, col: int) -> int:
    """Convert a 0-based ``(row, col)`` TextArea location into a text offset."""
    if row <= 0:
        return max(0, min(col, len(text)))
    lines = text.split("\n")
    if row >= len(lines):
        return len(text)
    offset = sum(len(line) + 1 for line in lines[:row])
    return offset + max(0, min(col, len(lines[row])))


def offset_to_location(text: str, offset: int) -> tuple[int, int]:
    """Convert an absolute text offset into a 0-based ``(row, col)`` location."""
    clamped = max(0, min(offset, len(text)))
    row = text.count("\n", 0, clamped)
    line_start = text.rfind("\n", 0, clamped) + 1
    return row, clamped - line_start


def rank_paths(
    query: str,
    paths: tuple[str, ...] | list[str],
    *,
    limit: int = DEFAULT_MAX_MENTION_MATCHES,
) -> list[str]:
    """Return fuzzy-matched workspace paths ordered by descending relevance."""
    needle = query.strip().lower()
    if not needle:
        return sorted(paths)[:limit]
    scored: list[tuple[int, int, str]] = []
    for path in paths:
        score = _fuzzy_score(needle, path)
        if score is not None:
            scored.append((-score, len(path), path))
    scored.sort()
    return [path for _, _, path in scored[:limit]]


def _fuzzy_score(needle: str, candidate: str) -> int | None:
    lowered = candidate.lower()
    positions = _subsequence_positions(needle, lowered)
    if positions is None:
        return None
    basename_start = lowered.rfind("/") + 1
    score = 100 - min(len(candidate), 100)
    score += _run_bonus(positions)
    score += _basename_bonus(needle, lowered, positions, basename_start)
    score -= positions[0]
    return score


def _subsequence_positions(needle: str, haystack: str) -> list[int] | None:
    positions: list[int] = []
    cursor = 0
    for char in needle:
        found = haystack.find(char, cursor)
        if found == -1:
            return None
        positions.append(found)
        cursor = found + 1
    return positions


def _run_bonus(positions: list[int]) -> int:
    bonus = 0
    run = 1
    for previous, current in pairwise(positions):
        if current == previous + 1:
            run += 1
            bonus += 8 + run * 2
        else:
            run = 1
    return bonus


def _basename_bonus(needle: str, lowered: str, positions: list[int], basename_start: int) -> int:
    bonus = 0
    if positions[0] >= basename_start:
        bonus += 25
        if positions[0] == basename_start:
            bonus += 25
    if needle in lowered:
        bonus += 40
        basename = lowered[basename_start:]
        if lowered.startswith(needle) or basename.startswith(needle):
            bonus += 30
    return bonus
