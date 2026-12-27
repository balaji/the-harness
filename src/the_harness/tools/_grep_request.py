from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class GrepRequest:
    """Validated parameters for executing a content search backend."""

    pattern: str
    target: Path
    workspace_root: Path
    glob: str | None
    file_type: str | None
    case_insensitive: bool
    literal: bool
    context: int
    output_mode: str
    max_matches: int
    max_output_chars: int
