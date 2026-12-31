from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SandboxMissingBinaryPolicy = Literal["error", "warn"]
VALID_MISSING_BINARY_POLICIES: frozenset[str] = frozenset({"error", "warn"})


@dataclass(frozen=True)
class SandboxConfig:
    """Layered configuration for optional OS-level ``Bash`` command sandboxing."""

    enabled: bool = False
    allow_network: bool = False
    writable_paths: tuple[str, ...] = ()
    on_missing_binary: SandboxMissingBinaryPolicy = "error"
