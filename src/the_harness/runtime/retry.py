from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from the_harness.runtime.errors import extract_retry_after

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_SECONDS = 0.5
DEFAULT_MAX_DELAY_SECONDS = 30.0
DEFAULT_JITTER_RATIO = 0.5


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff policy with jitter and ``Retry-After`` support."""

    max_retries: int = DEFAULT_MAX_RETRIES
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS
    jitter_ratio: float = DEFAULT_JITTER_RATIO
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    rng: Callable[[], float] = random.random
    now: Callable[[], float] = time.time

    def compute_delay(self, attempt: int, exc: Exception) -> float:
        """Compute the delay in seconds before retrying after zero-based ``attempt``."""
        retry_after = extract_retry_after(exc, now=self.now)
        if retry_after is not None:
            return min(self.max_delay, max(0.0, retry_after))
        raw = min(self.max_delay, self.base_delay * (2**attempt))
        ratio = min(max(self.jitter_ratio, 0.0), 1.0)
        sample = min(max(self.rng(), 0.0), 1.0)
        factor = (1.0 - ratio) + ratio * sample
        return min(self.max_delay, raw * factor)
