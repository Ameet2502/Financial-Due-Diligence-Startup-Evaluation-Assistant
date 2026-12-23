"""Per-user sliding-window rate limiting.

In-process memory is enough for a single instance. When running several
backend replicas, swap this for a shared store (Redis) so limits are
global: the interface (`check(key, limit, window)`) stays the same.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque

from app.core.errors import RateLimitedError


class RateLimiter:
    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            events = self._events[key]
            while events and now - events[0] >= window_seconds:
                events.popleft()
            if len(events) >= limit:
                retry_after = math.ceil(window_seconds - (now - events[0]))
                raise RateLimitedError(
                    f"Too many requests. Try again in {retry_after} seconds.", retry_after=retry_after
                )
            events.append(now)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


rate_limiter = RateLimiter()
