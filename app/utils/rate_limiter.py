"""A simple async sliding-window rate limiter.

Used to cap Gemini API calls during evaluation runs (see app/evaluation),
where retrieval, answer generation, and every judge-LLM call ragas/deepeval
make internally would otherwise fire concurrently and blow through the API's
requests-per-minute quota.
"""

import asyncio
import time
from collections import deque


class RateLimiter:
    """Allows at most `max_calls` calls within any rolling `period_seconds` window."""

    def __init__(self, max_calls: int, period_seconds: float = 60.0) -> None:
        self._max_calls = max_calls
        self._period = period_seconds
        self._call_times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Block until a call is allowed under the rate limit, then record it."""
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._call_times and now - self._call_times[0] >= self._period:
                    self._call_times.popleft()

                if len(self._call_times) < self._max_calls:
                    self._call_times.append(now)
                    return

                wait_for = self._period - (now - self._call_times[0])
                await asyncio.sleep(max(wait_for, 0.05))
