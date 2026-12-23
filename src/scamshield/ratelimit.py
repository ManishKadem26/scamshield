"""In-memory sliding-window rate limiter.

It works per process, which is enough for one small instance. Several instances
would need a shared store such as Redis.
"""

import time
from collections import OrderedDict, deque
from collections.abc import Callable, Hashable


class RateLimiter:
    def __init__(
        self,
        limit: int,
        window: float,
        clock: Callable[[], float] = time.monotonic,
        max_keys=10_000,
    ):
        self._limit, self._window, self._clock, self._max_keys = limit, window, clock, max_keys
        self._seen: OrderedDict[Hashable, deque[float]] = OrderedDict()

    def allow(self, key: Hashable) -> bool:
        now = self._clock()
        q = self._seen.setdefault(key, deque())
        self._seen.move_to_end(key)
        while q and now - q[0] >= self._window:
            q.popleft()
        while len(self._seen) > self._max_keys:  # bound memory against many fake clients
            self._seen.popitem(last=False)
        if len(q) >= self._limit:
            return False
        q.append(now)
        return True
