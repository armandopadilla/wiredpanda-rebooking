"""Fault injection: make the API slow, flaky or rate limited on purpose.

Chapters 5 (retries), 23 (long-running agents) and 27 (failure drills) need an API that
misbehaves in a repeatable way. Faults never touch /admin, /health or the docs.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class FaultConfig:
    latency_ms: int = 0
    error_rate: float = 0.0  # 0.0-1.0, share of requests that get a 503
    rate_limit_per_minute: int | None = None  # None = unlimited
    endpoints: list[str] = field(default_factory=list)  # path prefixes; empty = every agent-facing endpoint
    seed: int = 0


class Faults:
    EXEMPT = ("/admin", "/health", "/docs", "/openapi.json", "/redoc")

    def __init__(self):
        self._lock = threading.Lock()
        self.set(FaultConfig())

    def set(self, config: FaultConfig) -> None:
        with self._lock:
            self.config = config
            self._rng = random.Random(config.seed)
            self._calls: deque[float] = deque()

    def clear(self) -> None:
        self.set(FaultConfig())

    def applies_to(self, path: str) -> bool:
        if path.startswith(self.EXEMPT):
            return False
        return not self.config.endpoints or any(path.startswith(p) for p in self.config.endpoints)

    def check(self, path: str) -> tuple[int, str, str] | None:
        """Returns (status, code, message) for an injected failure, or None to carry on."""
        if not self.applies_to(path):
            return None
        c = self.config
        with self._lock:
            if c.rate_limit_per_minute is not None:
                now = time.monotonic()
                while self._calls and now - self._calls[0] > 60:
                    self._calls.popleft()
                if len(self._calls) >= c.rate_limit_per_minute:
                    return 429, "rate_limited", f"More than {c.rate_limit_per_minute} requests a minute. Retry later."
                self._calls.append(now)
            fail = c.error_rate > 0 and self._rng.random() < c.error_rate
        if c.latency_ms:
            time.sleep(c.latency_ms / 1000)
        if fail:
            return 503, "temporarily_unavailable", "The service is temporarily unavailable. Retry later."
        return None


faults = Faults()
