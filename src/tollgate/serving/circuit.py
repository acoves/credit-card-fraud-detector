"""Lightweight in-process circuit breaker for Redis dependency calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Consecutive-failure circuit breaker with timed half-open recovery."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._state: CircuitState = "closed"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> CircuitState:
        """Current effective breaker state, transitioning open -> half_open after cooldown."""
        if self._state == "open" and (self._clock() - self._opened_at) >= self.recovery_timeout_s:
            self._state = "half_open"
        return self._state

    def allow_request(self) -> bool:
        """Return True if a dependency call should be attempted."""
        return self.state in {"closed", "half_open"}

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        self._failures = 0
        self._state = "closed"

    def record_failure(self) -> None:
        """Increment failures and trip open if threshold reached or half-open probe failed."""
        current = self.state
        if current == "half_open":
            self._state = "open"
            self._opened_at = self._clock()
            self._failures = self.failure_threshold
            return

        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = self._clock()
