"""Per-API rate limiter shared across threads and processes.

Each API gets a minimum interval between request *starts*. The last start time lives in a small
file guarded by ``fcntl.flock`` so that several processes using the same key also share the
interval (required by the Semantic Scholar and OpenAlex usage rules).
"""

from __future__ import annotations

import fcntl
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path


class RateLimiter:
    """Blocks until at least ``min_interval`` seconds passed since the previous start."""

    def __init__(
        self,
        name: str,
        min_interval: float,
        state_dir: str | Path,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.min_interval = float(min_interval)
        self.state_file = Path(state_dir) / f"ratelimit_{name}.ts"
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._sleep = sleep
        self._thread_lock = threading.Lock()

    def acquire(self) -> float:
        """Wait for the slot, record the start time and return the seconds waited."""
        if self.min_interval <= 0:
            return 0.0
        with self._thread_lock:
            fd = os.open(self.state_file, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                raw = os.read(fd, 64).decode().strip()
                last = float(raw) if raw else 0.0
                wait = max(0.0, last + self.min_interval - self._clock())
                if wait > 0:
                    self._sleep(wait)
                now = self._clock()
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, f"{now:.6f}".encode())
                return wait
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)


class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; callers then skip the provider."""

    def __init__(self, threshold: int = 3) -> None:
        self.threshold = threshold
        self.failures = 0
        self._lock = threading.Lock()

    @property
    def open(self) -> bool:
        return self.failures >= self.threshold

    def record(self, ok: bool) -> None:
        with self._lock:
            self.failures = 0 if ok else self.failures + 1
