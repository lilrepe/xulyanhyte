"""Time budget + graceful stop, so cloud sessions save state before they are killed."""

from __future__ import annotations

import logging
import signal
import time

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    """Raised at a safe point when the time budget is used up or a stop signal arrived."""


class Budget:
    def __init__(self, minutes: float = 0) -> None:
        self.start = time.monotonic()
        self.deadline = self.start + minutes * 60 if minutes and minutes > 0 else None
        self.stop_requested = False
        for sig in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
            if sig is not None:
                try:
                    signal.signal(sig, self._on_signal)
                except ValueError:  # not in main thread
                    pass

    def _on_signal(self, signum, _frame) -> None:
        log.warning("Received signal %s: will stop at the next safe point", signum)
        self.stop_requested = True

    def elapsed_min(self) -> float:
        return (time.monotonic() - self.start) / 60

    def exhausted(self) -> bool:
        return self.stop_requested or (
            self.deadline is not None and time.monotonic() >= self.deadline
        )

    def check(self) -> None:
        if self.exhausted():
            raise BudgetExceeded(f"stopping after {self.elapsed_min():.1f} min")
