from __future__ import annotations

import time

import tmt.util.validation as validation


def validate_budget(updates: int | None, wall_clock_seconds: float | None) -> None:
    validation.require(updates is not None or wall_clock_seconds is not None, 'provide an update or wall-clock budget')
    if updates is not None:
        validation.instance(updates, int, 'updates')
        validation.positive(updates, 'updates')
    if wall_clock_seconds is not None:
        validation.finite(wall_clock_seconds, 'wall_clock_seconds')
        validation.positive(wall_clock_seconds, 'wall_clock_seconds')


class Budget:
    """Stop between synchronized optimizer updates when either limit is reached."""

    def __init__(self, updates: int | None, wall_clock_seconds: float | None):
        self.updates = updates
        self.wall_clock_seconds = wall_clock_seconds
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def stop_reason(self, completed: int) -> str | None:
        if self.updates is not None and completed >= self.updates:
            return 'updates'
        if self.wall_clock_seconds is not None and self.elapsed() >= self.wall_clock_seconds:
            return 'wall_clock_seconds'
        return None
