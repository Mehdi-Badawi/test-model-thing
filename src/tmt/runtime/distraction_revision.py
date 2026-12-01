"""Route recent prose updates from a verified, versioned source."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_gate import R8_SETTINGS, Prompt
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, SleepConsolidation


@dataclass(frozen=True)
class Observation:
    record: Record
    # The ingestion layer supplies this only after verifying the source and
    # its binding to this record. Public prose carries no verified revision.
    revision: int | None = None

    def __post_init__(self):
        if self.revision is not None and (type(self.revision) is not int or self.revision < 0):
            raise ValueError('verified revisions must be nonnegative integers')


class RevisionGate:
    """Admit the newest corroborated revision and fence a disputed revision."""

    def __init__(self, focus: tuple[Record, ...], minimum_support: int):
        if minimum_support < 1:
            raise ValueError('minimum support must be positive')
        self.minimum_support = minimum_support
        self.focus = {record.prompt: record.answer for record in focus}
        self.heads: dict[Prompt, tuple[int, tuple[int, ...] | None]] = {
            prompt: (0, answer) for prompt, answer in self.focus.items()
        }
        self.arrivals: deque[Observation] = deque()
        self.support: Counter[Observation] = Counter()

    def observe(self, item: Observation) -> None:
        self.arrivals.append(item)
        if len(self.arrivals) > R8_SETTINGS.window_arrivals:
            expired = self.arrivals.popleft()
            if expired.revision is not None:
                self.support[expired] -= 1
                if not self.support[expired]:
                    del self.support[expired]
        if item.revision is None:
            return
        self.support[item] += 1
        record = item.record
        head = self.heads.get(record.prompt)
        if head is None or item.revision > head[0]:
            self.heads[record.prompt] = item.revision, record.answer
        elif item.revision == head[0] and record.answer != head[1]:
            self.heads[record.prompt] = item.revision, None

    def select(self, batch: tuple[Observation, ...]) -> tuple[int, ...]:
        # The full cycle arrives before its paid wake phase, as in R8. Decide
        # after processing that cycle so a later conflict also fences earlier rows.
        for item in batch:
            self.observe(item)
        return tuple(
            index for index, item in enumerate(batch)
            if item.revision is not None
            and (item.revision, item.record.answer) == self.heads[item.record.prompt]
            and (item.revision != 0 or item.record.prompt not in self.focus)
            and self.support[item] >= self.minimum_support
        )


class RevisionSleep(SleepConsolidation):
    def __init__(self, teacher, focus, seed, minimum_support):
        super().__init__(teacher, focus, seed, gated=False)
        self.gate = RevisionGate(self.focus, minimum_support)

    def train_cycle(self, model, observations: tuple[Observation, ...]):
        if len(observations) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        plan, _, _ = self.draw_plan(self.gate.select(observations), gate_wake=True)
        incoming = tuple(item.record for item in observations)
        return plan, self.train_wake(model, incoming, plan), self.train_sleep(model, incoming, plan)
