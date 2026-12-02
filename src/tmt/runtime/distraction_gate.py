"""Causal recurrence and paid-update learnability gating for the distraction stream."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite

from tmt.model.model import Model
from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, RECENT_REPLAYS, WAKE_RECORDS, SleepConsolidation, SleepPlan


@dataclass(frozen=True)
class RecurrenceSettings:
    window_arrivals: int = 192
    pair_minimum: int = 3
    pair_share: float = 0.40
    minimum_drop_nats: float = 0.10
    learned_floor_nats: float = 0.35
    retry_cycles: int = 2


R8_SETTINGS = RecurrenceSettings()
type Prompt = tuple[int, ...]
type Pair = tuple[Prompt, tuple[int, ...]]


class RecurrenceGate:
    """Keep arrival counts and recent wake feedback keyed by prompt body and answer."""

    def __init__(self, settings: RecurrenceSettings = R8_SETTINGS):
        self.settings = settings
        self.arrivals: deque[Pair | None] = deque()
        self.prompts: Counter[Prompt] = Counter()
        self.pairs: Counter[Pair] = Counter()
        self.feedback: dict[Pair, tuple[int, bool]] = {}
        self.cycle = 0

    @staticmethod
    def key(record: Record) -> Pair:
        return record.prompt[1:], record.answer

    def begin_cycle(self) -> None:
        self.cycle += 1
        self.feedback = {
            pair: outcome for pair, outcome in self.feedback.items()
            if self.cycle - outcome[0] < self.settings.retry_cycles
        }

    def observe(self, pair: Pair | None) -> bool:
        self.arrivals.append(pair)
        if pair is not None:
            self.prompts[pair[0]] += 1
            self.pairs[pair] += 1
        if len(self.arrivals) > self.settings.window_arrivals:
            old = self.arrivals.popleft()
            if old is not None:
                self.pairs[old] -= 1
                self.prompts[old[0]] -= 1
                if not self.pairs[old]:
                    del self.pairs[old]
                if not self.prompts[old[0]]:
                    del self.prompts[old[0]]
        return (
            pair is not None
            and self.pairs[pair] >= self.settings.pair_minimum
            and self.pairs[pair] >= self.settings.pair_share * self.prompts[pair[0]]
        )

    def wake_allowed(self, pair: Pair) -> bool:
        outcome = self.feedback.get(pair)
        return outcome is None or outcome[1]

    def sleep_allowed(self, pair: Pair) -> bool:
        outcome = self.feedback.get(pair)
        return outcome is not None and outcome[1]

    def record_drop(self, pair: Pair, before: float, after: float) -> None:
        passed = isfinite(before) and isfinite(after) and (
            before - after >= self.settings.minimum_drop_nats or after <= self.settings.learned_floor_nats
        )
        self.feedback[pair] = self.cycle, passed


class RecurrenceSleep(SleepConsolidation):
    def __init__(
        self, teacher, focus, seed, answer_nll: Callable[[Model, Prompt, tuple[int, ...]], float],
        *, gate: RecurrenceGate | None = None,
    ):
        super().__init__(teacher, focus, seed, gated=False)
        self.gate = RecurrenceGate() if gate is None else gate
        self.answer_nll = answer_nll

    def train_cycle(
        self, model: Model, incoming: tuple[Record, ...], *, visible: tuple[int, ...] | None = None,
    ) -> tuple[SleepPlan, int, int]:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        self.gate.begin_cycle()
        keys = tuple(self.gate.key(record) for record in incoming)
        recurrent = tuple(
            index for index, pair in enumerate(keys)
            if self.gate.observe(pair if visible is None or index in visible else None)
        )
        eligible = tuple(index for index in recurrent if self.gate.wake_allowed(keys[index]))
        plan, ranked, focus_draw = self.draw_plan(eligible, gate_wake=True)

        # Measure the change across the paid wake phase. A pre/post pair costs
        # frozen forward passes, and the optimizer is advanced only by the schedule.
        before = {pair: self.answer_nll(model, *pair) for pair in dict.fromkeys(keys[i] for i in plan.wake)}
        wake_updates = self.train_wake(model, incoming, plan)
        for pair, nll in before.items():
            self.gate.record_drop(pair, nll, self.answer_nll(model, *pair))

        admitted = tuple(index for index in recurrent if self.gate.sleep_allowed(keys[index]))
        recent = tuple(index for index in ranked if index in admitted)[:RECENT_REPLAYS]
        plan = replace(plan, admitted=admitted, recent=recent, focus=tuple(focus_draw[:WAKE_RECORDS - len(recent)]))
        return plan, wake_updates, self.train_sleep(model, incoming, plan)
