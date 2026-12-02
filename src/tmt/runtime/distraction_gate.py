"""Causal recurrence and paid-update learnability gating for the distraction stream."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite
from random import Random
from statistics import mean
from typing import Literal

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime.distraction_data import Record
from tmt.runtime.distraction_sleep import (
    CYCLE_RECORDS, RECENT_REPLAYS, WAKE_RECORDS, FocusTeacher, SleepConsolidation, SleepPlan,
)


@dataclass(frozen=True)
class PairRecurrenceSettings:
    window_arrivals: int = 192
    pair_minimum: int = 3
    pair_share: float = 0.40


@dataclass(frozen=True)
class RecurrenceSettings(PairRecurrenceSettings):
    minimum_drop_nats: float = 0.10
    learned_floor_nats: float = 0.35
    retry_cycles: int = 2


R8_SETTINGS = RecurrenceSettings()


@dataclass(frozen=True)
class UnifiedSettings(PairRecurrenceSettings):
    pair_minimum: int = 4
    pair_share: float = 0.30
    prefix_transitions: int = 3
    prefix_mode: Literal['learned', 'first-token', 'off'] = 'learned'
    recurrence_gate: bool = True
    replay_mask: bool = True


R9_SETTINGS = UnifiedSettings()
type Prompt = tuple[int, ...]
type Pair = tuple[Prompt, tuple[int, ...]]


class PairRecurrence:
    """Track counts of observed prompt and answer token sequences."""

    def __init__(self, settings: PairRecurrenceSettings):
        self.settings = settings
        self.arrivals: deque[Pair | None] = deque()
        self.prompts: Counter[Prompt] = Counter()
        self.pairs: Counter[Pair] = Counter()

    def observe(self, pair: Pair) -> bool:
        self.advance(pair)
        return (
            self.pairs[pair] >= self.settings.pair_minimum
            and self.pairs[pair] >= self.settings.pair_share * self.prompts[pair[0]]
        )

    def advance(self, pair: Pair | None) -> None:
        self.arrivals.append(pair)
        if pair is not None:
            self.prompts[pair[0]] += 1
            self.pairs[pair] += 1
        if len(self.arrivals) > self.settings.window_arrivals:
            old = self.arrivals.popleft()
            if old is None:
                return
            self.pairs[old] -= 1
            self.prompts[old[0]] -= 1
            if not self.pairs[old]:
                del self.pairs[old]
            if not self.prompts[old[0]]:
                del self.prompts[old[0]]


class RecurrenceGate(PairRecurrence):
    """Add R8's recent wake feedback to arrival counts."""

    def __init__(self, settings: RecurrenceSettings = R8_SETTINGS):
        super().__init__(settings)
        self.settings = settings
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


class ConflictGate(RecurrenceGate):
    """Abstain when two answers to a prompt each recur in the causal window."""

    def unambiguous(self, pair: Pair) -> bool:
        prompt, _ = pair
        if self.prompts[prompt] - self.pairs[pair] < 2:
            return True
        return not any(other != pair and other[0] == prompt and count >= 2 for other, count in self.pairs.items())

    def wake_allowed(self, pair: Pair) -> bool:
        return super().wake_allowed(pair) and self.unambiguous(pair)

    def sleep_allowed(self, pair: Pair) -> bool:
        return super().sleep_allowed(pair) and self.unambiguous(pair)


class RecurrenceSleep(SleepConsolidation):
    def __init__(
        self, teacher, focus, seed, answer_nll: Callable[[Model, Prompt, tuple[int, ...]], float],
        *, gate: RecurrenceGate | None = None,
    ):
        super().__init__(teacher, focus, seed, gated=False)
        self.gate = RecurrenceGate() if gate is None else gate
        self.answer_nll = answer_nll

    def train_cycle(self, model: Model, incoming: tuple[Record, ...]) -> tuple[SleepPlan, int, int]:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        self.gate.begin_cycle()
        keys = tuple(self.gate.key(record) for record in incoming)
        recurrent = tuple(index for index, pair in enumerate(keys) if self.gate.observe(pair))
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


class PrefixCompatibility:
    """Calibrate the frozen model's early next-token log odds on focus text."""

    def __init__(self, teacher: FocusTeacher, focus: tuple[Record, ...], transitions: int):
        self.teacher = teacher
        self.transitions = transitions
        self.cache: dict[Prompt, float] = {}
        self.threshold = max(self.score(record.prompt) for record in focus)

    def score(self, prompt: Prompt) -> float:
        prefix = prompt[:self.transitions + 1]
        if prefix not in self.cache:
            predictions = self.teacher.log_probs(prefix[:-1])
            # Use the odds against all other tokens to retain resolution near probability 1.
            self.cache[prefix] = mean(
                float((mx.logsumexp(mx.concatenate((probs[:token], probs[token + 1:]))) - probs[token]).item())
                for probs, token in zip(predictions, prefix[1:], strict=True)
            )
        return self.cache[prefix]

    def allows(self, prompt: Prompt) -> bool:
        score = self.score(prompt)
        return isfinite(score) and score <= self.threshold


class UnifiedSleep(SleepConsolidation):
    """Combine prefix compatibility and causal recurrence for wake and sleep."""

    def __init__(
        self, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int,
        settings: UnifiedSettings = R9_SETTINGS,
    ):
        super().__init__(teacher, focus, seed, gated=False)
        self.settings = settings
        if settings.prefix_mode == 'learned':
            prefix = PrefixCompatibility(teacher, self.focus, settings.prefix_transitions)
            self.prefix_allows = prefix.allows
            self.prefix_threshold = prefix.threshold
        else:
            focus_first_tokens = {record.prompt[0] for record in self.focus}
            self.prefix_allows = (
                (lambda prompt: prompt[0] in focus_first_tokens)
                if settings.prefix_mode == 'first-token' else (lambda _: True)
            )
            self.prefix_threshold = None
        self.gate = PairRecurrence(settings)
        self.focus_pairs = {(record.prompt, record.answer) for record in self.focus}
        self.focus_prompts = {prompt for prompt, _ in self.focus_pairs}
        self.replacement_rng = Random(f'distraction-replacement:{seed}')
        self.superseded: dict[Prompt, Pair] = {}

    def plan(self, incoming: tuple[Record, ...]) -> SleepPlan:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        keys = tuple((record.prompt, record.answer) for record in incoming)
        # Keep observing pairs when recurrence admission is off so replay expiry still works.
        eligible = tuple(
            index for index, pair in enumerate(keys)
            if (self.gate.observe(pair) or not self.settings.recurrence_gate) and self.prefix_allows(pair[0])
        )
        plan, _, _ = self.draw_plan(eligible, gate_wake=True)
        if not self.settings.replay_mask:
            return plan
        # A conflicting arrival must earn a paid wake slot before muting old replay.
        for index in plan.wake:
            pair = keys[index]
            if pair[0] in self.focus_prompts and pair not in self.focus_pairs:
                self.superseded[pair[0]] = pair
        self.superseded = {
            prompt: pair for prompt, pair in self.superseded.items()
            if self.gate.pairs[pair] >= self.settings.pair_minimum
        }
        pool = tuple(record for record in self.focus if record.prompt not in self.superseded)
        if pool and self.superseded:
            plan = replace(
                plan,
                wake_focus=self.without_superseded(plan.wake_focus, pool),
                focus=self.without_superseded(plan.focus, pool),
            )
        return plan

    def without_superseded(self, draw: tuple[Record, ...], pool: tuple[Record, ...]) -> tuple[Record, ...]:
        missing = sum(record.prompt in self.superseded for record in draw)
        remaining = tuple(record for record in pool if record not in draw)
        distinct = min(missing, len(remaining))
        replacements = iter(
            self.replacement_rng.sample(remaining, distinct) + self.replacement_rng.choices(pool, k=missing - distinct)
        )
        return tuple(next(replacements) if record.prompt in self.superseded else record for record in draw)
