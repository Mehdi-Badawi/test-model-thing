"""Sleep schedules and objectives for the synthetic distraction benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from random import Random

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.blocks import CEOnlyLoss
from tmt.model.model import Model, Optimizer
from tmt.runtime.distraction_data import Record


SLEEP_ARMS = ('R4', 'R5', 'R6', 'R7')
EXPOSURE_MATCHED_ARM = 'R7_ungated_backfill'
CYCLE_RECORDS = 24
WAKE_RECORDS = CYCLE_RECORDS // 2
RECENT_REPLAYS = WAKE_RECORDS // 2
KL_WEIGHT = 1.0
ELASTIC_STRENGTH = 0.01


class WeightedCE(CEOnlyLoss):
    weight = 1.0
    teacher_log_probs: mx.array | None = None

    def loss(self, fields, metrics):
        loss = self.weight * super().loss(fields, metrics)
        teacher = self.teacher_log_probs
        if teacher is not None:
            logits = fields['output']
            student = logits - mx.logsumexp(logits)
            loss += KL_WEIGHT * mx.sum(mx.exp(teacher) * (teacher - student))
        return loss


class ElasticOptimizer(Optimizer):
    """Apply the gradient of an L2 penalty alongside the ordinary update."""

    anchor = None

    def apply(self, model, grads):
        if self.anchor is not None:
            grads = tree_map(
                lambda grad, param, origin: grad + ELASTIC_STRENGTH * (param - origin),
                grads, model.trainable_parameters(), self.anchor,
            )
        super().apply(model, grads)


def train_record(
    model: Model, record: Record, weight: float = 1.0, *,
    teacher_log_probs: tuple[mx.array, ...] | None = None,
) -> int:
    model.reset()
    model.loss.weight = weight
    tokens = record.tokens
    if teacher_log_probs is None:
        for current, target in zip(tokens, tokens[1:]):
            model.train_step((current, target, False))
        return record.target_tokens

    try:
        for current, target, teacher in zip(tokens[:-1], tokens[1:], teacher_log_probs, strict=True):
            model.loss.teacher_log_probs = teacher
            model.train_step((current, target, False))
    finally:
        model.loss.teacher_log_probs = None
    return record.target_tokens


def train_wake_pair(model: Model, primary: Record, extra: Record) -> int:
    """Sum the two CE gradients before each AdamW step, with independent traces."""
    model.reset()
    primary_state = extra_state = model.snapshot()
    model.loss.weight = 1.0
    for current, target, extra_current, extra_target in zip(
        primary.tokens[:-1], primary.tokens[1:], extra.tokens[:-1], extra.tokens[1:], strict=True,
    ):
        model.restore(extra_state)
        _, _, extra_grads = model.train_step_gradients((extra_current, extra_target, False))
        extra_state = model.snapshot()
        model.restore(primary_state)
        _, _, primary_grads = model.train_step_gradients((current, target, False))
        primary_state = model.snapshot()
        model.optimizer.apply(model, tree_map(lambda left, right: left + right, primary_grads, extra_grads))
    return primary.target_tokens


class FocusTeacher:
    """Cache frozen predictions on observed training text."""

    def __init__(self, model: Model):
        self.model = model
        self.replay_cache: dict[Record, tuple[mx.array, ...]] = {}
        self.context_cache: dict[tuple[int, ...], float] = {}

    def log_probs(self, context: tuple[int, ...]) -> tuple[mx.array, ...]:
        self.model.reset()
        predictions = []
        for token in context:
            _, (logits, _) = self.model.step(mx.array(token), frozen=True)
            predictions.append(logits - mx.logsumexp(logits))
        mx.eval(predictions)
        return tuple(predictions)

    def replay_targets(self, record: Record) -> tuple[mx.array, ...]:
        if record not in self.replay_cache:
            self.replay_cache[record] = self.log_probs(record.tokens[:-1])
        return self.replay_cache[record]

    def context_surprisal(self, prompt: tuple[int, ...]) -> float:
        # The leading token is the wrapper in this corpus. Score the shared record body.
        body = prompt[1:]
        if body not in self.context_cache:
            predictions = self.log_probs(body[:-1])
            nll = mx.mean(mx.stack([-probs[token] for probs, token in zip(predictions, body[1:], strict=True)]))
            self.context_cache[body] = float(nll.item())
        return self.context_cache[body]


@dataclass(frozen=True)
class SleepPlan:
    wake: tuple[int, ...]
    admitted: tuple[int, ...]
    recent: tuple[int, ...]
    focus: tuple[Record, ...]
    wake_focus: tuple[Record, ...]
    paired_arrivals: tuple[int, ...] = ()


class SleepConsolidation:
    def __init__(
        self, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int, *, gated: bool, gate_wake: bool = False,
        match_wake_exposure: bool = False,
    ):
        self.teacher = teacher
        self.focus = tuple(dict.fromkeys(focus))
        self.rng = Random(f'distraction-sleep:{seed}')
        self.wake_focus_rng = Random(f'distraction-wake-focus:{seed}')
        self.gate_wake = gate_wake
        self.match_wake_exposure = match_wake_exposure
        self.threshold = max(teacher.context_surprisal(record.prompt) for record in self.focus) if gated or gate_wake else None

    def plan(self, incoming: tuple[Record, ...]) -> SleepPlan:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        eligible = tuple(
            index for index, record in enumerate(incoming)
            if self.threshold is None or self.teacher.context_surprisal(record.prompt) <= self.threshold
        )
        wake_sample = self.rng.sample(range(CYCLE_RECORDS), WAKE_RECORDS)
        ranked = self.rng.sample(range(CYCLE_RECORDS), CYCLE_RECORDS)
        wake_focus = ()
        paired_arrivals = ()
        if self.gate_wake:
            # Prefer the paired wake draw, then backfill from other admitted arrivals.
            wake_order = dict.fromkeys((*wake_sample, *ranked))
            selected = [index for index in wake_order if index in eligible][:WAKE_RECORDS]
            if self.match_wake_exposure:
                # Restore the full ungated draw without displacing any primary exposure.
                paired_arrivals = tuple(sorted(set(wake_sample).difference(selected)))
            wake_sample = selected
            wake_focus = tuple(self.wake_focus_rng.sample(self.focus, WAKE_RECORDS - len(wake_sample)))
        recent = tuple(index for index in ranked if index in eligible)[:RECENT_REPLAYS]
        focus = tuple(self.rng.sample(self.focus, WAKE_RECORDS)[:WAKE_RECORDS - len(recent)])
        return SleepPlan(tuple(sorted(wake_sample)), eligible, recent, focus, wake_focus, paired_arrivals)

    def train_cycle(self, model: Model, incoming: tuple[Record, ...]) -> tuple[SleepPlan, int, int]:
        plan = self.plan(incoming)
        if plan.paired_arrivals:
            wake = (*plan.wake_focus, *(incoming[index] for index in plan.wake))
            paired = (incoming[index] for index in plan.paired_arrivals)
            wake_updates = sum(
                train_record(model, record) if extra is None else train_wake_pair(model, record, extra)
                for record, extra in zip_longest(wake, paired)
            )
        else:
            wake_updates = sum(train_record(model, focus) for focus in plan.wake_focus)
            wake_updates += sum(train_record(model, incoming[index]) for index in plan.wake)
        sleep_updates = 0
        optimizer = model.optimizer
        if isinstance(optimizer, ElasticOptimizer):
            optimizer.anchor = self.teacher.model.trainable_parameters()
        try:
            for focus, index in zip_longest(plan.focus, plan.recent):
                sleep_updates += train_record(model, focus, teacher_log_probs=self.teacher.replay_targets(focus))
                if index is not None:
                    sleep_updates += train_record(model, incoming[index])
        finally:
            if isinstance(optimizer, ElasticOptimizer):
                optimizer.anchor = None
        return plan, wake_updates, sleep_updates
