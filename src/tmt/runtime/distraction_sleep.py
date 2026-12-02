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
CYCLE_RECORDS = 24
WAKE_RECORDS = CYCLE_RECORDS // 2
RECENT_REPLAYS = WAKE_RECORDS // 2
KL_WEIGHT = 1.0
ELASTIC_STRENGTH = 0.01
SUPPRESS_EPSILON = 1e-6


class WeightedCE(CEOnlyLoss):
    weight = 1.0
    kl_weight = KL_WEIGHT
    teacher_log_probs: mx.array | None = None
    # Unlikelihood term on one obsolete answer token, used only by Wave 25.
    suppress_token: int | None = None
    suppress_weight = 0.0

    def loss(self, fields, metrics):
        loss = self.weight * super().loss(fields, metrics)
        teacher = self.teacher_log_probs
        if teacher is not None:
            logits = fields['output']
            student = logits - mx.logsumexp(logits)
            loss += self.kl_weight * mx.sum(mx.exp(teacher) * (teacher - student))
        if self.suppress_token is not None:
            logits = fields['output']
            probability = mx.exp(logits[self.suppress_token] - mx.logsumexp(logits))
            loss += self.suppress_weight * -mx.log(1.0 - probability + SUPPRESS_EPSILON)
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
    teacher_log_probs: tuple[mx.array | None, ...] | None = None,
    suppress: tuple[int, float] | None = None,
    kl_weight: float = KL_WEIGHT,
) -> int:
    if kl_weight < 0:
        raise ValueError('kl_weight must be nonnegative')
    model.reset()
    model.loss.weight = weight
    tokens = record.tokens
    if suppress is not None:
        # Fold an unlikelihood penalty into the one step that predicts the answer. It adds no optimizer step.
        if teacher_log_probs is not None:
            raise ValueError('suppression is defined only for steps without teacher distillation')
        token, strength = suppress
        answer_step = len(record.prompt) - 1
        model.loss.suppress_weight = strength
        try:
            for step, (current, target) in enumerate(zip(tokens, tokens[1:])):
                model.loss.suppress_token = token if step == answer_step else None
                model.train_step((current, target, False))
        finally:
            model.loss.suppress_token = None
        return record.target_tokens
    if teacher_log_probs is None:
        for current, target in zip(tokens, tokens[1:]):
            model.train_step((current, target, False))
        return record.target_tokens

    model.loss.kl_weight = kl_weight
    try:
        for current, target, teacher in zip(tokens[:-1], tokens[1:], teacher_log_probs, strict=True):
            model.loss.teacher_log_probs = teacher
            model.train_step((current, target, False))
    finally:
        model.loss.teacher_log_probs = None
        model.loss.kl_weight = KL_WEIGHT
    return record.target_tokens


class FocusTeacher:
    """Cache frozen predictions on observed training text."""

    def __init__(self, model: Model, *, wrapper_tokens: int = 1):
        self.model = model
        self.wrapper_tokens = wrapper_tokens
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
        # Discard a format wrapper only when the corpus defines one.
        body = prompt[self.wrapper_tokens:]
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


class SleepConsolidation:
    def __init__(
        self, teacher: FocusTeacher, focus: tuple[Record, ...], seed: int, *, gated: bool, gate_wake: bool = False,
    ):
        self.teacher = teacher
        self.focus = tuple(dict.fromkeys(focus))
        self.rng = Random(f'distraction-sleep:{seed}')
        self.wake_focus_rng = Random(f'distraction-wake-focus:{seed}')
        self.gate_wake = gate_wake
        self.threshold = max(teacher.context_surprisal(record.prompt) for record in self.focus) if gated or gate_wake else None

    def plan(self, incoming: tuple[Record, ...]) -> SleepPlan:
        if len(incoming) != CYCLE_RECORDS:
            raise ValueError(f'sleep requires {CYCLE_RECORDS} incoming records per cycle')
        eligible = tuple(
            index for index, record in enumerate(incoming)
            if self.threshold is None or self.teacher.context_surprisal(record.prompt) <= self.threshold
        )
        plan, _, _ = self.draw_plan(eligible, gate_wake=self.gate_wake)
        return plan

    def draw_plan(self, eligible: tuple[int, ...], *, gate_wake: bool) -> tuple[SleepPlan, list[int], list[Record]]:
        wake_sample = self.rng.sample(range(CYCLE_RECORDS), WAKE_RECORDS)
        ranked = self.rng.sample(range(CYCLE_RECORDS), CYCLE_RECORDS)
        wake_focus = ()
        if gate_wake:
            # Prefer the paired wake draw, then backfill from other admitted arrivals.
            wake_order = dict.fromkeys((*wake_sample, *ranked))
            wake_sample = [index for index in wake_order if index in eligible][:WAKE_RECORDS]
            wake_focus = tuple(self.wake_focus_rng.sample(self.focus, WAKE_RECORDS - len(wake_sample)))
        recent = tuple(index for index in ranked if index in eligible)[:RECENT_REPLAYS]
        focus_draw = self.rng.sample(self.focus, WAKE_RECORDS)
        focus = tuple(focus_draw[:WAKE_RECORDS - len(recent)])
        return SleepPlan(tuple(sorted(wake_sample)), eligible, recent, focus, wake_focus), ranked, focus_draw

    def train_cycle(self, model: Model, incoming: tuple[Record, ...]) -> tuple[SleepPlan, int, int]:
        plan = self.plan(incoming)
        return plan, self.train_wake(model, incoming, plan), self.train_sleep(model, incoming, plan)

    def train_wake(self, model: Model, incoming: tuple[Record, ...], plan: SleepPlan) -> int:
        wake_updates = sum(train_record(model, focus) for focus in plan.wake_focus)
        return wake_updates + sum(train_record(model, incoming[index]) for index in plan.wake)

    def train_sleep(self, model: Model, incoming: tuple[Record, ...], plan: SleepPlan) -> int:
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
        return sleep_updates
