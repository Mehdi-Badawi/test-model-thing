"""Seed-separated replay comparisons for the scoped recall benchmark."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from statistics import mean

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime.consolidation import Episode, EpisodicMemory, replay_schedule
from tmt.runtime.regularization import Example, FrozenTeacher, log_probs, mean_teacher_kl
from tmt.runtime.regularization_benchmark import (
    BUDGET, clauses, copy_slow_model, fact_accuracy, format_probability, learn, pretrain, remember,
    scoped_pair, stream,
)
from tmt.util.validation import require


DEV_SEEDS = (11, 22, 33)
TEST_SEEDS = (44, 55, 66, 77, 88)
BETA_GRID = (0.25, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
TEMPERATURES = (0.5, 1.0, 2.0)
CONTEXT_LENGTH = 4
# Round down to whole episodes so the retained payload never exceeds 10%.
SMALL_CAPACITY = BUDGET // 10

ONLINE = 'Online'
PLAIN = 'Plain LwF (origin)'
ROLLING = 'Plain LwF (rolling)'
DUAL = 'Dual-Anchor Rolling+Origin LwF'
TUNED = 'Tuned Buffer-Free LwF-Sleep'
RAW_KL = '10%-Buffer Raw-Only Sleep KL'
SMALL_CE = '10%-Buffer CE Replay'
HYBRID = '10%-Buffer Hybrid LwF-Sleep'
DUAL_HYBRID = '10%-Buffer Hybrid LwF-Sleep (rolling + origin)'
FULL_KL = 'Sleep Uniform KL (100%)'
FULL_CE = 'CE Replay (100%)'
FORMAT = 'FormatControl'
SMALL_ARMS = (RAW_KL, SMALL_CE, HYBRID, DUAL_HYBRID)
FULL_ARMS = (FULL_KL, FULL_CE, FORMAT)
DUAL_ARMS = (DUAL, DUAL_HYBRID)
ORIGIN_ARMS = (PLAIN, TUNED, HYBRID, *DUAL_ARMS)
TEST_ARMS = (ONLINE, PLAIN, TUNED, RAW_KL, SMALL_CE, HYBRID, FULL_KL, FORMAT)
DRIFT_ARMS = (ONLINE, PLAIN, ROLLING, TUNED, HYBRID, FULL_CE, FULL_KL)


@dataclass(frozen = True)
class Balance:
    beta_anchor: float
    temperature: float


@dataclass(frozen = True)
class Session:
    scope: bytes
    facts: list[tuple[int, int]]

    def examples(self, seed: int):
        return stream(self.facts, 4, seed, self.scope)


@dataclass(frozen = True)
class NightTraining:
    prior_buffer_bytes: int
    anchor_bytes: int
    slow_updates: int
    wall_seconds: float


@dataclass(frozen = True)
class NightResult(NightTraining):
    arm: str
    night: int
    prior_recall: float
    new_recall: float
    format_confidence: float
    session_recall: tuple[float, ...]


def sessions() -> tuple[Session, ...]:
    prior, novel = scoped_pair()
    result = [Session(b'A', prior), Session(b'B', novel)]
    for scope, fresh in zip((b'C', b'D', b'E'), (b'qrst', b'uvwx', b'yzij')):
        shared = [(key, ord('0') + ord('1') - answer) for key, answer in result[-1].facts[:4]]
        result.append(Session(scope, shared + clauses(fresh)))
    return tuple(result)


def buffer_bytes(reservoir: EpisodicMemory) -> int:
    # Match the checkpoint payload: int32 length/target/context and two float16 logit rows.
    token_bytes = (CONTEXT_LENGTH + 2) * mx.int32.size
    return sum(token_bytes + ep.arrival.nbytes + ep.teacher.nbytes for ep in reservoir.episodes)


def small_replay(prior: EpisodicMemory, wake: EpisodicMemory, seed: int) -> list[Episode]:
    old = prior.episodes
    require(len(old) == SMALL_CAPACITY, 'unexpected capped prior episode count')
    schedule = [*old, *replay_schedule(wake.episodes, BUDGET - len(old), seed)]
    random.Random(seed).shuffle(schedule)
    return schedule


class Arm:
    def __init__(self, base: Model, name: str, seed: int, balance: Balance, *,
                 consolidation_capacity: int = BUDGET) -> None:
        require(name in (*TEST_ARMS, *DRIFT_ARMS, *DUAL_ARMS), 'unknown comparison arm')
        self.name = name
        self.seed = seed
        config = dict(base.config)
        if name in (*FULL_ARMS, *SMALL_ARMS, TUNED):
            tuned = name in (TUNED, HYBRID, DUAL_HYBRID)
            config['consolidation'] = {
                'capacity': consolidation_capacity, 'context_length': CONTEXT_LENGTH, 'sleep_steps': BUDGET, 'seed': seed,
                'fast_lr': 4.0, 'teacher_weight': 0.5,
                'anchor_weight': balance.beta_anchor if tuned else 0.25,
                'distillation_temperature': balance.temperature if tuned else 1.0,
            }
        self.model = copy_slow_model(base, config)
        self.teacher: FrozenTeacher | None = None
        self.prior: EpisodicMemory | None = None
        if name in SMALL_ARMS:
            self.prior = (self.model.consolidation.memory if consolidation_capacity == SMALL_CAPACITY
                          else EpisodicMemory(SMALL_CAPACITY, seed))
        elif name in FULL_ARMS:
            self.prior = self.model.consolidation.memory

    def run_night(self, history: tuple[Session, ...], current: Session, *, retain: bool = False) -> NightResult:
        night = len(history)
        require(night > 0, 'a pretrained origin session is required')
        arrivals = current.examples(self.seed + (night - 1) * 100)
        training = self.train_night(history[0], arrivals, night, retain = retain)
        seen = (*history, current)
        recall = tuple(fact_accuracy(self.model, session.facts, session.scope) for session in seen)
        surface = mean(format_probability(self.model, session.facts, session.scope) for session in seen)
        return NightResult(**asdict(training), arm = self.name, night = night, prior_recall = mean(recall[:-1]),
                           new_recall = recall[-1], format_confidence = surface, session_recall = recall)

    def train_night(self, origin: Session, arrivals: list[Example], night: int, *, retain: bool) -> NightTraining:
        model, name = self.model, self.name
        memory = model.consolidation
        seed = self.seed + (night - 1) * 100
        require(len(arrivals) == BUDGET, 'unexpected wake stream length')
        initial_step = model.optimizer.opt.step.item()
        started = time.perf_counter()

        if self.prior is not None and night == 1:
            remember(model, origin.examples(seed), reservoir = self.prior)
            memory.clear_fast()
        prior_bytes = 0 if self.prior is None else buffer_bytes(self.prior)
        if name == ROLLING or (name in ORIGIN_ARMS and self.teacher is None):
            self.teacher = FrozenTeacher(model)
        teachers = () if self.teacher is None else (self.teacher,)
        # Before N1 the rolling and origin weights are identical, so share one snapshot.
        if name in DUAL_ARMS and night > 1:
            teachers = (*teachers, FrozenTeacher(model))

        if memory is None:
            for context, target in arrivals:
                if not teachers:
                    learn(model, context, target)
                else:
                    self._learn_anchored(context, target, teachers)
        elif name == FORMAT:
            control = memory.format_control()
            # Give the control the same wake exposure without changing its origin-only replay.
            remember(model, arrivals, reservoir = EpisodicMemory(BUDGET, seed))
            memory.sleep(model, control = control)
        elif name in FULL_ARMS:
            remember(model, arrivals)
            if name == FULL_CE:
                self._ce_replay(replay_schedule(memory.memory.episodes, BUDGET, seed))
                memory.clear_fast()
            else:
                memory.sleep(model)
        else:
            wake = EpisodicMemory(BUDGET, seed)
            remember(model, arrivals, reservoir = wake)
            if self.prior is None:
                schedule = replay_schedule(wake.episodes, BUDGET, seed)
            else:
                schedule = small_replay(self.prior, wake, seed)
            if name == SMALL_CE:
                self._ce_replay(schedule)
                memory.clear_fast()
            else:
                memory.distill_replay(model, schedule, teacher = teachers)
            if retain and self.prior is not None:
                for episode in wake.episodes:
                    self.prior.add(episode)

        updates = model.optimizer.opt.step.item() - initial_step
        require(updates == BUDGET, f'{name} took {updates} slow updates, expected {BUDGET}')
        elapsed = time.perf_counter() - started
        anchor_bytes = sum(teacher.nbytes for teacher in teachers)
        return NightTraining(prior_bytes, anchor_bytes, updates, elapsed)

    def _learn_anchored(self, context, target, teachers) -> None:
        anchors = tuple(log_probs(teacher.logits(context)) for teacher in teachers)
        learn(self.model, context, target, logit_loss = lambda logits: {
            'anchor_kl': mean_teacher_kl(log_probs(logits), anchors),
        })

    def _ce_replay(self, schedule) -> None:
        for episode in schedule:
            learn(self.model, episode.context, episode.target)


def trial(seed: int, arms: tuple[str, ...], balance: Balance, *, nights: int = 1) -> dict:
    sequence = sessions()
    base = pretrain(sequence[0].facts, seed)
    results = []
    for name in arms:
        arm = Arm(base, name, seed, balance)
        for night in range(1, nights + 1):
            results.append(asdict(arm.run_night(sequence[:night], sequence[night], retain = night < nights)))
    return {'seed': seed, 'balance': asdict(balance), 'results': results}


def development_sweep() -> None:
    sequence = sessions()
    bases = {seed: pretrain(sequence[0].facts, seed) for seed in DEV_SEEDS}
    candidates = []
    for beta in BETA_GRID:
        for temperature in TEMPERATURES:
            balance = Balance(beta, temperature)
            rows = [Arm(base, TUNED, seed, balance).run_night(sequence[:1], sequence[1])
                    for seed, base in bases.items()]
            prior = mean(row.prior_recall for row in rows)
            new = mean(row.new_recall for row in rows)
            rank = (min(prior, new), mean((prior, new)), -beta, -abs(temperature - 1))
            candidates.append((rank, balance))
            emit({'balance': asdict(balance), 'prior_mean': prior, 'new_mean': new,
                  'dev': [{'seed': seed, **asdict(row)} for seed, row in zip(DEV_SEEDS, rows)]})
    selected = max(candidates, key = lambda candidate: candidate[0])[1]
    emit({'selected': asdict(selected)})


def emit(row: dict) -> None:
    print(json.dumps(row, allow_nan = False), flush = True)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('phase', choices = ('dev', 'held-out', 'drift'))
    phase = parser.parse_args().phase
    if phase == 'dev':
        development_sweep()
        return

    from tmt.runtime.lwf_sleep_frozen import BETA_ANCHOR, TEMPERATURE

    balance = Balance(BETA_ANCHOR, TEMPERATURE)
    if phase == 'held-out':
        for seed in TEST_SEEDS:
            emit(trial(seed, TEST_ARMS, balance))
    else:
        for seed in DEV_SEEDS:
            emit(trial(seed, DRIFT_ARMS, balance, nights = 4))


if __name__ == '__main__':
    main()
