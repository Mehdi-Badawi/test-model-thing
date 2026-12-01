"""Online conflict masking for the scoped eight-night LwF comparison."""

from dataclasses import dataclass
import random
import time

import mlx.core as mx

from tmt.runtime import lwf_sleep_benchmark as replay
from tmt.runtime.consolidation import Episode, EpisodicMemory, replay_schedule
from tmt.runtime.regularization import Example, FrozenTeacher, kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import BUDGET, learn, remember
from tmt.util import validation


ROLLING = 'Selective Rolling'
DUAL = 'Selective Dual'
HYBRID = 'Selective 10%-Buffer Hybrid'
ARMS = (ROLLING, DUAL, HYBRID)


@dataclass(frozen = True)
class Mask:
    beta: float
    gamma: float
    buffer_gap: float
    rule: str = 'opposition'

    def __post_init__(self) -> None:
        for name in ('beta', 'gamma', 'buffer_gap'):
            value = getattr(self, name)
            validation.finite(value, name)
            validation.require(0 <= value <= 1e6, f'{name} outside supported range')
        validation.require(self.rule in ('opposition', 'agreement'), 'unknown conflict mask')


@dataclass(frozen = True)
class NightTraining(replay.NightTraining):
    suppressed_prior_slots: int


def target_conflict(student: mx.array, teacher: mx.array, target: int) -> mx.array:
    """Target-logit pressure from KL divided by the magnitude of the CE pressure."""
    p_student, p_teacher = mx.exp(student[target]), mx.exp(teacher[target])
    return mx.maximum(0.0, p_student - p_teacher) / mx.maximum(1e-6, 1.0 - p_student)


def mask_weight(student: mx.array, teacher: mx.array, target: int, mask: Mask) -> mx.array:
    if mask.rule == 'agreement':
        conflict = -teacher[target]
    else:
        conflict = target_conflict(student, teacher, target)
    return mx.stop_gradient(mx.exp(-mask.gamma * conflict))


def masked_kl(logits: mx.array, teachers: tuple[mx.array, ...], target: int, mask: Mask,
              temperature: float = 1.0) -> mx.array:
    student = log_probs(logits)
    soft_student = student if temperature == 1.0 else log_probs(logits.astype(mx.float32) / temperature)
    terms = []
    for teacher in teachers:
        weight = mask_weight(student, log_probs(teacher), target, mask)
        soft_teacher = log_probs(teacher.astype(mx.float32) / temperature)
        terms.append(weight * kl_divergence(soft_student, soft_teacher))
    return temperature ** 2 * sum(terms) / len(terms)


def buffer_conflict(student: mx.array, episode: Episode, gap: float) -> bool:
    """Suppress replay when the wake student rejects a target its stored teacher favored."""
    validation.arrays_finite((student, episode.teacher), 'buffer conflict logits')
    if student.argmax().item() == episode.target or episode.teacher.argmax().item() != episode.target:
        return False
    stale = log_probs(episode.teacher)[episode.target] - log_probs(student)[episode.target]
    validation.arrays_finite((stale,), 'buffer conflict gap')
    return stale.item() > gap


class Arm(replay.Arm):
    def __init__(self, base, name: str, seed: int, balance: replay.Balance, mask: Mask) -> None:
        validation.require(name in ARMS, 'unknown selective arm')
        super().__init__(
            base, replay.DUAL_HYBRID if name == HYBRID else replay.ONLINE, seed, balance,
            consolidation_capacity = replay.SMALL_CAPACITY,
        )
        self.name = name
        self.mask = mask
        if name != ROLLING:
            self.teacher = FrozenTeacher(base)

    def _learn_anchored(self, context, target, teachers) -> None:
        anchors = tuple(teacher.logits(context) for teacher in teachers)
        learn(self.model, context, target, logit_loss = lambda logits: {
            'anchor_kl': self.mask.beta * masked_kl(logits, anchors, target, self.mask),
        })

    def train_night(self, origin: replay.Session, arrivals: list[Example], night: int, *, retain: bool) -> NightTraining:
        model = self.model
        validation.require(len(arrivals) == BUDGET, 'unexpected wake stream length')
        initial_step = model.optimizer.opt.step.item()
        started = time.perf_counter()
        teachers = (self.teacher,) if self.teacher is not None else (FrozenTeacher(model),)
        if self.teacher is not None and night > 1:
            teachers = (*teachers, FrozenTeacher(model))

        prior_bytes = suppressed = 0
        if self.name == HYBRID:
            prior_bytes, suppressed = self._hybrid(origin, arrivals, night, teachers, retain)
        else:
            for context, target in arrivals:
                self._learn_anchored(context, target, teachers)
        updates = model.optimizer.opt.step.item() - initial_step
        validation.require(updates == BUDGET, f'{self.name} took {updates} slow updates, expected {BUDGET}')
        return NightTraining(prior_bytes, sum(teacher.nbytes for teacher in teachers), updates,
                             time.perf_counter() - started, suppressed)

    def _hybrid(self, origin, arrivals, night, teachers, retain) -> tuple[int, int]:
        model, prior = self.model, self.prior
        memory = model.consolidation
        seed = self.seed + (night - 1) * 100
        if night == 1:
            remember(model, origin.examples(seed), reservoir = prior)
            memory.clear_fast()
        prior_bytes = replay.buffer_bytes(prior)
        wake = EpisodicMemory(BUDGET, seed)
        remember(model, arrivals, reservoir = wake)
        episodes = prior.episodes
        validation.require(len(episodes) == replay.SMALL_CAPACITY, 'unexpected capped prior episode count')
        kept = [episode for episode in episodes if not buffer_conflict(
            model.context_logits(episode.context, fast = True), episode, self.mask.buffer_gap)]
        schedule = [*kept, *replay_schedule(wake.episodes, BUDGET - len(kept), seed)]
        random.Random(seed).shuffle(schedule)
        memory.distill_replay(model, schedule, teacher = teachers, objective = self._distill)
        if retain:
            for episode in wake.episodes:
                prior.add(episode)
        return prior_bytes, replay.SMALL_CAPACITY - len(kept)

    def _distill(self, logits: mx.array, episode: Episode, anchors: tuple[mx.array, ...]) -> dict[str, mx.array]:
        config = self.model.consolidation.config
        return {
            'teacher_kl': config.teacher_weight * masked_kl(logits, (episode.teacher,), episode.target, self.mask),
            'anchor_kl': config.anchor_weight * self.mask.beta * masked_kl(
                logits, anchors, episode.target, self.mask, config.distillation_temperature),
        }
