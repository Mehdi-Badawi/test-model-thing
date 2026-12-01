"""Replay distillation for a test-time residual decoder."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, fields
from itertools import islice
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.utils as util

import tmt.util.validation as validation
from tmt.runtime.regularization import FrozenTeacher, kl_divergence, log_probs, mean_teacher_kl

if TYPE_CHECKING:
    from tmt.model.blocks import Config, Fields
    from tmt.model.model import Model, ModelInputs


@dataclass(frozen = True)
class ConsolidationConfig:
    capacity: int = 128
    context_length: int = 16
    fast_lr: float = 1.0
    sleep_steps: int = 64
    teacher_weight: float = 1.0
    anchor_weight: float = 1.0
    seed: int = 0
    anchor_mode: str = 'uniform'
    anchor_temperature: float = 1.0
    distillation_temperature: float = 1.0

    def __post_init__(self) -> None:
        for name in ('capacity', 'context_length', 'sleep_steps'):
            value = getattr(self, name)
            validation.require(type(value) is int and value > 0, f'{name} must be a positive integer')
        for name in ('fast_lr', 'teacher_weight', 'anchor_weight', 'anchor_temperature', 'distillation_temperature'):
            value = getattr(self, name)
            validation.finite(value, name)
            validation.positive(value, name)
        validation.require(self.anchor_mode in ('uniform', 'surprise_gated'), 'invalid anchor_mode')
        validation.seed(self.seed, 'consolidation seed')

    @classmethod
    def from_model_config(cls, config: Config) -> ConsolidationConfig | None:
        if 'consolidation' not in config: return None
        options = config['consolidation']
        validation.instance(options, dict, 'consolidation config')
        names = {field.name for field in fields(cls)}
        validation.require(options.keys() <= names, 'unknown consolidation config option')
        return cls(**options)


@dataclass(frozen = True)
class Episode:
    context: tuple[int, ...]  # Includes the input token, excludes the target.
    target: int
    arrival: mx.array
    teacher: mx.array


class EpisodicMemory:
    """Uniform reservoir with a deterministic, checkpointable arrival counter."""

    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.seed = seed
        self.seen = 0
        self._episodes: list[Episode] = []

    @property
    def episodes(self) -> tuple[Episode, ...]: return tuple(self._episodes)

    def add(self, episode: Episode) -> None:
        self.seen += 1
        if len(self._episodes) < self.capacity:
            self._episodes.append(episode)
            return

        # Each arrival gets its own reproducible draw so resume needs no RNG state.
        index = random.Random((self.seed << 64) + self.seen).randrange(self.seen)
        if index < self.capacity: self._episodes[index] = episode


@dataclass(frozen = True)
class FormatControl:
    """Prior-stream replay captured before exposure to the new clauses."""

    _owner: Consolidation
    _prior: tuple[Episode, ...]


@dataclass(frozen = True)
class BufferFreeAnchor:
    """Pre-wake teacher captured before the first write to the new episode buffer."""

    _owner: Consolidation
    _teacher: FrozenTeacher

    @property
    def nbytes(self) -> int: return self._teacher.nbytes


@dataclass(frozen = True)
class SleepReport:
    steps: int
    loss: float
    teacher_kl: float
    anchor_kl: float  # Includes novelty gating, before the global anchor weight.


def replay_schedule(episodes: tuple[Episode, ...], steps: int, seed: int) -> Iterator[Episode]:
    if not episodes: return
    rng = random.Random(seed)
    order = list(range(len(episodes)))
    for step in range(steps):
        offset = step % len(order)
        if offset == 0: rng.shuffle(order)
        yield episodes[order[offset]]


class Consolidation:
    def __init__(self, config: ConsolidationConfig, vocab: int, dim: int) -> None:
        self.config = config
        self.memory = EpisodicMemory(config.capacity, config.seed)
        self._fast = mx.zeros((vocab, dim))

    def predict(self, features: mx.array, logits: mx.array) -> mx.array:
        return logits + self._fast @ features

    def clear_fast(self) -> None:
        self._fast = mx.zeros_like(self._fast)

    def wake_step(
        self, model: Model, inputs: ModelInputs, prefix: tuple[int, ...] = (),
        metrics: dict[str, float] | None = None, *, reservoir: EpisodicMemory | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """Predict before adapting to the observed next token, leaving slow weights frozen."""
        validation.require(model.consolidation is self, 'memory belongs to another model')
        current, target, _ = inputs
        start = max(0, len(prefix) - self.config.context_length + 1)
        context = (*prefix[start:], current)
        vocab = self._fast.shape[0]
        validation.require(
            all(type(token) is int and 0 <= token < vocab for token in (*context, target)),
            'wake token outside vocabulary'
        )

        snapshot = model.snapshot()
        try:
            model.replay_prefix(context[:-1])
            (features, _, _), (slow, _) = model.step(mx.array(current), fast = False)
            arrival = self.predict(features, slow)
            probabilities = mx.softmax(arrival)
            error = probabilities.at[target].add(-1.0)
            scale = self.config.fast_lr / (1.0 + mx.sum(mx.square(features)))
            fast = self._fast - scale * error[:, None] * features[None, :]
            teacher = slow + fast @ features
            loss = mx.logsumexp(arrival) - arrival[target]
            episode = Episode(context, target, arrival.astype(mx.float16), teacher.astype(mx.float16))
            stop = probabilities[256:257]
            validation.arrays_finite((fast, loss, stop, arrival, episode.arrival, episode.teacher), 'wake state and logits')
        finally:
            model.restore(snapshot)

        destination = self.memory if reservoir is None else reservoir
        destination.add(episode)
        self._fast = fast
        if metrics is not None: metrics['wake_ce'] = float(loss.item())
        return loss, (arrival, stop)

    def format_control(self) -> FormatControl:
        prior = self.memory.episodes
        validation.require(prior, 'FormatControl requires prior-stream episodes')
        return FormatControl(self, prior)

    def begin_buffer_free_wake(self, model: Model) -> BufferFreeAnchor:
        validation.require(model.consolidation is self, 'memory belongs to another model')
        validation.require(self.memory.seen == 0, 'buffer-free wake requires a fresh episode buffer')
        validation.require(self.config.anchor_mode == 'uniform', 'buffer-free wake requires uniform anchor weighting')
        return BufferFreeAnchor(self, FrozenTeacher(model))

    def sleep(
        self, model: Model, *, control: FormatControl | None = None, anchor: BufferFreeAnchor | None = None,
    ) -> SleepReport:
        """Train slow weights on a bounded replay schedule and clear the fast residual."""
        validation.require(model.consolidation is self, 'memory belongs to another model')
        if control is not None:
            validation.require(control._owner is self, 'FormatControl belongs to another memory')
        if anchor is not None:
            validation.require(control is None, 'buffer-free anchor cannot be used with prior replay')
            validation.require(anchor._owner is self, 'buffer-free anchor belongs to another memory')
        episodes = self.memory.episodes if control is None else control._prior
        if not episodes: return SleepReport(0, 0.0, 0.0, 0.0)
        schedule = replay_schedule(episodes, self.config.sleep_steps, self.config.seed)
        return self.distill_replay(model, schedule, teacher = None if anchor is None else anchor._teacher)

    def distill_replay(
        self, model: Model, schedule: Iterable[Episode], *,
        teacher: FrozenTeacher | tuple[FrozenTeacher, ...] | None = None,
        objective: Callable[[mx.array, Episode, tuple[mx.array, ...]], dict[str, mx.array]] | None = None,
    ) -> SleepReport:
        """Distill an explicit replay schedule of exactly the configured length."""
        validation.require(model.consolidation is self, 'memory belongs to another model')
        steps = self.config.sleep_steps
        episodes = tuple(islice(schedule, steps + 1))
        validation.require(len(episodes) == steps, 'unexpected sleep schedule length')
        teachers = teacher if isinstance(teacher, tuple) else (() if teacher is None else (teacher,))
        validation.require(not teachers or self.config.anchor_mode == 'uniform',
                           'frozen teacher requires uniform anchor weighting')
        distill = self._distill if objective is None else objective

        snapshot = model.snapshot()
        parameters = model.trainable_parameters()
        optimizer = util.tree_map(lambda value: value, model.optimizer.opt.state)
        total_loss = teacher_kl = anchor_kl = 0.0
        try:
            for episode in episodes:
                anchor_logits = tuple(frozen.logits(episode.context) for frozen in teachers)
                model.replay_prefix(episode.context[:-1])
                terms: dict[str, float] = {}
                loss, _ = model.train_step(
                    (episode.context[-1], episode.target, episode.target == 256),
                    terms, logit_loss = lambda logits: distill(logits, episode, anchor_logits)
                )
                total_loss += float(loss.item())
                teacher_kl += terms['teacher_kl'] / self.config.teacher_weight
                anchor_kl += terms['anchor_kl'] / self.config.anchor_weight
        except BaseException:
            model.update(parameters)
            model.optimizer.opt.state = optimizer
            model.optimizer.compiled = None
            raise
        finally:
            model.restore(snapshot)

        self.clear_fast()
        return SleepReport(steps, total_loss / steps, teacher_kl / steps, anchor_kl / steps)

    def _distill(
        self, logits: mx.array, episode: Episode, anchor_logits: mx.array | tuple[mx.array, ...] = (),
    ) -> dict[str, mx.array]:
        student = log_probs(logits)
        anchor = log_probs(episode.arrival)
        anchor_weight = self.config.anchor_weight
        if self.config.anchor_mode == 'surprise_gated':
            # Surprise uses the pre-adaptation prediction stored with the episode.
            temperature = max(self.config.anchor_temperature, mx.finfo(mx.float32).smallest_normal)
            anchor_weight = anchor_weight * mx.exp(anchor[episode.target] / temperature)

        anchors = (anchor_logits,) if isinstance(anchor_logits, mx.array) else anchor_logits
        if anchors:
            temperature = self.config.distillation_temperature
            anchor_kl = temperature ** 2 * mean_teacher_kl(
                log_probs(logits.astype(mx.float32) / temperature),
                tuple(log_probs(frozen / temperature) for frozen in anchors),
            )
        else:
            anchor_kl = kl_divergence(student, anchor)
        return {
            'teacher_kl': self.config.teacher_weight * kl_divergence(student, log_probs(episode.teacher)),
            'anchor_kl': anchor_weight * anchor_kl,
        }

    def checkpoint_tensors(self) -> dict[str, mx.array]:
        episodes = self.memory.episodes
        width = self.config.context_length
        tokens = [
            (len(ep.context), ep.target, *ep.context, *((0,) * (width - len(ep.context))))
            for ep in episodes
        ]
        empty = mx.zeros((0, self._fast.shape[0]), dtype = mx.float16)
        return {
            'fast': self._fast,
            'seen': mx.array(self.memory.seen, dtype = mx.uint64),
            'tokens': mx.array(tokens, dtype = mx.int32).reshape((-1, width + 2)),
            'arrival': mx.stack([ep.arrival for ep in episodes]) if episodes else empty,
            'teacher': mx.stack([ep.teacher for ep in episodes]) if episodes else empty,
        }

    def restore_tensors(self, tensors: Fields) -> None:
        validation.key_difference(tensors, ('fast', 'seen', 'tokens', 'arrival', 'teacher'), 'consolidation tensors')
        validation.array_match(tensors['fast'], self._fast, 'fast weights')
        validation.array_shape(tensors['seen'], (), mx.uint64, 'reservoir arrival count')
        width = self.config.context_length
        vocab = self._fast.shape[0]
        validation.array_shape(tensors['tokens'], (None, width + 2), mx.int32, 'episode tokens')
        seen = tensors['seen'].item()
        count = tensors['tokens'].shape[0]
        validation.require(count == min(seen, self.config.capacity), 'inconsistent episode count')
        for name in ('arrival', 'teacher'):
            validation.array_shape(tensors[name], (count, vocab), mx.float16, f'episode {name} logits')
        validation.arrays_finite((tensors['fast'], tensors['arrival'], tensors['teacher']), 'consolidation tensors')

        episodes = []
        for index, (length, target, *tokens) in enumerate(tensors['tokens'].tolist()):
            validation.require(0 < length <= width, 'invalid episode context length')
            context = tuple(tokens[:length])
            validation.require(all(0 <= token < vocab for token in (*context, target)), 'episode token outside vocabulary')
            # Materialize independent rows so subsequent evictions can release them.
            arrival = tensors['arrival'][index] + mx.array(0, dtype = mx.float16)
            teacher = tensors['teacher'][index] + mx.array(0, dtype = mx.float16)
            mx.eval(arrival, teacher)
            episodes.append(Episode(context, target, arrival, teacher))

        self._fast = tensors['fast']
        self.memory.seen = seen
        self.memory._episodes = episodes
