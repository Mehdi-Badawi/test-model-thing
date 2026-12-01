"""Replay distillation for a test-time residual decoder."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.utils as util

import tmt.util.validation as validation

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

    def __post_init__(self) -> None:
        for name in ('capacity', 'context_length', 'sleep_steps'):
            value = getattr(self, name)
            validation.require(type(value) is int and value > 0, f'{name} must be a positive integer')
        for name in ('fast_lr', 'teacher_weight', 'anchor_weight', 'anchor_temperature'):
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


class EpisodicMemory[T]:
    """Uniform reservoir with a deterministic, checkpointable arrival counter."""

    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.seed = seed
        self.seen = 0
        self._episodes: list[T] = []

    @property
    def episodes(self) -> tuple[T, ...]: return tuple(self._episodes)

    def add(self, episode: T) -> None:
        self.seen += 1
        if len(self._episodes) < self.capacity:
            self._episodes.append(episode)
            return

        # Each arrival gets its own reproducible draw so resume needs no RNG state.
        index = random.Random((self.seed << 64) + self.seen).randrange(self.seen)
        if index < self.capacity: self._episodes[index] = episode

    def restore(self, seen: int, episodes: list[T]) -> None:
        validation.require(type(seen) is int and seen >= 0, 'invalid reservoir arrival count')
        validation.require(len(episodes) == min(seen, self.capacity), 'inconsistent episode count')
        self.seen = seen
        self._episodes = episodes.copy()


@dataclass(frozen = True)
class FormatControl:
    """Prior-stream replay captured before exposure to the new clauses."""

    _owner: Consolidation
    _prior: tuple[Episode, ...]


@dataclass(frozen = True)
class SleepReport:
    steps: int
    loss: float
    teacher_kl: float
    anchor_kl: float  # Includes novelty gating, before the global anchor weight.


def replay_schedule[T](episodes: tuple[T, ...], steps: int, seed: int) -> Iterator[T]:
    if not episodes: return
    rng = random.Random(seed)
    order = list(range(len(episodes)))
    for step in range(steps):
        offset = step % len(order)
        if offset == 0: rng.shuffle(order)
        yield episodes[order[offset]]


def replay_prefix(model: Model, prefix: tuple[int, ...]) -> None:
    # Reconstruct the recurrent features with detached prefix state.
    model.reset()
    for token in prefix:
        model.step(mx.array(token), frozen = True, fast = False)
    model.evaluate()


class Consolidation:
    def __init__(self, config: ConsolidationConfig, vocab: int, dim: int) -> None:
        self.config = config
        self.memory = EpisodicMemory[Episode](config.capacity, config.seed)
        self._fast = mx.zeros((vocab, dim))

    def predict(self, features: mx.array, logits: mx.array) -> mx.array:
        return logits + self._fast @ features

    def clear_fast(self) -> None:
        self._fast = mx.zeros_like(self._fast)

    def wake_step(
        self, model: Model, inputs: ModelInputs, prefix: tuple[int, ...] = (),
        metrics: dict[str, float] | None = None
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
            replay_prefix(model, context[:-1])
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
            mx.eval(fast, loss, stop, arrival, episode.arrival, episode.teacher)
        finally:
            model.restore(snapshot)

        self.memory.add(episode)
        self._fast = fast
        if metrics is not None: metrics['wake_ce'] = float(loss.item())
        return loss, (arrival, stop)

    def format_control(self) -> FormatControl:
        prior = self.memory.episodes
        validation.require(prior, 'FormatControl requires prior-stream episodes')
        return FormatControl(self, prior)

    def sleep(
        self, model: Model, *, control: FormatControl | None = None, replay_seed: int | None = None
    ) -> SleepReport:
        """Train slow weights on a bounded replay schedule and clear the fast residual."""
        validation.require(model.consolidation is self, 'memory belongs to another model')
        if control is not None:
            validation.require(control._owner is self, 'FormatControl belongs to another memory')
        episodes = self.memory.episodes if control is None else control._prior
        if not episodes: return SleepReport(0, 0.0, 0.0, 0.0)

        snapshot = model.snapshot()
        parameters = model.trainable_parameters()
        optimizer = util.tree_map(lambda value: value, model.optimizer.opt.state)
        total_loss = teacher_kl = anchor_kl = 0.0
        steps = self.config.sleep_steps
        try:
            seed = self.config.seed if replay_seed is None else replay_seed
            for episode in replay_schedule(episodes, steps, seed):
                replay_prefix(model, episode.context[:-1])
                terms: dict[str, float] = {}
                loss, _ = model.train_step(
                    (episode.context[-1], episode.target, episode.target == 256),
                    terms, logit_loss = lambda logits: self._distill(logits, episode)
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

    def _distill(self, logits: mx.array, episode: Episode) -> dict[str, mx.array]:
        student = logits - mx.logsumexp(logits)

        def log_probs(logits: mx.array) -> mx.array:
            logits = logits.astype(mx.float32)
            return logits - mx.logsumexp(logits)

        def kl(teacher: mx.array) -> mx.array:
            return mx.sum(mx.exp(teacher) * (teacher - student))

        arrival = log_probs(episode.arrival)
        anchor_weight = self.config.anchor_weight
        if self.config.anchor_mode == 'surprise_gated':
            # Surprise uses the pre-adaptation prediction stored with the episode.
            temperature = max(self.config.anchor_temperature, mx.finfo(mx.float32).smallest_normal)
            anchor_weight = anchor_weight * mx.exp(arrival[episode.target] / temperature)

        return {
            'teacher_kl': self.config.teacher_weight * kl(log_probs(episode.teacher)),
            'anchor_kl': anchor_weight * kl(arrival),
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

        self.memory.restore(seen, episodes)
        self._fast = tensors['fast']
