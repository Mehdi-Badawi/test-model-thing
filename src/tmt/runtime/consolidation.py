"""Replay distillation for a test-time residual decoder."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, replace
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
    session_stratified: bool = False
    origin_anchored: bool = False
    recency_current_steps: int | None = None
    dual_anchor: bool = False

    def __post_init__(self) -> None:
        for name in ('capacity', 'context_length', 'sleep_steps'):
            value = getattr(self, name)
            validation.require(type(value) is int and value > 0, f'{name} must be a positive integer')
        for name in ('fast_lr', 'teacher_weight', 'anchor_weight', 'anchor_temperature'):
            value = getattr(self, name)
            validation.finite(value, name)
            validation.positive(value, name)
        validation.require(self.anchor_mode in ('uniform', 'surprise_gated'), 'invalid anchor_mode')
        for name in ('session_stratified', 'origin_anchored', 'dual_anchor'):
            validation.require(type(getattr(self, name)) is bool, f'{name} must be a boolean')
        if self.recency_current_steps is not None:
            validation.require(
                self.session_stratified and type(self.recency_current_steps) is int
                and 0 < self.recency_current_steps < self.sleep_steps,
                'recency_current_steps requires session stratification and a split within sleep_steps',
            )
        validation.require(
            not self.dual_anchor or (self.origin_anchored and self.recency_current_steps is not None),
            'dual_anchor requires origin anchoring and a recency split',
        )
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
    origin: mx.array | None = None  # Slow logits captured after the first sleep.


class EpisodicMemory[T]:
    """A uniform reservoir, optionally partitioned into equal session quotas."""

    def __init__(self, capacity: int, seed: int, *, session_stratified: bool = False) -> None:
        self.capacity = capacity
        self.seed = seed
        self.session_stratified = session_stratified
        self._sessions: list[list[T]] = []
        self._session_seen: list[int] = []

    @property
    def seen(self) -> int: return sum(self._session_seen)

    @property
    def session_seen(self) -> tuple[int, ...]: return tuple(self._session_seen)

    @property
    def episodes(self) -> tuple[T, ...]:
        return tuple(episode for bucket in self._sessions for episode in bucket)

    @property
    def episodes_by_session(self) -> tuple[tuple[T, ...], ...]:
        return tuple(tuple(bucket) for bucket in self._sessions)

    def _quotas(self, sessions: int) -> tuple[int, ...]:
        if sessions == 0: return ()
        quota, remainder = divmod(self.capacity, sessions)
        return tuple(quota + (index < remainder) for index in range(sessions))

    def add(self, episode: T, *, session: int = 1) -> None:
        num_sessions = len(self._sessions)
        validation.require(
            type(session) is int and session in (num_sessions, num_sessions + 1)
            and 1 <= session <= self.capacity and (self.session_stratified or session == 1),
            'invalid reservoir session or no slots for another session',
        )
        if session > num_sessions:
            for index, (bucket, quota) in enumerate(zip(self._sessions, self._quotas(session))):
                if len(bucket) > quota:
                    rng = random.Random(f'{self.seed}:resize:{session}:{index}')
                    self._sessions[index] = rng.sample(bucket, quota)
            self._sessions.append([])
            self._session_seen.append(0)

        self._session_seen[-1] += 1
        count = self._session_seen[-1]
        bucket = self._sessions[-1]
        quota = self.capacity // session
        if len(bucket) < quota:
            bucket.append(episode)
            return

        # Keep the original draw for S1 and use separate draws for later sessions.
        index = random.Random(((session - 1) << 128) + (self.seed << 64) + count).randrange(count)
        if index < quota: bucket[index] = episode

    def restore(self, seen: int, episodes: tuple[T, ...] | list[T], *, session_seen: tuple[int, ...] = ()) -> None:
        validation.require(type(seen) is int and seen >= 0, 'invalid reservoir arrival count')
        if not self.session_stratified:
            validation.require(not session_seen, 'unexpected session counts for a flat reservoir')
            session_seen = (seen,) if seen else ()
        validation.require(
            len(session_seen) <= self.capacity and all(type(count) is int and count > 0 for count in session_seen)
            and sum(session_seen) == seen, 'invalid reservoir session counts',
        )
        sizes = tuple(min(quota, count) for quota, count in zip(self._quotas(len(session_seen)), session_seen))
        validation.require(len(episodes) == sum(sizes), 'inconsistent episode count')
        buckets = []
        offset = 0
        for size in sizes:
            buckets.append(list(episodes[offset:offset + size]))
            offset += size
        self._sessions = buckets
        self._session_seen = list(session_seen)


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


def recency_update_counts(sessions: int, steps: int, current_steps: int) -> tuple[int, ...]:
    if sessions == 0: return ()
    if sessions == 1: return (steps,)
    quota, remainder = divmod(steps - current_steps, sessions - 1)
    return tuple(quota + (index < remainder) for index in range(sessions - 1)) + (current_steps,)


def recency_replay_schedule[T](
    sessions: tuple[tuple[T, ...], ...], steps: int, current_steps: int, seed: int,
) -> Iterator[T]:
    validation.require(all(sessions), 'recency replay requires nonempty session buckets')
    if len(sessions) == 1:
        yield from replay_schedule(sessions[0], steps, seed)
        return
    rng = random.Random(seed)
    counts = recency_update_counts(len(sessions), steps, current_steps)
    schedule = []
    for bucket, count in zip(sessions, counts, strict = True):
        schedule.extend(replay_schedule(bucket, count, rng.getrandbits(64)))
    rng.shuffle(schedule)
    yield from schedule


def replay_prefix(model: Model, prefix: tuple[int, ...]) -> None:
    # Reconstruct the recurrent features with detached prefix state.
    model.reset()
    for token in prefix:
        model.step(mx.array(token), frozen = True, fast = False)
    model.evaluate()


class Consolidation:
    def __init__(self, config: ConsolidationConfig, vocab: int, dim: int) -> None:
        self.config = config
        self.memory = EpisodicMemory[Episode](config.capacity, config.seed, session_stratified = config.session_stratified)
        self._session_complete = False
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

        session = 1
        if self.config.session_stratified:
            session = max(1, len(self.memory.session_seen) + self._session_complete)
        self.memory.add(episode, session = session)
        self._session_complete = False
        self._fast = fast
        if metrics is not None: metrics['wake_ce'] = float(loss.item())
        return loss, (arrival, stop)

    def format_control(self) -> FormatControl:
        prior = self.memory.episodes
        validation.require(prior, 'FormatControl requires prior-stream episodes')
        return FormatControl(self, prior)

    def sleep(
        self, model: Model, *, control: FormatControl | None = None, replay_seed: int | None = None,
        on_replay: Callable[[Episode], None] | None = None,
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
            schedule = replay_schedule(episodes, steps, seed)
            recent_anchors: dict[int, mx.array] = {}
            if control is None and self.config.recency_current_steps is not None:
                sessions = self.memory.episodes_by_session
                schedule = recency_replay_schedule(sessions, steps, self.config.recency_current_steps, seed)
                if self.config.dual_anchor and len(sessions) > 1:
                    recent_anchors = {id(episode): self._slow_logits(model, episode.context)
                                      for episode in sessions[-2]}
            for episode in schedule:
                if on_replay is not None: on_replay(episode)
                replay_prefix(model, episode.context[:-1])
                terms: dict[str, float] = {}
                previous_anchor = recent_anchors.get(id(episode))
                loss, _ = model.train_step(
                    (episode.context[-1], episode.target, episode.target == 256),
                    terms, logit_loss = lambda logits: self._distill(logits, episode, previous_anchor)
                )
                total_loss += float(loss.item())
                teacher_kl += terms['teacher_kl'] / self.config.teacher_weight
                anchor_kl += terms['anchor_kl'] / self.config.anchor_weight
            if control is None and self.config.origin_anchored:
                episodes = tuple(self._capture_origin(model, episode) for episode in episodes)
                self.memory.restore(
                    self.memory.seen, episodes,
                    session_seen = self.memory.session_seen if self.config.session_stratified else (),
                )
        except BaseException:
            model.update(parameters)
            model.optimizer.opt.state = optimizer
            model.optimizer.compiled = None
            raise
        finally:
            model.restore(snapshot)

        self.clear_fast()
        if control is None and self.config.session_stratified:
            self._session_complete = True
        return SleepReport(steps, total_loss / steps, teacher_kl / steps, anchor_kl / steps)

    def _capture_origin(self, model: Model, episode: Episode) -> Episode:
        if episode.origin is not None: return episode
        return replace(episode, origin = self._slow_logits(model, episode.context))

    def _slow_logits(self, model: Model, context: tuple[int, ...]) -> mx.array:
        replay_prefix(model, context[:-1])
        _, (logits, _) = model.step(mx.array(context[-1]), frozen = True, fast = False)
        logits = logits.astype(mx.float16)
        mx.eval(logits)
        return logits

    def _distill(
        self, logits: mx.array, episode: Episode, previous_anchor: mx.array | None = None,
    ) -> dict[str, mx.array]:
        student = logits - mx.logsumexp(logits)

        def log_probs(logits: mx.array) -> mx.array:
            logits = logits.astype(mx.float32)
            return logits - mx.logsumexp(logits)

        def kl(teacher: mx.array) -> mx.array:
            return mx.sum(mx.exp(teacher) * (teacher - student))

        arrival = log_probs(episode.arrival)
        # Keep the wake teacher on the recent tier and consolidate older episodes to their origin.
        if previous_anchor is not None:
            anchor = log_probs(previous_anchor)
            teacher = log_probs(episode.teacher)
        elif episode.origin is not None:
            anchor = teacher = log_probs(episode.origin)
        else:
            anchor = arrival
            teacher = log_probs(episode.teacher)
        anchor_weight = self.config.anchor_weight
        if self.config.anchor_mode == 'surprise_gated':
            # Surprise uses the pre-adaptation prediction stored with the episode.
            temperature = max(self.config.anchor_temperature, mx.finfo(mx.float32).smallest_normal)
            anchor_weight = anchor_weight * mx.exp(arrival[episode.target] / temperature)

        return {
            'teacher_kl': self.config.teacher_weight * kl(teacher),
            'anchor_kl': anchor_weight * kl(anchor),
        }

    def checkpoint_tensors(self) -> dict[str, mx.array]:
        episodes = self.memory.episodes
        width = self.config.context_length
        tokens = [
            (len(ep.context), ep.target, *ep.context, *((0,) * (width - len(ep.context))))
            for ep in episodes
        ]
        empty = mx.zeros((0, self._fast.shape[0]), dtype = mx.float16)
        tensors = {
            'fast': self._fast,
            'seen': mx.array(self.memory.seen, dtype = mx.uint64),
            'tokens': mx.array(tokens, dtype = mx.int32).reshape((-1, width + 2)),
            'arrival': mx.stack([ep.arrival for ep in episodes]) if episodes else empty,
            'teacher': mx.stack([ep.teacher for ep in episodes]) if episodes else empty,
        }
        if self.config.session_stratified:
            tensors['session_seen'] = mx.array(self.memory.session_seen, dtype = mx.uint64)
            tensors['session_complete'] = mx.array(self._session_complete)
        if self.config.origin_anchored:
            origins = [ep.teacher if ep.origin is None else ep.origin for ep in episodes]
            tensors['origin'] = mx.stack(origins) if origins else empty
            tensors['origin_locked'] = mx.array([ep.origin is not None for ep in episodes], dtype = mx.bool_)
        return tensors

    def restore_tensors(self, tensors: Fields) -> None:
        keys = ['fast', 'seen', 'tokens', 'arrival', 'teacher']
        if self.config.session_stratified: keys.extend(('session_seen', 'session_complete'))
        if self.config.origin_anchored: keys.extend(('origin', 'origin_locked'))
        validation.key_difference(tensors, keys, 'consolidation tensors')
        validation.array_match(tensors['fast'], self._fast, 'fast weights')
        validation.array_shape(tensors['seen'], (), mx.uint64, 'reservoir arrival count')
        width = self.config.context_length
        vocab = self._fast.shape[0]
        validation.array_shape(tensors['tokens'], (None, width + 2), mx.int32, 'episode tokens')
        seen = tensors['seen'].item()
        count = tensors['tokens'].shape[0]
        validation.require(count <= min(seen, self.config.capacity), 'inconsistent episode count')
        for name in ('arrival', 'teacher'):
            validation.array_shape(tensors[name], (count, vocab), mx.float16, f'episode {name} logits')

        session_seen = ()
        session_complete = False
        if self.config.session_stratified:
            validation.array_shape(tensors['session_seen'], (None,), mx.uint64, 'reservoir session counts')
            validation.array_shape(tensors['session_complete'], (), mx.bool_, 'reservoir session boundary')
            session_seen = tuple(tensors['session_seen'].tolist())
            session_complete = tensors['session_complete'].item()
            validation.require(not session_complete or session_seen, 'completed reservoir has no sessions')

        locked = [False] * count
        if self.config.origin_anchored:
            validation.array_shape(tensors['origin'], (count, vocab), mx.float16, 'episode origin logits')
            validation.array_shape(tensors['origin_locked'], (count,), mx.bool_, 'episode origin locks')
            locked = tensors['origin_locked'].tolist()
            validation.require(not session_complete or all(locked), 'completed session has unlocked origin logits')

        episodes = []
        for index, ((length, target, *tokens), is_locked) in enumerate(zip(tensors['tokens'].tolist(), locked)):
            validation.require(0 < length <= width, 'invalid episode context length')
            context = tuple(tokens[:length])
            validation.require(all(0 <= token < vocab for token in (*context, target)), 'episode token outside vocabulary')
            # Materialize independent rows so subsequent evictions can release them.
            zero = mx.array(0, dtype = mx.float16)
            arrival = tensors['arrival'][index] + zero
            teacher = tensors['teacher'][index] + zero
            origin = mx.take(tensors['origin'], mx.array(index), axis = 0) if is_locked else None
            mx.eval(arrival, teacher, origin)
            episodes.append(Episode(context, target, arrival, teacher, origin))

        self.memory.restore(seen, episodes, session_seen = session_seen)
        self._fast = tensors['fast']
        self._session_complete = session_complete
