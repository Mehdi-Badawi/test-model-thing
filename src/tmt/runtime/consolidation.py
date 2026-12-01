"""Replay distillation for a test-time residual decoder."""

from __future__ import annotations

import random
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.utils as util

import tmt.util.validation as validation

if TYPE_CHECKING:
    from tmt.model.blocks import Config, Fields
    from tmt.model.model import Model, ModelInputs


RECURRENCE_GATES = ('recurrence_surprise', 'recurrence_learnability')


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
    wake_threshold: float | None = None  # Next-token NLL in nats. None keeps the prefix-replay wake API.
    wake_gate: str = 'raw_surprise'
    wake_min_gain: float = 0.75
    wake_max_post_loss: float = 2.0
    wake_min_recurrence: int = 2
    three_tier_sleep_prior_ratio: float = 0.0
    sleep_distinct_wake: bool = False
    sleep_objective: str = 'episode_kl'
    sleep_teacher_temperature: float = 1.0
    sleep_prior_temperature: float = 1.0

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
        if self.wake_threshold is not None:
            validation.finite(self.wake_threshold, 'wake_threshold')
            validation.positive(self.wake_threshold, 'wake_threshold', strict = False)
        validation.require(
            self.wake_gate in ('raw_surprise', 'learnability_gain', *RECURRENCE_GATES), 'invalid wake_gate'
        )
        for name in ('wake_min_gain', 'wake_max_post_loss'):
            value = getattr(self, name)
            validation.finite(value, name)
            validation.positive(value, name)
        validation.require(
            type(self.wake_min_recurrence) is int and 2 <= self.wake_min_recurrence <= 2 ** 31 - 1,
            'wake_min_recurrence must be an integer between 2 and 2**31 - 1'
        )
        ratio = self.three_tier_sleep_prior_ratio
        validation.finite(ratio, 'three_tier_sleep_prior_ratio')
        validation.require(0 <= ratio < 1, 'three_tier_sleep_prior_ratio must be in [0, 1)')
        if ratio:
            validation.require(self.sleep_steps >= 2, 'balanced sleep requires at least two sleep steps')
        validation.instance(self.sleep_distinct_wake, bool, 'sleep_distinct_wake')
        if ratio or self.wake_gate != 'raw_surprise' or self.sleep_distinct_wake:
            validation.require(self.wake_threshold is not None, 'three-tier options require wake_threshold')
        validation.require(
            self.sleep_objective in ('episode_kl', 'ce_replay', 'prior_anchor_kl'), 'invalid sleep_objective'
        )
        if self.sleep_objective != 'episode_kl':
            validation.require(ratio, 'sleep_objective requires a positive prior ratio')
        for name in ('sleep_teacher_temperature', 'sleep_prior_temperature'):
            temperature = getattr(self, name)
            validation.finite(temperature, name)
            validation.positive(temperature, name)
            if temperature != 1.0:
                validation.require(self.sleep_objective == 'prior_anchor_kl', f'{name} requires prior_anchor_kl')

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

    def clear(self) -> None:
        self.seen = 0
        self._episodes.clear()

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
    anchor_only: bool = False


@dataclass(frozen = True)
class SleepReport:
    steps: int
    loss: float
    teacher_kl: float
    anchor_kl: float  # Includes novelty gating, before the global anchor weight.
    wake_steps: int = 0
    prior_steps: int = 0


def replay_schedule(episodes: tuple[Episode, ...], steps: int, seed: int) -> Iterator[Episode]:
    if not episodes: return
    rng = random.Random(seed)
    order = list(range(len(episodes)))
    for step in range(steps):
        offset = step % len(order)
        if offset == 0: rng.shuffle(order)
        yield episodes[order[offset]]


def distinct_wake_episodes(episodes: tuple[Episode, ...]) -> tuple[Episode, ...]:
    """Keep the most confident teacher for each observed context and target."""
    best: dict[tuple[tuple[int, ...], int], tuple[float, Episode]] = {}
    for episode in episodes:
        pattern = (episode.context, episode.target)
        teacher = episode.teacher.astype(mx.float32)
        loss = (mx.logsumexp(teacher) - teacher[episode.target]).item()
        validation.finite(loss, 'wake replay teacher loss')
        if pattern not in best or loss < best[pattern][0]:
            best[pattern] = (loss, episode)
    return tuple(episode for _, episode in best.values())


def log_probs(logits: mx.array) -> mx.array:
    return logits - mx.logsumexp(logits)


def kl_divergence(teacher: mx.array, student: mx.array) -> mx.array:
    return mx.sum(mx.exp(teacher) * (teacher - student))


class Consolidation:
    def __init__(self, config: ConsolidationConfig, vocab: int, dim: int) -> None:
        self.config = config
        self.memory = EpisodicMemory(config.capacity, config.seed)
        self._prior: tuple[Episode, ...] = ()
        self._recurrences: OrderedDict[tuple[tuple[int, ...], int], int] = OrderedDict()
        self._fast = mx.zeros((vocab, dim))

    def predict(self, features: mx.array, logits: mx.array) -> mx.array:
        return logits + self._fast @ features

    def clear_fast(self) -> None:
        self._fast = mx.zeros_like(self._fast)
        mx.eval(self._fast)

    def _replay_prefix(self, model: Model, prefix: tuple[int, ...]) -> None:
        # Reconstruct the recurrent features with detached prefix state.
        model.reset()
        for token in prefix:
            model.step(mx.array(token), frozen = True, fast = False)
        model.evaluate()

    def wake_step(
        self, model: Model, inputs: ModelInputs, prefix: tuple[int, ...] = (),
        metrics: dict[str, float] | None = None
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        """Predict before adapting to the observed next token, leaving slow weights frozen.

        In gated mode the caller resets recurrence at sequence boundaries and feeds
        inputs in order. The supplied prefix is used only to archive the bounded
        replay context. Replay starts at zero state, so context before this window
        affects arrival logits but is outside the replay input.
        """
        validation.require(model.consolidation is self, 'memory belongs to another model')
        current, target, _ = inputs
        start = max(0, len(prefix) - self.config.context_length + 1)
        context = (*prefix[start:], current)
        vocab = self._fast.shape[0]
        validation.require(
            all(type(token) is int and 0 <= token < vocab for token in (*context, target)),
            'wake token outside vocabulary'
        )

        threshold = self.config.wake_threshold
        gate = self.config.wake_gate
        pattern = (context, target)
        recurrence = None
        if gate in RECURRENCE_GATES:
            recurrence = min(self._recurrences.get(pattern, 0) + 1, self.config.wake_min_recurrence)
        snapshot = model.snapshot() if threshold is None else None
        try:
            if snapshot is not None: self._replay_prefix(model, context[:-1])
            (features, states, _), (slow, _) = model.step(mx.array(current), fast = False)
            arrival = self.predict(features, slow)
            probabilities = mx.softmax(arrival)
            loss = mx.logsumexp(arrival) - arrival[target]
            surprise = loss.item()
            validation.finite(surprise, 'wake surprise')
            write = threshold is None or surprise > threshold
            trial = gate == 'learnability_gain'
            if gate == 'recurrence_surprise':
                write = write and recurrence >= self.config.wake_min_recurrence
            elif gate == 'recurrence_learnability':
                trial = recurrence < self.config.wake_min_recurrence
                if not trial:
                    # A previous fast write can already explain the repeat. Use
                    # the slow prediction to assess whether it still needs replay.
                    slow_surprise = (mx.logsumexp(slow) - slow[target]).item()
                    validation.finite(slow_surprise, 'wake slow surprise')
                    write = slow_surprise > threshold
            if write:
                # One normalized CE gradient step on the linear associative memory.
                error = probabilities.at[target].add(-1.0)
                scale = self.config.fast_lr / (1.0 + mx.sum(mx.square(features)))
                fast = self._fast - scale * error[:, None] * features[None, :]
                teacher = slow + fast @ features
                if trial:
                    post_loss = (mx.logsumexp(teacher) - teacher[target]).item()
                    validation.finite(post_loss, 'wake post-update loss')
                    gain = surprise - post_loss
                    write = gain >= self.config.wake_min_gain and post_loss <= self.config.wake_max_post_loss
                    if metrics is not None:
                        metrics.update(wake_gain = gain, wake_post_ce = post_loss)
                if write:
                    episode = Episode(context, target, arrival.astype(mx.float16), teacher.astype(mx.float16))
                    for name, tensor in (('fast', fast), ('arrival', episode.arrival), ('teacher', episode.teacher)):
                        validation.array_finite(tensor, name)
        finally:
            if snapshot is not None: model.restore(snapshot)

        if threshold is not None:
            for block, state in zip(model.blocks, states): block.commit(state, {})
            model.evaluate()
        if recurrence is not None:
            self._recurrences[pattern] = recurrence
            self._recurrences.move_to_end(pattern)
            if len(self._recurrences) > self.config.capacity: self._recurrences.popitem(last = False)
        if write:
            self.memory.add(episode)
            self._fast = fast
        if metrics is not None:
            metrics['wake_ce'] = surprise
            if threshold is not None:
                metrics.update(wake_write = float(write), wake_promote = float(write))
        return loss, (arrival, probabilities[256:257])

    def format_control(self, prior: tuple[Episode, ...] | None = None, *, anchor_only: bool = False) -> FormatControl:
        if prior is None: prior = self.memory.episodes
        validation.require(prior, 'FormatControl requires prior-stream episodes')
        return FormatControl(self, prior, anchor_only)

    def set_sleep_prior(self, prior: tuple[Episode, ...]) -> None:
        """Register a bounded reservoir of frozen pre-wake arrival anchors."""
        validation.require(self.config.three_tier_sleep_prior_ratio, 'prior anchors require balanced sleep')
        validation.require(0 < len(prior) <= self.config.capacity, 'invalid prior anchor count')
        for episode in prior:
            validation.require(
                all(type(token) is int for token in (*episode.context, episode.target)), 'invalid prior anchor token'
            )
            self._validate_context(len(episode.context), episode.target, episode.context)
        tensors = self._pack_episodes(prior)
        self._validate_episodes(tensors)
        self._prior = self._unpack_episodes(tensors)

    def validate_sleep_prior(self) -> None:
        if self.config.three_tier_sleep_prior_ratio:
            validation.require(self._prior, 'balanced sleep requires prior anchors from set_sleep_prior')

    def sleep(self, model: Model, *, control: FormatControl | None = None) -> SleepReport:
        """Train slow weights on a bounded replay schedule and clear the fast residual."""
        validation.require(model.consolidation is self, 'memory belongs to another model')
        if control is not None:
            validation.require(control._owner is self, 'FormatControl belongs to another memory')
        if control is None: self.validate_sleep_prior()
        wake = self.memory.episodes if control is None else ()
        if self.config.sleep_distinct_wake:
            wake = distinct_wake_episodes(wake)
        prior = self._prior if control is None else control._prior
        gated = self.config.wake_threshold is not None
        if not (wake or prior):
            if gated:
                self.clear_fast()
                self._recurrences.clear()
            return SleepReport(0, 0.0, 0.0, 0.0)
        objective = self.config.sleep_objective if control is None else 'episode_kl'
        prior_anchor_only = control is None or control.anchor_only

        steps = self.config.sleep_steps
        if wake and prior:
            quota = int(steps * self.config.three_tier_sleep_prior_ratio + 0.5)
            prior_steps = min(steps - 1, max(1, quota))
        else:
            prior_steps = steps if prior else 0
        wake_steps = steps - prior_steps
        prior_replay = replay_schedule(prior, prior_steps, self.config.seed)

        snapshot = model.snapshot()
        parameters = model.trainable_parameters()
        optimizer = util.tree_map(lambda value: value, model.optimizer.opt.state)
        total_loss = teacher_kl = anchor_kl = 0.0
        try:
            if objective == 'prior_anchor_kl':
                wake = self._capture_live_teachers(model, wake)
            wake_replay = replay_schedule(wake, wake_steps, self.config.seed)
            for step in range(steps):
                use_prior = (step + 1) * prior_steps // steps > step * prior_steps // steps
                episode = next(prior_replay if use_prior else wake_replay)
                anchor_only = use_prior and prior_anchor_only
                self._replay_prefix(model, episode.context[:-1])
                terms: dict[str, float] = {}
                inputs = (episode.context[-1], episode.target, episode.target == 256)
                if objective == 'prior_anchor_kl':
                    logit_loss = lambda logits: self._distill_reference(logits, episode, prior = use_prior)
                elif objective == 'episode_kl':
                    logit_loss = lambda logits: self._distill(logits, episode, anchor_only = anchor_only)
                else:
                    logit_loss = lambda logits: {'ce': -logits[episode.target] + mx.logsumexp(logits)}
                loss, _ = model.train_step(
                    inputs, terms, logit_loss = logit_loss,
                    include_base_loss = objective == 'episode_kl' and not (anchor_only or gated),
                )
                value = loss.item()
                validation.finite(value, 'sleep loss')
                total_loss += value
                teacher_kl += terms.get('teacher_kl', 0.0) / self.config.teacher_weight
                anchor_kl += terms.get('anchor_kl', 0.0) / self.config.anchor_weight
        except BaseException:
            model.update(parameters)
            model.optimizer.opt.state = optimizer
            model.optimizer.compiled = None
            raise
        finally:
            model.restore(snapshot)

        self.clear_fast()
        if gated and control is None:
            self.memory.clear()
            self._recurrences.clear()
        return SleepReport(steps, total_loss / steps, teacher_kl / steps, anchor_kl / steps, wake_steps, prior_steps)

    def _capture_live_teachers(self, model: Model, episodes: tuple[Episode, ...]) -> tuple[Episode, ...]:
        """Capture the final wake prediction for each replay context before any slow updates."""
        teachers = []
        for episode in episodes:
            self._replay_prefix(model, episode.context[:-1])
            _, (logits, _) = model.step(mx.array(episode.context[-1]), frozen = True)
            teacher = logits.astype(mx.float16)
            validation.array_finite(teacher, 'live wake teacher logits')
            teachers.append(Episode(episode.context, episode.target, episode.arrival, teacher))
        return tuple(teachers)

    def _distill_reference(self, logits: mx.array, episode: Episode, *, prior: bool) -> dict[str, mx.array]:
        if prior:
            reference, key = episode.arrival, 'anchor_kl'
            temperature, weight = self.config.sleep_prior_temperature, self.config.anchor_weight
        else:
            reference, key = episode.teacher, 'teacher_kl'
            temperature, weight = self.config.sleep_teacher_temperature, self.config.teacher_weight
        teacher = log_probs(reference.astype(mx.float32) / temperature)
        student = log_probs(logits / temperature)
        return {key: weight * temperature * temperature * kl_divergence(teacher, student)}

    def _distill(self, logits: mx.array, episode: Episode, *, anchor_only: bool = False) -> dict[str, mx.array]:
        student = log_probs(logits)
        arrival = log_probs(episode.arrival.astype(mx.float32))
        anchor_weight = self.config.anchor_weight
        if self.config.anchor_mode == 'surprise_gated' and not anchor_only:
            # Surprise uses the pre-adaptation prediction stored with the episode.
            temperature = max(self.config.anchor_temperature, mx.finfo(mx.float32).smallest_normal)
            anchor_weight = anchor_weight * mx.exp(arrival[episode.target] / temperature)

        terms = {'anchor_kl': anchor_weight * kl_divergence(arrival, student)}
        if not anchor_only:
            teacher = log_probs(episode.teacher.astype(mx.float32))
            terms['teacher_kl'] = self.config.teacher_weight * kl_divergence(teacher, student)
        return terms

    def checkpoint_tensors(self) -> dict[str, mx.array]:
        tensors = {
            'fast': self._fast,
            'seen': mx.array(self.memory.seen, dtype = mx.uint64),
            **self._pack_episodes(self.memory.episodes),
        }
        if self.config.three_tier_sleep_prior_ratio:
            tensors.update({f'prior_{name}': value for name, value in self._pack_episodes(self._prior).items()})
        if self.config.wake_gate in RECURRENCE_GATES:
            width = self.config.context_length
            rows = [
                (count, len(context), target, *context, *((0,) * (width - len(context))))
                for (context, target), count in self._recurrences.items()
            ]
            tensors['recurrences'] = mx.array(rows, dtype = mx.int32).reshape((-1, width + 3))
        return tensors

    def _pack_episodes(self, episodes: tuple[Episode, ...]) -> dict[str, mx.array]:
        width = self.config.context_length
        tokens = [
            (len(ep.context), ep.target, *ep.context, *((0,) * (width - len(ep.context))))
            for ep in episodes
        ]
        empty = mx.zeros((0, self._fast.shape[0]), dtype = mx.float16)
        return {
            'tokens': mx.array(tokens, dtype = mx.int32).reshape((-1, width + 2)),
            'arrival': mx.stack([ep.arrival for ep in episodes]) if episodes else empty,
            'teacher': mx.stack([ep.teacher for ep in episodes]) if episodes else empty,
        }

    def validate_runtime(self, tensors: Fields) -> None:
        keys = ['fast', 'seen', 'tokens', 'arrival', 'teacher']
        if self.config.three_tier_sleep_prior_ratio: keys.extend(('prior_tokens', 'prior_arrival', 'prior_teacher'))
        if self.config.wake_gate in RECURRENCE_GATES: keys.append('recurrences')
        validation.key_difference(tensors, keys, 'consolidation tensors')
        validation.array_match(tensors['fast'], self._fast, 'fast weights')
        validation.array_finite(tensors['fast'], 'consolidation fast')
        validation.array_shape(tensors['seen'], (), mx.uint64, 'reservoir arrival count')
        self._validate_episodes(tensors)
        validation.require(
            tensors['tokens'].shape[0] == min(tensors['seen'].item(), self.config.capacity),
            'inconsistent episode count'
        )
        if self.config.three_tier_sleep_prior_ratio: self._validate_episodes(tensors, 'prior_')
        if self.config.wake_gate in RECURRENCE_GATES:
            table = tensors['recurrences']
            validation.array_shape(table, (None, self.config.context_length + 3), mx.int32, 'recurrence rows')
            validation.require(table.shape[0] <= self.config.capacity, 'recurrence capacity exceeded')
            patterns = set()
            for count, length, target, *tokens in table.tolist():
                self._validate_context(length, target, tokens)
                pattern = (tuple(tokens[:length]), target)
                validation.require(
                    1 <= count <= self.config.wake_min_recurrence and pattern not in patterns,
                    'invalid recurrence row'
                )
                patterns.add(pattern)

    def _validate_episodes(self, tensors: Fields, prefix: str = '') -> None:
        width = self.config.context_length
        vocab = self._fast.shape[0]
        table = tensors[f'{prefix}tokens']
        validation.array_shape(table, (None, width + 2), mx.int32, 'episode tokens')
        count = table.shape[0]
        validation.require(count <= self.config.capacity, 'episode capacity exceeded')
        for name in ('arrival', 'teacher'):
            logits = tensors[f'{prefix}{name}']
            validation.array_shape(logits, (count, vocab), mx.float16, f'episode {name} logits')
            validation.array_finite(logits, f'episode {name} logits')

        for length, target, *tokens in table.tolist(): self._validate_context(length, target, tokens)

    def _validate_context(self, length: int, target: int, tokens: list[int] | tuple[int, ...]) -> None:
        validation.require(0 < length <= self.config.context_length, 'invalid episode context length')
        validation.require(
            all(0 <= token < self._fast.shape[0] for token in (*tokens[:length], target)),
            'episode token outside vocabulary'
        )

    def _unpack_episodes(self, tensors: Fields, prefix: str = '') -> tuple[Episode, ...]:
        episodes = []
        for index, (length, target, *tokens) in enumerate(tensors[f'{prefix}tokens'].tolist()):
            # Materialize independent rows so subsequent evictions can release them.
            arrival = tensors[f'{prefix}arrival'][index] + mx.array(0, dtype = mx.float16)
            teacher = tensors[f'{prefix}teacher'][index] + mx.array(0, dtype = mx.float16)
            mx.eval(arrival, teacher)
            episodes.append(Episode(tuple(tokens[:length]), target, arrival, teacher))
        return tuple(episodes)

    def restore_tensors(self, tensors: Fields) -> None:
        self.validate_runtime(tensors)
        episodes = self._unpack_episodes(tensors)
        if self.config.three_tier_sleep_prior_ratio: self._prior = self._unpack_episodes(tensors, 'prior_')
        if self.config.wake_gate in RECURRENCE_GATES:
            self._recurrences = OrderedDict(
                ((tuple(tokens[:length]), target), count)
                for count, length, target, *tokens in tensors['recurrences'].tolist()
            )
        self._fast = tensors['fast']
        self.memory.seen = tensors['seen'].item()
        self.memory._episodes = list(episodes)
