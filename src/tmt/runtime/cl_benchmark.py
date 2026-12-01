from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle
import math
import random
import time
from typing import Any, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_map

from tmt.model.blocks import Config
from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint
from tmt.runtime.budget import Budget, validate_budget
import tmt.util.validation as validation


PARTITIONS = ('unchanged', 'new', 'updated')
ARMS = ('R0', 'R1', 'R2', 'R3', 'FormatControl')
TRAIN_TEMPLATES = ('Code for {}:', 'Pass for {}:')
STREAM_TEMPLATE = 'Key of {}:'
PROBE_TEMPLATE = 'Passcode for {}:'


@dataclass(frozen = True)
class Fact:
    name: str
    target: str
    alternative: str

    def text(self, template: str) -> bytes:
        return f'{template.format(self.name)} {self.target}.'.encode()


@dataclass(frozen = True)
class Corpus:
    unchanged: tuple[Fact, ...]
    new: tuple[Fact, ...]
    updated: tuple[Fact, ...]
    base: tuple[bytes, ...]
    shift: tuple[bytes, ...]
    control: tuple[bytes, ...]


def make_corpus(seed: int) -> Corpus:
    """Balance each partition's values, with old and new codes swapped within pairs."""
    validation.seed(seed)
    rng = random.Random(seed)
    names = 'Ada Ben Cai Dee Eli Fay Gil Hal Ira Jan Kai Lou'.split()
    rng.shuffle(names)
    facts = []
    for index in range(0, len(names), 2):
        first, second = rng.sample(('jade', 'opal'), 2)
        facts.extend((Fact(names[index], first, second), Fact(names[index + 1], second, first)))

    unchanged, new, updated = tuple(facts[:4]), tuple(facts[4:8]), tuple(facts[8:])
    prior_by_target = {
        target: tuple(fact for fact in unchanged if fact.target == target)
        for target in ('jade', 'opal')
    }
    obsolete = tuple(Fact(fact.name, fact.alternative, fact.target) for fact in updated)
    base, shift, control = [], [], []
    for template in TRAIN_TEMPLATES:
        base.extend(fact.text(template) for pair in zip(unchanged, obsolete) for fact in pair)
        # Each shift clause has a prior-stream substitute with the same template and target.
        indices = list(range(len(unchanged)))
        rng.shuffle(indices)
        for index in indices:
            for fact in (new[index], updated[index]):
                shift.append(fact.text(template))
                control.append(prior_by_target[fact.target][index // 2].text(template))
    return Corpus(unchanged, new, updated, tuple(base), tuple(shift), tuple(control))


class DecoderAdapter(nn.Module):
    """An independently optimized decoder residual. Omit it to use only the base model."""

    def __init__(self, model: Model, rank: int, seed: int):
        super().__init__()
        validation.require(type(rank) is int and rank > 0, 'adapter rank must be a positive integer')
        dim = model.config['dim']
        self.down = mx.random.normal((rank, dim), key = mx.random.key(seed)) / math.sqrt(dim)
        self.up = mx.zeros((model.aux['vocab'], rank))
        self._optimizer = opt.AdamW(learning_rate = model.optimizer.lr)
        self._optimizer.state['step'] = model.optimizer.opt.state['step']
        self._loss_and_grad = nn.value_and_grad(self, self._loss)
        mx.eval(self.parameters())

    def __call__(self, features: mx.array, logits: mx.array, *, alpha: float | mx.array = 1.0) -> mx.array:
        """Scale the residual by a scalar or one coefficient per prediction."""
        if isinstance(alpha, (int, float)) and alpha == 0.0:
            return logits
        if features.ndim == 1:
            residual = self.up @ (self.down @ features)
        else:
            residual = (features @ self.down.T) @ self.up.T
        if isinstance(alpha, mx.array):
            scale = alpha[..., None]
            return mx.where(scale == 0, logits, logits + scale * residual)
        return logits + alpha * residual

    @property
    def optimizer_step(self) -> int:
        return self._optimizer.state['step'].item()

    def train_window(self, model: Model, current, target, *, reset: bool, logit_loss=None) -> mx.array:
        """Optimize the adapter over a full window, using frozen base features."""
        batch, width = len(current), len(current[0]) if current else 0
        validation.require(batch == model.batch_size and 0 < width <= model.seq_len
                           and len(target) == batch
                           and all(len(row) == width for row in (*current, *target)),
                           'adapter training requires a full rectangular window')
        vocab = model.aux['vocab']
        validation.require(all(type(token) is int and 0 <= token < vocab for row in target for token in row),
                           'adapter target outside vocabulary')
        features, logits = model.rollout_window(current, reset=reset, fast=False)
        dest = mx.array(target)
        target_emb = model.encoder(dest)

        def objective():
            output = self(features, logits)
            losses = model.loss.token_losses({
                'x': features, 'output': output, 'target': dest, 'target_emb': target_emb,
            }, {})
            if logit_loss is not None:
                extra = logit_loss(output)
                validation.require(all(term.shape == dest.shape for term in extra.values()),
                                   'window logit loss must have shape (B, T)')
                losses += sum(extra.values())
            return mx.mean(losses)

        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite adapter training loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)
        return loss

    def _loss(self, features, logits, target, target_emb, loss):
        return loss.loss({
            'x': features, 'output': self(features, logits),
            'target': mx.array(target), 'target_emb': target_emb,
        }, {})

    def train_step(self, model: Model, current: int, target: int) -> None:
        (features, _, _), (logits, _) = model.step(mx.array(current), frozen = True)
        loss, grads = self._loss_and_grad(features, logits, target, model.encoder(mx.array(target)), model.loss)
        self._optimizer.update(self, grads)
        model.evaluate()
        mx.eval(loss, self.parameters(), self._optimizer.state)


def train_stream(
    model: Model, documents: Iterable[tuple[bytes, bool]],
    updates: int | None, wall_clock_seconds: float | None = None,
    adapter: DecoderAdapter | None = None,
) -> dict[str, Any]:
    encoded = [(model.tokenizer.encode(doc), replay) for doc, replay in documents]
    completed = replay_updates = 0
    budget = Budget(updates, wall_clock_seconds)
    for tokens, replay in cycle(encoded):
        if budget.stop_reason(completed): break
        model.reset()
        for index, current in enumerate(tokens):
            if budget.stop_reason(completed): break
            end = index == len(tokens) - 1
            target = 256 if end else tokens[index + 1]
            if adapter is None:
                model.train_step((current, target, end))
            else:
                adapter.train_step(model, current, target)
            completed += 1
            replay_updates += int(replay)
    report = {'updates': completed, 'replay_updates': replay_updates, 'stop_reason': budget.stop_reason(completed)}
    if wall_clock_seconds is not None: report['elapsed_seconds'] = budget.elapsed()
    return report


def score_tokens(
    model: Model, prompt: bytes, completion: bytes, suffix: bytes, adapter: DecoderAdapter | None,
) -> tuple[float, int, float]:
    # Encode each segment independently so a BPE merge cannot straddle the scored span.
    context, target, tail = (model.tokenizer.encode(segment) for segment in (prompt, completion, suffix))
    tokens = [*context, *target, *tail]
    model.reset()
    losses = []
    for current, following in zip(tokens, tokens[1:]):
        (features, _, _), (logits, _) = model.step(mx.array(current), frozen = True)
        if adapter is not None: logits = adapter(features, logits)
        losses.append(mx.logsumexp(logits) - logits[following])
    model.evaluate()
    values = mx.stack(losses).tolist()
    scored_bytes = len(prompt) + len(completion) + len(suffix) - len(model.tokenizer.decode(tokens[0]))
    return sum(values), scored_bytes, sum(values[len(context) - 1 : len(context) - 1 + len(target)])


def evaluate(model: Model, corpus: Corpus, adapter: DecoderAdapter | None = None):
    scores, margins = {}, {}
    for partition in PARTITIONS:
        stream_nll = stream_bytes = span_nll = 0
        margins[partition] = []
        facts = getattr(corpus, partition)
        for fact in facts:
            target, alternative = (f' {value}'.encode() for value in (fact.target, fact.alternative))
            nll, size, span = score_tokens(model, STREAM_TEMPLATE.format(fact.name).encode(), target, b'.', adapter)
            stream_nll += nll
            stream_bytes += size
            span_nll += span
            prompt = PROBE_TEMPLATE.format(fact.name).encode()
            positive = score_tokens(model, prompt, target, b'', adapter)[2]
            negative = score_tokens(model, prompt, alternative, b'', adapter)[2]
            margins[partition].append(negative - positive)
        scores[f'{partition}_bpb'] = stream_nll / (math.log(2) * stream_bytes)
        scores[f'{partition}_target_nll'] = span_nll / len(facts)
        scores[f'{partition}_margin'] = sum(margins[partition]) / len(facts)
        scores[f'{partition}_recall'] = sum(value > 0 for value in margins[partition]) / len(facts)
    return scores, margins['updated']


def restore_training(model: Model, params, optimizer_state) -> None:
    model.update(params)
    model.optimizer = type(model.optimizer)(model.config, model.aux)
    # MLX replaces array leaves on update. Copy the mutable containers.
    model.optimizer.opt.state = tree_map(lambda value: value, optimizer_state)


def arm_result(training, before, before_margins, after, after_margins) -> dict[str, Any]:
    old_preferred = sum(margin < 0 for margin in before_margins)
    reversed_facts = sum(old < 0 < new for old, new in zip(before_margins, after_margins))
    return {
        'training': training,
        'after': after,
        'forgetting_delta': after['unchanged_bpb'] - before['unchanged_bpb'],
        'acquisition_delta': after['new_bpb'] - before['new_bpb'],
        'obsolete_preferred_before': old_preferred,
        'obsolete_reversed': reversed_facts,
        'obsolete_reversal_rate': reversed_facts / old_preferred if old_preferred else None,
    }


def train_arm(
    model: Model, corpus: Corpus, arm: str, seed: int, rank: int, updates: int | None,
    wall_clock_seconds: float | None = None, *, measure_time: bool = False,
) -> tuple[dict[str, Any], DecoderAdapter | None]:
    start = time.perf_counter()
    adapter = None
    documents = [(doc, False) for doc in corpus.shift]
    if arm == 'R2':
        documents = [
            item for shift, prior in zip(corpus.shift, corpus.base, strict = True)
            for item in ((shift, False), (prior, True))
        ]
    elif arm == 'R3':
        adapter = DecoderAdapter(model, rank, seed)
    elif arm == 'FormatControl':
        documents = [(doc, False) for doc in corpus.control]
    trainable = model.count() if adapter is None else sum(value.size for value in adapter.parameters().values())
    training = train_stream(model, documents, updates, wall_clock_seconds, adapter)
    if measure_time: training['elapsed_seconds'] = time.perf_counter() - start
    return {**training, 'trainable_parameters': trainable}, adapter


def run_seed(
    model: Model, seed: int, warmup_updates: int, updates: int | None,
    wall_clock_seconds: float | None, rank: int,
) -> dict[str, Any]:
    corpus = make_corpus(seed)
    if warmup_updates:
        train_stream(model, ((doc, False) for doc in corpus.base), warmup_updates)

    params = model.parameters()
    optimizer_state = model.optimizer.opt.state
    before, before_margins = evaluate(model, corpus)
    arms = {}
    for arm in ARMS:
        if arm == 'R0':
            training = {'updates': 0, 'replay_updates': 0, 'stop_reason': 'frozen', 'trainable_parameters': 0}
            if wall_clock_seconds is not None: training['elapsed_seconds'] = 0.0
            after, after_margins = before.copy(), before_margins
        else:
            restore_training(model, params, optimizer_state)
            training, adapter = train_arm(model, corpus, arm, seed, rank, updates, wall_clock_seconds)
            after, after_margins = evaluate(model, corpus, adapter)

        arms[arm] = arm_result(training, before, before_margins, after, after_margins)
    return {'seed': seed, 'before': before, 'arms': arms}


def cl_benchmark(
    model: Model | None = None, *, seed: int | None = None, seeds: Sequence[int] | None = None,
    config: Config | None = None, warmup_updates: int = 2048,
    updates: int | None = None, wall_clock_seconds: float | None = None, rank: int = 4,
) -> dict[str, Any]:
    """Run independent arms from a common warm-start per seed on a private working model."""
    run_seeds = benchmark.validate_seeds(seed, seeds)
    validation.require(model is None or config is None, 'provide a checkpoint model or config')
    if model is not None: config = model.config
    if config is None: config = checkpoint.DEFAULT_CONFIG
    checkpoint.validate_config(config)
    validation.instance(warmup_updates, int, 'warmup_updates')
    validation.positive(warmup_updates, 'warmup_updates', strict = False)
    validation.instance(rank, int, 'rank')
    validation.require(0 < rank <= config['dim'], 'rank must be between 1 and model dimension')
    if updates is None and wall_clock_seconds is None: updates = 1024
    validate_budget(updates, wall_clock_seconds)

    runs = []
    for value in run_seeds:
        with checkpoint.preserve_seed():
            checkpoint.seed(value)
            worker = Model(dict(config), model.tokenizer.mergelist() if model is not None else None)
            if model is not None:
                worker.update(model.parameters())
                worker.optimizer.opt.state = tree_map(lambda leaf: leaf, model.optimizer.opt.state)
            param_count = worker.count()
            runs.append(run_seed(worker, value, warmup_updates, updates, wall_clock_seconds, rank))

    def summarize_rows(rows: list[dict[str, Any]], metrics: Iterable[str]) -> dict[str, Any]:
        return {metric: benchmark.summarize([row[metric] for row in rows]) for metric in metrics}

    aggregate = {}
    for arm in ARMS:
        rows = [run['arms'][arm] for run in runs]
        training_metrics = ('updates', 'replay_updates', 'trainable_parameters')
        if wall_clock_seconds is not None: training_metrics += ('elapsed_seconds',)
        aggregate[arm] = {
            'training': summarize_rows([row['training'] for row in rows], training_metrics),
            'after': summarize_rows([row['after'] for row in rows], rows[0]['after']),
            **summarize_rows(rows, (
                'forgetting_delta', 'acquisition_delta', 'obsolete_preferred_before',
                'obsolete_reversed', 'obsolete_reversal_rate',
            )),
        }
    return {
        'schema_version': 1,
        'model': checkpoint.group_config(config),
        'param_count': param_count,
        'tokenizer': {'mode': 'byte' if worker.tokenizer.mergelist() is None else 'bpe', 'vocab': worker.tokenizer.size},
        'initialization': 'fresh' if model is None else 'checkpoint',
        'seeds': run_seeds,
        'budget': {'warmup_updates': warmup_updates, 'updates': updates, 'wall_clock_seconds': wall_clock_seconds},
        'adapter_rank': rank,
        'runs': runs,
        'aggregate_before': summarize_rows([run['before'] for run in runs], runs[0]['before']),
        'aggregate': aggregate,
    }
