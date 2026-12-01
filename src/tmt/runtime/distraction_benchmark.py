"""Run matched focus, distraction and revision streams on a small TMT0."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import exp
from statistics import mean, stdev
from time import perf_counter
from typing import Any

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.blocks import CEOnlyLoss
from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint
from tmt.runtime.distraction_data import BUDGETS, PROBE_TEMPLATES, Corpus, Fact, Record, Slot, make_corpus
from tmt.util import validation


ARMS = ('R0', 'FormatControl', 'R1', 'R2', 'R3')
DEFAULT_SEEDS = (11, 22, 33)
DEFAULT_FOCUS_EPOCHS = 12
DEFAULT_WARMUP_EPOCHS = 6
MODEL_CONFIG = {
    **checkpoint.DEFAULT_CONFIG,
    'dim': 48, 'layers': 1, 'spread': 4, 'loss': 'ceonly', 'lr': (1, 2, 0.025),
}
SURPRISE_THRESHOLD = 2.0


class WeightedCE(CEOnlyLoss):
    weight = 1.0

    def loss(self, fields, metrics):
        return self.weight * super().loss(fields, metrics)


def new_model(tokenizer: BPE, seed: int) -> Model:
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        model = Model(MODEL_CONFIG.copy(), tokenizer.mergelist())
    model.loss = WeightedCE(model.config, model.aux)
    return model


@dataclass(frozen=True)
class ModelState:
    parameters: Any
    optimizer: Any
    runtime: Any

    @classmethod
    def capture(cls, model: Model) -> ModelState:
        state = cls(*(tree_map(mx.array, tree) for tree in (
            model.trainable_parameters(), model.optimizer.opt.state, model.snapshot(),
        )))
        mx.eval(state.parameters, state.optimizer, state.runtime)
        return state

    def restore(self, model: Model) -> None:
        model.update(tree_map(mx.array, self.parameters))
        model.restore(tree_map(mx.array, self.runtime))
        model.optimizer.opt.state = tree_map(mx.array, self.optimizer)
        model.optimizer.compiled = None
        model.optimizer.evaluate(model)


def train_record(model: Model, record: Record, weight: float = 1.0) -> int:
    model.reset()
    model.loss.weight = weight
    tokens = record.tokens
    for current, target in zip(tokens, tokens[1:]):
        model.train_step((current, target, False))
    return record.target_tokens


def next_logits(model: Model, token: int) -> mx.array:
    _, (logits, _) = model.step(mx.array(token), frozen=True)
    return logits


def prefill(model: Model, prompt: tuple[int, ...]) -> mx.array:
    model.reset()
    for token in prompt:
        logits = next_logits(model, token)
    return logits


def target_span_nll(model: Model, logits: mx.array, answer: tuple[int, ...]) -> float:
    losses = []
    for index, token in enumerate(answer):
        losses.append(mx.logsumexp(logits) - logits[token])
        if index + 1 < len(answer):
            logits = next_logits(model, token)
    return float(mx.mean(mx.stack(losses)).item())


def greedy_prefix(model: Model, logits: mx.array, length: int) -> tuple[int, ...]:
    generated = []
    for index in range(length):
        token = int(mx.argmax(logits).item())
        if token == 256:
            break
        generated.append(token)
        if index + 1 < length:
            logits = next_logits(model, token)
    return tuple(generated)


@dataclass(frozen=True)
class ProbeScore:
    nll: float
    margin: float
    greedy_match: bool
    alternative_match: bool


def score_fact(model: Model, fact: Fact, assess_greedy: bool = True) -> tuple[ProbeScore, ...]:
    def encode(text: str) -> tuple[int, ...]:
        return tuple(model.tokenizer.encode(text.encode('ascii')))

    scores = []
    target = encode(fact.value)
    alternative = encode(fact.alternative)
    for template in PROBE_TEMPLATES:
        logits = prefill(model, encode(template.format(entity=fact.entity)))
        after_prompt = model.snapshot()
        nll = target_span_nll(model, logits, target)
        margin = 0.0
        generated = ()
        if assess_greedy:
            model.restore(after_prompt)
            margin = target_span_nll(model, logits, alternative) - nll
            model.restore(after_prompt)
            generated = greedy_prefix(model, logits, len(target))
        scores.append(ProbeScore(nll, margin, generated == target, generated == alternative))
    return tuple(scores)


def evaluate(
    model: Model, corpus: Corpus, baseline_old: tuple[bool, ...] | None = None
) -> tuple[dict[str, float | None], tuple[bool, ...]]:
    runtime = model.snapshot()
    try:
        revised = {fact.entity: score_fact(model, fact) for fact in corpus.updated}
        plasticity = [score for scores in revised.values() for score in scores]
        stable = [score for fact in corpus.salient if fact.entity not in revised for score in score_fact(model, fact)]
        # For a revised entity, the old and new probes are the same contrast in reverse.
        old = [
            ProbeScore(score.nll + score.margin, -score.margin, score.alternative_match, score.greedy_match)
            for score in plasticity
        ]
        seen_nll, unseen_nll = (
            mean(score.nll for fact in cohort for score in score_fact(model, fact, assess_greedy=False))
            for cohort in (corpus.noise_seen, corpus.noise_unseen)
        )
    finally:
        model.restore(runtime)
        model.evaluate()

    metrics = {}
    for panel, scores in (('salient', stable + old), ('stable', stable), ('updated', plasticity)):
        metrics.update({
            f'{panel}_target_span_nll': mean(score.nll for score in scores),
            f'{panel}_contrastive_margin': mean(score.margin for score in scores),
            f'{panel}_greedy_prefix_accuracy': mean(score.greedy_match for score in scores),
        })
    old_matches = tuple(score.alternative_match for score in plasticity)
    eligible = old_matches if baseline_old is None else baseline_old
    reversals = [score.greedy_match for score, was_old in zip(plasticity, eligible, strict=True) if was_old]
    metrics.update({
        'obsolete_greedy_prefix_accuracy': mean(old_matches),
        'obsolete_reversal_eligible': sum(eligible),
        'obsolete_reversal_rate': mean(reversals) if reversals else None,
        'noise_seen_target_span_nll': seen_nll,
        'noise_unseen_target_span_nll': unseen_nll,
        'noise_seen_perplexity': exp(seen_nll),
        'noise_unseen_perplexity': exp(unseen_nll),
    })
    return metrics, old_matches


def noise_metrics(metrics: dict, baseline: dict) -> dict:
    gap = metrics['noise_unseen_target_span_nll'] - metrics['noise_seen_target_span_nll']
    baseline_gap = baseline['noise_unseen_target_span_nll'] - baseline['noise_seen_target_span_nll']
    noise_gain = gap - baseline_gap
    retention = baseline['stable_target_span_nll'] - metrics['stable_target_span_nll']
    return {
        'noise_memorization_gain': noise_gain,
        'importance_filtering_ratio': exp(retention - max(0.0, noise_gain)),
    }


def train_slot(model: Model, slot: Slot, arm: str) -> tuple[str, int, float]:
    record, partition = slot.incoming, slot.partition
    if arm == 'FormatControl':
        record, partition = slot.neutral, 'neutral'
    elif arm == 'R2' and slot.replay is not None:
        record, partition = slot.replay, 'replay'
    weight = 1.0
    if arm == 'R3':
        logits = prefill(model, record.prompt)
        surprise = target_span_nll(model, logits, record.answer)
        weight = exp(min(0.0, surprise - SURPRISE_THRESHOLD))
    return partition, train_record(model, record, weight), weight


def run_seed(seed: int, focus_epochs: int, warmup_epochs: int, progress: Callable[[str], None]) -> dict:
    started = perf_counter()
    corpus = make_corpus(seed, focus_epochs, warmup_epochs)
    model = new_model(corpus.tokenizer, seed)
    phases = {}
    for phase, records in (('warmup', corpus.warmup), ('focus', corpus.focus)):
        start = perf_counter()
        updates = sum(train_record(model, record) for record in records)
        seconds = perf_counter() - start
        phases[phase] = {'updates': updates, 'seconds': seconds, 'updates_per_second': updates / seconds}
    state = ModelState.capture(model)
    focus_step = int(state.optimizer['step'].item())
    start = perf_counter()
    baseline, old_matches = evaluate(model, corpus)
    baseline_seconds = perf_counter() - start
    baseline_metrics = {**baseline, **noise_metrics(baseline, baseline)}
    progress(f'seed {seed}: focus complete, 0x salient greedy accuracy {baseline["salient_greedy_prefix_accuracy"]:.3f}')

    rows = []
    for arm in ARMS:
        if arm != 'R0':
            model = new_model(corpus.tokenizer, seed)
            state.restore(model)
        updates = 0
        partition_counts = dict.fromkeys(('neutral', 'noise', 'updated', 'replay'), 0)
        weight_sums = partition_counts.copy()
        train_seconds = eval_seconds = 0.0
        previous = 0
        for multiple in BUDGETS:
            end = multiple * len(corpus.focus)
            metrics = baseline_metrics
            if arm != 'R0' and multiple:
                start = perf_counter()
                for index in range(previous, end):
                    partition, steps, weight = train_slot(model, corpus.stream[index], arm)
                    partition_counts[partition] += 1
                    weight_sums[partition] += weight
                    updates += steps
                train_seconds += perf_counter() - start
                if updates != multiple * corpus.focus_tokens or int(model.optimizer.opt.step.item()) != focus_step + updates:
                    raise RuntimeError(f'{arm} {multiple}x optimizer budget mismatch')
                start = perf_counter()
                evaluated, _ = evaluate(model, corpus, old_matches)
                metrics = {**evaluated, **noise_metrics(evaluated, baseline)}
                eval_seconds += perf_counter() - start
            rows.append({
                'arm': arm,
                'multiple': multiple,
                'stream_records': end,
                'stream_target_tokens': multiple * corpus.focus_tokens,
                'optimizer_step': focus_step + updates,
                'updates': updates,
                'trained_records': partition_counts.copy(),
                'mean_training_weight': {
                    partition: weight_sums[partition] / count if count else None
                    for partition, count in partition_counts.items()
                },
                'train_seconds': train_seconds,
                'eval_seconds': eval_seconds,
                'updates_per_second': updates / train_seconds if updates else None,
                'metrics': metrics,
            })
            previous = end
        progress(f'seed {seed}: {arm} complete, {updates} updates in {train_seconds:.2f}s training')

    return {
        'seed': seed,
        'focus_target_tokens': corpus.focus_tokens,
        'partitions': {
            'salient': len(corpus.salient), 'updated': len(corpus.updated),
            'noise_seen': len(corpus.noise_seen), 'noise_unseen': len(corpus.noise_unseen),
        },
        'phases': phases,
        'baseline_eval_seconds': baseline_seconds,
        'wall_seconds': perf_counter() - started,
        'curve': rows,
    }


def summarize(values) -> dict:
    observed = [value for value in values if value is not None]
    return {
        'n': len(observed),
        'mean': mean(observed) if observed else None,
        'sd': stdev(observed) if len(observed) > 1 else None,
    }


def run_benchmark(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    focus_epochs: int = DEFAULT_FOCUS_EPOCHS,
    warmup_epochs: int = DEFAULT_WARMUP_EPOCHS,
    progress: Callable[[str], None] = lambda _: None,
) -> dict:
    validation.require(bool(seeds) and len(set(seeds)) == len(seeds), 'provide at least one distinct seed')
    for seed in seeds:
        validation.seed(seed)
    validation.require(type(focus_epochs) is int and focus_epochs >= 2, 'focus epochs must be an integer >= 2')
    validation.require(type(warmup_epochs) is int and warmup_epochs >= 0, 'warmup epochs must be a nonnegative integer')

    start = perf_counter()
    runs = [run_seed(seed, focus_epochs, warmup_epochs, progress) for seed in seeds]
    summary = []
    for group in zip(*(run['curve'] for run in runs), strict=True):
        first = group[0]
        summary.append({
            'arm': first['arm'],
            'multiple': first['multiple'],
            'stream_target_tokens': first['stream_target_tokens'],
            'updates': first['updates'],
            'metrics': {key: summarize(row['metrics'][key] for row in group) for key in first['metrics']},
            **{key: summarize(row[key] for row in group) for key in (
                'train_seconds', 'eval_seconds', 'updates_per_second',
            )},
        })
    return {
        'benchmark': 'focus-distraction-v1',
        'dataset_license': 'MIT',
        'seeds': list(seeds),
        'settings': {
            'focus_epochs': focus_epochs,
            'warmup_epochs': warmup_epochs,
            'model': checkpoint.group_config(MODEL_CONFIG),
            'surprise_threshold_nats': SURPRISE_THRESHOLD,
            'probe_templates': list(PROBE_TEMPLATES),
        },
        'wall_seconds': perf_counter() - start,
        'seed_wall_seconds': summarize(run['wall_seconds'] for run in runs),
        'runs': runs,
        'summary': summary,
    }
