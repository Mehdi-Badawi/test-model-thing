"""Run the matched-parameter byte LM and continual learning benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import cycle, islice
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl
from tmt.runtime.consolidation import ConsolidationConfig
from tmt.util import validation


SEEDS = (11, 22, 33)
BLOCKS = ('tmt0', 'tmt1', 'gdn', 'cms', 'titans')
BATCH = WIDTH = 16
LAYERS = 2
LM_UPDATES = 16
WARMUP_UPDATES = 32
SHIFT_UPDATES = 16
CHOICES = '1234'
ARMS = ('Online', '1:1 CE Replay', 'FormatControl')
SLEEP_STEP = 'Wake-to-Sleep (step-matched)'
SLEEP_TOKEN = 'Wake-to-Sleep (token-matched)'
RESET_ARM = 'Online / reset-M=0'
SOURCE = Path(__file__).resolve().parents[3] / 'VISION.md'
FFN_DIMS = {4: (191, 190, 182, 177, 126), 2: (128, 128, 56, 53, None)}


@dataclass(frozen=True)
class TimedTraining:
    updates: int
    optimized_tokens: int
    elapsed_seconds: float
    wake_tokens: int = 0

    def report(self) -> dict:
        return {**asdict(self), 'tokens_per_second': (self.optimized_tokens + self.wake_tokens) / self.elapsed_seconds}


def model_config(block: str, layers: int) -> dict:
    config = {
        **checkpoint.DEFAULT_CONFIG,
        'block': block, 'dim': 128, 'spread': 16, 'layers': layers,
        'batch_size': BATCH, 'seq_len': WIDTH, 'loss': 'ceonly', 'lr': (10000, 20000, 0.003),
    }
    width = FFN_DIMS[layers][BLOCKS.index(block)]
    if width is not None:
        config['ffn_dim'] = width
    return config


def make_corpus(seed: int) -> cl.Corpus:
    rng = random.Random(seed)
    names = list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuv')
    rng.shuffle(names)

    def group(names):
        codes = list(CHOICES * 4)
        rng.shuffle(codes)
        return tuple(cl.Fact(name, code, CHOICES[(CHOICES.index(code) + 1) % len(CHOICES)])
                     for name, code in zip(names, codes, strict=True))

    unchanged, new, updated = (group(names[offset:offset + 16]) for offset in (0, 16, 32))
    obsolete = tuple(cl.Fact(fact.name, fact.alternative, fact.target) for fact in updated)

    def document(label, fact):
        return f'{label} code -> {fact.name}{fact.target}.'.encode('ascii')

    base, shift, control = [], [], []
    substitutes = {value: cycle(tuple(fact for fact in unchanged if fact.target == value)) for value in CHOICES}
    for label in ('Save', 'Read'):
        prior = list(unchanged + obsolete)
        incoming = list(new + updated)
        rng.shuffle(prior)
        rng.shuffle(incoming)
        base.extend(document(label, fact) for fact in prior)
        shift.extend(document(label, fact) for fact in incoming)
        control.extend(document(label, next(substitutes[fact.target])) for fact in incoming)
    return cl.Corpus(unchanged, new, updated, tuple(base), tuple(shift), tuple(control))


def batches(documents, *, stop):
    for start in range(0, len(documents), BATCH):
        chunk = documents[start:start + BATCH]
        current = [list(doc if stop else doc[:-1]) for doc in chunk]
        target = [list(doc[1:]) + ([256] if stop else []) for doc in chunk]
        if len(chunk) != BATCH or any(len(row) != WIDTH for row in current):
            raise ValueError('training requires full 16 by 16 windows')
        yield current, target


def train(model: Model, schedule, updates: int, *, adapter: cl.DecoderAdapter | None = None,
          observe=None) -> TimedTraining:
    def optimizer_step():
        return model.optimizer.opt.state['step'].item() if adapter is None else adapter.optimizer_step

    step = optimizer_step()
    start = perf_counter()
    tokens = 0
    for current, target in islice(cycle(schedule), updates):
        if adapter is None:
            _, (logits, _) = model.train_window(current, target, reset=(True,) * BATCH, check_finite=True)
            mx.eval(logits)
        else:
            adapter.train_window(model, current, target, reset=True)
        if observe is not None:
            observe(current)
        tokens += sum(map(len, target))
    elapsed = perf_counter() - start
    if optimizer_step() - step != updates or tokens != updates * BATCH * WIDTH:
        raise RuntimeError('optimizer update/token budget was not met')
    return TimedTraining(updates, tokens, elapsed)


def lm_schedule(seed: int):
    data = SOURCE.read_text(encoding='utf-8').encode('utf-8')
    positions = random.Random(seed).sample(range(len(data) - WIDTH), LM_UPDATES * BATCH)
    return tuple(batches([data[pos:pos + WIDTH + 1] for pos in positions], stop=False))


def lm_bpb(model: Model) -> float:
    documents = benchmark.BPB_SENTENCES
    inputs = [doc[:-1] for doc in documents]
    total = 0.0
    for start in range(0, max(map(len, documents)) - 1, WIDTH):
        source = [list(doc[start:start + WIDTH]) for doc in inputs]
        _, logits = model.rollout_window(source, reset=start == 0)
        for lane, doc in enumerate(documents):
            targets = list(doc[start + 1:start + WIDTH + 1])
            if targets:
                outputs = logits[lane, :len(targets)]
                total += mx.sum(mx.logsumexp(outputs, axis=-1) - outputs[mx.arange(len(targets)), targets]).item()
    return total / (math.log(2.0) * sum(len(doc) - 1 for doc in documents))


def evaluate(model: Model, corpus: cl.Corpus, adapter: cl.DecoderAdapter | None = None):
    scores = {}
    for partition in cl.PARTITIONS:
        metrics, partition_margins = score_facts(model, getattr(corpus, partition), adapter)
        scores.update({f'{partition}_{name}': value for name, value in metrics.items()})
        if partition == 'updated':
            margins = partition_margins
    return scores, margins


def score_facts(model: Model, facts, adapter: cl.DecoderAdapter | None = None, *,
                route=None, wrapper='Rave code -> '):
    """Score next-byte facts and compute the target-over-alternative margins."""
    choices = mx.array(list(CHOICES.encode('ascii')))
    spans = mx.array([ord(fact.target) for fact in facts])
    obsolete = mx.array([ord(fact.alternative) for fact in facts])
    keys = tuple(ord(fact.name) for fact in facts)
    alpha = route(keys) if route is not None else None
    source = [list(f'{wrapper}{fact.name}{fact.target}'.encode('ascii')) for fact in facts]
    target = mx.array([row[1:] + [ord('.')] for row in source])
    features, logits = model.rollout_window(source, reset=True, fast=False)
    position = len(wrapper)
    if adapter is not None:
        if alpha is None:
            logits = adapter(features, logits)
        else:
            gate = mx.zeros(logits.shape[:-1]).at[:, position].add(mx.array(alpha))
            logits = adapter(features, logits, alpha=gate)
    nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
    probe = logits[:, position]
    predicted = choices[mx.argmax(probe[:, choices], axis=-1)]
    row = mx.arange(len(facts))
    return {
        'target_span_nll': mx.mean(nll[:, position]).item(),
        'recall_pct': 100 * mx.mean(predicted == spans).item(),
        'bpb': mx.mean(nll).item() / math.log(2.0),
    }, (probe[row, spans] - probe[row, obsolete]).tolist()


def sleep_arm(config, state, corpus, seed, updates, *, sleep_batch_size=BATCH):
    """Wake, then replay `sleep_batch_size` episodic targets per optimizer update.

    Wake tokens are reported separately.
    """
    # Use both formats during warmup and all facts in one format during wake.
    prior, shift = corpus.base[:2 * BATCH], corpus.shift[:2 * BATCH]
    arrivals = sum(map(len, prior + shift))
    memory_config = ConsolidationConfig(capacity=arrivals, sleep_steps=updates, seed=seed)
    worker = Model({**config, 'batch_size': sleep_batch_size, 'consolidation': asdict(memory_config)})
    cl.restore_training(worker, *state)
    start = perf_counter()
    prior_tokens = worker.consolidation.wake_documents(worker, prior)
    worker.consolidation.clear_fast()
    shift_tokens = worker.consolidation.wake_documents(worker, shift)
    sleep = worker.consolidation.sleep(worker, batched=True)
    elapsed = perf_counter() - start
    completed = worker.optimizer.opt.state['step'].item() - state[1]['step'].item()
    if completed != updates or sleep.steps != updates:
        raise RuntimeError('sleep optimizer update budget was not met')
    if not all(math.isfinite(value) for value in (sleep.loss, sleep.teacher_kl, sleep.anchor_kl)):
        raise RuntimeError(f"non-finite {config['block']} sleep loss")
    return worker, TimedTraining(updates, updates * sleep_batch_size, elapsed, prior_tokens + shift_tokens)


def run_block(block, layers, seed, corpus, lm, warmup_updates, updates):
    config = model_config(block, layers)
    checkpoint.seed(seed)
    model = Model(config)
    lm_training = train(model, lm, len(lm))
    throughput = {**lm_training.report(), 'eval_bpb': lm_bpb(model)}
    base = tuple(batches(corpus.base, stop=True))
    shift = tuple(batches(corpus.shift, stop=True))
    control = tuple(batches(corpus.control, stop=True))
    replay = [window for pair in zip(shift, base, strict=True) for window in pair]

    # Independent initialization keeps the LM experiment out of the CL baseline.
    checkpoint.seed(seed)
    model = Model(config)
    train(model, base, warmup_updates)
    state = model.trainable_parameters(), tree_map(lambda value: value, model.optimizer.opt.state)
    before, before_margins = evaluate(model, corpus)
    clamped_before = None
    if block == 'titans':
        # Same warmup weights with the matrix clamped: the matched pre-shift reference for reset-M=0.
        clamped = Model({**config, 'titans_reset_memory': True})
        clamped.update(model.trainable_parameters())
        clamped_before = evaluate(clamped, corpus)
    results = {}
    for arm, schedule in zip(ARMS, (shift, replay, control), strict=True):
        cl.restore_training(model, *state)
        training = train(model, schedule, updates).report()
        training['replay_tokens'] = training['optimized_tokens'] // 2 if arm == ARMS[1] else 0
        after, margins = evaluate(model, corpus)
        results[arm] = cl.arm_result(training, before, before_margins, after, margins)

        if block == 'titans' and arm == 'Online':
            ablated = Model({**config, 'titans_reset_memory': True})
            ablated.update(model.trainable_parameters())
            after, margins = evaluate(ablated, corpus)
            # Primary delta uses the clamped pre-shift reference so clamping is not read as forgetting.
            result = cl.arm_result(training, *clamped_before, after, margins)
            result['forgetting_delta_live_ref'] = after['unchanged_bpb'] - before['unchanged_bpb']
            results[RESET_ARM] = result

    if block in ('tmt0', 'tmt1'):
        # Step-matched equals the other arms' optimizer updates; token-matched equals their optimized tokens.
        for arm, sleep_updates in ((SLEEP_STEP, updates), (SLEEP_TOKEN, updates * BATCH)):
            worker, training = sleep_arm(config, state, corpus, seed, sleep_updates)
            after, margins = evaluate(worker, corpus)
            results[arm] = cl.arm_result(training.report(), before, before_margins, after, margins)
    return {'lm': throughput, 'before': before, 'arms': results}


def aggregate(rows, keys):
    return {key: benchmark.summarize([row[key] for row in rows]) for key in keys}


def run(seeds=SEEDS, layers=LAYERS, warmup_updates=WARMUP_UPDATES, updates=SHIFT_UPDATES, *, progress=None):
    seeds = benchmark.validate_seeds(None, seeds)
    validation.require(layers in FFN_DIMS, 'layers must be 2 or 4')
    validation.require(type(warmup_updates) is int and warmup_updates > 0 and warmup_updates % 4 == 0,
                       'warmup updates must be a positive multiple of 4')
    validation.require(type(updates) is int and updates > 0 and updates % 8 == 0,
                       'shift updates must be a positive multiple of 8 for balanced 1:1 replay')
    start = perf_counter()
    with checkpoint.preserve_seed():
        counts = {block: Model(model_config(block, layers)).count() for block in BLOCKS}
        gap = max(counts.values()) / min(counts.values()) - 1
        if gap > 0.05:
            raise RuntimeError(f'max/min parameter gap {gap:.2%} exceeds 5%')
        runs = {}
        for seed in seeds:
            corpus, lm = make_corpus(seed), lm_schedule(seed)
            runs[seed] = {}
            for block in BLOCKS:
                begin = perf_counter()
                runs[seed][block] = run_block(block, layers, seed, corpus, lm, warmup_updates, updates)
                if progress is not None:
                    progress(f'{seed} {block}: {perf_counter() - begin:.1f} s')

    summaries = {}
    for block in BLOCKS:
        rows = [runs[seed][block] for seed in seeds]
        arms = {}
        for arm in rows[0]['arms']:
            arms[arm] = cl_summary([row['arms'][arm] for row in rows])
        summaries[block] = {
            'lm': aggregate([row['lm'] for row in rows], ('tokens_per_second', 'elapsed_seconds', 'eval_bpb')),
            'arms': arms,
        }
    return {
        'seeds': seeds, 'device': str(mx.default_device()), 'dim': 128, 'layers': layers, 'batch_size': BATCH,
        'seq_len': WIDTH, 'lm_updates': LM_UPDATES, 'warmup_updates': warmup_updates, 'shift_updates': updates,
        'trainable_parameters': counts, 'max_min_parameter_gap_pct': 100 * gap,
        'elapsed_seconds': perf_counter() - start, 'runs': runs, 'summary': summaries,
    }


def cl_summary(rows):
    return {
        **aggregate([row['after'] for row in rows], rows[0]['after']),
        **aggregate([row['training'] for row in rows],
                    ('updates', 'optimized_tokens', 'tokens_per_second', 'elapsed_seconds')),
        **aggregate(rows, ('obsolete_reversal_rate', 'forgetting_delta')),
    }


def markdown(report):
    def fmt(stat, digits=2, scale=1):
        mean, sd, n = stat['mean'], stat['std'], stat['n']
        if mean is None:
            return '— (n=0)'
        value = f'{mean * scale:,.{digits}f}'
        if sd is not None:
            value += f' ± {sd * scale:,.{digits}f}'
        if n != len(report['seeds']) or sd is None:
            value += f' (n={n})'
        return value

    def table(headers, rows):
        return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                          *('| ' + ' | '.join(row) + ' |' for row in rows)])

    lm_rows, cl_rows = [], []
    for block, summary in report['summary'].items():
        lm = summary['lm']
        lm_rows.append((block, f"{report['trainable_parameters'][block]:,}", fmt(lm['tokens_per_second'], 0),
                        fmt(lm['elapsed_seconds']), fmt(lm['eval_bpb'], 3)))
        for arm, stats in summary['arms'].items():
            nll = [fmt(stats[f'{part}_target_span_nll'], 3) for part in cl.PARTITIONS]
            recall = [fmt(stats[f'{part}_recall_pct'], 1) for part in cl.PARTITIONS]
            cl_rows.append((block, arm, *nll, *recall, fmt(stats['obsolete_reversal_rate'], 1, 100),
                            fmt(stats['forgetting_delta'], 3), fmt(stats['updates'], 0),
                            fmt(stats['optimized_tokens'], 0), fmt(stats['tokens_per_second'], 0),
                            fmt(stats['elapsed_seconds'])))

    return (
        table(('Block', 'Trainable params', 'tok/s', 'Wall s', 'Eval BPB'), lm_rows)
        + '\n\n'
        + table(('Block', 'Arm', 'Unchanged NLL', 'New NLL', 'Updated NLL', 'Unchanged recall %',
                 'New recall %', 'Updated recall %', 'Reversed %', 'Unchanged BPB delta', 'Opt updates', 'Opt tokens', 'tok/s', 'Wall s'),
                cl_rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--layers', type=int, choices=FFN_DIMS, default=LAYERS)
    parser.add_argument('--warmup-updates', type=int, default=WARMUP_UPDATES)
    parser.add_argument('--shift-updates', type=int, default=SHIFT_UPDATES)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = run(args.seeds, args.layers, args.warmup_updates, args.shift_updates,
                 progress=lambda message: print(message, file=sys.stderr, flush=True))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(markdown(report))
    print(f"\nFull elapsed time {report['elapsed_seconds']:.2f} s")


if __name__ == '__main__':
    main()
