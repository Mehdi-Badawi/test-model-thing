"""Fixed-update, multi-seed comparison of online and wake/sleep learning."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from itertools import cycle, islice
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import mlx.core as mx

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl
from tmt.runtime.consolidation import ConsolidationConfig
from tmt.util import validation


SEEDS = (11, 22, 33)
WARMUP_UPDATES = 1824
UPDATES = 912
RANK = 4
MODEL_CONFIG = {
    **checkpoint.DEFAULT_CONFIG, 'dim': 64, 'layers': 2, 'spread': 16,
    'lr': (10000, 20000, 0.002),
}
ARMS = (
    'R0', 'FormatControl', 'R1-tmt0', 'R2-replay-tmt0', 'R3-lora-tmt0',
    'R1-tmt1', 'R2-replay-tmt1', 'Sleep-tmt0', 'Sleep-tmt1',
)


def wake(model: Model, documents: Sequence[bytes], count: int) -> None:
    memory = model.consolidation
    width = memory.config.context_length
    encoded = [model.tokenizer.encode(doc) for doc in documents]
    arrivals = (
        ((token, target, target == 256), tuple(tokens[max(0, index - width + 1):index]))
        for tokens in cycle(encoded)
        for index, (token, target) in enumerate(zip(tokens, [*tokens[1:], 256]))
    )
    for inputs, prefix in islice(arrivals, count):
        memory.wake_step(model, inputs, prefix)


def sleep_arms(model, state, corpus, seed, updates, before, before_margins):
    config = ConsolidationConfig(sleep_steps = updates, seed = seed)
    worker = Model({**model.config, 'consolidation': asdict(config)})
    cl.restore_training(worker, *state)
    memory = worker.consolidation

    start = perf_counter()
    prior_arrivals = sum(map(len, corpus.base))  # Byte tokenizer, including one stop target per clause.
    wake(worker, corpus.base, prior_arrivals)
    control = memory.format_control()
    memory.clear_fast()
    wake(worker, corpus.shift, updates)
    wake_seconds = perf_counter() - start

    results = []
    for replay_control in (None, control):
        cl.restore_training(worker, *state)
        start = perf_counter()
        sleep = memory.sleep(worker, control = replay_control)
        elapsed = perf_counter() - start
        completed = worker.optimizer.opt.state['step'].item() - state[1]['step'].item()
        if completed != updates or completed != sleep.steps:
            raise RuntimeError('sleep did not complete the fixed optimizer budget')
        after, margins = cl.evaluate(worker, corpus)
        training = {
            'updates': completed, 'trainable_parameters': worker.count(),
            'fast_parameters': worker.aux['vocab'] * worker.config['dim'],
            'prior_wake_arrivals': prior_arrivals, 'shift_wake_arrivals': updates,
            'wake_seconds': wake_seconds, 'sleep_seconds': elapsed,
            'elapsed_seconds': wake_seconds + elapsed,
        }
        result = cl.arm_result(training, before, before_margins, after, margins)
        results.append({**result, 'sleep': asdict(sleep)})
    return tuple(results)


def run_architecture(block: str, corpus: cl.Corpus, seed: int, warmup_updates: int, updates: int):
    checkpoint.seed(seed)
    model = Model({**MODEL_CONFIG, 'block': block})
    if warmup_updates:
        cl.train_stream(model, [(doc, False) for doc in corpus.base], warmup_updates)
    state = model.trainable_parameters(), model.optimizer.opt.state
    before, before_margins = cl.evaluate(model, corpus)
    arms = {}
    if block == 'tmt0':
        frozen = {'updates': 0, 'trainable_parameters': 0, 'elapsed_seconds': 0.0}
        arms['R0'] = cl.arm_result(frozen, before, before_margins, before, before_margins)

    online = {'R1': f'R1-{block}', 'R2': f'R2-replay-{block}'}
    if block == 'tmt0': online['R3'] = 'R3-lora-tmt0'
    online['FormatControl'] = 'FormatControl'
    for method, name in online.items():
        cl.restore_training(model, *state)
        training, adapter = cl.train_arm(model, corpus, method, seed, RANK, updates, measure_time = True)
        after, margins = cl.evaluate(model, corpus, adapter)
        arms[name] = cl.arm_result(training, before, before_margins, after, margins)
    control = arms['FormatControl'] if block == 'tmt0' else arms.pop('FormatControl')
    for result in arms.values():
        result['format_control_delta'] = result['forgetting_delta'] - control['forgetting_delta']

    sleep, sleep_control = sleep_arms(model, state, corpus, seed, updates, before, before_margins)
    sleep['format_control_delta'] = sleep['forgetting_delta'] - sleep_control['forgetting_delta']
    arms[f'Sleep-{block}'] = sleep
    return before, arms, {'online': control, 'sleep': sleep_control}


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **{key: benchmark.summarize([row['after'][key] for row in rows]) for key in rows[0]['after']},
        **{key: benchmark.summarize([row['training'][key] for row in rows]) for key in rows[0]['training']
           if key != 'stop_reason'},
        **{key: benchmark.summarize([row[key] for row in rows]) for key in
           ('forgetting_delta', 'obsolete_reversal_rate', 'format_control_delta')},
    }


def cl_matrix(
    *, seeds: Sequence[int] = SEEDS, warmup_updates: int = WARMUP_UPDATES, updates: int = UPDATES,
) -> dict[str, Any]:
    seeds = benchmark.validate_seeds(None, seeds)
    validation.require(type(warmup_updates) is int and warmup_updates >= 0, 'warmup updates must be nonnegative')
    clause_size = len(cl.make_corpus(seeds[0]).shift[0])
    pair_size = 2 * clause_size
    validation.require(type(updates) is int and updates > 0 and updates % pair_size == 0,
                       f'updates must be a positive multiple of {pair_size} for exact 1:1 replay')
    runs = []
    for seed in seeds:
        corpus = cl.make_corpus(seed)
        before, arms, controls = {}, {}, {}
        with checkpoint.preserve_seed():
            for block in ('tmt0', 'tmt1'):
                before[block], results, controls[block] = run_architecture(block, corpus, seed, warmup_updates, updates)
                arms.update(results)
        runs.append({'seed': seed, 'before': before, 'arms': {arm: arms[arm] for arm in ARMS}, 'controls': controls})

    return {
        'schema_version': 1, 'seeds': seeds, 'device': str(mx.default_device()),
        'model': {block: checkpoint.group_config({**MODEL_CONFIG, 'block': block}) for block in ('tmt0', 'tmt1')},
        'batch_size': 1, 'seq_len': 1, 'warmup_updates': warmup_updates, 'updates': updates,
        'tokenizer': 'byte', 'adapter_rank': RANK,
        'consolidation': {key: value for key, value in asdict(ConsolidationConfig(sleep_steps = updates)).items()
                          if key != 'seed'},
        'runs': runs, 'aggregate': {arm: summarize_arm([run['arms'][arm] for run in runs]) for arm in ARMS},
    }


def markdown(report: dict[str, Any]) -> str:
    def format_stat(stat, digits):
        mean, sd, count = stat['mean'], stat['std'], stat['n']
        if mean is None: return '— (n=0)'
        value = f'{mean:,.{digits}f}'
        if sd is not None: value += f' ± {sd:,.{digits}f}'
        if count != len(report['seeds']) or sd is None: value += f' (n={count})'
        return value

    columns = (
        ('Updates', 'updates', 0), ('New recall', 'new_recall', 3),
        ('Unchanged recall', 'unchanged_recall', 3), ('Forgetting Δ BPB', 'forgetting_delta', 3),
        ('Obsolete reversal rate', 'obsolete_reversal_rate', 3), ('Updated margin (nats)', 'updated_margin', 3),
        ('FormatControl Δ BPB', 'format_control_delta', 3), ('Trainable params', 'trainable_parameters', 0),
        ('Wall-clock s', 'elapsed_seconds', 3),
    )
    lines = [
        '| Arm | ' + ' | '.join(title for title, _, _ in columns) + ' |',
        '|---|' + '---:|' * len(columns),
    ]
    for arm, stats in report['aggregate'].items():
        values = [format_stat(stats[key], digits) for _, key, digits in columns]
        lines.append(f'| {arm} | ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--seeds', nargs = '+', type = int, default = SEEDS)
    parser.add_argument('--warmup-updates', type = int, default = WARMUP_UPDATES)
    parser.add_argument('--updates', type = int, default = UPDATES)
    parser.add_argument('--json', type = Path, help = 'write the per-seed results and aggregates to this path')
    args = parser.parse_args(argv)
    try:
        report = cl_matrix(seeds = args.seeds, warmup_updates = args.warmup_updates, updates = args.updates)
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')
    except (validation.ValidationError, OSError) as error:
        parser.error(str(error))
    print(markdown(report))


if __name__ == '__main__':
    main()
