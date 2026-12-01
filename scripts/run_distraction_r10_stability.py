#!/usr/bin/env python3
"""Run a preregistered R10 stability matrix on Host R CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
import re

from audit_distraction_r10_stability import audit_split, first_token_traces, rekey
from tmt.runtime.distraction_benchmark import (
    DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS, UNIFIED_ARMS, run_seed,
)
from tmt.runtime.distraction_content import R10_SETTINGS, STABLE_CONTENT_SETTINGS


SEEDS = {'dev': (11, 22, 33), 'heldout': (440, 451, 462, 473, 484)}
REGIMES = {'standard': {}, 'hard-adversarial': {'adversarial': True}, 'mixed': {'mixed': True}}
CANDIDATE = 'R10-stable'
BASELINES = ('R0', 'R7', 'R8', 'R9', 'R10')
ARMS = (*BASELINES, CANDIDATE)
BUDGETS = (0, 5, 10)


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')


def fit(seed, regime, arms, transform=None):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    return run_seed(
        seed, DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS,
        lambda message: print(f'{regime}: {message}', flush=True),
        arms=arms, budgets=BUDGETS, stream_transform=transform, trace_schedule=True, **REGIMES[regime],
    )


def matrix_cell(seed, regime, output, dev_comparators):
    if dev_comparators is None:
        run = fit(seed, regime, ARMS)
    else:
        suffix = 'adversarial' if regime == 'hard-adversarial' else regime
        source = dev_comparators / f'comparators-{seed}-{suffix}.json'
        report = json.loads(source.read_bytes())
        settings = report['settings']
        if (
            settings['regime'] != regime or tuple(settings['arms']) != BASELINES
            or tuple(settings['budgets']) != BUDGETS or settings['r10'] != asdict(R10_SETTINGS)
            or (settings['focus_epochs'], settings['warmup_epochs']) != (DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS)
            or report['seeds'] != [seed]
        ):
            raise ValueError(f'Unexpected development comparator protocol in {source.name}')
        comparator, = report['runs']
        run = fit(seed, regime, (CANDIDATE,))
        run['curve'] = [*comparator['curve'], *run['curve']]
    write_json(output / f'matrix-{seed}-{regime}.json', {'regime': regime, 'run': run})


def fit_control(seed, output):
    regime = 'hard-adversarial'
    reference = fit(seed, regime, ('FirstToken',))
    changed = fit(seed, regime, ('FirstToken',), lambda corpus: rekey(corpus, seed)[0])
    write_json(output / 'first-token-control.json', {
        'seed': seed, 'regime': regime, 'settings': asdict(UNIFIED_ARMS['FirstToken']),
        'runs': {'reference': reference, 'single-token-rekey': changed}, 'traces': first_token_traces(seed),
    })


def write_audit(seeds, output):
    write_json(output / 'audit.json', {'settings': asdict(STABLE_CONTENT_SETTINGS), 'seeds': audit_split(seeds)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SEEDS, required=True)
    parser.add_argument('--freeze', required=True, help='implementation commit checked by the Windows launcher')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--dev-comparators', type=Path)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.freeze) or args.workers < 1:
        parser.error('supply a full freeze SHA and a positive worker count')
    if args.dev_comparators is not None and args.split != 'dev':
        parser.error('precomputed comparators are allowed only for dev')
    seeds = SEEDS[args.split]
    # This marker is acquired before constructing any fresh fixture and retained on errors.
    write_json(args.output / 'protocol.json', {
        'split': args.split, 'freeze': args.freeze, 'device': 'cpu',
        'seeds': seeds, 'regimes': tuple(REGIMES), 'arms': ARMS, 'budgets': BUDGETS,
        'focus_epochs': DEFAULT_FOCUS_EPOCHS, 'warmup_epochs': DEFAULT_WARMUP_EPOCHS,
        'candidate': asdict(STABLE_CONTENT_SETTINGS), 'legacy_r10': asdict(R10_SETTINGS),
        'fresh_comparators': args.dev_comparators is None,
    })
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(write_audit, seeds, args.output)]
        jobs += [
            pool.submit(matrix_cell, seed, regime, args.output, args.dev_comparators)
            for regime in ('hard-adversarial', 'mixed', 'standard') for seed in seeds
        ]
        jobs.append(pool.submit(fit_control, seeds[0], args.output))
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
