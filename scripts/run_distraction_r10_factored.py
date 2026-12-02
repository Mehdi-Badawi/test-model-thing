#!/usr/bin/env python3
"""Run the Wave 24 CPU matrix on the predeclared split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from multiprocessing import get_context
from pathlib import Path

from run_distraction_r10_stability import write_json
from tmt.runtime.distraction_benchmark import (
    DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS, MODEL_CONFIG, ContentVariant, run_seed,
)
from tmt.runtime.distraction_cadence import ATTACK_CYCLES, PHASE_SHIFT, REPEAT_CYCLES, cadence_chatter
from tmt.runtime.distraction_content import R10_SETTINGS, STABLE_CONTENT_SETTINGS
from tmt.runtime.distraction_gate import R8_SETTINGS


SEEDS = {'dev': (11, 22, 33), 'heldout': (6101, 6112, 6123, 6134, 6145)}
BUDGETS = (0, 5, 10)
REGIMES = ('hard-adversarial', 'mixed', 'cadence-matched', 'phase-shifted', 'standard')
VARIANTS = {
    'R10-1.00': ContentVariant(R10_SETTINGS, 1.0, cadence_enabled=False),
    'R10-0.60': ContentVariant(R10_SETTINGS, 0.60, cadence_enabled=False),
    'R10-stable-1.00': ContentVariant(STABLE_CONTENT_SETTINGS, 1.0),
    'R10-stable-0.60': ContentVariant(STABLE_CONTENT_SETTINGS, 0.60),
    'cadence-off-1.00': ContentVariant(STABLE_CONTENT_SETTINGS, 1.0, cadence_enabled=False),
    'cadence-off-0.60': ContentVariant(STABLE_CONTENT_SETTINGS, 0.60, cadence_enabled=False),
}
TRAIN_ARMS = (*VARIANTS, 'R8-Conflict', 'R1')
ARMS = (*VARIANTS, 'R8-Conflict', 'Online')


def validate_seeds(split, seeds):
    """Calibration and final evaluation accept only their locked seed tuples."""
    seeds = tuple(seeds)
    if split not in SEEDS or any(type(seed) is not int for seed in seeds) or seeds != SEEDS[split]:
        raise ValueError(f'expected the preregistered seed tuple for {split!r}')
    return seeds


def protocol(split, freeze, seeds):
    return {
        'split': split, 'freeze': freeze, 'seeds': seeds, 'device': 'cpu', 'regimes': REGIMES,
        'arms': ARMS, 'budgets': BUDGETS, 'model': MODEL_CONFIG,
        'focus_epochs': DEFAULT_FOCUS_EPOCHS, 'warmup_epochs': DEFAULT_WARMUP_EPOCHS,
        'content_variants': {name: asdict(variant) for name, variant in VARIANTS.items()},
        'r8_conflict': asdict(R8_SETTINGS), 'online': 'R1',
        'attack_cycles': ATTACK_CYCLES, 'attack_repeat_cycles': REPEAT_CYCLES, 'phase_shift': PHASE_SHIFT,
    }


def run_cell(seed, regime, output):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    transform = None
    if regime in ('cadence-matched', 'phase-shifted'):
        transform = lambda corpus: cadence_chatter(corpus, shifted=regime == 'phase-shifted')
    run = run_seed(
        seed, DEFAULT_FOCUS_EPOCHS, DEFAULT_WARMUP_EPOCHS,
        lambda message: print(f'{regime}: {message}', flush=True),
        adversarial=regime == 'hard-adversarial', mixed=regime in ('mixed', 'cadence-matched', 'phase-shifted'),
        arms=TRAIN_ARMS, budgets=BUDGETS, stream_transform=transform, trace_schedule=True, content_variants=VARIANTS,
    )
    for row in run['curve']:
        if row['arm'] == 'R1':
            row['arm'] = 'Online'
    write_json(output / f'matrix-{seed}-{regime}.json', {'regime': regime, 'run': run})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=SEEDS)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    try:
        seeds = validate_seeds(args.split, args.seeds if args.seeds is not None else SEEDS[args.split])
    except ValueError as error:
        parser.error(str(error))
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.split == 'heldout':
        if args.output.resolve() != Path('runs/wave24/evaluation-heldout').resolve():
            parser.error('held-out requires the canonical one-shot directory')
        import json

        receipt = json.loads((args.output / 'preflight.json').read_bytes())
        if not args.freeze or receipt != {'head': args.freeze, 'clean': True}:
            parser.error('use the PowerShell freeze launcher for held-out')
    # Exclusive acquisition. Retain the file even when a worker fails.
    write_json(args.output / 'protocol.json', protocol(args.split, args.freeze, seeds))
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(run_cell, seed, regime, args.output) for regime, seed in product(REGIMES, seeds)]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
