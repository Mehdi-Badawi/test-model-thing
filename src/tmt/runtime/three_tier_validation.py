"""Reproduce the development sweep or evaluate the fixed three-tier recovery arm."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from tmt.runtime.three_tier_benchmark import BUDGET, GATED_ARMS, SEEDS, markdown, run_seed
from tmt.util.validation import require

HELD_OUT_SEEDS = (44, 55, 66, 77, 88)
RECOVERY = '3-Tier Two-Stage Recovery'


def gate_options(threshold, prior_steps, fast_lr, teacher_weight, distinct=False):
    return {
        'wake_gate': 'recurrence_learnability',
        'wake_threshold': threshold,
        'three_tier_sleep_prior_ratio': prior_steps / BUDGET,
        'fast_lr': fast_lr,
        'teacher_weight': teacher_weight,
        'sleep_distinct_wake': distinct,
    }


# Selected using only development seeds, then frozen for test mode.
FROZEN_RECOVERY = gate_options(0.5, 94, 4.0, 0.25)


def development_candidates():
    grids = (
        product((0.5, 1.0), (72, 80, 88), (4.0, 6.0, 8.0), (0.5, 1.0), (False,)),
        product((0.5, 1.0), (80, 88, 96), (4.0,), (0.125, 0.25, 0.375), (False,)),
        product((0.5, 1.0), (80, 88, 96), (4.0,), (0.25, 0.375, 0.5), (True,)),
        product((0.5,), (82, 84, 86, 90, 92, 94), (4.0,), (0.25, 0.3125, 0.375), (False,)),
    )
    return {'/'.join(map(str, knobs)): gate_options(*knobs) for grid in grids for knobs in grid}


def rank_development(runs, candidates):
    require(tuple(run['seed'] for run in runs) == SEEDS, 'selection requires the development seeds')
    rows = []
    for name, options in candidates.items():
        arms = [run['arms'][name] for run in runs]
        rare = sum(row['counts']['rare']['writes'] for row in arms)
        fact = mean(row['counts']['fact']['writes'] / row['counts']['fact']['seen'] for row in arms)
        prior = mean(row['scores']['prior'] for row in arms)
        wake = mean(row['scores']['novel'] for row in arms)
        rows.append(dict(name=name, options=options, rare=rare, fact=fact, prior=prior, wake=wake))

    def rank(row):
        prior, wake = row['prior'], row['wake']
        retained = prior >= 0.85
        return (row['rare'] == 0, row['fact'] > 0.55, retained,
                wake if retained else prior, prior if retained else wake, row['fact'])

    return sorted(rows, key=rank, reverse=True)


def evaluate_split(seeds, path, frozen):
    candidates = {RECOVERY: FROZEN_RECOVERY}
    if frozen is None:
        frozen = [run_seed(seed, path) for seed in seeds]
    require(tuple(run['seed'] for run in frozen) == seeds, 'baseline seeds must match requested split')
    for seed, baseline in zip(seeds, frozen, strict=True):
        recovery = run_seed(seed, path, candidates=candidates)
        require(recovery['warmup'] == baseline['warmup'], 'recovery warmup differs from the baseline')
        yield {**baseline, 'arms': {**baseline['arms'], **recovery['arms']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('search-dev', 'dev', 'test'))
    parser.add_argument('--baseline-json', type=Path, help='baseline results from the frozen revision')
    parser.add_argument('--json', action='store_true', help='write machine-readable results to stdout')
    args = parser.parse_args()
    if args.mode == 'search-dev' and args.baseline_json is not None:
        parser.error('--baseline-json applies to evaluation only')

    with TemporaryDirectory(prefix='tmt-three-tier-validation-') as directory:
        path = Path(directory) / 'warmup.safetensors'
        if args.mode == 'search-dev':
            candidates = development_candidates()
            runs = [run_seed(seed, path, candidates=candidates) for seed in SEEDS]
            print(json.dumps(rank_development(runs, candidates), indent=2, allow_nan=False))
            return

        seeds = SEEDS if args.mode == 'dev' else HELD_OUT_SEEDS
        frozen = json.loads(args.baseline_json.read_text(encoding='utf-8')) if args.baseline_json else None
        runs = list(evaluate_split(seeds, path, frozen))
        if args.json:
            print(json.dumps({'recovery_options': FROZEN_RECOVERY, 'runs': runs}, indent=2, allow_nan=False))
        else:
            print(f'## {args.mode.title()} seeds {", ".join(map(str, seeds))}\n')
            print(markdown(runs, gated_arms=(*GATED_ARMS, RECOVERY)))


if __name__ == '__main__':
    main()
