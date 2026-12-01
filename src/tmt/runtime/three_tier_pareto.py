"""Compare sleep objectives behind the frozen Two-Stage Recovery wake gate."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from tmt.runtime.three_tier_benchmark import BUDGET, SEEDS, run_seed
from tmt.runtime.three_tier_validation import FROZEN_RECOVERY, HELD_OUT_SEEDS
from tmt.util.validation import require


TEST_SEEDS = (*HELD_OUT_SEEDS, 99, 111)
BASELINE = 'Recovery 94/34'


def controls():
    return {
        BASELINE: dict(FROZEN_RECOVERY),
        **{
            f'CE {prior}/{BUDGET - prior}': {
                **FROZEN_RECOVERY, 'sleep_objective': 'ce_replay',
                'three_tier_sleep_prior_ratio': prior / BUDGET,
            }
            for prior in (80, 76, 72)
        },
    }


def anchor_options(prior, weight, temperature, distinct, prior_temperature=1.0):
    return {
        **FROZEN_RECOVERY, 'sleep_objective': 'prior_anchor_kl',
        'three_tier_sleep_prior_ratio': prior / BUDGET, 'teacher_weight': weight,
        'sleep_teacher_temperature': temperature, 'sleep_distinct_wake': distinct,
        'sleep_prior_temperature': prior_temperature,
    }


# Selected on the development seeds before running any test seed.
FROZEN_ANCHOR_ARMS = {
    'Anchor KL 94/34': anchor_options(94, 0.25, 1.0, True),
    'Anchor KL 72/56': anchor_options(72, 0.5, 1.0, True),
}


def development_candidates():
    grid = product((72, 76, 80, 88, 94), (0.125, 0.25, 0.5, 1.0), (1.0, 2.0), (False, True))
    return {
        f'KL {prior}/{BUDGET - prior} w={weight:g} T={temperature:g} distinct={distinct}':
            anchor_options(prior, weight, temperature, distinct)
        for prior, weight, temperature, distinct in grid
    }


def prior_temperature_candidates():
    grid = product((72, 80, 94), (0.25, 0.5, 1.0), (2.0, 4.0))
    return {
        f'KL {prior}/{BUDGET - prior} w={weight:g} T=1 prior T={prior_temperature:g} distinct=True':
            anchor_options(prior, weight, 1.0, True, prior_temperature)
        for prior, weight, prior_temperature in grid
    }


def evaluate_split(seeds, path, arms):
    for seed in seeds:
        run = run_seed(seed, path, candidates=arms)
        rows = run['arms'].values()
        first = next(iter(rows))
        for row in rows:
            require(row['counts'] == first['counts'], 'sleep options changed wake admissions')
            for phase in ('live', 'reset'):
                require(row[phase]['scores'] == first[phase]['scores'], 'sleep options changed wake scores')
        yield run


def outcomes(runs):
    for name in runs[0]['arms']:
        rows = [run['arms'][name] for run in runs]
        prior = mean(row['scores']['prior'] for row in rows)
        wake = mean(row['scores']['novel'] for row in rows)
        fact = mean(row['counts']['fact']['writes'] / row['counts']['fact']['seen'] for row in rows)
        rare_writes = sum(row['counts']['rare']['writes'] for row in rows)
        yield {
            'arm': name, 'prior': prior, 'wake': wake, 'fact': fact, 'rare_writes': rare_writes,
            'meets_target': prior >= 0.85 and wake >= 0.72 and fact >= 0.65 and rare_writes == 0,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('search-dev', 'search-prior-dev', 'dev', 'test'))
    args = parser.parse_args()
    seeds = TEST_SEEDS if args.mode == 'test' else SEEDS
    if args.mode == 'search-dev':
        anchor_arms = development_candidates()
    elif args.mode == 'search-prior-dev':
        anchor_arms = prior_temperature_candidates()
    else:
        anchor_arms = FROZEN_ANCHOR_ARMS
    arms = {**controls(), **anchor_arms}
    with TemporaryDirectory(prefix='tmt-three-tier-pareto-') as directory:
        runs = list(evaluate_split(seeds, Path(directory) / 'warmup.safetensors', arms))
    print(json.dumps({'options': arms, 'outcomes': list(outcomes(runs)), 'runs': runs}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
