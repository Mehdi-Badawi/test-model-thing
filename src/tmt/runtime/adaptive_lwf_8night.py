"""Select an adaptive rolling LwF rule and evaluate it on a fixed eight-night split."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

from tmt.runtime import adaptive_lwf as adaptive, lwf_8night_stress as stress, lwf_sleep_benchmark as replay
from tmt.runtime import selective_lwf as selective
from tmt.runtime.consolidation import EpisodicMemory
from tmt.runtime.regularization_benchmark import pretrain
from tmt.runtime.selective_lwf_8night import run_arm
from tmt.runtime.selective_lwf_frozen import MASKS
from tmt.util.validation import require


DEV_SEEDS = (*replay.DEV_SEEDS, 101, 102)
TEST_SEEDS = (*replay.TEST_SEEDS, 99, 111, 122)
BASELINES = (replay.ONLINE, selective.ROLLING)


def forbidden_buffer_access(*args):
    raise AssertionError('buffer-free arm attempted an episode buffer access')


def seed_trials(seed: int, *, rules: tuple[str, ...], dev: bool) -> list[dict]:
    base = pretrain(stress.ORIGIN.facts, seed)
    rows = []
    for track in stress.TRACKS:
        arms = {
            replay.ONLINE: replay.Arm(base, replay.ONLINE, seed, stress.BALANCE),
            selective.ROLLING: selective.Arm(base, selective.ROLLING, seed, stress.BALANCE, MASKS[selective.ROLLING]),
        }
        if dev:
            arms.update({
                'Rolling A': selective.Arm(base, selective.ROLLING, seed, stress.BALANCE, MASKS[selective.DUAL]),
                selective.DUAL: selective.Arm(base, selective.DUAL, seed, stress.BALANCE, MASKS[selective.DUAL]),
                'Dual B': selective.Arm(base, selective.DUAL, seed, stress.BALANCE, MASKS[selective.ROLLING]),
            })
        arms.update({rule: adaptive.Arm(base, seed, stress.BALANCE, rule) for rule in rules})
        sequence = stress.sessions(seed, track)
        with (
            patch.object(EpisodicMemory, 'episodes', property(forbidden_buffer_access)),
            patch.object(EpisodicMemory, 'add', forbidden_buffer_access),
        ):
            results = {}
            for name, arm in arms.items():
                require(arm.prior is None and arm.model.consolidation is None, 'unexpected episode buffer')
                nights = run_arm(arm, sequence)
                for night in nights:
                    night['arm'] = name
                    require(night['slow_updates'] == replay.BUDGET, 'unexpected slow update count')
                    require(night['prior_buffer_bytes'] == 0, 'unexpected prior buffer payload')
                    night['prior_buffer_reads'] = 0  # Any read would have raised above.
                results[name] = nights
        rows.append({'seed': seed, 'track': track, 'results': results})
    return rows


def select(dev_rows: list[dict]) -> str:
    expected = {(seed, track) for seed in DEV_SEEDS for track in stress.TRACKS}
    indexed = {(row['seed'], row['track']): row['results'] for row in dev_rows}
    require(len(dev_rows) == len(expected) and set(indexed) == expected, 'selection requires the complete dev matrix')

    def final(seed, track, arm):
        nights = indexed[seed, track].get(arm, ())
        require([row['night'] for row in nights] == list(range(1, stress.NIGHTS + 1)), 'missing candidate nights')
        return nights[-1]

    def rank(rule):
        revision = [final(seed, 'revisions', rule) for seed in DEV_SEEDS]
        disjoint = mean(final(seed, 'disjoint', rule)['latest_accuracy'] for seed in DEV_SEEDS)
        revised = mean(row['revision_latest_accuracy'] for row in revision)
        obsolete = mean(row['obsolete_reversal_rate'] for row in revision)
        latest = [row['latest_accuracy'] for row in revision]
        deltas = [value - final(seed, 'revisions', replay.ONLINE)['latest_accuracy']
                  for seed, value in zip(DEV_SEEDS, latest, strict = True)]
        penalty = max(0.0, 0.90 - disjoint) + max(0.0, 0.90 - revised) + max(0.0, obsolete - 0.10)
        return mean(latest) - penalty - 0.25 * stdev(deltas)

    return max(adaptive.RULES, key = rank)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('phase', choices = ('dev', 'select', 'test'))
    parser.add_argument('--jobs', type = int, default = 1)
    parser.add_argument('--dev-results', type = Path)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.phase == 'select':
        if args.dev_results is None:
            parser.error('select requires --dev-results')
        with args.dev_results.open(encoding = 'utf-8') as source:
            replay.emit({'selected': select([json.loads(line) for line in source])})
        return
    if args.dev_results is not None:
        parser.error('--dev-results requires select')
    dev = args.phase == 'dev'
    if dev:
        seeds, rules = DEV_SEEDS, adaptive.RULES
    else:
        from tmt.runtime.adaptive_lwf_frozen import RULE

        seeds, rules = TEST_SEEDS, (RULE,)
    run = partial(seed_trials, rules = rules, dev = dev)
    if args.jobs == 1:
        for seed in seeds:
            for row in run(seed):
                replay.emit(row)
    else:
        with ProcessPoolExecutor(min(args.jobs, len(seeds)), mp_context = multiprocessing.get_context('spawn')) as pool:
            for pair in pool.map(run, seeds):
                for row in pair:
                    replay.emit(row)


if __name__ == '__main__':
    main()
