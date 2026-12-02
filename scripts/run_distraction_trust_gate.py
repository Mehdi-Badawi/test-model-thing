#!/usr/bin/env python3
"""Calibrate on development seeds, execute the held-out matrix once, or report the Wave 25 matrix."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from tmt.runtime.distraction_conflict import run_matrix
from tmt.runtime.distraction_conflict_data import FRESH, SINGLE
from tmt.runtime.distraction_prose import DEV_SEEDS
from tmt.runtime.distraction_trust import (
    ARMS, AUDIT_PARTITIONS, AWARE, CASES, HELD_OUT_SEEDS, MAX_JUMP, MINIMUM_SUPPORT, MULTI, SUPPRESS_CANDIDATES,
    SUPPRESS_WEIGHT, TRUST, UNSIGNED_SUPPORT, calibrate, make_corpus, run_seed, scheduler_for, train_cycle,
    validate_seed,
)
from tmt.runtime.distraction_trust_report import report, select_suppression, verify_freeze


REPOSITORY = Path(__file__).resolve().parents[1]
# The suppression sweep runs where unlearning has verified revisions to act on.
SWEEP_REGIMES = (FRESH, SINGLE, MULTI)


def write_json(path, result):
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


def develop(seed, output):
    validate_seed('dev', seed)
    arms = (AWARE, *(f'{TRUST}@{weight}' for weight in SUPPRESS_CANDIDATES))
    result = run_matrix(seed, lambda line: print(line, flush=True), dict.fromkeys(SWEEP_REGIMES, arms),
                        make_corpus, scheduler_for, train_cycle, partitions=AUDIT_PARTITIONS)
    write_json(output, {**result, 'split': 'dev'})


def dev_matrix(seed, regimes, arms, output):
    validate_seed('dev', seed)
    result = run_seed('dev', seed, lambda line: print(line, flush=True), cases={regime: tuple(arms) for regime in regimes})
    write_json(output, result)


def held_out(seed, freeze, output):
    result = run_seed('held-out', seed, lambda line: print(line, flush=True))
    write_json(output / f'held-out-{seed}.json', {**result, 'freeze_commit': freeze})


def run_once(freeze, workers):
    verify_freeze(freeze, REPOSITORY)
    output = REPOSITORY / 'runs' / 'wave25-held-out'
    # The fixed directory is an exclusive, persistent start marker, including if any worker fails.
    # Reporting can be repeated without running models.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'started.json', {'freeze_commit': freeze, 'seeds': HELD_OUT_SEEDS, 'workers': workers})
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
            futures = [executor.submit(held_out, seed, freeze, output) for seed in HELD_OUT_SEEDS]
            for future in futures:
                future.result()
    finally:
        verify_freeze(freeze, REPOSITORY)
    write_json(output / 'complete.json', {'freeze_commit': freeze, 'seeds': HELD_OUT_SEEDS})


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    tune = modes.add_parser('calibrate')
    tune.add_argument('--output', type=Path, required=True)
    sweep = modes.add_parser('dev-train')
    sweep.add_argument('--seed', type=int, choices=DEV_SEEDS, required=True)
    sweep.add_argument('--output', type=Path, required=True)
    check = modes.add_parser('dev-matrix')
    check.add_argument('--seed', type=int, choices=DEV_SEEDS, required=True)
    check.add_argument('--regimes', nargs='+', choices=tuple(CASES), default=tuple(CASES))
    check.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    check.add_argument('--output', type=Path, required=True)
    choose = modes.add_parser('select-suppression')
    choose.add_argument('--sweep', type=Path, nargs=len(DEV_SEEDS), required=True)
    choose.add_argument('--control', type=Path, nargs=len(DEV_SEEDS), required=True)
    execute = modes.add_parser('held-out')
    execute.add_argument('--freeze-commit', required=True)
    execute.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5), default=5)
    summarize = modes.add_parser('report')
    summarize.add_argument('raw', type=Path, nargs=len(HELD_OUT_SEEDS))
    args = parser.parse_args()
    if args.mode == 'calibrate':
        result = calibrate()
        frozen = {'minimum_support': MINIMUM_SUPPORT, 'max_jump': MAX_JUMP, 'unsigned_support': UNSIGNED_SUPPORT}
        if result['selected'] != frozen:
            parser.error(f'calibration selected {result["selected"]}, frozen constants are {frozen}')
        write_json(args.output, result)
    elif args.mode == 'dev-train':
        develop(args.seed, args.output)
    elif args.mode == 'dev-matrix':
        dev_matrix(args.seed, args.regimes, args.arms, args.output)
    elif args.mode == 'select-suppression':
        loaded = [json.loads(path.read_text(encoding='utf-8')) for path in (*args.sweep, *args.control)]
        merged = {}
        for result in loaded:
            merged.setdefault(result['seed'], {'seed': result['seed'], 'rows': []})['rows'] += result['rows']
        results = [merged[seed] for seed in sorted(merged)]
        if tuple(result['seed'] for result in results) != DEV_SEEDS:
            parser.error('expected one sweep and one control artifact for each development seed')
        chosen = select_suppression(results, regimes=SWEEP_REGIMES)
        print(json.dumps(chosen, indent=2))
        if chosen['selected'] != SUPPRESS_WEIGHT:
            parser.error(f'selection chose {chosen["selected"]}, frozen weight is {SUPPRESS_WEIGHT}')
    elif args.mode == 'held-out':
        run_once(args.freeze_commit, args.workers)
    else:
        report(args.raw)


if __name__ == '__main__':
    main()
