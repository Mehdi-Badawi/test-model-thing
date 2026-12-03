#!/usr/bin/env python3
"""Run the Wave 30 dev calibration or the single frozen held-out matrix."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
from multiprocessing import get_context
import json
import os
from pathlib import Path
from time import perf_counter

from tmt.runtime import checkpoint
from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_conflict_report import git_snapshot
from tmt.runtime.w30_unlearning import (
    ARMS, BASE, DEV_SEEDS, HELD_OUT_SEEDS, KV, PREREG, REGIMES, SEEDS, TMT,
    backbone_for, prepare_focus, run_cell, validate_seed,
)


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / 'runs'
LOCK = RUNS / 'held_out_w30_r12_salience_kv.lock'
HELD_OUT = RUNS / 'wave30-r12-held-out'
WORKERS = 4
TARGET_SECONDS = 25 * 60


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(out, payload):
    with out.open('x', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write('\n')


def acquire_lock(path, payload):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as file:
        json.dump(payload, file, allow_nan=False)
        file.write('\n')
        file.flush()
        os.fsync(file.fileno())


def verify_freeze(freeze):
    head, parents, changes = git_snapshot(REPO)
    if freeze != head or parents != [BASE] or changes or not (REPO / PREREG).is_file():
        raise ValueError('held-out requires the clean freeze commit directly on the pinned showcase base')


def focus_job(split, seed, backbone, output):
    validate_seed(split, seed)
    start = perf_counter()
    model, metrics = prepare_focus(seed, backbone)
    checkpoint.save(output / f'focus-{seed}-{backbone}.safetensors', model, model.config, model.tokenizer.mergelist())
    return {'seed': seed, 'backbone': backbone, 'seconds': perf_counter() - start, **metrics}


def cell_job(split, seed, regime, arm, output):
    validate_seed(split, seed)
    model, _ = checkpoint.load(output / f'focus-{seed}-{backbone_for(arm)}.safetensors')
    result = run_cell(seed, regime, arm, ModelState.capture(model))
    write_json(output / f'{seed}-{regime}-{arm}.json', result)
    return result


def project_held_out(seconds):
    # The dev run executes every arm/regime pairing at the actual four-worker
    # concurrency. Scale the complete elapsed time, including pool/IO overhead.
    return seconds * len(HELD_OUT_SEEDS) / len(DEV_SEEDS)


def run(split, output, workers, freeze=None):
    started = perf_counter()
    metadata = {'split': split, 'seeds': SEEDS[split], 'freeze': freeze, 'workers': workers, 'started_utc': now()}
    if split == 'held-out':
        verify_freeze(freeze)
        if output.exists():
            raise FileExistsError(f'held-out output directory already exists: {output}')
        acquire_lock(LOCK, metadata)
    output.mkdir()
    write_json(output / 'started.json', metadata)

    seeds = SEEDS[split]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = [pool.submit(focus_job, split, seed, model, output) for seed, model in product(seeds, (KV, TMT))]
        focuses = []
        for task in as_completed(tasks):
            focus = task.result()
            focuses.append(focus)
            print('focus', focus, flush=True)
        counts = {backbone: {row['parameters'] for row in focuses if row['backbone'] == backbone}
                  for backbone in (TMT, KV)}
        if any(len(count) != 1 for count in counts.values()):
            raise RuntimeError('parameter count changed across seeds')
        tmt, kv = (next(iter(counts[name])) for name in (TMT, KV))
        if abs(kv - tmt) / tmt > 0.02:
            raise RuntimeError('parameter count mismatch exceeds 2%')
        # Submit the slower KV jobs first to keep the end of the pool balanced.
        tasks = [
            pool.submit(cell_job, split, seed, regime, arm, output)
            for arm, seed, regime in product(reversed(ARMS), seeds, REGIMES)
        ]
        results = []
        for task in as_completed(tasks):
            cell = task.result()
            results.append(cell)
            last = cell['rows'][-1]
            print(cell['seed'], cell['regime'], cell['arm'], f'{cell["seconds"]:.1f}s',
                  f'evicted={last["evicted"]} sidecar={last["sidecar"]}', flush=True)
    if split == 'held-out':
        verify_freeze(freeze)
    seconds = perf_counter() - started
    summary = {**metadata, 'complete_utc': now(), 'seconds': seconds, 'focus': focuses, 'cells': results}
    if split == 'dev':
        summary['projected_held_out_seconds'] = project_held_out(seconds)
    write_json(output / 'complete.json', summary)
    print(f'{len(results)} trajectories, {sum(len(cell["rows"]) for cell in results)} cadence rows, {seconds:.1f}s')
    if split == 'dev' and summary['projected_held_out_seconds'] > TARGET_SECONDS:
        raise RuntimeError(f'held-out projection exceeds {TARGET_SECONDS}s')


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='split', required=True)
    dev = subcommands.add_parser('dev')
    dev.add_argument('--output', type=Path, required=True)
    held = subcommands.add_parser('held-out')
    held.add_argument('--freeze', required=True)
    for subcommand in (dev, held):
        subcommand.add_argument('--workers', type=int, choices=(WORKERS,), default=WORKERS)
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 10:
        parser.error('launch under nice -n 10')
    RUNS.mkdir(exist_ok=True)
    if args.split == 'dev':
        output = args.output.resolve()
        if output == HELD_OUT:
            parser.error('dev output cannot use the held-out directory')
        run('dev', output, args.workers)
    else:
        run('held-out', HELD_OUT, args.workers, args.freeze)


if __name__ == '__main__':
    main()
