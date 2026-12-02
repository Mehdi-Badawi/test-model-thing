#!/usr/bin/env python3
"""Calibrate Wave 27 R12b on dev seeds (11, 22, 33), run held-out once behind O_EXCL lock, or report."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.runtime.distraction_benchmark import ModelState, SleepAudit
from tmt.runtime.distraction_conflict import BUDGETS, audit_schedule, batches
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, BaseSettings, evaluate_panels, filtering_metrics, new_prose_model, train_focus,
)
from tmt.runtime.distraction_prose_data import make_prose_corpus, prose_tokenizer
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher
from tmt.runtime.distraction_preservation import (
    AUDIT_PARTITIONS, CALIBRATION_REGIMES, CASES, FROZEN_KL_WEIGHT, FROZEN_SLEEP_FLOOR,
    HELD_OUT_SEEDS, MAX_JUMP, MAX_PRESERVATION_STATE_BYTES, MINIMUM_SUPPORT,
    PRESERVATION_CANDIDATES, R11, R12, UNSIGNED_SUPPORT, PreservationConfig, candidate_arm_name,
    make_corpus, preservation_snapshot, run_preservation_matrix, scheduler_for, train_cycle,
    validate_seed,
)
from tmt.runtime.distraction_preservation_report import report, select_preservation, verify_freeze


REPOSITORY = Path(__file__).resolve().parents[1]
HELD_OUT_LOCK = REPOSITORY / 'runs' / 'held_out_w27_r12_preservation.lock'
HELD_OUT_DIR = REPOSITORY / 'runs' / 'wave27-held-out'

_MX_DTYPES = {
    'mlx.core.float32': mx.float32,
    'mlx.core.int32': mx.int32,
    'mlx.core.uint32': mx.uint32,
    'mlx.core.int64': mx.int64,
    'mlx.core.uint64': mx.uint64,
    'mlx.core.bool': mx.bool_,
}


def _encode_leaf(value):
    if isinstance(value, mx.array):
        return ('__mx__', value.tolist(), str(value.dtype))
    return value


def _is_encoded_leaf(value) -> bool:
    return isinstance(value, tuple) and len(value) == 3 and value[0] == '__mx__'


def _decode_leaf(value):
    if _is_encoded_leaf(value):
        return mx.array(value[1], dtype=_MX_DTYPES[value[2]])
    return value


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


def write_json_atomic(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def acquire_held_out_lock(lock_path: Path, freeze: str, workers: int) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        payload = json.dumps({
            'freeze_commit': freeze,
            'seeds': list(HELD_OUT_SEEDS),
            'workers': workers,
            'pid': os.getpid(),
            'started_utc': datetime.now(timezone.utc).isoformat(),
        }, indent=2) + '\n'
        os.write(fd, payload.encode('utf-8'))
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_resume_lock(lock_path: Path, output_dir: Path, freeze: str) -> None:
    if not lock_path.is_file():
        raise FileNotFoundError('cannot resume: held-out O_EXCL lock file does not exist')
    if (output_dir / 'complete.json').exists():
        raise RuntimeError('cannot resume: held-out run already completed')
    payload = json.loads(lock_path.read_text(encoding='utf-8'))
    if payload.get('freeze_commit') != freeze or tuple(payload.get('seeds', ())) != HELD_OUT_SEEDS:
        raise ValueError('cannot resume: lock metadata does not match freeze commit or held-out seeds')


def dev_sweep_seed(seed: int, output_dir: Path) -> Path:
    validate_seed('dev', seed)
    arms = (R11, R12, *(candidate_arm_name(*cand) for cand in PRESERVATION_CANDIDATES))
    cases = dict.fromkeys(CALIBRATION_REGIMES, arms)
    result = {
        **run_preservation_matrix(seed, lambda line: print(line, flush=True), cases),
        'split': 'dev',
    }
    path = output_dir / f'dev-sweep-{seed}.json'
    write_json(path, result)
    return path


def run_dev_sweep(output_dir: Path, workers: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
        futures = [executor.submit(dev_sweep_seed, seed, output_dir) for seed in DEV_SEEDS]
        for future in futures:
            future.result()


def _focus_cache_path(progress_dir: Path, seed: int) -> Path:
    return progress_dir / f'focus-{seed}.pkl'


def _cell_cache_path(progress_dir: Path, seed: int, regime: str, arm: str) -> Path:
    safe_arm = arm.replace('/', '_').replace(':', '_').replace('@', '_')
    return progress_dir / f'cell-{seed}__{regime}__{safe_arm}.json'


def _prepare_held_out_focus(args: tuple[int, Path]) -> None:
    seed, progress_dir = args
    validate_seed('held-out', seed)
    cache_path = _focus_cache_path(progress_dir, seed)
    if cache_path.exists():
        return
    started = perf_counter()
    settings = BaseSettings()
    reference = make_prose_corpus(seed, 'standard', settings.warmup_epochs, stream=False)
    model = new_prose_model(seed, settings)
    train_focus(model, reference, seed, settings.focus_epochs)
    state = ModelState.capture(model)
    focus_step = int(state.optimizer['step'].item())
    base_seconds = perf_counter() - started
    payload = {
        'seed': seed,
        'settings': asdict(settings),
        'parameters': model.count(),
        'vocabulary': prose_tokenizer().size,
        'focus_step': focus_step,
        'base_seconds': base_seconds,
        'state': {
            'parameters': tree_map(_encode_leaf, state.parameters),
            'optimizer': tree_map(_encode_leaf, state.optimizer),
            'runtime': tree_map(_encode_leaf, state.runtime),
        },
    }
    progress_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as out:
        pickle.dump(payload, out)
    tmp.replace(cache_path)
    print(f'seed {seed} focus complete in {base_seconds:.1f}s', flush=True)


def _run_held_out_cell(args: tuple[int, str, str, Path]) -> None:
    seed, regime, arm, progress_dir = args
    validate_seed('held-out', seed)
    cell_path = _cell_cache_path(progress_dir, seed, regime, arm)
    if cell_path.exists():
        return
    with _focus_cache_path(progress_dir, seed).open('rb') as handle:
        cached = pickle.load(handle)
    settings = BaseSettings(**cached['settings'])
    state = ModelState(
        tree_map(_decode_leaf, cached['state']['parameters'], is_leaf=_is_encoded_leaf),
        tree_map(_decode_leaf, cached['state']['optimizer'], is_leaf=_is_encoded_leaf),
        tree_map(_decode_leaf, cached['state']['runtime'], is_leaf=_is_encoded_leaf),
    )
    focus_step = int(cached['focus_step'])
    model = new_prose_model(seed, settings)
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(state.parameters)
    corpus = make_corpus(seed, regime, settings.warmup_epochs)
    state.restore(model)
    baseline = evaluate_panels(model, corpus, regime)

    def new_scheduler():
        return scheduler_for(arm, teacher, corpus.focus, seed)

    invariance = audit_schedule(arm, seed, settings, state, corpus, train_cycle, new_scheduler)
    state.restore(model)
    scheduler = new_scheduler()
    audit = SleepAudit(AUDIT_PARTITIONS)
    arrivals = Counter(dict.fromkeys(AUDIT_PARTITIONS, 0))
    writes = arrivals.copy()
    updates = 0
    train_seconds = 0.0
    rows = []
    for cycle, (slots, revisions) in enumerate(batches(corpus), 1):
        cycle_started = perf_counter()
        plan, wake, sleep = train_cycle(arm, model, scheduler, slots, revisions)
        train_seconds += perf_counter() - cycle_started
        audit.add(slots, plan, wake, sleep)
        if wake != sleep or wake + sleep != sum(slot.incoming.target_tokens for slot in slots):
            raise RuntimeError('wake/sleep budget mismatch')
        updates += wake + sleep
        arrivals.update(slot.partition for slot in slots)
        writes.update(slots[index].partition for index in set(plan.wake).union(plan.recent))
        if cycle * CYCLE_RECORDS % (BUDGETS[0] * len(corpus.focus)):
            continue
        multiple = cycle * CYCLE_RECORDS // len(corpus.focus)
        optimizer_step = int(model.optimizer.opt.step.item())
        if updates != multiple * sum(record.target_tokens for record in corpus.focus) or optimizer_step != focus_step + updates:
            raise RuntimeError('optimizer budget mismatch')
        panels = evaluate_panels(model, corpus, regime)
        rows.append({
            'regime': regime,
            'arm': arm,
            'multiple': multiple,
            'panels': panels,
            **filtering_metrics(panels, baseline),
            'writes': dict(writes),
            'arrivals': dict(arrivals),
            'updates': updates,
            'optimizer_step': optimizer_step,
            'train_seconds': train_seconds,
            'updates_per_second': updates / train_seconds if train_seconds > 0 else 0.0,
            'sleep': audit.report(scheduler.threshold),
            'preservation': preservation_snapshot(scheduler, corpus.focus),
        })
    write_json_atomic(cell_path, {
        'seed': seed, 'regime': regime, 'arm': arm, 'invariance': invariance, 'rows': rows,
    })
    print(f'seed {seed} {regime} {arm}: {updates} updates in {train_seconds:.1f}s ({updates / train_seconds:.1f} upd/s)', flush=True)


def _assemble_held_out_seed(seed: int, freeze: str, output_dir: Path, progress_dir: Path) -> None:
    final_path = output_dir / f'held-out-{seed}.json'
    if final_path.exists():
        return
    with _focus_cache_path(progress_dir, seed).open('rb') as handle:
        cached = pickle.load(handle)
    rows = []
    invariance: dict[str, dict] = {}
    total_train_seconds = float(cached['base_seconds'])
    for regime, arms in CASES.items():
        invariance[regime] = {}
        for arm in arms:
            cell = json.loads(_cell_cache_path(progress_dir, seed, regime, arm).read_text(encoding='utf-8'))
            invariance[regime][arm] = cell['invariance']
            rows.extend(cell['rows'])
            total_train_seconds += float(cell['rows'][-1]['train_seconds'])
    write_json(final_path, {
        'seed': seed,
        'split': 'held-out',
        'freeze_commit': freeze,
        'minimum_support': MINIMUM_SUPPORT,
        'max_jump': MAX_JUMP,
        'unsigned_support': UNSIGNED_SUPPORT,
        'frozen_config': asdict(PreservationConfig()),
        'max_preservation_state_bytes': MAX_PRESERVATION_STATE_BYTES,
        'settings': cached['settings'],
        'parameters': cached['parameters'],
        'vocabulary': cached['vocabulary'],
        'focus_step': cached['focus_step'],
        'base_seconds': cached['base_seconds'],
        'rows': rows,
        'invariance': invariance,
        'seconds': total_train_seconds,
    })


def run_held_out_once(
    freeze: str,
    workers: int,
    *,
    resume_incomplete: bool = False,
    lock_path: Path = HELD_OUT_LOCK,
    output_dir: Path = HELD_OUT_DIR,
) -> None:
    verify_freeze(freeze, REPOSITORY)
    progress_dir = output_dir / '.progress'
    if resume_incomplete:
        verify_resume_lock(lock_path, output_dir, freeze)
    else:
        # Atomic O_EXCL lock guarantees strictly single execution of the held-out suite.
        acquire_held_out_lock(lock_path, freeze, workers)
        output_dir.mkdir(parents=True, exist_ok=False)
        write_json(output_dir / 'started.json', {'freeze_commit': freeze, 'seeds': list(HELD_OUT_SEEDS), 'workers': workers})
    progress_dir.mkdir(parents=True, exist_ok=True)
    try:
        focus_jobs = [(seed, progress_dir) for seed in HELD_OUT_SEEDS if not _focus_cache_path(progress_dir, seed).exists()]
        if focus_jobs:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
                for _ in executor.map(_prepare_held_out_focus, focus_jobs):
                    pass
        cell_jobs = [
            (seed, regime, arm, progress_dir)
            for seed in HELD_OUT_SEEDS
            for regime, arms in CASES.items()
            for arm in arms
            if not _cell_cache_path(progress_dir, seed, regime, arm).exists()
        ]
        if cell_jobs:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
                for _ in executor.map(_run_held_out_cell, cell_jobs):
                    pass
        for seed in HELD_OUT_SEEDS:
            _assemble_held_out_seed(seed, freeze, output_dir, progress_dir)
    finally:
        verify_freeze(freeze, REPOSITORY)
    write_json(output_dir / 'complete.json', {'freeze_commit': freeze, 'seeds': list(HELD_OUT_SEEDS)})


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)

    sweep = modes.add_parser('dev-sweep')
    sweep.add_argument('--output-dir', type=Path, required=True)
    sweep.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)

    choose = modes.add_parser('select')
    choose.add_argument('raw', type=Path, nargs=len(DEV_SEEDS))
    choose.add_argument('--check-frozen', action='store_true')

    execute = modes.add_parser('held-out')
    execute.add_argument('--freeze-commit', required=True)
    execute.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5), default=5)
    execute.add_argument('--resume-incomplete', action='store_true')

    summarize = modes.add_parser('report')
    summarize.add_argument('raw', type=Path, nargs=len(HELD_OUT_SEEDS))

    args = parser.parse_args()
    if args.mode == 'dev-sweep':
        run_dev_sweep(args.output_dir, args.workers)
    elif args.mode == 'select':
        results = sorted((json.loads(path.read_text(encoding='utf-8')) for path in args.raw), key=lambda r: r['seed'])
        if tuple(r['seed'] for r in results) != DEV_SEEDS:
            parser.error('selection requires exactly the three development seeds (11, 22, 33)')
        chosen = select_preservation(results)
        print(json.dumps(chosen, indent=2))
        if args.check_frozen:
            expected = {'sleep_floor': list(FROZEN_SLEEP_FLOOR), 'kl_weight': FROZEN_KL_WEIGHT}
            if chosen['selected_params'] != expected:
                parser.error(f'dev selection chose {chosen["selected_params"]}, frozen constants are {expected}')
    elif args.mode == 'held-out':
        run_held_out_once(args.freeze_commit, args.workers, resume_incomplete=args.resume_incomplete)
    else:
        report(args.raw)


if __name__ == '__main__':
    main()
