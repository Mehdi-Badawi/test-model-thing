#!/usr/bin/env python3
"""Wave 29: dev confirmation, a single O_EXCL-locked held-out run, or the report for hybrid-backbone R11/R12/R12b."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import ctypes
import errno
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import shutil
import sys
import uuid

import mlx.core as mx
from mlx.utils import tree_map

from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_preservation import (
    MAX_PRESERVATION_STATE_BYTES, PRESERVATION_CANDIDATES, R11, R12, R12B, candidate_arm_name,
)
from tmt.runtime.w29_hybrid_report import HardConstraintViolation, dev_confirmation, report, verify_freeze
from tmt.runtime.w29_hybrid_unlearning import (
    BACKBONES, CASES, DEV_CONTESTED, GATES, HELD_OUT_SEEDS, HYBRID, MAX_SIDECAR_BYTES, SEEDS, TMT0,
    frozen_config, parameter_counts, prepare_focus, run_cell,
)
from dataclasses import asdict


REPOSITORY = Path(__file__).resolve().parents[1]
HELD_OUT_LOCK = REPOSITORY / 'runs' / 'held_out_w29_hybrid_r12_unlearning.lock'
HELD_OUT_DIR = REPOSITORY / 'runs' / 'wave29-held-out'

_MX_DTYPES = {
    'mlx.core.float32': mx.float32, 'mlx.core.int32': mx.int32, 'mlx.core.uint32': mx.uint32,
    'mlx.core.int64': mx.int64, 'mlx.core.uint64': mx.uint64, 'mlx.core.bool': mx.bool_,
}


def _encode_leaf(value):
    return ('__mx__', value.tolist(), str(value.dtype)) if isinstance(value, mx.array) else value


def _is_encoded_leaf(value) -> bool:
    return isinstance(value, tuple) and len(value) == 3 and value[0] == '__mx__'


def _decode_leaf(value):
    return mx.array(value[1], dtype=_MX_DTYPES[value[2]]) if _is_encoded_leaf(value) else value


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


def write_json_atomic(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def acquire_held_out_lock(lock_path: Path, freeze: str, workers: int, token: str | None = None) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        payload = json.dumps({
            'freeze_commit': freeze, 'seeds': list(HELD_OUT_SEEDS), 'workers': workers,
            'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(), 'run_token': token,
        }, indent=2) + '\n'
        os.write(fd, payload.encode('utf-8'))
        os.fsync(fd)
    except BaseException:
        lock_path.unlink(missing_ok=True)  # this call just created it (O_EXCL): never leave a half-written lock
        raise
    finally:
        os.close(fd)


def verify_resume_lock(lock_path: Path, output_dir: Path, freeze: str) -> None:
    if not lock_path.is_file():
        raise FileNotFoundError('cannot resume: held-out O_EXCL lock file does not exist')
    if not (output_dir / 'started.json').is_file():
        raise RuntimeError('cannot resume: no started.json (output directory was not initialized by a fresh run)')
    if (output_dir / 'complete.json').exists():
        raise RuntimeError('cannot resume: held-out run already completed')
    payload = json.loads(lock_path.read_text(encoding='utf-8'))
    if payload.get('freeze_commit') != freeze or tuple(payload.get('seeds', ())) != HELD_OUT_SEEDS:
        raise ValueError('cannot resume: lock metadata does not match freeze commit or held-out seeds')


def dev_cases() -> dict[str, dict[str, tuple[str, ...]]]:
    candidates = tuple(candidate_arm_name(*candidate) for candidate in PRESERVATION_CANDIDATES)
    return {
        HYBRID: dict.fromkeys(DEV_CONTESTED, (R11, R12, *candidates)),
        TMT0: dict.fromkeys(DEV_CONTESTED, GATES),
    }


def held_out_cases() -> dict[str, dict[str, tuple[str, ...]]]:
    return {backbone: CASES for backbone in BACKBONES}


def _focus_path(progress: Path, seed: int, backbone: str) -> Path:
    return progress / f'focus-{seed}-{backbone}.pkl'


def _cell_path(progress: Path, seed: int, backbone: str, regime: str, arm: str) -> Path:
    safe = arm.replace('/', '_').replace(':', '_').replace('@', '_').replace('+', 'p')
    return progress / f'cell-{seed}__{backbone.replace("+", "p")}__{regime}__{safe}.json'


def _prepare_focus_job(args: tuple[str, int, str, Path]) -> None:
    split, seed, backbone, progress = args
    path = _focus_path(progress, seed, backbone)
    if path.exists():
        return
    payload = prepare_focus(seed, backbone, split)
    state = payload.pop('state')
    payload['state'] = {name: tree_map(_encode_leaf, getattr(state, name)) for name in ('parameters', 'optimizer', 'runtime')}
    progress.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as out:
        pickle.dump(payload, out)
    tmp.replace(path)
    print(f'seed {seed} {backbone} focus in {payload["base_seconds"]:.1f}s '
          f'(causality delta {payload["causality_delta"]})', flush=True)


def _load_focus(progress: Path, seed: int, backbone: str) -> dict:
    with _focus_path(progress, seed, backbone).open('rb') as handle:
        cached = pickle.load(handle)
    decoded = {name: tree_map(_decode_leaf, cached['state'][name], is_leaf=_is_encoded_leaf)
               for name in ('parameters', 'optimizer', 'runtime')}
    return {**cached, 'state': ModelState(decoded['parameters'], decoded['optimizer'], decoded['runtime'])}


def _cell_job(args: tuple[str, int, str, str, str, Path]) -> None:
    split, seed, backbone, regime, arm, progress = args
    path = _cell_path(progress, seed, backbone, regime, arm)
    if path.exists():
        return
    cell = run_cell(split, seed, backbone, regime, arm, _load_focus(progress, seed, backbone))
    write_json_atomic(path, cell)
    rate = cell['updates'] / cell['train_seconds']
    print(f'seed {seed} {backbone} {regime} {arm}: {cell["updates"]} updates in {cell["train_seconds"]:.1f}s ({rate:.1f} upd/s)', flush=True)


def _assemble(split: str, seed: int, freeze: str | None, cases, progress: Path, final: Path) -> None:
    if final.exists():
        return
    backbones, rows, invariance = {}, [], {}
    seconds = 0.0
    settings = None
    for backbone in BACKBONES:
        focus = json.loads(json.dumps({k: v for k, v in _load_focus(progress, seed, backbone).items() if k != 'state'}))
        backbones[backbone] = {k: focus[k] for k in ('parameters', 'vocabulary', 'focus_step', 'base_seconds', 'causality_delta')}
        settings = focus['settings']
        seconds += focus['base_seconds']
        invariance[backbone] = {}
        for regime, arms in cases[backbone].items():
            invariance[backbone][regime] = {}
            for arm in arms:
                cell = json.loads(_cell_path(progress, seed, backbone, regime, arm).read_text(encoding='utf-8'))
                invariance[backbone][regime][arm] = cell['invariance']
                rows.extend(cell['rows'])
                seconds += cell['train_seconds']
    write_json(final, {
        'seed': seed, 'split': split, 'freeze_commit': freeze, 'frozen_config': asdict(frozen_config()),
        'max_sidecar_bytes': MAX_SIDECAR_BYTES, 'preservation_state_cap': MAX_PRESERVATION_STATE_BYTES,
        'settings': settings, 'backbones': backbones, 'rows': rows, 'invariance': invariance, 'seconds': seconds,
    })


def run_matrix(split: str, seeds, cases, progress: Path, workers: int) -> None:
    progress.mkdir(parents=True, exist_ok=True)
    focus_jobs = [
        (split, seed, backbone, progress) for seed in seeds for backbone in BACKBONES
        if backbone in cases and not _focus_path(progress, seed, backbone).exists()
    ]
    context = get_context('spawn')
    if focus_jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            for _ in executor.map(_prepare_focus_job, sorted(focus_jobs, key=lambda job: job[2] != HYBRID)):
                pass
    cell_jobs = [
        (split, seed, backbone, regime, arm, progress)
        for backbone in (HYBRID, TMT0) for seed in seeds
        for regime, arms in cases.get(backbone, {}).items() for arm in arms
        if not _cell_path(progress, seed, backbone, regime, arm).exists()
    ]
    if cell_jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            for _ in executor.map(_cell_job, cell_jobs):
                pass


def run_dev(output_dir: Path, workers: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = dev_cases()
    progress = output_dir / '.progress'
    run_matrix('dev', SEEDS['dev'], cases, progress, workers)
    for seed in SEEDS['dev']:
        _assemble('dev', seed, None, cases, progress, output_dir / f'dev-{seed}.json')


def acquire_resume_lock(output_dir: Path, token: str | None = None) -> Path:
    """Exclusive atomic active-execution lock (`.resume.lock`) held by BOTH fresh and resumed held-out runs,
    so no two executions (fresh/resume, resume/resume) can ever share one output_dir. Never leaves a stale
    lock behind if the write or fsync fails."""
    path = output_dir / '.resume.lock'
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        try:
            os.write(fd, json.dumps({'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(),
                                     'run_token': token}).encode('utf-8'))
            os.fsync(fd)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    finally:
        os.close(fd)
    return path


_AT_FDCWD, _RENAME_NOREPLACE = -100, 1


def _renameat2_noreplace(source: Path, destination: Path) -> bool:
    """Linux `renameat2(RENAME_NOREPLACE)`: True if renamed; False if unsupported here (non-Linux, no libc symbol,
    ENOSYS/EINVAL); raises FileExistsError if `destination` exists (even as an empty directory)."""
    if not (os.name == 'posix' and sys.platform.startswith('linux')):
        return False
    try:
        function = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(_AT_FDCWD, os.fsencode(source), _AT_FDCWD, os.fsencode(destination), _RENAME_NOREPLACE) == 0:
        return True
    code = ctypes.get_errno()
    if code in (errno.EEXIST, errno.ENOTEMPTY):
        raise FileExistsError(f'held-out output directory already exists: {destination}')
    if code in (errno.ENOSYS, errno.EINVAL):
        return False
    raise OSError(code, os.strerror(code), str(destination))


def _publish_staging(staging: Path, output_dir: Path) -> None:
    """Atomically move the fully initialized staging directory (lock + started.json) to `output_dir`.

    On Linux `renameat2(RENAME_NOREPLACE)` refuses to replace a concurrently created (even empty) directory;
    where it is unsupported the pre-check plus `os.rename` is the best-effort fallback."""
    if output_dir.exists():
        raise FileExistsError(f'held-out output directory already exists: {output_dir}')
    if not _renameat2_noreplace(staging, output_dir):
        os.rename(str(staging), str(output_dir))


def _holds_token(path: Path, token: str | None) -> bool:
    """True only if `path` is a JSON file carrying THIS invocation's run token (never true for a preexisting file)."""
    if token is None:
        return False
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('run_token') == token
    except (OSError, ValueError, AttributeError):
        return False


def _initialize_fresh_output(output_dir: Path, freeze: str, workers: int, token: str | None = None,
                             state: dict | None = None) -> Path:
    """Create the output directory ATOMICALLY already holding `.resume.lock` and `started.json`.

    The directory is built in a private sibling staging directory and renamed into place, so `output_dir`
    never exists without the active-execution lock (no mkdir -> lock window a concurrent --resume-incomplete
    could slip through). On any caught exception (incl. KeyboardInterrupt): before publication the staging
    directory is removed; after publication only `.resume.lock` is released, leaving the initialized
    directory resumable. SIGKILL / power loss cannot run these handlers."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError(f'held-out output directory already exists: {output_dir}')
    staging = output_dir.with_name(f'.{output_dir.name}.staging-{os.getpid()}')
    staging.mkdir(parents=False, exist_ok=False)
    published = False
    try:
        acquire_resume_lock(staging, token)
        write_json(staging / 'started.json', {'freeze_commit': freeze, 'seeds': list(HELD_OUT_SEEDS), 'workers': workers,
                                              'run_token': token})
        _publish_staging(staging, output_dir)
        published = True
        if state is not None:
            state['published_by_this_call'] = True
    except BaseException:
        # `staging` no longer existing means the rename already happened even if the interrupt landed before
        # `published = True` was set; only then is `output_dir/.resume.lock` ours to release.
        if published or not staging.exists():
            (output_dir / '.resume.lock').unlink(missing_ok=True)
        else:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return output_dir / '.resume.lock'


def run_held_out_once(freeze: str, workers: int, *, resume_incomplete: bool = False,
                      lock_path: Path = HELD_OUT_LOCK, output_dir: Path = HELD_OUT_DIR) -> None:
    """Ownership of every file this call creates is decided by a per-invocation `run_token` written into the
    one-shot lock, `.resume.lock` and `started.json`, never by call-return bookkeeping. A catchable exception or
    `KeyboardInterrupt` at ANY point (even between a function's return and the caller's assignment) therefore
    releases exactly what THIS call created and never a preexisting lock/directory."""
    verify_freeze(freeze, REPOSITORY)
    progress = output_dir / '.progress'
    token = uuid.uuid4().hex
    state = {'published_by_this_call': False}
    if resume_incomplete and not output_dir.is_dir():
        raise FileNotFoundError(f'cannot resume: output directory does not exist: {output_dir}')
    cases = held_out_cases()
    try:
        if resume_incomplete:
            # Active-execution lock first (raises FileExistsError if any other run is active); validate only
            # AFTER holding it (started.json present, complete.json absent), so a concurrent, uninitialized
            # or already-completed directory can never reach run_matrix.
            acquire_resume_lock(output_dir, token)
            verify_resume_lock(lock_path, output_dir, freeze)
        else:
            acquire_held_out_lock(lock_path, freeze, workers, token)  # atomic: a second held-out run is impossible
            # Fresh run: output_dir appears atomically with the lock and started.json already inside it.
            _initialize_fresh_output(output_dir, freeze, workers, token, state)
        try:
            run_matrix('held-out', HELD_OUT_SEEDS, cases, progress, workers)
            for seed in HELD_OUT_SEEDS:
                _assemble('held-out', seed, freeze, cases, progress, output_dir / f'held-out-{seed}.json')
        finally:
            verify_freeze(freeze, REPOSITORY)
        write_json(output_dir / 'complete.json', {'freeze_commit': freeze, 'seeds': list(HELD_OUT_SEEDS)})
    except BaseException:
        # Fresh run: release the one-shot lock only if THIS call created it (token match, so a lock left by another
        # run is never touched, e.g. after FileExistsError) and THIS call did not publish its own run directory
        # (flag or its token in started.json). A concurrently created foreign/empty `output_dir` therefore does
        # not strand the lock; a published run keeps it so --resume-incomplete can recover.
        if not resume_incomplete:
            published = state['published_by_this_call'] or _holds_token(output_dir / 'started.json', token)
            if not published and _holds_token(lock_path, token):
                lock_path.unlink(missing_ok=True)
        raise
    finally:
        if _holds_token(output_dir / '.resume.lock', token):
            (output_dir / '.resume.lock').unlink(missing_ok=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    sweep = modes.add_parser('dev')
    sweep.add_argument('--output-dir', type=Path, required=True)
    sweep.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5, 6), default=3)
    choose = modes.add_parser('select')
    choose.add_argument('raw', type=Path, nargs=len(SEEDS['dev']))
    modes.add_parser('params')
    execute = modes.add_parser('held-out')
    execute.add_argument('--freeze-commit', required=True)
    execute.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5, 6), default=5)
    execute.add_argument('--resume-incomplete', action='store_true')
    summarize = modes.add_parser('report')
    summarize.add_argument('raw', type=Path, nargs=len(HELD_OUT_SEEDS))
    args = parser.parse_args()
    if args.mode == 'dev':
        run_dev(args.output_dir, args.workers)
    elif args.mode == 'params':
        counts = parameter_counts()
        print(json.dumps({**counts, 'gap': abs(counts[HYBRID] - counts[TMT0]) / counts[TMT0]}, indent=2))
    elif args.mode == 'select':
        results = sorted((json.loads(path.read_text(encoding='utf-8')) for path in args.raw), key=lambda r: r['seed'])
        if tuple(r['seed'] for r in results) != SEEDS['dev']:
            parser.error('selection requires exactly the three development seeds (11, 22, 33)')
        print(json.dumps(dev_confirmation(results), indent=2))
    elif args.mode == 'held-out':
        run_held_out_once(args.freeze_commit, args.workers, resume_incomplete=args.resume_incomplete)
    else:
        try:
            report(args.raw)
        except HardConstraintViolation:
            sys.exit(1)


if __name__ == '__main__':
    main()
