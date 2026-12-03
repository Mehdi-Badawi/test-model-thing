"""Launch the Wave 33 dev or single-attempt held-out experiment, or render its report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path('/var/tmp/tmt-w33-d51-d47-pipe-byz')
LOCK = ROOT / 'held_out.lock'
HELDOUT_OUTPUT = ROOT / 'held_out.json'
REPO = Path(__file__).resolve().parents[1]
BASE = 'b9549cd49bd87ff2850cc1c600eae8c29b3dd07d'
FREEZE_FILES = {
    'src/tmt/runtime/w33_pipeline_activation_byzantine.py',
    'scripts/w33_pipeline_byzantine_run.py',
    'test/runtime/test_w33_pipeline_byzantine.py',
    'docs/w33-d51-d47-pipeline-activation-byzantine-prereg.md',
}


def validate_paths(mode, raw_output, raw_lock):
    lock = Path(raw_lock).resolve()
    if raw_lock != str(LOCK) or lock != LOCK or LOCK.is_symlink():
        raise ValueError(f'--lock must be the canonical path {LOCK}')
    output = Path(raw_output)
    resolved = output.resolve()
    if output != resolved or resolved.parent != ROOT or output.is_symlink() or output.suffix != '.json':
        raise ValueError(f'output must be a canonical JSON path directly inside {ROOT}')
    if (mode in ('held_out', 'report')) != (output == HELDOUT_OUTPUT):
        raise ValueError(f'{HELDOUT_OUTPUT} is reserved for held_out and report')
    return output


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire_lock(seeds, freeze_sha):
    fd = os.open(LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'created_unix': time.time(), 'seeds': seeds, 'freeze_sha': freeze_sha}, handle)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    sync_directory(LOCK.parent)


def publish_json(path, payload):
    # Same filesystem. A racing destination wins, and readers see a whole file.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
            os.link(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink()


def _git(*args):
    proc = subprocess.run(
        ['git', '-c', 'core.autocrlf=true', '-c', 'core.filemode=false', *args],
        cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if proc.returncode:
        raise ValueError(f'cannot verify freeze with git {args[0]}: {proc.stderr.strip()}')
    return proc.stdout.strip()


def frozen_head():
    sha, parent = _git('rev-list', '--parents', '-n', '1', 'HEAD').split()
    changes = set(_git('diff', '--name-status', BASE, sha).splitlines())
    if parent != BASE or changes != {f'A\t{path}' for path in FREEZE_FILES} or _git('status', '--porcelain'):
        raise ValueError('held_out requires a clean checkout of the four-file additive freeze on the pinned base')
    return sha


def render_report(payload, sha256):
    from tmt.runtime.w33_pipeline_activation_byzantine import FULL, METRICS, UNVERIFIED

    cells = payload['cells']
    rates = payload['summary']['rates']
    contrasts = payload['summary']['contrasts']
    print('# Wave 33 D#51 × D#47 — Byzantine pipeline activation verification\n')
    print(f"Freeze commit `{payload['freeze_sha']}`. Artifact `{HELDOUT_OUTPUT}` (SHA-256 `{sha256}`).")
    print(f"Held-out seeds `{tuple(payload['seeds'])}`. Four workers, nice 10, {payload['wall_sec']:.1f} s elapsed. "
          "All paired contrasts use eight seeds and seven degrees of freedom.\n")

    counters = ('replica_drift', 'replica_checks', 'replica_scalars')
    drift, comparisons, scalars = (sum(row[key] for row in rates) for key in counters)
    steps = sum(cell['train']['steps'] for cell in cells)
    paths = sum(cell['train']['checked_paths'] for cell in cells)
    cross = max(cell['train']['max_abs_cross_grad'] for cell in cells)
    print(f"Every clean decoupled training step passed the backward isolation check "
          f"({steps:,}/{steps:,} steps, {paths:,} receiving paths, max absolute gradient `{cross:.1f}`). "
          f"Independent replica output differed in **{drift}/{comparisons:,}** audited honest transfers "
          f"({scalars:,} fixed-point scalars). Separate clean full-reexecution arms covered every stage and batch.\n")

    print('## Parameters and analytic verification count\n')
    print(f"Backbone spread **{payload['backbone_spread']:.2%}** (ceiling 2.00%). "
          f"Spread across the total of all three training-only `LocalCEHead` instances "
          f"**{payload['head_spread']:.2%}**. Total training parameter spread including the heads "
          f"**{payload['trainable_spread']:.2%}**. Spread uses (max − min) / min.\n")
    print('| Cell | Width | Backbone parameters | Three local heads | Total trainable | Mean analytic constraints per transfer at boundary 1 / 2 / 3 |')
    print('|---|---:|---:|---:|---:|---|')
    for name in sorted({cell['cell'] for cell in cells}):
        group = [cell for cell in cells if cell['cell'] == name]
        example = group[0]
        backbone_params = example['backbone_params']
        heads = example['train']['local_ce_params']
        numerators = zip(*(cell['arms']['clean'][FULL]['stage_constraint_totals'] for cell in group), strict=True)
        counts = ' / '.join(f"{sum(values) / sum(cell['eval_microbatches'] for cell in group):,.0f}"
                            for values in numerators)
        print(f"| {name} | {example['dim']} | {backbone_params:,} | {heads:,} | {backbone_params + heads:,} | {counts} |")
    print('\nCounts apply to a hypothetical forward TMT0 scan arithmetic model for the three transmitting stages. '
          'They exclude hashing, local heads, final-stage decoding, derivative gates and proof-system costs. '
          'No real ZK circuit, prover, proof or succinct verifier was built.\n')

    print('## Detection, downstream quality and measured overhead\n')
    print('Intervals are 99% Wilson over transfer counts, nominal under the binomial model. '
          'Messages share trained checkpoints and spot-check coins are nested across rates. '
          'False rejections count honest messages, including honest stages in attacked chains. '
          'Wall ratios are means of per-seed timed forward-pass ratios against the same attack under '
          '`unverified_chain`. Timing includes serialization, sender attack computation and receiver recovery. '
          'It excludes training and scoring and measures a local CPU simulation with four concurrent workers.\n')
    print('Each metric is the seed mean. Parentheses show the change from the matching clean seed mean '
          'in bits per byte or percentage points. Recall columns use spans 16, 48 and 80.\n')
    for name in sorted({row['cell'] for row in rates}):
        print(f'### {name}\n')
        print('| Attack | Verification | Detected / attempted (rate, 99% CI) | False / honest | Wall ratio | Prose BPB (Δ) | Recall @16 (Δ pp) | Recall @48 (Δ pp) | Recall @80 (Δ pp) |')
        print('|---|---|---|---|---:|---:|---:|---:|---:|')
        clean = next(row['metrics'] for row in rates if row['cell'] == name and row['attack'] == 'clean'
                     and row['mechanism'] == UNVERIFIED)
        for row in (entry for entry in rates if entry['cell'] == name):
            detection = '—'
            if row['attacked']:
                lo, hi = row['wilson99']
                detection = (f"{row['detected']}/{row['attacked']} ({row['detected'] / row['attacked']:.1%}, "
                             f'{lo:.1%}–{hi:.1%})')
            metrics = []
            for metric in METRICS:
                value = row['metrics'][metric]
                delta = value - clean[metric]
                metrics.append(f'{value:.3f} ({delta:+.3f})' if metric == 'prose_bpb'
                               else f'{value:.1%} ({100 * delta:+.1f})')
            print(f"| {row['attack']} | {row['mechanism']} | {detection} | "
                  f"{row['false_rejections']}/{row['honest']} | {row['wall_ratio']:.2f}× | " + ' | '.join(metrics) + ' |')
        print()

    print('## Paired contrasts\n')
    print('Unverified rows compare the attacked chain against its clean control. All other rows compare the '
          'verified chain against the unverified chain under the same attack. A lower BPB or higher recall is better. '
          'Confidence intervals are unadjusted 95% paired t intervals. Holm adjusts across 96 contrasts per metric '
          'and 384 pooled contrasts across all four metrics. Recall differences use percentage points.\n')
    for name in sorted({row['cell'] for row in contrasts}):
        print(f'### {name}\n')
        print('| Attack | Verification | Metric | Paired Δ [95% CI] | Raw p | Per-metric Holm p | Pooled family Holm p |')
        print('|---|---|---|---:|---:|---:|---:|')
        for row in (entry for entry in contrasts if entry['cell'] == name):
            scale = 1 if row['metric'] == 'prose_bpb' else 100
            print(f"| {row['attack']} | {row['mechanism']} | {row['metric']} | "
                  f"{row['mean_diff'] * scale:+.3f} [{row['ci95_low'] * scale:+.3f}, {row['ci95_high'] * scale:+.3f}] | "
                  f"{row['p_raw']:.4g} | {row['p_holm_metric']:.4g} | {row['p_holm_pooled']:.4g} |")
        print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dev', 'held_out', 'report'))
    parser.add_argument('output')
    parser.add_argument('--lock', default=str(LOCK))
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    try:
        output = validate_paths(args.mode, args.output, args.lock)
        if args.mode != 'report' and output.exists():
            raise FileExistsError(f'output already exists at {output}')
        if args.mode == 'held_out' and (args.workers != 4 or os.nice(0) < 10):
            raise ValueError('held_out requires --workers 4 and nice -n 10')
        freeze_sha = frozen_head() if args.mode == 'held_out' else None
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))

    sys.path.insert(0, str(REPO / 'src'))
    from tmt.runtime.w33_pipeline_activation_byzantine import HELDOUT_SEEDS, run

    if args.mode == 'report':
        contents = output.read_bytes()
        payload = json.loads(contents)
        if (payload['mode'] != 'held_out' or tuple(payload['seeds']) != HELDOUT_SEEDS
                or payload['workers'] != 4 or not payload['freeze_sha']):
            parser.error('artifact does not match the frozen held-out contract')
        render_report(payload, hashlib.sha256(contents).hexdigest())
        return
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        if args.mode == 'held_out':
            acquire_lock(HELDOUT_SEEDS, freeze_sha)
    except OSError as exc:
        parser.error(str(exc))
    payload = run(args.mode, args.workers, freeze_sha)
    publish_json(output, payload)
    print(f"Published {output} after {payload['wall_sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
