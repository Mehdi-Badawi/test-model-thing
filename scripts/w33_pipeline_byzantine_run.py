"""Launch the Wave 33 dev or single-attempt held-out experiment, or render its report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def publish_json(path, payload):
    from tmt.runtime.w33_pipeline_activation_byzantine import sync_directory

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


def render_report(payload, sha256):
    from tmt.runtime.w33_pipeline_activation_byzantine import BASE, FULL, HELDOUT_OUTPUT, METRICS, UNVERIFIED

    cells = payload['cells']
    rates = payload['summary']['rates']
    contrasts = payload['summary']['contrasts']
    print('# Wave 33 D#51 × D#47 — Byzantine pipeline activation verification\n')
    print(f"Freeze commit `{payload['freeze_sha']}`. Artifact `{HELDOUT_OUTPUT}` (SHA-256 `{sha256}`).")
    workers = payload['workers']
    nice = payload.get('nice')
    niceness = f'nice {nice}' if nice is not None else 'niceness unrecorded in the artifact'
    print(f"Held-out seeds `{tuple(payload['seeds'])}`. {workers} workers, {niceness}, {payload['wall_sec']:.1f} s elapsed. "
          "All paired contrasts use eight seeds and seven degrees of freedom.\n")
    print(f'`held_out` mode requires `HEAD^ == BASE` (freeze commit `{BASE}`). '
          '`report` mode can render the artifact from any commit.\n')

    counters = ('replica_drift', 'replica_checks', 'replica_scalars')
    drift, comparisons, scalars = (sum(row[key] for row in rates) for key in counters)
    steps = sum(cell['train']['steps'] for cell in cells)
    paths = sum(cell['train']['checked_paths'] for cell in cells)
    cross = max(cell['train']['max_abs_cross_grad'] for cell in cells)
    print(f"Every clean decoupled training step passed the receiving-activation gradient check "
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
          f'It excludes training and scoring and measures a local CPU simulation with {workers} concurrent workers.\n')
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
    sys.path.insert(0, str(REPO / 'src'))
    from tmt.runtime import w33_pipeline_activation_byzantine as w33

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dev', 'held_out', 'report'))
    parser.add_argument('output')
    parser.add_argument('--lock', default=str(w33.LOCK))
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    try:
        output = (w33.HELDOUT_OUTPUT if args.mode == 'held_out'
                  else w33.validate_paths(args.mode, args.output, args.lock))
        if args.mode == 'dev' and output.exists():
            raise FileExistsError(f'output already exists at {output}')
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))

    if args.mode == 'report':
        contents = output.read_bytes()
        payload = json.loads(contents)
        if (payload['mode'] != 'held_out' or tuple(payload['seeds']) != w33.HELDOUT_SEEDS
                or payload['workers'] != 4 or not payload['freeze_sha']):
            parser.error('artifact does not match the frozen held-out contract')
        render_report(payload, hashlib.sha256(contents).hexdigest())
        return
    try:
        if args.mode == 'held_out':
            payload = w33.run(args.mode, args.workers, w33.BASE, output=args.output, lock=args.lock)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = w33.run(args.mode, args.workers)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    try:
        publish_json(output, payload)
    except FileExistsError:
        parser.error(f'output already exists at {output}')
    print(f"Published {output} after {payload['wall_sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
