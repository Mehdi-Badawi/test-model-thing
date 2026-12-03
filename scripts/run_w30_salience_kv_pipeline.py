#!/usr/bin/env python3
"""Wave 30 Partner (`D#51 x D#52`) CLI: dev calibration, alignment sweep, held-out, report, digests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from tmt.runtime.w30_salience_kv_pipeline import (
    ALIGN_MODES,
    ALIGN_TARGETS,
    BACKBONE_ORDER,
    BACKBONE_SALIENCE,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    FOCUSED_CELL_PAIRS,
    HELDOUT_SEEDS,
    REGIME_ORDER,
    W30Hyperparams,
    cell_key,
    run_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

FREEZE_FILES: tuple[str, ...] = (
    'src/tmt/runtime/w30_salience_kv_pipeline.py',
    'scripts/run_w30_salience_kv_pipeline.py',
    'test/runtime/test_w30_salience_kv_pipeline.py',
    'docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md',
)


def lf_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(raw).hexdigest()


def cmd_digests() -> int:
    for rel in FREEZE_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            print(f'MISSING  {rel}', file = sys.stderr)
            return 1
        print(f'{lf_sha256(p)}  {rel}')
    return 0


def _fmt_pct(val: float, sd: float | None = None) -> str:
    if sd is None:
        return f'{val * 100:.2f}%'
    return f'{val * 100:.2f} ± {sd * 100:.2f}%'


def _fmt_diff(metric: str, val: float) -> str:
    if metric.startswith('recall_'):
        return f'{val * 100:+.2f} pp'
    if metric == 'prose_bpb':
        return f'{val:+.4f}'
    return f'{val:+.1f}'


def _fmt_ci(metric: str, lo: float, hi: float) -> str:
    if metric.startswith('recall_'):
        return f'[{lo * 100:+.2f}, {hi * 100:+.2f}]'
    if metric == 'prose_bpb':
        return f'[{lo:+.4f}, {hi:+.4f}]'
    return f'[{lo:+.1f}, {hi:+.1f}]'


def _fmt_t(t_val: Any) -> str:
    if isinstance(t_val, str):
        return t_val
    return f'{float(t_val):+.2f}'


def _fmt_p(p_val: float) -> str:
    if p_val < 0.00001:
        return '<0.00001'
    return f'{p_val:.5f}'


def format_report_markdown(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    cells = summary['cells']
    backbones = summary['backbones']
    regimes = summary['regimes']
    seeds = summary['seeds']
    n = len(seeds)
    df = max(1, n - 1)

    lines: list[str] = []
    lines.append(f"Seeds: `{seeds}` (`n = {n}`, `df = {df}`), wall `{payload['wall_sec']:.1f}s`, workers `{payload['workers']}`.")
    lines.append('')
    lines.append('### Parameter Parity')
    lines.append('')
    lines.append('| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    min_p = min(summary['param_counts'].values())
    for b in backbones:
        ck = cell_key(b, regimes[0])
        c = cells[ck]
        p = c['params']
        delta = (p - min_p) / float(min_p) * 100.0
        kv_kb = c['metrics']['kv_bank_mem_bytes']['mean'] / 1024.0
        stack_str = ' + '.join(payload['configs'][b]['block_stack'])
        lines.append(f'| `{b}` | {stack_str} | {c["dim"]} | {p:,} | +{delta:.2f}% | {kv_kb:.2f} KB |')
    lines.append('')
    lines.append(f"Parameter spread: **{summary['param_spread'] * 100:.2f}%** (`<= 2.00%`).")
    lines.append('')

    lines.append('### Aggregate Performance, Stage Memory & Simulated Pipeline Metrics')
    lines.append('')
    lines.append(
        '| Backbone | Regime | Partition | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | '
        'Prose BPB | Bank Hit @48/80 | Peak Stage Mem | Sim Bubble (c=0/4) | Sim Speedup (c=0/4) | Train tok/s |'
    )
    lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for b in backbones:
        for r in regimes:
            ck = cell_key(b, r)
            if ck not in cells:
                continue
            c = cells[ck]
            m = c['metrics']
            part = str(c['partition']).replace(' ', '')
            hit_str = (
                f"{m['bank_hit_span48']['mean']*100:.1f}% / {m['bank_hit_span80']['mean']*100:.1f}%"
                if 'bank_hit_span48' in m else 'n/a'
            )
            mem_kb = m['stage_mem_peak_bytes']['mean'] / 1024.0
            bub_str = f"{m['sim_sync_bubble_c0']['mean']*100:.1f}% / {m['sim_sync_bubble_c4']['mean']*100:.1f}%"
            spd_str = f"{m['sim_speedup_vs_tau0_c0']['mean']:.2f}x / {m['sim_speedup_vs_tau0_c4']['mean']:.2f}x"
            lines.append(
                f"| `{b}` | `{r}` | `{part}` | "
                f"{_fmt_pct(m['recall_span16']['mean'], m['recall_span16']['sd'])} | "
                f"{_fmt_pct(m['recall_span48']['mean'], m['recall_span48']['sd'])} | "
                f"{_fmt_pct(m['recall_span80']['mean'], m['recall_span80']['sd'])} | "
                f"{_fmt_pct(m['recall_beyond']['mean'], m['recall_beyond']['sd'])} | "
                f"{m['prose_bpb']['mean']:.3f} ± {m['prose_bpb']['sd']:.3f} | "
                f"{hit_str} | {mem_kb:.1f} KB | {bub_str} | {spd_str} | "
                f"{m['train_tokens_per_sec']['mean']:,.0f} ± {m['train_tokens_per_sec']['sd']:,.0f} |"
            )
    lines.append('')

    fam_titles = {
        'family_a_vs_e2e': 'Family A — Decoupled Regimes vs `e2e_k1` Baseline (Within Backbone)',
        'family_b_salience_vs_swa': 'Family B — Rear `SalienceKVSWABlock` Upgrade (`tmt0x6+swa_rear_salience_kv - tmt0x7+swa`)',
        'family_c_objectives': 'Family C — Decoupled Objectives (`align`, `local_ce`, `diffusion`) at Matched Partition',
        'family_d_partitions': 'Family D — Partition Scaling (`K=4 [1,1,2,4] - K=2 [3,5]`)',
    }
    report_metrics = ('recall_span16', 'recall_span48', 'recall_span80', 'recall_beyond', 'prose_bpb')

    for fam_key, title in fam_titles.items():
        fam_data = summary['paired_families'].get(fam_key, {})
        if not fam_data:
            continue
        lines.append(f'### {title}')
        lines.append('')
        lines.append(f'| Metric | Contrast | Mean Diff | 95% Paired CI | `t_{df}` | `p_raw` | `p_holm` | Sig | W/L/T |')
        lines.append('| --- | --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |')
        for metric in report_metrics:
            for row in fam_data.get(metric, []):
                sig = '**Yes**' if row['holm_significant'] else 'No'
                wlt = f"{row['wins']}/{row['losses']}/{row['ties']}"
                lines.append(
                    f"| `{metric}` | `{row['comparison']}` | {_fmt_diff(metric, row['mean_diff'])} | "
                    f"{_fmt_ci(metric, row['ci95_low'], row['ci95_high'])} | {_fmt_t(row['t_stat'])} | "
                    f"{_fmt_p(row['p_raw'])} | {_fmt_p(row['p_holm'])} | {sig} | {wlt} |"
                )
        lines.append('')

    return '\n'.join(lines)


def cmd_dev_sweep(args: argparse.Namespace) -> int:
    """Dev-only sweep for `local_ce_boundary_align` strictly on DEV_SEEDS = (11, 22, 33)."""

    candidates = [
        ('cosine', 'next_stage', 0.05),
        ('cosine', 'next_stage', 0.15),
        ('cosine', 'next_stage', 0.30),
        ('norm_mse', 'next_stage', 0.10),
        ('cosine', 'enc', 0.10),
        ('cosine', 'both', 0.15),
    ]
    base_hp = W30Hyperparams(updates = args.updates, batch_mult = args.batch_mult)
    base_out = run_benchmark(
        mode = 'dev',
        seeds = DEV_SEEDS,
        hp = base_hp,
        backbones = (BACKBONE_SALIENCE,),
        regimes = ('local_ce_k4_1124_tau1',),
        workers = args.workers,
        verbose = True,
    )
    c_ce = base_out['summary']['cells'][cell_key(BACKBONE_SALIENCE, 'local_ce_k4_1124_tau1')]['metrics']
    print(
        f"[baseline local_ce_k4_1124_tau1] r16={c_ce['recall_span16']['mean']*100:5.1f}% "
        f"beyond={c_ce['recall_beyond']['mean']*100:5.1f}% bpb={c_ce['prose_bpb']['mean']:.3f} "
        f"wall={base_out['wall_sec']:.1f}s",
        flush = True,
    )

    results: list[dict[str, Any]] = []
    for mode, target, weight in candidates:
        hp = W30Hyperparams(
            updates = args.updates,
            batch_mult = args.batch_mult,
            align_mode = mode,
            align_target = target,
            align_weight = weight,
        )
        out = run_benchmark(
            mode = 'dev',
            seeds = DEV_SEEDS,
            hp = hp,
            backbones = (BACKBONE_SALIENCE,),
            regimes = ('align_k4_1124_tau1',),
            workers = args.workers,
            verbose = False,
        )
        cells = out['summary']['cells']
        c_al = cells[cell_key(BACKBONE_SALIENCE, 'align_k4_1124_tau1')]['metrics']
        rec = {
            'align_mode': mode,
            'align_target': target,
            'align_weight': weight,
            'ce_r16': c_ce['recall_span16']['mean'],
            'ce_beyond': c_ce['recall_beyond']['mean'],
            'ce_bpb': c_ce['prose_bpb']['mean'],
            'al_r16': c_al['recall_span16']['mean'],
            'al_beyond': c_al['recall_beyond']['mean'],
            'al_bpb': c_al['prose_bpb']['mean'],
            'delta_r16': c_al['recall_span16']['mean'] - c_ce['recall_span16']['mean'],
            'delta_beyond': c_al['recall_beyond']['mean'] - c_ce['recall_beyond']['mean'],
            'delta_bpb': c_al['prose_bpb']['mean'] - c_ce['prose_bpb']['mean'],
            'wall_sec': out['wall_sec'],
        }
        results.append(rec)
        print(
            f"[sweep mode={mode:8s} tgt={target:10s} w={weight:.2f}] "
            f"r16={rec['al_r16']*100:5.1f}% ({rec['delta_r16']*100:+5.1f}pp) "
            f"beyond={rec['al_beyond']*100:5.1f}% ({rec['delta_beyond']*100:+5.1f}pp) "
            f"bpb={rec['al_bpb']:.3f} ({rec['delta_bpb']:+.3f}) wall={rec['wall_sec']:.1f}s",
            flush = True,
        )

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents = True, exist_ok = True)
        p.write_text(json.dumps({'dev_seeds': list(DEV_SEEDS), 'candidates': results}, indent = 2) + '\n', encoding = 'utf-8')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = 'Wave 30 Partner (D#51 x D#52) benchmark CLI')
    sub = parser.add_subparsers(dest = 'cmd', required = True)

    p_dev = sub.add_parser('dev', help = 'Run dev calibration on DEV_SEEDS = (11, 22, 33)')
    p_dev.add_argument('output', type = Path, nargs = '?', default = Path('runs/dev_w30_salience_kv_pipeline.json'))
    p_dev.add_argument('--workers', type = int, default = 3)
    p_dev.add_argument('--updates', type = int, default = W30Hyperparams().updates)
    p_dev.add_argument('--batch-mult', type = int, default = W30Hyperparams().batch_mult)
    p_dev.add_argument('--align-mode', choices = ALIGN_MODES, default = W30Hyperparams().align_mode)
    p_dev.add_argument('--align-target', choices = ALIGN_TARGETS, default = W30Hyperparams().align_target)
    p_dev.add_argument('--align-weight', type = float, default = W30Hyperparams().align_weight)
    p_dev.add_argument('--regimes', nargs = '+', default = None)

    p_sw = sub.add_parser('dev_sweep', help = 'Sweep boundary alignment hyperparameters strictly on DEV_SEEDS')
    p_sw.add_argument('output', type = Path, nargs = '?', default = Path('runs/dev_sweep_w30_align.json'))
    p_sw.add_argument('--workers', type = int, default = 3)
    p_sw.add_argument('--updates', type = int, default = W30Hyperparams().updates)
    p_sw.add_argument('--batch-mult', type = int, default = W30Hyperparams().batch_mult)

    p_ho = sub.add_parser('held_out', help = 'Run frozen single-attempt held-out benchmark behind O_EXCL lock')
    p_ho.add_argument('output', type = Path, nargs = '?', default = Path('runs/held_out_w30_salience_kv_pipeline.json'))
    p_ho.add_argument('--lock', type = Path, default = DEFAULT_HELDOUT_LOCK)
    p_ho.add_argument('--workers', type = int, default = 3)

    p_rep = sub.add_parser('report', help = 'Format markdown report tables from a saved JSON result')
    p_rep.add_argument('input', type = Path)

    sub.add_parser('digests', help = 'Print LF-normalized SHA-256 digests of the freeze files')

    args = parser.parse_args(argv)

    if args.cmd == 'digests':
        return cmd_digests()

    if args.cmd == 'report':
        payload = json.loads(args.input.read_text(encoding = 'utf-8'))
        print(format_report_markdown(payload))
        return 0

    if args.cmd == 'dev_sweep':
        return cmd_dev_sweep(args)

    if args.cmd == 'dev':
        hp = replace(
            W30Hyperparams(),
            updates = args.updates,
            batch_mult = args.batch_mult,
            align_mode = args.align_mode,
            align_target = args.align_target,
            align_weight = args.align_weight,
        )
        payload = run_benchmark(
            mode = 'dev',
            seeds = DEV_SEEDS,
            hp = hp,
            cell_pairs = (
                tuple((b, r) for b in BACKBONE_ORDER for r in args.regimes)
                if args.regimes else FOCUSED_CELL_PAIRS
            ),
            workers = args.workers,
            output_path = args.output,
            verbose = True,
        )
        print(f"\nDev wall: {payload['wall_sec']:.1f}s -> {args.output}", flush = True)
        return 0

    if args.cmd == 'held_out':
        # Frozen hyperparameters & focused 12-cell matrix — no tuning flags accepted in held_out mode
        workers = max(1, min(3, int(args.workers)))
        payload = run_benchmark(
            mode = 'held_out',
            seeds = HELDOUT_SEEDS,
            hp = W30Hyperparams(),
            cell_pairs = FOCUSED_CELL_PAIRS,
            workers = workers,
            output_path = args.output,
            lock_path = args.lock,
            verbose = True,
        )
        print(f"\nHeld-out wall: {payload['wall_sec']:.1f}s -> {args.output}", flush = True)
        return 0

    return 2


if __name__ == '__main__':
    raise SystemExit(main())
