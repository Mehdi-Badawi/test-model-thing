#!/usr/bin/env python3
"""Wave 33 Partner (`D#51 x D#52`) CLI: dev, held_out, report, digests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from tmt.runtime.w33_early_kv_stability import (
    ARM_SPECS,
    BACKBONE_EARLY_KV,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    FOCUSED_CELL_PAIRS,
    HELDOUT_COHORT_SHA,
    HELDOUT_SEEDS,
    W33Hyperparams,
    cell_key,
    reject_out_path_overlapping_lock,
    resolve_pinned_lock,
    run_benchmark,
)
from tmt.util.validation import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]

FREEZE_FILES: tuple[str, ...] = (
    'src/tmt/runtime/w33_early_kv_stability.py',
    'scripts/run_w33_early_kv_stability.py',
    'test/runtime/test_w33_early_kv_stability.py',
    'docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md',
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
    lines.append(
        f"Seeds: `{seeds}` (`n = {n}`, `df = {df}`, `cohort_sha = {summary['cohort_sha']}`), "
        f"wall `{payload['wall_sec']:.1f}s`, workers `{payload['workers']}`."
    )
    lines.append('')
    lines.append('### Parameter Parity')
    lines.append('')
    lines.append('| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    min_p = min(summary['param_counts'].values())
    for b in backbones:
        ck = next(k for k in cells if cells[k]['backbone'] == b)
        c = cells[ck]
        p = c['params']
        delta = (p - min_p) / float(min_p) * 100.0
        kv_kb = c['metrics']['kv_bank_mem_bytes']['mean'] / 1024.0
        stack_str = ' + '.join(payload['configs'][b]['block_stack'])
        lines.append(f'| `{b}` | {stack_str} | {c["dim"]} | {p:,} | +{delta:.2f}% | {kv_kb:.2f} KB |')
    lines.append('')
    lines.append(f"Backbone parameter spread: **{summary['param_spread'] * 100:.2f}%** (`<= 2.00%`).")
    lines.append('')
    lines.append('Training-only `LocalCEHead` parameters (discarded at inference; not part of the backbone gate):')
    lines.append('')
    lines.append('| Cell | Backbone params | `LocalCEHead` params | Total training params | Leak steps / checked steps |')
    lines.append('| --- | ---: | ---: | ---: | ---: |')
    for ck, c in cells.items():
        lines.append(
            f"| `{ck}` | {c['params']:,} | {c['train_head_params']:,} | {c['total_train_params']:,} | "
            f"{c['cross_stage_leak_steps']} / {c['cross_stage_checked_steps']} |"
        )
    lines.append('')
    lines.append(
        f"Total training-parameter spread across all cells (backbone + heads): "
        f"**{summary['total_train_param_spread'] * 100:.2f}%** (disclosed, not gated)."
    )
    lines.append('')

    lines.append('### Stage-0 Interventions per Arm')
    lines.append('')
    lines.append('| Backbone | Regime | Partition | Gate warm-up | Explore noise (anneal) | Stage-0 assoc-row mult |')
    lines.append('| --- | --- | :---: | ---: | ---: | ---: |')
    for b in backbones:
        for r in regimes:
            ck = cell_key(b, r)
            if ck not in cells:
                continue
            c = cells[ck]
            part_str = '[' + ','.join(str(x) for x in c['partition']) + ']'
            lines.append(
                f"| `{b}` | `{r}` | `{part_str}` | {c['gate_warm_frac']:.2f} | "
                f"{c['explore_noise']:.2f} ({c['explore_anneal_frac']:.2f}) | {c['s0_assoc_mult']:.1f}x |"
            )
    lines.append('')

    lines.append('### Aggregate Performance, Analytic Stage Memory & Discrete-Event DAG Metrics')
    lines.append('')
    lines.append(
        '| Backbone | Regime | Partition | Cross-Stage Grad | Recall @16 | Recall @48 | Recall @80 | '
        'Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Salience Gap (digit - other) | Peak Stage Mem | '
        'Sim Bubble (c=0/4) | Sim Speedup (c=0/4) | Peak RSS | Train tok/s |'
    )
    lines.append(
        '| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    )
    for b in backbones:
        for r in regimes:
            ck = cell_key(b, r)
            if ck not in cells:
                continue
            c = cells[ck]
            m = c['metrics']
            hit_str = (
                f"{m['bank_hit_span48']['mean']*100:.1f}% / {m['bank_hit_span80']['mean']*100:.1f}%"
                if 'bank_hit_span48' in m else 'n/a'
            )
            gap_str = (
                f"{m['sal_digit_gap']['mean']:+.2f} ± {m['sal_digit_gap']['sd']:.2f}"
                if 'sal_digit_gap' in m else 'n/a'
            )
            part_str = '[' + ','.join(str(x) for x in c['partition']) + ']'
            cg = c.get('cross_stage_grad_max_sq_norm')
            cg_str = 'E2E' if cg is None else f'{cg:.1f}'
            pk_kb = m['stage_mem_peak_bytes']['mean'] / 1024.0
            bub_str = f"{m['sim_sync_bubble_c0']['mean']*100:.1f}% / {m['sim_sync_bubble_c4']['mean']*100:.1f}%"
            spd_str = f"{m['sim_speedup_vs_tau0_c0']['mean']:.2f}x / {m['sim_speedup_vs_tau0_c4']['mean']:.2f}x"
            rss_str = f"{m['peak_rss_mb']['mean']:.1f} MB"
            lines.append(
                f"| `{b}` | `{r}` | `{part_str}` | {cg_str} | "
                f"{_fmt_pct(m['recall_span16']['mean'], m['recall_span16']['sd'])} | "
                f"{_fmt_pct(m['recall_span48']['mean'], m['recall_span48']['sd'])} | "
                f"{_fmt_pct(m['recall_span80']['mean'], m['recall_span80']['sd'])} | "
                f"{_fmt_pct(m['recall_beyond']['mean'], m['recall_beyond']['sd'])} | "
                f"{m['prose_bpb']['mean']:.3f} ± {m['prose_bpb']['sd']:.3f} | "
                f"{hit_str} | {gap_str} | {pk_kb:.1f} KB | {bub_str} | {spd_str} | {rss_str} | "
                f"{m['train_tokens_per_sec']['mean']:,.0f} ± {m['train_tokens_per_sec']['sd']:,.0f} |"
            )
    lines.append('')

    lines.append('### Binding Reliability (beyond-window recall per seed)')
    lines.append('')
    lines.append('| Backbone | Regime | Bound (`>= 90%`) | Collapsed (`<= 30%`) | Middle | Beyond SD |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    for b in backbones:
        for r in regimes:
            ck = cell_key(b, r)
            if ck not in cells:
                continue
            bd = cells[ck]['binding']
            sd = cells[ck]['metrics']['recall_beyond']['sd']
            lines.append(
                f"| `{b}` | `{r}` | {bd['n_bound']}/{bd['n']} | {bd['n_collapsed']}/{bd['n']} | "
                f"{bd['n_middle']}/{bd['n']} | {sd * 100:.2f} pp |"
            )
    lines.append('')

    # Per-seed breakdown for early_stage_kv
    runs_by_cell: dict[str, dict[int, dict[str, Any]]] = {}
    for row in payload['runs']:
        runs_by_cell.setdefault(row['cell'], {})[int(row['seed'])] = row
    early_regimes = [r for r in regimes if cell_key(BACKBONE_EARLY_KV, r) in runs_by_cell]
    if early_regimes:
        lines.append('### Per-Seed Breakdown (`early_stage_kv`: Beyond-Window Recall / Prose BPB)')
        lines.append('')
        hdr = '| Seed | ' + ' | '.join(f'`{r}`' for r in early_regimes) + ' |'
        sep = '| ---: | ' + ' | '.join('---:' for _ in early_regimes) + ' |'
        lines.append(hdr)
        lines.append(sep)
        for s in seeds:
            vals = []
            for r in early_regimes:
                rw = runs_by_cell[cell_key(BACKBONE_EARLY_KV, r)][int(s)]
                vals.append(f"{rw['recall_beyond']*100:.1f}% / {rw['prose_bpb']:.3f}")
            lines.append(f'| `{s}` | ' + ' | '.join(vals) + ' |')
        lines.append('')

    fam_titles = {
        'family_a_stabilization_vs_w32_ref': 'Family A — Stage-0 Stabilization vs Wave 32 Reference `pair_lnh0_k4_2123_tau1`',
        'family_b_gap_to_e2e': 'Family B — Remaining Gap Relative to `early_stage_kv::e2e_k1`',
        'family_c_vs_swa_baseline': 'Family C — `early_stage_kv` Decoupled Arms vs `tmt0x7+swa::local_ce_k4_1124_tau1`',
    }
    report_metrics = ('recall_span16', 'recall_span48', 'recall_span80', 'recall_beyond', 'prose_bpb')

    for fam_key, title in fam_titles.items():
        fam_data = summary['paired_families'].get(fam_key, {})
        if not fam_data:
            continue
        m_size = summary['family_sizes'].get(fam_key, 0)
        lines.append(f'### {title} (`m = {m_size}` per metric)')
        lines.append('')
        lines.append(
            f'| Metric | Contrast | Delta | 95% Paired CI | t (df={df}) | p_raw | p_holm (per-metric) | '
            f'p_holm (pooled) | W/L/T | Sig (per-metric) |'
        )
        lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |')
        for metric in report_metrics:
            rows = fam_data.get(metric, [])
            for r in rows:
                sig = 'YES' if r['holm_significant'] else 'no'
                wlt = f"{r['wins']}/{r['losses']}/{r['ties']}"
                lines.append(
                    f"| `{metric}` | `{r['comparison']}` | {_fmt_diff(metric, r['mean_diff'])} | "
                    f"{_fmt_ci(metric, r['ci95_low'], r['ci95_high'])} | {_fmt_t(r['t_stat'])} | "
                    f"{_fmt_p(r['p_raw'])} | {_fmt_p(r['p_holm'])} | {_fmt_p(r['p_holm_pooled'])} | "
                    f"{wlt} | {sig} |"
                )
        lines.append('')

    return '\n'.join(lines)


def _pin_lock_or_exit(lock: Path) -> Path | None:
    """Return the canonical lock path, or `None` after printing a one-line error (caller exits 2).

    Any resolution failure (non-canonical path, cyclic symlink, embedded NUL, ...) is reported
    without a traceback.
    """

    try:
        return resolve_pinned_lock(lock)
    except (ValidationError, RuntimeError, OSError, ValueError) as exc:
        print(f'error: {exc}', file = sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = 'Wave 33 Partner (D#51 x D#52) benchmark CLI')
    sub = parser.add_subparsers(dest = 'cmd', required = True)

    p_dev = sub.add_parser('dev', help = 'Run dev calibration on DEV_SEEDS only')
    p_dev.add_argument('out', type = Path)
    p_dev.add_argument('--workers', type = int, default = 3)
    p_dev.add_argument(
        '--arms',
        default = None,
        help = 'Comma-separated early_stage_kv regimes to screen (dev only); default: frozen focused matrix.',
    )

    p_ho = sub.add_parser(
        'held_out',
        help = f'Run single O_EXCL-locked held-out on frozen HELDOUT_SEEDS (cohort_sha={HELDOUT_COHORT_SHA})',
    )
    p_ho.add_argument('out', type = Path)
    p_ho.add_argument('--workers', type = int, default = 3)
    p_ho.add_argument(
        '--lock',
        type = Path,
        default = DEFAULT_HELDOUT_LOCK,
        help = 'Must resolve to the canonical O_EXCL lock path (default); anything else exits 2.',
    )

    p_rep = sub.add_parser('report', help = 'Format Markdown tables from a saved JSON payload')
    p_rep.add_argument('json_path', type = Path)

    sub.add_parser('digests', help = 'Print LF-normalized SHA-256 digests of the 4 freeze files')

    args = parser.parse_args(argv)
    if args.cmd == 'digests':
        return cmd_digests()
    if args.cmd == 'dev':
        if args.arms is None:
            pairs = FOCUSED_CELL_PAIRS
        else:
            names = [a.strip() for a in args.arms.split(',') if a.strip()]
            unknown = [a for a in names if a not in ARM_SPECS]
            if unknown:
                print(f'error: unknown arms {unknown}', file = sys.stderr)
                return 2
            pairs = tuple((BACKBONE_EARLY_KV, a) for a in names)
        payload = run_benchmark(
            mode = 'dev',
            seeds = DEV_SEEDS,
            hp = W33Hyperparams(),
            cell_pairs = pairs,
            workers = args.workers,
            out_path = args.out,
            verbose = True,
        )
        print('\n' + format_report_markdown(payload))
        return 0
    if args.cmd == 'held_out':
        # Lock path is strictly pinned to the canonical cohort_sha lock path, checked BEFORE
        # any benchmark work and before touching the lock or output paths.
        lock_path = _pin_lock_or_exit(args.lock)
        if lock_path is None:
            return 2
        try:
            # Output path must not equal / sit inside / contain the lock path (checked before any lock).
            reject_out_path_overlapping_lock(args.out, lock_path)
        except (ValidationError, RuntimeError, OSError, ValueError) as exc:
            print(f'error: {exc}', file = sys.stderr)
            return 2
        payload = run_benchmark(
            mode = 'held_out',
            seeds = HELDOUT_SEEDS,
            hp = W33Hyperparams(),
            cell_pairs = FOCUSED_CELL_PAIRS,
            workers = args.workers,
            lock_path = lock_path,
            out_path = args.out,
            verbose = True,
        )
        print('\n' + format_report_markdown(payload))
        return 0
    if args.cmd == 'report':
        payload = json.loads(args.json_path.read_text(encoding = 'utf-8'))
        print(format_report_markdown(payload))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
