"""Render Wave 30 benchmark JSON artifacts as markdown tables.

Usage: python scripts/w30_report.py <runs/artifact.json> [--per-seed]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KS = (4, 8, 16, 24)

def pct(x: float) -> str: return f'{x * 100:.1f}'

def ms(stat: dict, scale: float = 1.0, fmt: str = '{:.2f}') -> str:
    return (fmt + ' ± ' + fmt).format(stat['mean'] * scale, stat['sd'] * scale)

def cond_acc(d: dict, name: str, count_name: str) -> str:
    """Accuracy conditional on a bank hit / miss with its conditioning-set size (`correct/n`); `n/a` when no seed has such a probe."""

    kind = 'misses' if 'miss' in name else 'hits'
    entry, counts = d[name], d.get(count_name, {}).get('values')
    if entry['mean'] is None or (counts is not None and round(sum(counts)) == 0): return f'n/a (0 {kind})'  # undefined, never `0.0%`, for an empty conditioning set
    if counts is None: return f"{pct(entry['mean'])}%"
    correct = round(sum(v * n for v, n in zip(entry['values'], counts) if v is not None))
    return f"{pct(entry['mean'])}% ({correct}/{round(sum(counts))} {kind})"

def signed(x: float, fmt: str) -> str: return ('+' if x >= 0 else '−') + fmt.format(abs(x))

def p_text(p: float) -> str: return '<0.00001' if p < 1e-5 else f'{p:.5f}'

def short(arm: str) -> str: return arm.replace('tmt0_multiscalex3+', '')

HOLM_NOTE = ('*`95% Paired CI` is the unadjusted per-comparison interval; multiplicity is controlled only by the monotone step-down `p_holm`, '
             'so an interval may exclude 0 while `p_holm` ≥ 0.05 (no rank-local Holm-adjusted interval is reported).*')

def holm_table(rows: list[dict], scale: float, unit: str, fmt: str) -> list[str]:
    out = [
        f'| Comparison | Mean Diff ({unit}) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |',
        '| --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |',
    ]
    for r in sorted(rows, key = lambda r: r['p_raw']):
        t = r['t_stat'] if isinstance(r['t_stat'], str) else f"{r['t_stat']:+.3f}"
        out.append(
            f"| `{short(r['arm_a'])} − {short(r['arm_b'])}` | {signed(r['mean_diff'] * scale, fmt)} "
            f"| [{signed(r['ci95_low'] * scale, fmt)}, {signed(r['ci95_high'] * scale, fmt)}] "
            f"| {t} | {p_text(r['p_raw'])} | {p_text(r['p_holm'])} | {'Yes' if r['holm_significant'] else 'No'} "
            f"| {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return [*out, '', HOLM_NOTE]

def capacity_tables(criterion: dict) -> list[str]:
    cap = criterion['capacity']
    first = next(iter(cap.values()))
    arms = [a for a, v in first.items() if isinstance(v, dict)]  # salience / overwrite entries carry class and contrasts
    plain = [a for a, v in first.items() if a != 'bank_reference' and not isinstance(v, dict)]  # dense / stride means
    out = ['#### Capacity: mean beyond-window recall (@48/80/128) by number of bindings `K` (slots `M = 16`); reference = bank-only capacity line (not a hard ceiling)', '',
           '| K | reference | ' + ' | '.join(f'`{short(a)}`' for a in (*arms, *plain)) + ' |', '| --- | ---: ' + '| ---: ' * (len(arms) + len(plain)) + '|']
    for name, entry in cap.items():
        cells = [f"{pct(entry[a]['beyond_mean'])}% ({entry[a]['class']}, {entry[a]['of_reference'] * 100:.0f}% of ref)" for a in arms] + [f'{pct(entry[a])}%' for a in plain]
        out.append(f"| {name[1:]} | {pct(entry['bank_reference'])}% | " + ' | '.join(cells) + ' |')
    out += ['', '| K | arm | in-window @16 | Δ vs dense (pp) | p_holm | Δ vs stride (pp) | p_holm |', '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name, entry in cap.items():
        for a in arms:
            e = entry[a]
            out.append(f"| {name[1:]} | `{short(a)}` | {pct(e['in_window_mean'])}% | {signed(e['diff_vs_dense'] * 100, '{:.1f}')} | {p_text(e['p_holm_vs_dense'])} "
                       f"| {signed(e['diff_vs_stride'] * 100, '{:.1f}')} | {p_text(e['p_holm_vs_stride'])} |")
    return [*out, '']

def criterion_table(criterion: dict | None) -> list[str]:
    if criterion is None: return ['Criterion not evaluated (not all four arms were run).', '']

    names = {
        'latest_beats_salience_holm': 'latest recall beats `salience_kv` (Holm p<0.05)',
        'obsolete_below_salience_holm': 'obsolete intrusion below `salience_kv` (Holm p<0.05)',
        'latest_beats_dense_and_stride_holm': 'latest recall beats dense SWA and stride (Holm p<0.05)',
        'no_collateral_damage': 'unrevised recall ≥ `salience_kv` − 5 pp',
        'no_capacity_regression': 'beyond recall at K=4,8,16 ≥ `salience_kv` − 5 pp',
        'bpb_not_collapsed': 'prose BPB ≤ dense SWA + 0.10',
    }
    ov = criterion['overwrite']
    out = ['| Clause | `salience_kv_overwrite` |', '| --- | :---: |']
    for key, label in names.items(): out.append(f"| {label} | {'PASS' if ov['checks'][key] else 'FAIL'} |")
    out.append(f"| **all clauses** | **{'PASS' if ov['passes'] else 'FAIL'}** |")
    out += ['', f"**`overwrite_wins`: {'YES' if criterion['overwrite_wins'] else 'NO'}**", '']
    return out

def render(payload: dict, per_seed: bool) -> str:
    summary, hp = payload['summary'], payload['hyperparams']
    arms = summary['arms']
    spans = hp['eval_spans']
    lines: list[str] = []

    lo = min(summary['param_counts'].values())
    lines += ['#### Parameter parity', '', '| Arm | Block stack | dim | Params | Delta vs min |', '| --- | --- | ---: | ---: | ---: |']
    for arm, info in arms.items():
        lines.append(f"| `{arm}` | {' + '.join(info['block_stack'])} | {info['dim']} | {info['param_count']:,} | {signed((info['param_count'] - lo) / lo * 100, '{:.2f}')}% |")
    lines += [
        '', f"Parameter spread: **{summary['param_spread'] * 100:.2f}%**; seeds {payload['seeds']}; wall {payload['wall_sec']:.1f}s; workers {payload['workers']}; "
        f"overwrite threshold `τ = {hp['kv_ow_milli'] / 1000:.3f}`; updates {hp['updates']}; lr {hp['lr']}; Holm family size m = {summary['holm_family_size']}.", '',
    ]

    lines += ['#### Aggregate 4-choice recall by `K` and span (mean ± SD over seeds; chance 25%)', '',
              '| Arm | K | ' + ' | '.join(f'@{s}' for s in spans) + ' | beyond | in-window |', '| --- | ---: ' + '| ---: ' * (len(spans) + 2) + '|']
    for arm, info in arms.items():
        m = info['metrics']
        for k in KS:
            cells = ' | '.join(ms(m[f'recall_K{k}_span{s}'], 100, '{:.1f}') + '%' for s in spans)
            lines.append(f"| `{short(arm)}` | {k} | {cells} | {ms(m[f'recall_K{k}_beyond'], 100, '{:.1f}')}% | {ms(m[f'recall_K{k}_inwin'], 100, '{:.1f}')}% |")
    lines.append('')

    lines += ['#### Revision (K = 8, R = 4 re-defined): latest-value recall vs obsolete-value intrusion (chance 25% each)', '',
              '| Arm | ' + ' | '.join(f'latest @{s}' for s in spans) + ' | latest beyond | obsolete beyond | unrevised beyond |', '| --- ' + '| ---: ' * (len(spans) + 3) + '|']
    for arm, info in arms.items():
        m = info['metrics']
        cells = ' | '.join(ms(m[f'rev_latest_span{s}'], 100, '{:.1f}') + '%' for s in spans)
        lines.append(f"| `{short(arm)}` | {cells} | {ms(m['rev_latest_beyond'], 100, '{:.1f}')}% | {ms(m['rev_obsolete_beyond'], 100, '{:.1f}')}% | {ms(m['unrev_beyond'], 100, '{:.1f}')}% |")
    lines.append('')

    lines += ['#### Throughput and BPB (mean ± SD)', '', '| Arm | Prose BPB | Train tok/s | Streaming eval tok/s | Batched probe tok/s |', '| --- | ---: | ---: | ---: | ---: |']
    for arm, info in arms.items():
        m = info['metrics']
        lines.append(f"| `{short(arm)}` | {ms(m['prose_bpb'], 1, '{:.3f}')} | {ms(m['train_tokens_per_sec'], 1, '{:,.0f}')} | {ms(m['eval_tokens_per_sec'], 1, '{:,.0f}')} | {ms(m['probe_tokens_per_sec'], 1, '{:,.0f}')} |")
    lines.append('')

    diag_arms = {arm: info['diagnostics'] for arm, info in arms.items() if info.get('diagnostics')}
    if diag_arms:
        lines += ['#### Bank diagnostics (mean over seeds; value token / definition neighbourhood in the bank at the answer position; accuracy given hit / miss, averaged only over seeds with ≥ 1 such probe; `correct/n` pooled over seeds)', '',
                  '| Arm | K | span | value in bank | neighbourhood in bank | acc given hit | acc given miss |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for arm, d in diag_arms.items():
            for k in KS:
                for s in (s for s in spans if s in (48, 128)):
                    if f'bank_hit_value_K{k}_span{s}' not in d: continue
                    lines.append(f"| `{short(arm)}` | {k} | {s} | {pct(d[f'bank_hit_value_K{k}_span{s}']['mean'])}% | {pct(d[f'bank_hit_any3_K{k}_span{s}']['mean'])}% "
                                 f"| {cond_acc(d, f'acc_given_hit_K{k}_span{s}', f'n_hit_K{k}_span{s}')} | {cond_acc(d, f'acc_given_miss_K{k}_span{s}', f'n_miss_K{k}_span{s}')} |")
        lines += ['', '#### Overwrite diagnostics, revision cells beyond the window (mean over seeds)', '',
                  '| Arm | latest in bank | obsolete still in bank | clean overwrite (latest ∧ ¬obsolete) |', '| --- | ---: | ---: | ---: |']
        for arm, d in diag_arms.items():
            if 'rev_new_in_bank_beyond' in d:
                lines.append(f"| `{short(arm)}` | {pct(d['rev_new_in_bank_beyond']['mean'])}% | {pct(d['rev_old_in_bank_beyond']['mean'])}% | {pct(d['rev_overwrite_hit_beyond']['mean'])}% |")
        lines.append('')

    if summary.get('criterion'):
        lines += ['#### Capacity verdicts', '', *capacity_tables(summary['criterion']), '#### Preregistered overwrite criterion', '', *criterion_table(summary['criterion'])]

    for metric, rows in summary.get('vs_chance_holm', {}).items():
        lines += [f'#### `{metric}` vs 25% chance floor (df={rows[0]["df"]}, Holm over {len(rows)} arms)', '', *holm_table(rows, 100, 'pp', '{:.2f}'), '']

    for metric, rows in summary['paired_holm'].items():
        scale, unit, fmt = (100, 'pp', '{:.2f}') if metric.startswith(('recall', 'rev_', 'unrev')) else ((1, 'BPB', '{:.3f}') if metric == 'prose_bpb' else (1, 'tok/s', '{:,.1f}'))
        lines += [f'#### `{metric}`: paired Student-t (df={rows[0]["df"]}) with Holm over {len(rows)} comparisons', '', *holm_table(rows, scale, unit, fmt), '']

    if per_seed:
        lines += ['#### Per-seed', '', '| Seed | Arm | K4 | K8 | K16 | K24 | latest | obsolete | unrevised | BPB | train tok/s |', '| ---: | --- ' + '| ---: ' * 9 + '|']
        for row in payload['runs']:
            m = row['metrics']
            cells = ' | '.join(pct(m[f'recall_K{k}_beyond']) + '%' for k in KS)
            lines.append(f"| {row['seed']} | `{short(row['arm'])}` | {cells} | {pct(m['rev_latest_beyond'])}% | {pct(m['rev_obsolete_beyond'])}% | {pct(m['unrev_beyond'])}% | {m['prose_bpb']:.3f} | {m['train_tokens_per_sec']:,.0f} |")
        lines.append('')

    return '\n'.join(lines)

def main(argv: list[str]) -> None:
    paths = [a for a in argv if not a.startswith('--')]
    if len(paths) != 1: raise SystemExit(__doc__)
    payload = json.loads(Path(paths[0]).read_text())
    print(render(payload, '--per-seed' in argv))

if __name__ == '__main__':
    main(sys.argv[1:])
