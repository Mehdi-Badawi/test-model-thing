"""Render Wave 29 benchmark JSON artifacts as markdown tables.

Usage: python scripts/w29_report.py <runs/artifact.json> [--per-seed]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

def pct(x: float) -> str: return f'{x * 100:.2f}'

def ms(stat: dict, scale: float = 1.0, fmt: str = '{:.2f}') -> str:
    return (fmt + ' ± ' + fmt).format(stat['mean'] * scale, stat['sd'] * scale)

def signed(x: float, fmt: str) -> str: return ('+' if x >= 0 else '−') + fmt.format(abs(x))

def p_text(p: float) -> str: return '<0.00001' if p < 1e-5 else f'{p:.5f}'

def holm_table(rows: list[dict], scale: float, unit: str, fmt: str) -> list[str]:
    out = [
        f'| Comparison | Mean Diff ({unit}) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |',
    ]
    for r in sorted(rows, key = lambda r: r['p_raw']):
        t = r['t_stat'] if isinstance(r['t_stat'], str) else f"{r['t_stat']:+.3f}"
        out.append(
            f"| `{r['comparison']}` | {signed(r['mean_diff'] * scale, fmt)} "
            f"| [{signed(r['ci95_low'] * scale, fmt)}, {signed(r['ci95_high'] * scale, fmt)}] "
            f"| [{signed(r['holm_ci_low'] * scale, fmt)}, {signed(r['holm_ci_high'] * scale, fmt)}] "
            f"| {t} | {p_text(r['p_raw'])} | {p_text(r['p_holm'])} | {'Yes' if r['holm_significant'] else 'No'} "
            f"| {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return out

def criterion_table(criterion: dict | None) -> list[str]:
    if criterion is None: return ['Criterion not evaluated (not all five arms were run).', '']

    names = {
        'beats_swa_holm': 'beats `tmt0_multiscalex3+swa` (Holm p<0.05)',
        'beats_stride_holm': 'beats `stride_kv` control (Holm p<0.05)',
        'beyond_above_60': 'mean beyond-window recall > 60%',
        'in_window_at_least_90': 'in-window @16 ≥ 90%',
        'bpb_not_collapsed': 'prose BPB ≤ `tmt0_multiscalex3+swa` + 0.10',
    }
    arms = criterion['arms']
    out = ['| Clause | ' + ' | '.join(f'`{arm}`' for arm in arms) + ' |', '| --- ' + '| :---: ' * len(arms) + '|']
    for key, label in names.items(): out.append(f'| {label} | ' + ' | '.join('PASS' if v['checks'][key] else 'FAIL' for v in arms.values()) + ' |')
    out.append('| **all clauses** | ' + ' | '.join('**PASS**' if v['passes'] else '**FAIL**' for v in arms.values()) + ' |')
    out += ['', f"**Wall broken (any `salience_kv` arm passes every clause): {'YES' if criterion['wall_broken'] else 'NO'}**", '']
    return out

def render(payload: dict, per_seed: bool) -> str:
    summary, hp = payload['summary'], payload['hyperparams']
    spans = hp['eval_spans']
    arms = summary['arms']
    lines: list[str] = []

    lo = min(summary['param_counts'].values())
    lines += ['#### Parameter parity', '', '| Arm | Block stack | dim | Params | Delta vs min |', '| --- | --- | ---: | ---: | ---: |']
    for arm, info in arms.items():
        stack = ' + '.join(info['block_stack'])
        lines.append(f"| `{arm}` | {stack} | {info['dim']} | {info['param_count']:,} | {signed((info['param_count'] - lo) / lo * 100, '{:.2f}')}% |")
    lags = payload.get('dswa_lags', [])
    lines += [
        '', f"Parameter spread: **{summary['param_spread'] * 100:.2f}%**; seeds {payload['seeds']}; wall {payload['wall_sec']:.1f}s; workers {payload['workers']}.",
        '', f"Bank variant for the `salience_kv` arms: `{payload.get('kv_variant')}` (slots {hp['kv_slots']}, local window {hp['swa_window']}, control stride {hp['kv_stride']}). "
        f"Dilated baseline schedule `{hp['dswa_schedule']}` ({len(lags)} taps, max lag {max(lags) if lags else 0}).", '',
    ]

    head = ' | '.join(f'recall @{s}' for s in spans)
    lines += [
        f'#### Aggregate 4-choice recall (mean ± SD over {len(payload["seeds"])} seeds; chance 25%)', '',
        f'| Arm | {head} | beyond (@48/80/128) | off-lattice (@51/75/99) | Prose BPB | Train tok/s | Eval tok/s |',
        '| --- ' + '| ---: ' * (len(spans) + 5) + '|',
    ]
    for arm, info in arms.items():
        m = info['metrics']
        cells = ' | '.join(ms(m[f'recall_span{s}'], 100) + '%' for s in spans)
        lines.append(
            f"| `{arm}` | {cells} | {ms(m['recall_beyond'], 100)}% | {ms(m['recall_offlattice'], 100)}% "
            f"| {ms(m['prose_bpb'], 1, '{:.3f}')} | {ms(m['train_tokens_per_sec'], 1, '{:,.0f}')} | {ms(m['eval_tokens_per_sec'], 1, '{:,.0f}')} |"
        )
    lines.append('')

    diag_arms = {arm: info['diagnostics'] for arm, info in arms.items() if info.get('diagnostics')}
    if diag_arms:
        keys = sorted(next(iter(diag_arms.values())), key = lambda k: int(k.rsplit('span', 1)[1]))
        lines += ['#### Bank diagnostic: queried value token present in the memory bank at the answer position (mean over seeds)', '',
                  '| Arm | ' + ' | '.join(f'@{k.rsplit("span", 1)[1]}' for k in keys) + ' |', '| --- ' + '| ---: ' * len(keys) + '|']
        for arm, diag in diag_arms.items(): lines.append(f'| `{arm}` | ' + ' | '.join(f"{diag[k]['mean'] * 100:.1f}%" for k in keys) + ' |')
        lines += ['', 'In-window spans (@16) are served by the dense local window, so the bank rate is not meaningful there.', '']

    lines += ['#### Preregistered criterion', '', *criterion_table(summary.get('criterion'))]

    for span_key, rows in summary.get('vs_chance_holm', {}).items():
        lines += [f'#### `{span_key}` vs 25% chance floor (df={rows[0]["df"]}, Holm over {len(rows)} arms)', '', *holm_table(rows, 100, 'pp', '{:.2f}'), '']

    titles = {
        'recall_span16': ('In-window recall @16 (pp, higher better)', 100, 'pp', '{:.2f}'),
        'recall_span48': ('Beyond-window recall @48 (pp)', 100, 'pp', '{:.2f}'),
        'recall_span80': ('Beyond-window recall @80 (pp)', 100, 'pp', '{:.2f}'),
        'recall_span128': ('Deep beyond-window recall @128 (pp)', 100, 'pp', '{:.2f}'),
        'recall_beyond': ('Mean beyond-window recall (@48, @80, @128) (pp)', 100, 'pp', '{:.2f}'),
        'recall_offlattice': ('Mean off-lattice diagnostic recall (@51, @75, @99) (pp)', 100, 'pp', '{:.2f}'),
        'prose_bpb': ('Streaming prose BPB (lower better)', 1, 'BPB', '{:.3f}'),
        'train_tokens_per_sec': ('Training throughput (tok/s)', 1, 'tok/s', '{:,.1f}'),
        'eval_tokens_per_sec': ('Streaming eval throughput (tok/s)', 1, 'tok/s', '{:,.1f}'),
    }
    for metric, rows in summary['paired_holm'].items():
        title, scale, unit, fmt = titles.get(metric, (metric, 1, '', '{:.3f}'))
        lines += [f'#### {title}: paired Student-t (df={rows[0]["df"]}) with Holm over {len(rows)} comparisons', '', *holm_table(rows, scale, unit, fmt), '']

    if per_seed:
        lines += ['#### Per-seed', '', '| Seed | Arm | ' + ' | '.join(f'@{s}' for s in spans) + ' | BPB | train tok/s |', '| ---: | --- ' + '| ---: ' * (len(spans) + 2) + '|']
        for row in payload['runs']:
            m = row['metrics']
            cells = ' | '.join(pct(m[f'recall_span{s}']) + '%' for s in spans)
            lines.append(f"| {row['seed']} | `{row['arm']}` | {cells} | {m['prose_bpb']:.3f} | {m['train_tokens_per_sec']:,.0f} |")
        lines.append('')

    return '\n'.join(lines)

def main(argv: list[str]) -> None:
    paths = [a for a in argv if not a.startswith('--')]
    if len(paths) != 1: raise SystemExit(__doc__)
    payload = json.loads(Path(paths[0]).read_text())
    print(render(payload, '--per-seed' in argv))

if __name__ == '__main__':
    main(sys.argv[1:])
