"""Render Wave 26 benchmark JSON artifacts as markdown tables.

Usage: python scripts/w26_report.py <runs/artifact.json> [--per-seed]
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
    lines += ['', f"Parameter spread: **{summary['param_spread'] * 100:.2f}%**; seeds {payload['seeds']}; wall {payload['wall_sec']:.1f}s; workers {payload['workers']}.", '']

    head = ' | '.join(f'recall @{s} (4-choice)' for s in spans)
    exact_head = ' / '.join(f'@{s}' for s in spans)
    lines += [
        f'#### Aggregate (mean ± SD over {len(payload["seeds"])} seeds)', '',
        f'| Arm | {head} | in-window | beyond-window | 257-way exact {exact_head} | Prose BPB | Train tok/s | Eval tok/s |',
        '| --- ' + '| ---: ' * (len(spans) + 5) + '|',
    ]
    for arm, info in arms.items():
        m = info['metrics']
        cells = ' | '.join(ms(m[f'recall_span{s}'], 100) + '%' for s in spans)
        exact = ' / '.join(pct(m[f'exact_span{s}']['mean']) for s in spans)
        lines.append(
            f"| `{arm}` | {cells} | {ms(m['recall_in_window'], 100)}% | {ms(m['recall_beyond'], 100)}% | {exact} "
            f"| {ms(m['prose_bpb'], 1, '{:.3f}')} | {ms(m['train_tokens_per_sec'], 1, '{:,.0f}')} | {ms(m['eval_tokens_per_sec'], 1, '{:,.0f}')} |"
        )
    lines.append('')

    lines += [
        '#### Learned half-life spectra (tokens; pooled over recurrent channels in all layers, mean over seeds)', '',
        '| Arm | init min / q25 / median / q75 / max | learned min / q25 / median / q75 / max |', '| --- | --- | --- |',
    ]
    for arm, info in arms.items():
        def q(h: dict) -> str: return ' / '.join(f'{h[k]:.2f}' for k in ('min', 'q25', 'median', 'q75', 'max'))
        lines.append(f"| `{arm}` | {q(info['halflives_init'])} | {q(info['halflives_final'])} |")
    lines.append('')

    for span_key, rows in summary.get('vs_chance_holm', {}).items():
        lines += [f'#### `{span_key}` vs 25% chance floor (df={rows[0]["df"]}, Holm over {len(rows)} arms)', '', *holm_table(rows, 100, 'pp', '{:.2f}'), '']

    titles = {
        'recall_span16': ('In-window recall @16 (pp, higher better)', 100, 'pp', '{:.2f}'),
        'recall_span48': ('Beyond-window recall @48 (pp)', 100, 'pp', '{:.2f}'),
        'recall_span80': ('Beyond-window recall @80 (pp)', 100, 'pp', '{:.2f}'),
        'recall_beyond': ('Mean beyond-window recall (@48, @80) (pp)', 100, 'pp', '{:.2f}'),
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
