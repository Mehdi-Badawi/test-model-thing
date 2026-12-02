#!/usr/bin/env python3
"""Render frozen Wave 30 aggregate results and the paired tests."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean
from subprocess import check_output

from tmt.runtime.distraction_conflict import BUDGETS
from tmt.runtime.distraction_rev_control_report import holm, paired_t
from tmt.runtime.w30_unlearning import ARMS, HELD_OUT_SEEDS, KV, MAX_SIDECAR_BYTES, PREREG, REGIMES, TMT


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / 'runs'
REPEATED, FRESH, _ = REGIMES
TMT12, _, KV12, KV12B, EVICT = ARMS
FROZEN_PATHS = ('src/', 'test/', 'scripts/', PREREG)


def git(*args):
    return check_output(('git', *args), cwd=REPO)


def frozen_digests(freeze):
    if not re.fullmatch('[0-9a-f]{40}', freeze):
        raise ValueError('invalid freeze SHA')
    if git('diff', '--no-ext-diff', freeze, 'HEAD', '--', *FROZEN_PATHS):
        raise ValueError('frozen paths differ from the freeze commit')
    files = git('diff-tree', '--no-commit-id', '--name-only', '-r', freeze, '--', *FROZEN_PATHS)
    for path in files.decode().splitlines():
        contents = git('show', f'{freeze}:{path}').replace(b'\r\n', b'\n')
        yield path, sha256(contents).hexdigest()


def accuracy(row, panel, *, obsolete=False):
    score = row['panels'][panel]
    return 100 * score['alternative_hits' if obsolete else 'hits'] / score['probes']


METRICS = {
    'Obsolete': lambda row: accuracy(row, 'revised', obsolete=True),
    'Revised': lambda row: accuracy(row, 'revised'),
    'Unchanged': lambda row: accuracy(row, 'unchanged'),
    'IFR': lambda row: row['ifr'],
}


def load_results():
    result = json.loads((RUNS / 'wave30-r12-held-out/complete.json').read_text(encoding='utf-8'))
    lock = json.loads((RUNS / 'held_out_w30_r12_salience_kv.lock').read_text(encoding='utf-8'))
    expected = {'seeds': list(HELD_OUT_SEEDS), 'split': 'held-out', 'workers': 4}
    if any(result.get(key) != value for key, value in expected.items()) or any(result[key] != lock[key] for key in lock):
        raise ValueError('invalid held-out protocol metadata')
    focus = {(item['seed'], item['backbone']): item for item in result['focus']}
    if set(focus) != set(product(HELD_OUT_SEEDS, (TMT, KV))) or len(focus) != len(result['focus']):
        raise ValueError('missing or duplicate focus checkpoints')
    if any(item['causality'] != 0.0 for item in focus.values()):
        raise ValueError('nonzero future-token causality')
    counts = {backbone: {focus[seed, backbone]['parameters'] for seed in HELD_OUT_SEEDS}
              for backbone in (TMT, KV)}
    if any(len(count) != 1 for count in counts.values()):
        raise ValueError('parameters changed across seeds')
    tmt, kv = (next(iter(counts[backbone])) for backbone in (TMT, KV))
    if abs(kv - tmt) / tmt > 0.02:
        raise ValueError('parameter count mismatch exceeds 2%')
    rows = {}
    for cell in result['cells']:
        if cell['invariance'] != 0.0:
            raise ValueError('nonzero label-permutation delta')
        for row in cell['rows']:
            key = cell['seed'], cell['regime'], row['multiple'], cell['arm']
            if key in rows:
                raise ValueError('duplicate cadence row')
            if row['wrong'] or row['stale'] or row['genuine'] != row['genuine_arrivals'] or row['sidecar'] > MAX_SIDECAR_BYTES:
                raise ValueError('invalid write or sidecar audit')
            rows[key] = row
    if set(rows) != set(product(HELD_OUT_SEEDS, REGIMES, BUDGETS, ARMS)):
        raise ValueError('incomplete held-out matrix')
    for seed, regime, multiple in product(HELD_OUT_SEEDS, REGIMES, BUDGETS):
        group = [rows[seed, regime, multiple, arm] for arm in ARMS]
        if any((row['arrivals'], row['updates']) != (group[0]['arrivals'], group[0]['updates']) for row in group):
            raise ValueError('arrivals or paid updates differ across arms')
    return result, focus, rows


def contrasts(rows):
    def compute(regime, multiple, first, second, metric, margin=None):
        measure = METRICS[metric]
        deltas = [
            measure(rows[seed, regime, multiple, first]) - measure(rows[seed, regime, multiple, second])
            for seed in HELD_OUT_SEEDS
        ]
        estimate, lower, upper, p = paired_t(deltas)
        if margin is not None:
            center, _, _, p_two = paired_t([delta - margin for delta in deltas])
            p = p_two / 2 if center >= 0 else 1 - p_two / 2
        return estimate, lower, upper, p

    primary = (
        ('P1 · Repeated stale 5x: eviction vs KV R12b, obsolete (pp)',
         compute(REPEATED, 5, EVICT, KV12B, 'Obsolete')),
        ('P2 · Repeated stale 5x: eviction vs KV R12b, revised (pp)',
         compute(REPEATED, 5, EVICT, KV12B, 'Revised')),
        ('P3 · Repeated stale 5x: eviction vs KV R12b, unchanged (pp), NI margin −2 pp',
         compute(REPEATED, 5, EVICT, KV12B, 'Unchanged', margin=-2.0)),
        ('P4 · Contested fresh 5x: KV R12 vs tmt0 R12, obsolete (pp)',
         compute(FRESH, 5, KV12, TMT12, 'Obsolete')),
    )
    exploratory = tuple(
        (f'{regime} {multiple}x: {metric}', compute(regime, multiple, EVICT, KV12B, metric))
        for regime, multiple, metric in product(REGIMES, BUDGETS, METRICS)
        if (regime, multiple, metric) not in {(REPEATED, 5, 'Obsolete'), (REPEATED, 5, 'Revised')}
    )
    return primary, exploratory


def print_contrasts(title, family):
    print(f'\n### {title} (Holm m = {len(family)})\n')
    print('| Contrast | Effect | 95% Paired CI | p | p_holm |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for (label, (effect, lower, upper, p)), corrected in zip(
        family, holm([row[1][-1] for row in family]), strict=True,
    ):
        print(f'| {label} | {effect:+.4f} | [{lower:+.4f}, {upper:+.4f}] | {p:.8g} | {corrected:.8g} |')


def main():
    result, focus, rows = load_results()
    freeze = result['freeze']
    counts = {backbone: focus[HELD_OUT_SEEDS[0], backbone]['parameters'] for backbone in (TMT, KV)}
    print(f'Freeze `{freeze}`. Wall clock {result["seconds"]:.1f} s '
          f'(`{result["started_utc"]}` to `{result["complete_utc"]}`).')
    print(f'\nParameters {counts[TMT]:,} (tmt0) and {counts[KV]:,} (KV). '
          f'Maximum causality and label-permutation deltas both 0.0.')
    print('\n| Regime | Cadence | Arm | Obsolete % | Revised % | Unchanged % | IFR | '
          'Wrong | Stale | Genuine | Peak sidecar B | Evicted |')
    print('| --- | ---: | --- | ' + ' ---: |' * 9)
    for regime, multiple, arm in product(REGIMES, BUDGETS, ARMS):
        group = [rows[seed, regime, multiple, arm] for seed in HELD_OUT_SEEDS]
        scores = [mean(metric(row) for row in group) for metric in METRICS.values()]
        writes = [sum(row[name] for row in group) for name in ('wrong', 'stale', 'genuine', 'genuine_arrivals', 'evicted')]
        peak = max(row['sidecar'] for row in group)
        print(f'| {regime} | {multiple}x | `{arm}` | ' + ' | '.join(f'{score:.3f}' for score in scores)
              + f' | {writes[0]} | {writes[1]} | {writes[2]}/{writes[3]} | {peak} | {writes[4]} |')
    primary, exploratory = contrasts(rows)
    print_contrasts('Confirmatory family', primary)
    print_contrasts('Exploratory eviction contrasts', exploratory)
    print('\n### LF-normalized SHA-256 digests\n')
    for path, digest in frozen_digests(freeze):
        print(f'- `{digest}` · `{path}`')


if __name__ == '__main__':
    main()
