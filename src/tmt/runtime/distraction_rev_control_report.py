"""Wave 24 freeze verification and preregistered paired analysis."""
from hashlib import sha256
from itertools import product
import json
from math import hypot, sqrt
from pathlib import Path
import re
from statistics import mean, stdev

from tmt.runtime.distraction_conflict import BUDGETS
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE
from tmt.runtime.distraction_conflict_report import git_snapshot, recall, validate_run
from tmt.runtime.distraction_rev_control import (
    ARMS, AUDIT_PARTITIONS, BASE_COMMIT, BOUNDED, CASES, HELD_OUT_SEEDS, MAX_ADVANCE, MINIMUM_SUPPORT,
    SPOOF_EDIT, SPOOF_ROW, SPOOFED, UNSIGNED, UNSIGNED_EDIT, WRONG_PARTITIONS,
)


PREREGISTRATION = Path('docs/distraction-bpe-rev-aware-r8-control-preregistration.md')
T_975_DF4 = 2.7764451051977987
TARGETS = {FRESH: 'unsigned_target', UNSIGNED: 'unsigned_target', SINGLE: 'spoof_target', SPOOFED: 'spoof_target'}


def verify_freeze(freeze, repository, *, snapshot=git_snapshot):
    if not isinstance(freeze, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze):
        raise ValueError('provide the complete lowercase 40-character freeze SHA')
    head, parents, changes = snapshot(repository)
    if head != freeze or parents != [BASE_COMMIT] or not (repository / PREREGISTRATION).is_file():
        raise ValueError('checkout must be at the preregistered Wave 24 freeze directly on the Wave 22 base')
    if changes:
        raise ValueError('freeze checkout must be clean outside ignored paths')


def paired_t(deltas):
    if len(deltas) != len(HELD_OUT_SEEDS):
        raise ValueError('the paired test requires all five seed differences')
    center = mean(deltas)
    se = stdev(deltas) / sqrt(len(deltas))
    radius = T_975_DF4 * se
    if se == 0:
        p = float(center == 0)
    else:
        # Exact two-sided Student-t tail for df=4. Evaluate 1-u without
        # subtracting near-equal floats, where u = |t| / sqrt(t*t+4).
        t = abs(center) / se
        scale = hypot(t, 2.0)
        gap = (4 / scale) / (scale + t)
        p = 0.5 * gap**2 * (3 - gap)
    return center, center - radius, center + radius, p


def holm(p_values):
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        previous = min(1.0, max(previous, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def validate_artifact(result):
    rows = validate_run(result, cases=CASES, partitions=AUDIT_PARTITIONS)
    for (regime, arm, budget), row in rows.items():
        if row['arrivals'] != rows[regime, ARMS[0], budget]['arrivals']:
            raise ValueError('arrival counts differ by arm')
        if regime in TARGETS:
            target = row['panels'][TARGETS[regime]]
            size = 16 if TARGETS[regime] == 'unsigned_target' else 19
            if target['probes'] != size or not 0 <= target['hits'] <= size:
                raise ValueError('invalid target cohort probe counts')
        parent = {UNSIGNED: FRESH, SPOOFED: SINGLE}.get(regime)
        if parent and row['arrivals'] != rows[parent, arm, budget]['arrivals']:
            raise ValueError('stress arrivals differ from their clean parent')
    return rows


def write_count(row, partitions, field='writes'):
    return sum(row[field][part] for part in partitions)


def paired_contrasts(curves):
    control, metadata, r11 = ARMS
    contrasts = []
    for budget, regime in product(BUDGETS, CASES):
        metrics = {
            'Revised pp': lambda row: 100 * recall(row, 'revised'),
            'IFR': lambda row: row['ifr'],
            'Wrong + stale writes': lambda row: write_count(row, (*WRONG_PARTITIONS, 'stale')),
        }
        comparisons = [
            ('Sidecar screen', (regime, metadata), (regime, control)),
            ('R11 rule', (regime, r11), (regime, metadata)),
        ]
        if regime in (UNSIGNED, SPOOFED):
            parent = FRESH if regime == UNSIGNED else SINGLE
            partition = UNSIGNED_EDIT if regime == UNSIGNED else SPOOF_EDIT
            metrics = {
                **metrics,
                'Target revised pp': lambda row: 100 * recall(row, TARGETS[regime]),
                'Target genuine writes': lambda row: write_count(row, (partition,)),
            }
            comparisons.extend((f'Fault effect ({arm})', (regime, arm), (parent, arm)) for arm in CASES[regime])
        if regime in (SINGLE, SPOOFED):
            comparisons.append(('Bounded gate', (regime, BOUNDED), (regime, r11)))
        for name, arm_key, control_key in comparisons:
            for metric_name, metric in metrics.items():
                deltas = [metric(curve[*arm_key, budget]) - metric(curve[*control_key, budget]) for curve in curves]
                contrasts.append((regime, budget, name, metric_name, *paired_t(deltas)))
    return contrasts


def report(paths):
    payloads = [(path, path.read_bytes()) for path in paths]
    results = sorted((json.loads(payload) for _, payload in payloads), key=lambda result: result['seed'])
    if tuple(result['seed'] for result in results) != HELD_OUT_SEEDS:
        raise ValueError('expected one artifact for each of the five held-out seeds')
    freeze = results[0]['freeze_commit']
    if not re.fullmatch(r'[0-9a-f]{40}', freeze) or any(
        (result['split'], result['freeze_commit'], result['minimum_support'], result['max_advance'], result['settings'])
        != ('held-out', freeze, MINIMUM_SUPPORT, MAX_ADVANCE, results[0]['settings']) for result in results
    ):
        raise ValueError('inconsistent held-out metadata')
    curves = [validate_artifact(result) for result in results]
    print(f'Freeze commit `{freeze}`.\n')
    print('| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % |'
          ' Wrong writes | Stale writes | Target revised % | Target edit writes | Injected-slot writes |')
    print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for regime, arms in CASES.items():
        for budget, arm in product(BUDGETS, arms):
            rows = [curve[regime, arm, budget] for curve in curves]
            rates = [mean(recall(row, panel) for row in rows) * 100 for panel in ('unchanged', 'revised', 'novel')]
            obsolete = 100 * mean(row['panels']['revised']['alternative_hits'] / row['panels']['revised']['probes']
                                  for row in rows)

            def counts(partitions):
                writes, arrivals = (sum(write_count(row, partitions, field) for row in rows)
                                    for field in ('writes', 'arrivals'))
                return f'{writes}/{arrivals}' if arrivals else '—'

            target = '—'
            if regime in TARGETS:
                target = f'{100 * mean(recall(row, TARGETS[regime]) for row in rows):.2f}'
            edits = counts((UNSIGNED_EDIT, SPOOF_EDIT))
            print(f'| {regime} | {budget}x | {arm} | {mean(row["ifr"] for row in rows):.3f} | '
                  f'{" | ".join(f"{rate:.2f}" for rate in rates)} | {obsolete:.2f} | {counts(WRONG_PARTITIONS)} | '
                  f'{counts(("stale",))} | {target} | {edits} | {counts((SPOOF_ROW,))} |')

    contrasts = paired_contrasts(curves)
    print('\n| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Holm p |')
    print('| --- | ---: | --- | --- | ---: | ---: | ---: |')
    for (regime, budget, name, metric, effect, low, high, p), adjusted in zip(
        contrasts, holm([row[-1] for row in contrasts]), strict=True
    ):
        print(f'| {regime} | {budget}x | {name} | {metric} | {effect:.3f} [{low:.3f}, {high:.3f}] | {p:.4g} | {adjusted:.4g} |')
    print('\n## Held-out SHA-256\n')
    for path, payload in sorted(payloads):
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')
