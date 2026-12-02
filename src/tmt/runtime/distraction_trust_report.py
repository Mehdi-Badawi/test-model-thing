"""Wave 25 freeze verification, suppression-weight selection and preregistered paired analysis."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean

from tmt.runtime.distraction_conflict import BUDGETS
from tmt.runtime.distraction_conflict_data import FRESH, SINGLE
from tmt.runtime.distraction_conflict_report import git_snapshot, recall, validate_run
from tmt.runtime.distraction_rev_control_report import holm, paired_t
from tmt.runtime.distraction_trust import (
    ABLATION_WEIGHT, ARMS, AUDIT_PARTITIONS, AWARE, BASE_COMMIT, BOUNDED, CASES, GATE, HELD_OUT_SEEDS, JUMP_PANELS, JUMP_PARTITIONS,
    JUMPS, MAX_JUMP, MINIMUM_SUPPORT, R11, SPOOF_EDIT, SPOOF_ROW, SPOOFED, SUPPRESS_CANDIDATES, SUPPRESS_WEIGHT,
    SUPPRESS, TRUST, UNSIGNED, UNSIGNED_EDIT, UNSIGNED_SUPPORT, WRONG_PARTITIONS,
)


PREREGISTRATION = Path('docs/bpe-unlearning-trust-gate-preregistration.md')
# Target cohort panels and the genuine-edit partitions that carry each cohort's writes.
TARGETS = {
    UNSIGNED: (('unsigned_target',), (UNSIGNED_EDIT,)),
    SPOOFED: (('spoof_target',), (SPOOF_EDIT,)),
    JUMPS: (tuple(JUMP_PANELS.values()), tuple(JUMP_PARTITIONS.values())),
}
COHORT_SIZES = {'unsigned_target': 16, 'spoof_target': 19}
COMPARISONS = (
    ('R12 vs R8-RevAware', TRUST, AWARE),
    ('R12 vs R11', TRUST, R11),
    ('R12 vs R11-Bounded', TRUST, BOUNDED),
    ('Unlearning (R12 - GateOnly)', TRUST, GATE),
    ('Trust gate (GateOnly - R11)', GATE, R11),
    ('Suppression (R12-Suppress - R12)', SUPPRESS, TRUST),
)


def verify_freeze(freeze, repository, *, snapshot=git_snapshot):
    if not isinstance(freeze, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze):
        raise ValueError('provide the complete lowercase 40-character freeze SHA')
    head, parents, changes = snapshot(repository)
    if head != freeze or parents != [BASE_COMMIT] or not (repository / PREREGISTRATION).is_file():
        raise ValueError('checkout must be at the preregistered Wave 25 freeze directly on the Wave 24 report')
    if changes:
        raise ValueError('freeze checkout must be clean outside ignored paths')


def write_count(row, partitions, field='writes'):
    return sum(row[field][part] for part in partitions)


def target_recall(row, regime):
    panels, _ = TARGETS[regime]
    return sum(row['panels'][name]['hits'] for name in panels) / sum(row['panels'][name]['probes'] for name in panels)


def obsolete(row):
    score = row['panels']['revised']
    return score['alternative_hits'] / score['probes']


def validate_artifact(result):
    rows = validate_run(result, cases=CASES, partitions=AUDIT_PARTITIONS)
    for (regime, arm, budget), row in rows.items():
        if row['arrivals'] != rows[regime, ARMS[0], budget]['arrivals']:
            raise ValueError('arrival counts differ by arm')
        for name, size in COHORT_SIZES.items():
            if name in row['panels'] and row['panels'][name]['probes'] != size:
                raise ValueError('invalid target cohort probe counts')
        if regime == JUMPS:
            sizes = [row['panels'][name]['probes'] for name in JUMP_PANELS.values()]
            if min(sizes) < 1 or sum(sizes) >= 64:
                raise ValueError('invalid jump cohort probe counts')
        parent = {UNSIGNED: FRESH, SPOOFED: SINGLE}.get(regime)
        if parent and row['arrivals'] != rows[parent, arm, budget]['arrivals']:
            raise ValueError('stress arrivals differ from their clean parent')
        if arm in (GATE, TRUST, SUPPRESS) and 'unlearning' not in row:
            raise ValueError('missing unlearning counters')
    return rows


def paired_contrasts(curves):
    contrasts = []
    for budget, regime in product(BUDGETS, CASES):
        metrics = {
            'Revised pp': lambda row: 100 * recall(row, 'revised'),
            'Obsolete pp': lambda row: 100 * obsolete(row),
            'Unchanged pp': lambda row: 100 * recall(row, 'unchanged'),
            'IFR': lambda row: row['ifr'],
            'Wrong + stale writes': lambda row: write_count(row, (*WRONG_PARTITIONS, 'stale')),
        }
        if regime in TARGETS:
            metrics = {
                **metrics,
                'Target revised pp': lambda row: 100 * target_recall(row, regime),
                'Target genuine writes': lambda row: write_count(row, TARGETS[regime][1]),
            }
        for name, arm, control in COMPARISONS:
            for metric_name, metric in metrics.items():
                deltas = [metric(curve[regime, arm, budget]) - metric(curve[regime, control, budget]) for curve in curves]
                contrasts.append((regime, budget, name, metric_name, *paired_t(deltas)))
    return contrasts


def select_suppression(results, *, regimes, tolerance_pp=2.0):
    """Choose the suppression weight on development seeds only.

    A weight is eligible when it admits no wrong or stale writes and keeps mean unchanged recall within
    ``tolerance_pp`` of R11 at the 10x checkpoint in every listed regime. R11 makes the same genuine writes, so
    this isolates the cost of unlearning. Among eligible weights take the lowest mean obsolete-answer rate,
    then the smaller weight. Return None when no weight is eligible. The gap to R8-Conflict+RevMeta, which
    writes almost nothing, is reported but does not decide.
    """
    def arm_name(weight):
        return f'{TRUST}@{weight}'

    rows = {}
    for result in results:
        for row in result['rows']:
            rows.setdefault((row['regime'], row['arm'], row['multiple']), []).append(row)
    if any(len(group) != len(results) for group in rows.values()):
        raise ValueError('every development seed must cover the same cells')
    scores = {}
    for weight in SUPPRESS_CANDIDATES:
        unchanged, aware_gap, wrong, rates = [], [], 0, []
        for regime in regimes:
            candidate = rows[regime, arm_name(weight), BUDGETS[-1]]
            control = rows[regime, R11, BUDGETS[-1]]
            aware = rows[regime, AWARE, BUDGETS[-1]]
            unchanged.append(mean(100 * recall(c, 'unchanged') - 100 * recall(a, 'unchanged')
                                  for c, a in zip(candidate, control, strict=True)))
            aware_gap.append(mean(100 * recall(c, 'unchanged') - 100 * recall(a, 'unchanged')
                                  for c, a in zip(candidate, aware, strict=True)))
            wrong += sum(write_count(row, (*WRONG_PARTITIONS, 'stale')) for row in candidate)
            rates.append(mean(100 * obsolete(row) for row in candidate))
        scores[weight] = {
            'unchanged_gap_to_r11_pp': min(unchanged), 'unchanged_gap_to_aware_pp': min(aware_gap),
            'wrong_stale_writes': wrong, 'obsolete_pp': mean(rates),
        }
    eligible = [weight for weight, score in scores.items()
                if score['wrong_stale_writes'] == 0 and score['unchanged_gap_to_r11_pp'] >= -tolerance_pp]
    selected = min(eligible, key=lambda weight: (scores[weight]['obsolete_pp'], weight)) if eligible else None
    return {'scores': {str(weight): score for weight, score in scores.items()}, 'selected': selected}


def report(paths):
    payloads = [(path, path.read_bytes()) for path in paths]
    results = sorted((json.loads(payload) for _, payload in payloads), key=lambda result: result['seed'])
    if tuple(result['seed'] for result in results) != HELD_OUT_SEEDS:
        raise ValueError('expected one artifact for each of the five held-out seeds')
    freeze = results[0]['freeze_commit']
    constants = ('held-out', MINIMUM_SUPPORT, MAX_JUMP, UNSIGNED_SUPPORT, SUPPRESS_WEIGHT, ABLATION_WEIGHT)
    if not re.fullmatch(r'[0-9a-f]{40}', freeze) or any(
        (result['split'], result['minimum_support'], result['max_jump'], result['unsigned_support'],
         result['suppress_weight'], result['ablation_weight'], result['freeze_commit'], result['settings'])
        != (*constants, freeze, results[0]['settings']) for result in results
    ):
        raise ValueError('inconsistent held-out metadata')
    curves = [validate_artifact(result) for result in results]
    print(f'Freeze commit `{freeze}`.\n')
    print('| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % |'
          ' Wrong writes | Stale writes | Target revised % | Target edit writes | Injected-slot writes |'
          ' Replaced replays | Suppressed arrivals |')
    print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')

    def counts(rows, partitions):
        writes, arrivals = (sum(write_count(row, partitions, field) for row in rows) for field in ('writes', 'arrivals'))
        return f'{writes}/{arrivals}' if arrivals else '—'

    for regime, arms in CASES.items():
        for budget, arm in product(BUDGETS, arms):
            rows = [curve[regime, arm, budget] for curve in curves]
            rates = [100 * mean(recall(row, panel) for row in rows) for panel in ('unchanged', 'revised', 'novel')]
            target = edits = '—'
            if regime in TARGETS:
                target = f'{100 * mean(target_recall(row, regime) for row in rows):.2f}'
                edits = counts(rows, TARGETS[regime][1])
            replayed = [row['unlearning']['replaced_replays'] if 'unlearning' in row else None for row in rows]
            incoming = [row['unlearning']['suppressed_incoming'] if 'unlearning' in row else None for row in rows]
            stats = ('—', '—') if None in replayed else (str(sum(replayed)), str(sum(incoming)))
            print(f'| {regime} | {budget}x | {arm} | {mean(row["ifr"] for row in rows):.3f} | '
                  f'{" | ".join(f"{rate:.2f}" for rate in rates)} | {100 * mean(obsolete(row) for row in rows):.2f} | '
                  f'{counts(rows, WRONG_PARTITIONS)} | {counts(rows, ("stale",))} | {target} | {edits} | '
                  f'{counts(rows, (SPOOF_ROW,))} | {stats[0]} | {stats[1]} |')

    print('\n| Jump | Budget | Arm | Target revised % | Target edit writes |')
    print('| --- | ---: | --- | ---: | ---: |')
    for (size, panel), budget, arm in product(JUMP_PANELS.items(), BUDGETS, ARMS):
        rows = [curve[JUMPS, arm, budget] for curve in curves]
        hit = 100 * mean(recall(row, panel) for row in rows)
        print(f'| +{size} | {budget}x | {arm} | {hit:.2f} | {counts(rows, (JUMP_PARTITIONS[size],))} |')

    contrasts = paired_contrasts(curves)
    print(f'\n{len(contrasts)} preregistered contrasts, Holm-adjusted as one family.\n')
    print('| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Holm p |')
    print('| --- | ---: | --- | --- | ---: | ---: | ---: |')
    for (regime, budget, name, metric, effect, low, high, p), adjusted in zip(
        contrasts, holm([row[-1] for row in contrasts]), strict=True
    ):
        print(f'| {regime} | {budget}x | {name} | {metric} | {effect:.3f} [{low:.3f}, {high:.3f}] | {p:.4g} | {adjusted:.4g} |')
    print('\n## Held-out SHA-256\n')
    for path, payload in sorted(payloads):
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')
