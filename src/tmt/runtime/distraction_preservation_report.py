"""Wave 27 R12b freeze verification, strict dev selection, and per-family Holm paired reporting."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from tmt.runtime.distraction_conflict import BUDGETS
from tmt.runtime.distraction_conflict_data import FRESH, SINGLE
from tmt.runtime.distraction_conflict_report import git_snapshot, recall, validate_run
from tmt.runtime.distraction_preservation import (
    ARMS, AUDIT_PARTITIONS, BASE_COMMIT, CALIBRATION_REGIMES, CASES, FROZEN_BALANCED,
    FROZEN_KL_WEIGHT, FROZEN_SLEEP_FLOOR, FROZEN_WAKE_FLOOR, FROZEN_WAKE_KL, HELD_OUT_SEEDS,
    MAX_JUMP, MAX_PRESERVATION_STATE_BYTES, MINIMUM_SUPPORT, PRESERVATION_CANDIDATES,
    R11, R12, R12B, R12B_FLOOR, SPOOF_EDIT, SPOOF_ROW, SPOOFED, STATS_KEYS, UNSIGNED,
    UNSIGNED_EDIT, UNSIGNED_SUPPORT, WRONG_PARTITIONS, PreservationConfig, candidate_arm_name,
)
from tmt.runtime.distraction_rev_control_report import holm, paired_t


PREREGISTRATION = Path('docs/w27-r12-5x-unchanged-preservation-preregistration.md')
TARGETS = {
    UNSIGNED: (('unsigned_target',), (UNSIGNED_EDIT,)),
    SPOOFED: (('spoof_target',), (SPOOF_EDIT,)),
}
COHORT_SIZES = {'unsigned_target': 16, 'spoof_target': 19}
COMPARISONS = (
    ('R12b-Preserve vs R11', R12B, R11),
    ('R12b-Preserve vs R12', R12B, R12),
    ('R12b-Preserve vs R12b-FloorOnly', R12B, R12B_FLOOR),
    ('R12b-FloorOnly vs R12', R12B_FLOOR, R12),
)
METRIC_FAMILIES = (
    'Unchanged recall (pp)',
    'Revised recall (pp)',
    'Obsolete-answer rate (pp)',
    'IFR',
    'Wrong + stale pooled writes',
    'Throughput (updates/s)',
    'Target revised (pp)',
    'Target genuine writes',
)


def verify_freeze(freeze: str, repository: Path, *, snapshot=git_snapshot) -> None:
    if not isinstance(freeze, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze):
        raise ValueError('provide the complete lowercase 40-character freeze SHA')
    head, parents, changes = snapshot(repository)
    if head != freeze or parents != [BASE_COMMIT] or not (repository / PREREGISTRATION).is_file():
        raise ValueError('checkout must be at the preregistered Wave 27 freeze directly on the Wave 25 report')
    if changes:
        raise ValueError('freeze checkout must be clean outside ignored paths')


def write_count(row: dict, partitions: tuple[str, ...], field: str = 'writes') -> int:
    return sum(row[field][part] for part in partitions)


def target_recall(row: dict, regime: str) -> float:
    panels, _ = TARGETS[regime]
    return sum(row['panels'][name]['hits'] for name in panels) / sum(row['panels'][name]['probes'] for name in panels)


def obsolete(row: dict) -> float:
    score = row['panels']['revised']
    return score['alternative_hits'] / score['probes']


def validate_artifact(result: dict, *, cases=CASES) -> dict:
    rows = validate_run(result, cases=cases, partitions=AUDIT_PARTITIONS)
    for (regime, arm, budget), row in rows.items():
        first_arm = cases[regime][0]
        if row['arrivals'] != rows[regime, first_arm, budget]['arrivals']:
            raise ValueError('arrival counts differ by arm')
        for name, size in COHORT_SIZES.items():
            if name in row['panels'] and row['panels'][name]['probes'] != size:
                raise ValueError('invalid target cohort probe counts')
        parent = {UNSIGNED: FRESH, SPOOFED: SINGLE}.get(regime)
        if parent and parent in cases and arm in cases[parent]:
            if row['arrivals'] != rows[parent, arm, budget]['arrivals']:
                raise ValueError('stress arrivals differ from their clean parent')
        if 'preservation' not in row:
            raise ValueError('missing preservation counters')
        pres = row['preservation']
        if any(key not in pres for key in STATS_KEYS):
            raise ValueError('incomplete preservation counters')
        if pres['floor_violations'] != 0:
            raise ValueError('replay floor invariant violated')
        if pres['max_preservation_state_bytes'] > MAX_PRESERVATION_STATE_BYTES:
            raise ValueError('preservation state byte cap exceeded')
        if pres['replay_pool_bytes'] != rows[regime, first_arm, budget]['preservation']['replay_pool_bytes']:
            raise ValueError('replay pool byte budget differs across arms')
        if not isfinite(row['train_seconds']) or row['train_seconds'] <= 0 or not isfinite(row['updates_per_second']) or row['updates_per_second'] <= 0:
            raise ValueError('invalid throughput telemetry')
    return rows


def select_preservation(
    results: list[dict],
    *,
    regimes: tuple[str, ...] = CALIBRATION_REGIMES,
    tolerance_pp: float = 2.0,
    obsolete_cap_pp: float = 2.0,
) -> dict:
    """Strictly select (sleep_floor_num, sleep_floor_den, kl_weight) on dev seeds (11, 22, 33).

    Eligibility (Tier 1):
      - 0 wrong or stale pooled writes across all calibration regimes and both budgets (5x, 10x),
      - 100% genuine edit + novel writes matching R12,
      - mean unchanged recall within ``tolerance_pp`` (<= 2.0 pp dip) of R11 in every calibration
        regime at BOTH 5x and 10x,
      - mean 10x obsolete-answer rate <= ``obsolete_cap_pp`` (<= 2.0%) across calibration regimes.
    Among Tier-1 eligible candidates, choose the lowest mean 10x obsolete rate, then lowest mean 5x
    obsolete rate, then largest worst-case 5x unchanged gap vs R11, then smallest kl_weight.
    If no candidate meets Tier 1, fall back to Tier 2 (all conditions except the 2.0% obsolete cap)
    and minimize mean 10x obsolete rate.
    """
    rows: dict[tuple[str, str, int], list[dict]] = {}
    for result in results:
        for row in result['rows']:
            rows.setdefault((row['regime'], row['arm'], row['multiple']), []).append(row)
    expected_n = len(results)
    if expected_n < 1:
        raise ValueError('at least one development seed result is required')

    scores = {}
    for num, den, kl_weight in PRESERVATION_CANDIDATES:
        arm = candidate_arm_name(num, den, kl_weight)
        gaps_5x, gaps_10x = [], []
        obs_5x, obs_10x = [], []
        rev_5x, rev_10x = [], []
        wrong_stale = 0
        genuine_shortfall = 0
        for regime in regimes:
            for budget in BUDGETS:
                cand_rows = rows.get((regime, arm, budget), [])
                r11_rows = rows.get((regime, R11, budget), [])
                r12_rows = rows.get((regime, R12, budget), [])
                if len(cand_rows) != expected_n or len(r11_rows) != expected_n or len(r12_rows) != expected_n:
                    raise ValueError(f'incomplete dev calibration cells for {regime} {arm} {budget}x')
                gap = mean(
                    100.0 * recall(c, 'unchanged') - 100.0 * recall(ctrl, 'unchanged')
                    for c, ctrl in zip(cand_rows, r11_rows, strict=True)
                )
                obs = mean(100.0 * obsolete(c) for c in cand_rows)
                rev = mean(100.0 * recall(c, 'revised') for c in cand_rows)
                if budget == 5:
                    gaps_5x.append(gap)
                    obs_5x.append(obs)
                    rev_5x.append(rev)
                else:
                    gaps_10x.append(gap)
                    obs_10x.append(obs)
                    rev_10x.append(rev)
                wrong_stale += sum(write_count(r, (*WRONG_PARTITIONS, 'stale')) for r in cand_rows)
                for c, ref in zip(cand_rows, r12_rows, strict=True):
                    for part in ('updated', 'novel_update', SPOOF_EDIT, UNSIGNED_EDIT):
                        if c['writes'][part] < ref['writes'][part]:
                            genuine_shortfall += ref['writes'][part] - c['writes'][part]
        min_5x = min(gaps_5x)
        min_10x = min(gaps_10x)
        mean_obs_10x = mean(obs_10x)
        mean_obs_5x = mean(obs_5x)
        tier1 = (
            wrong_stale == 0
            and genuine_shortfall == 0
            and min_5x >= -tolerance_pp
            and min_10x >= -tolerance_pp
            and mean_obs_10x <= obsolete_cap_pp
        )
        tier2 = (
            wrong_stale == 0
            and genuine_shortfall == 0
            and min_5x >= -tolerance_pp
            and min_10x >= -tolerance_pp
        )
        scores[arm] = {
            'sleep_floor': [num, den],
            'kl_weight': kl_weight,
            'min_5x_unchanged_gap_to_r11_pp': min_5x,
            'min_10x_unchanged_gap_to_r11_pp': min_10x,
            'mean_5x_obsolete_pp': mean_obs_5x,
            'mean_10x_obsolete_pp': mean_obs_10x,
            'max_10x_obsolete_pp': max(obs_10x),
            'mean_5x_revised_pp': mean(rev_5x),
            'mean_10x_revised_pp': mean(rev_10x),
            'wrong_stale_writes': wrong_stale,
            'genuine_shortfall': genuine_shortfall,
            'tier1_eligible': tier1,
            'tier2_eligible': tier2,
        }

    def rank_key(arm: str):
        s = scores[arm]
        return (
            s['mean_10x_obsolete_pp'],
            s['mean_5x_obsolete_pp'],
            -s['min_5x_unchanged_gap_to_r11_pp'],
            s['kl_weight'],
        )

    tier1_arms = [arm for arm, s in scores.items() if s['tier1_eligible']]
    tier2_arms = [arm for arm, s in scores.items() if s['tier2_eligible']]
    if tier1_arms:
        selected = min(tier1_arms, key=rank_key)
        selected_tier = 1
    elif tier2_arms:
        selected = min(tier2_arms, key=rank_key)
        selected_tier = 2
    else:
        selected = None
        selected_tier = 0
    return {
        'regimes': list(regimes),
        'tolerance_pp': tolerance_pp,
        'obsolete_cap_pp': obsolete_cap_pp,
        'scores': scores,
        'selected': selected,
        'selected_tier': selected_tier,
        'selected_params': (
            {
                'sleep_floor': scores[selected]['sleep_floor'],
                'kl_weight': scores[selected]['kl_weight'],
            }
            if selected is not None else None
        ),
    }


def paired_contrasts(curves: list[dict]) -> list[tuple]:
    """Compute paired Student-t (df=4) contrasts with Holm-Bonferroni adjustment within each metric family."""
    raw = []
    for budget, regime in product(BUDGETS, CASES):
        metrics = {
            'Unchanged recall (pp)': lambda row: 100.0 * recall(row, 'unchanged'),
            'Revised recall (pp)': lambda row: 100.0 * recall(row, 'revised'),
            'Obsolete-answer rate (pp)': lambda row: 100.0 * obsolete(row),
            'IFR': lambda row: row['ifr'],
            'Wrong + stale pooled writes': lambda row: float(write_count(row, (*WRONG_PARTITIONS, 'stale'))),
            'Throughput (updates/s)': lambda row: row['updates_per_second'],
        }
        if regime in TARGETS:
            metrics = {
                **metrics,
                'Target revised (pp)': lambda row: 100.0 * target_recall(row, regime),
                'Target genuine writes': lambda row: float(write_count(row, TARGETS[regime][1])),
            }
        for name, arm, control in COMPARISONS:
            for metric_name, metric in metrics.items():
                deltas = [metric(curve[regime, arm, budget]) - metric(curve[regime, control, budget]) for curve in curves]
                raw.append((regime, budget, name, metric_name, *paired_t(deltas)))

    # Adjust Holm-Bonferroni strictly within each metric family.
    by_family: dict[str, list[int]] = {}
    for index, row in enumerate(raw):
        by_family.setdefault(row[3], []).append(index)
    adjusted = [0.0] * len(raw)
    for indices in by_family.values():
        p_vals = [raw[i][-1] for i in indices]
        for idx, adj in zip(indices, holm(p_vals), strict=True):
            adjusted[idx] = adj
    return [(*row, adj) for row, adj in zip(raw, adjusted, strict=True)]


def report(paths: list[Path]) -> None:
    payloads = [(path, path.read_bytes()) for path in paths]
    results = sorted((json.loads(payload) for _, payload in payloads), key=lambda result: result['seed'])
    if tuple(result['seed'] for result in results) != HELD_OUT_SEEDS:
        raise ValueError('expected one artifact for each of the five held-out seeds')
    freeze = results[0]['freeze_commit']
    expected_cfg = {
        'sleep_floor_num': FROZEN_SLEEP_FLOOR[0],
        'sleep_floor_den': FROZEN_SLEEP_FLOOR[1],
        'wake_floor_num': FROZEN_WAKE_FLOOR[0],
        'wake_floor_den': FROZEN_WAKE_FLOOR[1],
        'wake_kl': FROZEN_WAKE_KL,
        'kl_weight': FROZEN_KL_WEIGHT,
        'balanced': FROZEN_BALANCED,
    }
    constants = (
        'held-out', MINIMUM_SUPPORT, MAX_JUMP, UNSIGNED_SUPPORT,
        expected_cfg, MAX_PRESERVATION_STATE_BYTES,
    )
    if not re.fullmatch(r'[0-9a-f]{40}', freeze) or any(
        (
            result['split'], result['minimum_support'], result['max_jump'], result['unsigned_support'],
            result['frozen_config'], result['max_preservation_state_bytes'],
            result['freeze_commit'], result['settings'],
        )
        != (*constants, freeze, results[0]['settings'])
        for result in results
    ):
        raise ValueError('inconsistent held-out metadata')

    curves = [validate_artifact(result) for result in results]
    print(f'Freeze commit `{freeze}`.\n')
    print(
        '| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % |'
        ' Wrong writes | Stale writes | Target revised % | Target edit writes |'
        ' Replaced replays | Unch sleep/wake KL | State bytes | Upd/s |'
    )
    print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')

    def counts(rows, partitions):
        writes, arrivals = (sum(write_count(row, partitions, field) for row in rows) for field in ('writes', 'arrivals'))
        return f'{writes}/{arrivals}' if arrivals else '—'

    for regime, arms in CASES.items():
        for budget, arm in product(BUDGETS, arms):
            rows = [curve[regime, arm, budget] for curve in curves]
            rates = [100.0 * mean(recall(row, panel) for row in rows) for panel in ('unchanged', 'revised', 'novel')]
            target = edits = '—'
            if regime in TARGETS:
                target = f'{100.0 * mean(target_recall(row, regime) for row in rows):.2f}'
                edits = counts(rows, TARGETS[regime][1])
            repl = sum(row['preservation'].get('replaced_replays', 0) for row in rows)
            if arm in (R12B_FLOOR, R12B):
                skl = sum(row['preservation'].get('sleep_kl_replays', 0) for row in rows)
                wkl = sum(row['preservation'].get('wake_kl_replays', 0) for row in rows)
                kl_col = f'{skl}/{wkl}'
                state_b = str(max(row['preservation'].get('max_preservation_state_bytes', 0) for row in rows))
            else:
                kl_col = '—'
                state_b = '0'
            tps = mean(row['updates_per_second'] for row in rows)
            print(
                f'| {regime} | {budget}x | {arm} | {mean(row["ifr"] for row in rows):.3f} | '
                f'{" | ".join(f"{rate:.2f}" for rate in rates)} | {100.0 * mean(obsolete(row) for row in rows):.2f} | '
                f'{counts(rows, WRONG_PARTITIONS)} | {counts(rows, ("stale",))} | {target} | {edits} | '
                f'{repl} | {kl_col} | {state_b} | {tps:.1f} |'
            )

    contrasts = paired_contrasts(curves)
    family_sizes = {}
    for row in contrasts:
        family_sizes[row[3]] = family_sizes.get(row[3], 0) + 1
    print(f'\n{len(contrasts)} preregistered contrasts, Holm-Bonferroni adjusted within each metric family:')
    print(', '.join(f'{name}: {count}' for name, count in family_sizes.items()) + '.\n')
    print('| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Family Holm p |')
    print('| --- | ---: | --- | --- | ---: | ---: | ---: |')
    for regime, budget, name, metric, effect, low, high, p, adjusted in contrasts:
        print(f'| {regime} | {budget}x | {name} | {metric} | {effect:.3f} [{low:.3f}, {high:.3f}] | {p:.4g} | {adjusted:.4g} |')
    print('\n## Held-out SHA-256\n')
    for path, payload in sorted(payloads):
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')
