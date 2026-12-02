"""Wave 29 freeze verification, artifact validation, dev confirmation and paired (df=4, Holm) reporting."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from math import hypot, isfinite, sqrt
from pathlib import Path
import re
from statistics import mean, stdev

from tmt.runtime.distraction_conflict import BUDGETS
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED
from tmt.runtime.distraction_conflict_report import git_snapshot, recall, validate_run
from tmt.runtime.distraction_preservation import (
    AUDIT_PARTITIONS, R11, R12, R12B, SPOOF_EDIT, SPOOF_ROW, STATS_KEYS, WRONG_PARTITIONS,
)
from tmt.runtime.distraction_preservation_report import select_preservation
from tmt.runtime.distraction_rev_control_report import holm, paired_t
from tmt.runtime.distraction_trust import SPOOFED
from tmt.runtime.w29_hybrid_unlearning import (
    BACKBONES, BASE_COMMIT, CASES, DEV_CONTESTED, FROZEN_KL_WEIGHT, FROZEN_SLEEP_FLOOR, GATES, HELD_OUT_SEEDS,
    HYBRID, HYBRID_DIM, MAX_PARAM_GAP, MAX_SIDECAR_BYTES, PREREGISTRATION, SWA_WINDOW, TMT0, frozen_config,
)

TARGET_PROBES = {'spoof_target': 19}
MARGIN_PP = -2.0
BUDGET_UPDATES = 960
METRICS = (
    'Unchanged recall (pp)', 'Revised recall (pp)', 'Obsolete-answer rate (pp)', 'IFR',
    'Wrong + stale pooled writes', 'Genuine pooled writes',
)


def verify_freeze(freeze: str, repository: Path, *, snapshot=git_snapshot) -> None:
    if not isinstance(freeze, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze):
        raise ValueError('provide the complete lowercase 40-character freeze SHA')
    head, parents, changes = snapshot(repository)
    if head != freeze or parents != [BASE_COMMIT] or not (repository / PREREGISTRATION).is_file():
        raise ValueError('checkout must be at the preregistered Wave 29 freeze directly on the Wave 27 showcase base')
    if changes:
        raise ValueError('freeze checkout must be clean outside ignored paths')


def write_count(row: dict, partitions: tuple[str, ...], field: str = 'writes') -> int:
    return sum(row[field][part] for part in partitions)


def obsolete(row: dict) -> float:
    score = row['panels']['revised']
    return score['alternative_hits'] / score['probes']


def genuine_partitions(regime: str) -> tuple[str, ...]:
    return ('updated', 'novel_update') + ((SPOOF_EDIT,) if regime == SPOOFED else ())


def metric_value(name: str, row: dict, regime: str) -> float:
    if name == 'Unchanged recall (pp)':
        return 100.0 * recall(row, 'unchanged')
    if name == 'Revised recall (pp)':
        return 100.0 * recall(row, 'revised')
    if name == 'Obsolete-answer rate (pp)':
        return 100.0 * obsolete(row)
    if name == 'IFR':
        return row['ifr']
    if name == 'Wrong + stale pooled writes':
        return float(write_count(row, (*WRONG_PARTITIONS, 'stale')))
    if name == 'Genuine pooled writes':
        return float(write_count(row, genuine_partitions(regime)))
    raise KeyError(name)


def validate_artifact(result: dict, *, strict_safety: bool = True) -> dict:
    """Validate one seed artifact; returns {(backbone, regime, arm, budget): row}.

    With strict_safety=False the replay-floor and sidecar-size checks are left to hard_constraint_violations so the
    report can summarise them in one banner instead of aborting on the first.
    """
    if tuple(result['backbones']) != BACKBONES:
        raise ValueError('artifact must hold exactly the tmt0 and tmt0x3+swa backbones')
    rows: dict[tuple, dict] = {}
    for backbone in BACKBONES:
        meta = result['backbones'][backbone]
        subset = {
            'rows': [row for row in result['rows'] if row['backbone'] == backbone],
            'invariance': result['invariance'][backbone],
            'focus_step': meta['focus_step'],
        }
        for (regime, arm, budget), row in validate_run(subset, cases=CASES, partitions=AUDIT_PARTITIONS).items():
            rows[backbone, regime, arm, budget] = row
    if len(rows) != len(result['rows']):
        raise ValueError('unexpected extra rows')
    counts = {backbone: result['backbones'][backbone]['parameters'] for backbone in BACKBONES}
    if abs(counts[HYBRID] - counts[TMT0]) / counts[TMT0] > MAX_PARAM_GAP:
        raise ValueError('backbones are not parameter-matched within 2%')
    for backbone in BACKBONES:
        if result['backbones'][backbone]['causality_delta'] != 0.0:
            raise ValueError(f'{backbone} future-token causality delta is not exactly 0.0')
    if result['backbones'][HYBRID]['focus_step'] != result['backbones'][TMT0]['focus_step']:
        raise ValueError('focus optimizer budgets differ across backbones')
    for (backbone, regime, arm, budget), row in rows.items():
        reference = rows[TMT0, regime, GATES[0], budget]
        if row['arrivals'] != reference['arrivals']:
            raise ValueError('arrival counts differ by arm or backbone')
        if row['updates'] != BUDGET_UPDATES * budget or row['optimizer_step'] != result['backbones'][backbone]['focus_step'] + row['updates']:
            raise ValueError('update budget differs from the matched budget')
        if regime == SPOOFED and row['panels']['spoof_target']['probes'] != TARGET_PROBES['spoof_target']:
            raise ValueError('invalid target cohort probe counts')
        pres = row.get('preservation')
        if pres is None or any(key not in pres for key in STATS_KEYS):
            raise ValueError('incomplete preservation counters')
        if strict_safety and pres['floor_violations'] != 0:
            raise ValueError('replay floor invariant violated')
        if strict_safety and pres['max_preservation_state_bytes'] > MAX_SIDECAR_BYTES:
            raise ValueError('sidecar state exceeds the 1 KB cap')
        if pres['replay_pool_bytes'] != reference['preservation']['replay_pool_bytes']:
            raise ValueError('replay pool byte budget differs across arms or backbones')
        if not all(isfinite(row[key]) and row[key] > 0 for key in ('train_seconds', 'updates_per_second')):
            raise ValueError('invalid throughput telemetry')
    return rows


def dev_confirmation(results: list[dict]) -> dict:
    """Re-run the audited Wave 27 R12b selector on the hybrid's dev rows (all five candidates, contested regimes)."""
    hybrid_only = [
        {'seed': result['seed'], 'rows': [row for row in result['rows'] if row['backbone'] == HYBRID]}
        for result in results
    ]
    chosen = select_preservation(hybrid_only, regimes=DEV_CONTESTED)
    expected = {'sleep_floor': list(FROZEN_SLEEP_FLOOR), 'kl_weight': FROZEN_KL_WEIGHT}
    frozen_arm = frozen_config().label()
    chosen['frozen_params'] = expected
    chosen['frozen_confirmed'] = chosen['selected_params'] == expected
    chosen['frozen_tier1_eligible'] = chosen['scores'][frozen_arm]['tier1_eligible']
    return chosen


def stats_of(deltas: list[float]) -> dict:
    center, low, high, p = paired_t(deltas)
    se = stdev(deltas) / sqrt(len(deltas))
    return {'mean': center, 'low': low, 'high': high, 'p': p, 'se': se}


def one_sided_greater_p(deltas: list[float], margin: float) -> float:
    """Exact df=4 one-sided p for H0: mean <= margin vs H1: mean > margin."""
    center = mean(deltas)
    se = stdev(deltas) / sqrt(len(deltas))
    if se == 0:
        return 0.0 if center > margin else 1.0
    t = (center - margin) / se
    scale = hypot(abs(t), 2.0)
    gap = (4 / scale) / (scale + abs(t))
    two_sided = 0.5 * gap**2 * (3 - gap)
    return two_sided / 2 if t > 0 else 1.0 - two_sided / 2


def get(curve: dict, backbone: str, regime: str, arm: str, budget: int, metric: str) -> float:
    return metric_value(metric, curve[backbone, regime, arm, budget], regime)


def contrast_series(curves: list[dict], kind: str, regime: str, budget: int, metric: str) -> list[float]:
    """Per-seed paired differences. kind is 'bb:<gate>', 'gate:<backbone>:<arm>:<control>' or 'did'."""
    def value(curve, backbone, arm):
        return get(curve, backbone, regime, arm, budget, metric)

    if kind.startswith('bb:'):
        gate = kind[3:]
        return [value(c, HYBRID, gate) - value(c, TMT0, gate) for c in curves]
    if kind.startswith('gate:'):
        _, backbone, arm, control = kind.split(':')
        return [value(c, backbone, arm) - value(c, backbone, control) for c in curves]
    if kind == 'did':
        return [
            (value(c, HYBRID, R12B) - value(c, HYBRID, R12)) - (value(c, TMT0, R12B) - value(c, TMT0, R12))
            for c in curves
        ]
    raise KeyError(kind)


CONTRAST_KINDS = (
    *((f'bb:{gate}', f'hybrid - tmt0 | {gate}') for gate in GATES),
    *((f'gate:{bb}:{arm}:{control}', f'{arm} - {control} | {bb}')
      for bb in BACKBONES for arm, control in ((R12, R11), (R12B, R12))),
    ('did', 'DiD (R12b - R12): hybrid - tmt0'),
)

# Confirmatory family (Holm m = 4). Two-sided exact df=4 t tests, except P3 (one-sided non-inferiority).
PRIMARY = (
    ('P1', 'repeated-stale 5x obsolete lag shrinks (DiD, expect < 0)', 'did', REPEATED, 5, 'Obsolete-answer rate (pp)', 'two-sided'),
    ('P2', 'repeated-stale 5x revised lag shrinks (DiD, expect > 0)', 'did', REPEATED, 5, 'Revised recall (pp)', 'two-sided'),
    ('P3', 'hybrid R12b - hybrid R11 unchanged recall >= -2 pp at repeated-stale 5x', f'gate:{HYBRID}:{R12B}:{R11}', REPEATED, 5, 'Unchanged recall (pp)', 'non-inferiority'),
    ('P4', 'contested-fresh 5x acceleration: R12 obsolete hybrid - tmt0 (expect < 0)', f'bb:{R12}', FRESH, 5, 'Obsolete-answer rate (pp)', 'two-sided'),
)


def paired_contrasts(curves: list[dict]) -> list[tuple]:
    raw = []
    for metric, regime, budget, (kind, label) in product(METRICS, CASES, BUDGETS, CONTRAST_KINDS):
        raw.append((regime, budget, label, metric, *paired_t(contrast_series(curves, kind, regime, budget, metric))))
    by_family: dict[str, list[int]] = {}
    for index, row in enumerate(raw):
        by_family.setdefault(row[3], []).append(index)
    adjusted = [0.0] * len(raw)
    for indices in by_family.values():
        for index, value in zip(indices, holm([raw[i][-1] for i in indices]), strict=True):
            adjusted[index] = value
    return [(*row, adj) for row, adj in zip(raw, adjusted, strict=True)]


def primary_tests(curves: list[dict]) -> list[dict]:
    rows = []
    for name, text, kind, regime, budget, metric, mode in PRIMARY:
        deltas = contrast_series(curves, kind, regime, budget, metric)
        stats = stats_of(deltas)
        p = one_sided_greater_p(deltas, MARGIN_PP) if mode == 'non-inferiority' else stats['p']
        rows.append({'name': name, 'text': text, 'mode': mode, **stats, 'p_test': p})
    for row, adj in zip(rows, holm([row['p_test'] for row in rows]), strict=True):
        row['holm'] = adj
    return rows


def _counts(rows, partitions):
    writes, arrivals = (sum(write_count(row, partitions, field) for row in rows) for field in ('writes', 'arrivals'))
    return f'{writes}/{arrivals}' if arrivals else '—'


class HardConstraintViolation(RuntimeError):
    """A preregistered hard safety constraint failed; the experiment is failed and no pass tables are valid."""


def hard_constraint_violations(curves: list[dict]) -> list[str]:
    """Every violated hard safety constraint across all seeds and cells (empty when the run is clean)."""
    found = []
    for seed_index, curve in enumerate(curves):
        for (backbone, regime, gate, budget), row in curve.items():
            where = f'seed#{seed_index} {backbone} {regime} {gate} {budget}x'
            if gate in (R12, R12B):
                bad = write_count(row, (*WRONG_PARTITIONS, 'stale'))
                if bad:
                    found.append(f'{where}: {bad} wrong/stale pooled writes (must be 0 under R12/R12b)')
            size = row['preservation']['max_preservation_state_bytes']
            if size > MAX_SIDECAR_BYTES:
                found.append(f'{where}: sidecar state {size} B exceeds {MAX_SIDECAR_BYTES} B cap')
            floor = row['preservation']['floor_violations']
            if floor:
                found.append(f'{where}: {floor} replay-floor violation(s)')
    return found


def report(paths: list[Path]) -> None:
    payloads = [(path, path.read_bytes()) for path in paths]
    results = sorted((json.loads(payload) for _, payload in payloads), key=lambda result: result['seed'])
    if tuple(result['seed'] for result in results) != HELD_OUT_SEEDS:
        raise ValueError('expected one artifact for each of the five held-out seeds')
    freeze = results[0]['freeze_commit']
    expected_cfg = {
        'sleep_floor_num': FROZEN_SLEEP_FLOOR[0], 'sleep_floor_den': FROZEN_SLEEP_FLOOR[1],
        'wake_floor_num': 1, 'wake_floor_den': 1, 'wake_kl': True, 'kl_weight': FROZEN_KL_WEIGHT, 'balanced': True,
    }
    if not re.fullmatch(r'[0-9a-f]{40}', freeze) or any(
        (result['split'], result['frozen_config'], result['max_sidecar_bytes'], result['freeze_commit'], result['settings'])
        != ('held-out', expected_cfg, MAX_SIDECAR_BYTES, freeze, results[0]['settings'])
        for result in results
    ):
        raise ValueError('inconsistent held-out metadata')

    curves = [validate_artifact(result, strict_safety=False) for result in results]
    violations = hard_constraint_violations(curves)
    if violations:
        banner = (
            'HARD-CONSTRAINT VIOLATION — EXPERIMENT FAILED\n'
            f'{len(violations)} violation(s); no confirmatory or exploratory tables are valid.\n'
            + '\n'.join(f'- {item}' for item in violations[:20])
            + (f'\n- ... and {len(violations) - 20} more' if len(violations) > 20 else '')
        )
        print(banner)
        raise HardConstraintViolation(banner)
    counts = results[0]['backbones']
    print(f'Freeze commit `{freeze}`.\n')
    print(
        f'Backbones: `tmt0` {counts[TMT0]["parameters"]:,} params; `tmt0x3+swa` (dim {HYBRID_DIM}, W={SWA_WINDOW}) '
        f'{counts[HYBRID]["parameters"]:,} params '
        f'({100 * (counts[HYBRID]["parameters"] - counts[TMT0]["parameters"]) / counts[TMT0]["parameters"]:+.2f}%). '
        f'Max future-token causality delta: {max(r["backbones"][bb]["causality_delta"] for r in results for bb in BACKBONES)}.\n'
    )
    print(
        '| Regime | Budget | Backbone | Gate | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % |'
        ' Wrong writes | Stale writes | Genuine writes | Sidecar B | Upd/s |'
    )
    print('| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for regime, budget, backbone, gate in product(CASES, BUDGETS, BACKBONES, GATES):
        rows = [curve[backbone, regime, gate, budget] for curve in curves]
        rates = [100.0 * mean(recall(row, panel) for row in rows) for panel in ('unchanged', 'revised', 'novel')]
        sidecar = max(row['preservation']['max_preservation_state_bytes'] for row in rows) if gate == R12B else 0
        print(
            f'| {regime} | {budget}x | {backbone} | {gate} | {mean(row["ifr"] for row in rows):.3f} | '
            f'{" | ".join(f"{rate:.2f}" for rate in rates)} | {100.0 * mean(obsolete(row) for row in rows):.2f} | '
            f'{_counts(rows, WRONG_PARTITIONS)} | {_counts(rows, ("stale",))} | '
            f'{_counts(rows, genuine_partitions(regime))} | {sidecar} | '
            f'{mean(row["updates_per_second"] for row in rows):.1f} |'
        )

    bad = [
        (backbone, regime, gate, budget, write_count(curve[backbone, regime, gate, budget], (*WRONG_PARTITIONS, 'stale')))
        for curve in curves for backbone, regime, gate, budget in product(BACKBONES, CASES, (R12, R12B), BUDGETS)
        if write_count(curve[backbone, regime, gate, budget], (*WRONG_PARTITIONS, 'stale'))
    ]
    print(f'\nWrong/stale pooled writes under R12 and R12b across all cells: {sum(item[-1] for item in bad)} ({len(bad)} nonzero cells).')

    print('\n### Confirmatory family (Holm m = 4)\n')
    print('| Id | Test | Mode | Mean paired effect [95% CI] | p (test) | Holm p |')
    print('| --- | --- | --- | ---: | ---: | ---: |')
    for row in primary_tests(curves):
        print(
            f'| {row["name"]} | {row["text"]} | {row["mode"]} | {row["mean"]:.3f} [{row["low"]:.3f}, {row["high"]:.3f}] | '
            f'{row["p_test"]:.4g} | {row["holm"]:.4g} |'
        )

    contrasts = paired_contrasts(curves)
    sizes: dict[str, int] = {}
    for row in contrasts:
        sizes[row[3]] = sizes.get(row[3], 0) + 1
    print(f'\n### Exploratory contrasts: {len(contrasts)} total, Holm-Bonferroni within each metric family (m = {sizes[METRICS[0]]} each)\n')
    print('| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Family Holm p |')
    print('| --- | ---: | --- | --- | ---: | ---: | ---: |')
    for regime, budget, name, metric, effect, low, high, p, adjusted in contrasts:
        print(f'| {regime} | {budget}x | {name} | {metric} | {effect:.3f} [{low:.3f}, {high:.3f}] | {p:.4g} | {adjusted:.4g} |')
    print('\n## Held-out SHA-256\n')
    for path, payload in sorted(payloads):
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')


__all__ = ['HardConstraintViolation', 'hard_constraint_violations', 'verify_freeze', 'validate_artifact', 'dev_confirmation', 'paired_contrasts', 'primary_tests', 'report', 'SPOOF_ROW']
