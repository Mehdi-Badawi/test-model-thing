#!/usr/bin/env python3
"""Verify a complete R10 stability evaluation and compute paired Student-t intervals."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from audit_distraction_r10 import REGIMES as AUDIT_REGIMES
from audit_distraction_r10_stability import CHECKPOINTS, INVARIANTS, WRAPPER_INTERVENTIONS
from run_distraction_r10_stability import ARMS, BASELINES, BUDGETS, CANDIDATE, REGIMES, SEEDS, write_json
from tmt.runtime.distraction_benchmark import UNIFIED_ARMS
from tmt.runtime.distraction_content import R10_SETTINGS, STABLE_CONTENT_SETTINGS


DIGEST = 'schedule_and_training_input_sha256'
METRICS = {
    'stable_recall': ('metrics', 'stable_greedy_prefix_accuracy'),
    'revision_recall': ('metrics', 'updated_greedy_prefix_accuracy'),
    'novel_recall': ('metrics', 'novel_important_recall'),
    'fixed_chatter_rejection': ('chatter_rejection', 'standard'),
    'familiar_chatter_rejection': ('chatter_rejection', 'familiar'),
    'novel_chatter_rejection': ('chatter_rejection', 'novel'),
    'ifr': ('metrics', 'importance_filtering_ratio'),
}
T_975 = {3: 4.3026527297, 5: 2.7764451052}


class InvariantViolation(ValueError):
    """A perturbation changed the schedule or inputs supplied to the optimizer."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_invariant(reference, observed, intervention, budget):
    if reference[DIGEST] != observed[DIGEST]:
        raise InvariantViolation(f'{intervention} changed the schedule or optimizer inputs at {budget}x')


def check_audit(audit, seeds):
    require(audit['settings'] == asdict(STABLE_CONTENT_SETTINGS), 'incorrect audit settings')
    require(set(audit['seeds']) == {str(seed) for seed in seeds}, 'incomplete audit seed coverage')
    for cells in audit['seeds'].values():
        require(set(cells) == set(AUDIT_REGIMES), 'incomplete audit regime coverage')
        for regime, cell in cells.items():
            require(cell['variable_lengths'] == dict.fromkeys(('1', '2', '3', '4'), 720), 'invalid wrapper lengths')
            require(cell['changed_labels'] > 0, 'partition labels stayed unchanged')
            require(
                cell['changed_wrappers'] == dict.fromkeys(WRAPPER_INTERVENTIONS, 2880),
                'rekey failed to change every first token',
            )
            require(set(cell['reference']) == set(CHECKPOINTS), 'missing audit checkpoints')
            for budget in CHECKPOINTS:
                reference = cell['reference'][budget]
                for name in INVARIANTS:
                    observed = cell['traces'][name][budget]
                    require_invariant(reference, observed, name, budget)
                    if name in WRAPPER_INTERVENTIONS:
                        require(reference == observed, f'{name} changed counts at {budget}x')
                malformed = cell['traces']['malformed'][budget]
                require(malformed['arrivals'] == reference['arrivals'], 'malformed probe changed arrivals')
                require(not any(malformed['used'].values()), 'malformed body was trained')
                require(not any(malformed['admitted'].values()), 'malformed body was admitted')
                if regime == 'persistent':
                    observed = cell['traces']['boundary-role-swap'][budget]
                    require_invariant(reference, observed, 'boundary-role-swap', budget)
                    for field in ('arrivals', 'used', 'admitted'):
                        require(observed[field]['noise'] == reference[field]['novel_update'], 'broken role swap')
                        require(observed[field]['novel_update'] == reference[field]['noise'], 'broken role swap')
                    require(not (reference['used']['noise'] or reference['used']['novel_update']), 'boundary leak')


def check_rows(run, seed, arms):
    require(run['seed'] == seed and run['focus_target_tokens'] == 2592, 'unexpected seed or focus budget')
    rows = {(row['arm'], row['multiple']): row for row in run['curve']}
    expected = {(arm, budget) for arm in arms for budget in BUDGETS}
    require(set(rows) == expected and len(rows) == len(run['curve']), 'incomplete or duplicated checkpoint coverage')
    for (arm, budget), row in rows.items():
        arrivals = row['arrivals']
        used = row['trained_arrivals']
        require(sum(arrivals.values()) == row['stream_records'] == 288 * budget, 'incorrect arrival budget')
        require(set(arrivals) == set(used), 'incomplete arrival counts')
        require(all(0 <= used[key] <= count for key, count in arrivals.items()), 'incorrect trained-arrival count')
        updates = 0 if arm == 'R0' else 2592 * budget
        require(row['stream_target_tokens'] == 2592 * budget, 'incorrect stream target-token budget')
        require(row['updates'] == updates and row['optimizer_step'] == 3888 + updates, 'incorrect optimizer budget')
        require(sum(row['trained_records'].values()) == updates // 9, 'incorrect training-record count')
        require(isfinite(row['metrics']['importance_filtering_ratio']), 'nonfinite IFR')
        if arm != 'R0':
            sleep = row['sleep']
            require(sleep['wake_updates'] == sleep['sleep_updates'] == updates // 2, 'unmatched wake and sleep budget')
    return rows


def check_trace_row(trace, row):
    for report_key, trace_key in (('arrivals', 'arrivals'), ('trained_arrivals', 'used')):
        require(
            {k: v for k, v in row[report_key].items() if v} == {k: v for k, v in trace[trace_key].items() if v},
            f'{trace_key} differs between the audit and model run',
        )
    require(
        {k: v for k, v in row['sleep']['buffer_admitted_records'].items() if v} ==
        {k: v for k, v in trace['admitted'].items() if v}, 'admissions differ between the audit and model run',
    )
    require_invariant(trace, row['sleep'], row['arm'], row['multiple'])


def check_control(control, seed):
    require(control['seed'] == seed and control['regime'] == 'hard-adversarial', 'incorrect control seed or regime')
    require(control['settings'] == asdict(UNIFIED_ARMS['FirstToken']), 'incorrect control settings')
    source = 'reference'
    intervention = 'single-token-rekey'
    rows = {name: check_rows(control['runs'][name], seed, ('FirstToken',)) for name in (source, intervention)}
    require(rows[source]['FirstToken', 0]['metrics'] == rows[intervention]['FirstToken', 0]['metrics'], 'control 0x mismatch')
    detected = {}
    for checkpoint in CHECKPOINTS:
        original = control['traces'][source][checkpoint]
        changed = control['traces'][intervention][checkpoint]
        for name, trace in ((source, original), (intervention, changed)):
            check_trace_row(trace, rows[name]['FirstToken', int(checkpoint)])
        require(original['arrivals'] == changed['arrivals'], 'rekey changed control arrival counts')
        require(any(original['admitted'].values()) and not any(changed['admitted'].values()), 'control admission leak missing')
        try:
            require_invariant(original, changed, intervention, checkpoint)
        except InvariantViolation as error:
            detected[checkpoint] = str(error)
        else:
            raise ValueError(f'FirstToken passed the invariance check at {checkpoint}x')
    return detected


def paired_interval(values):
    center = mean(values)
    half_width = T_975[len(values)] * stdev(values) / sqrt(len(values))
    return {'n': len(values), 'mean': center, 'low': center - half_width, 'high': center + half_width}


def summarize(rows, seeds):
    summary = {}
    for regime in REGIMES:
        summary[regime] = {}
        for budget in BUDGETS[1:]:
            metrics = {}
            for metric, (field, key) in METRICS.items():
                values = {
                    arm: [rows[seed, regime][arm, budget][field].get(key) for seed in seeds] for arm in ARMS
                }
                if all(value is None for series in values.values() for value in series):
                    continue
                require(
                    all(value is not None and isfinite(value) for series in values.values() for value in series),
                    f'incomplete values for {regime} {budget}x {metric}',
                )
                metrics[metric] = {
                    'values_by_seed': {arm: dict(zip(seeds, series, strict=True)) for arm, series in values.items()},
                    'means': {arm: mean(series) for arm, series in values.items()},
                    'candidate_minus_baseline': {
                        baseline: paired_interval([a - b for a, b in zip(values[CANDIDATE], values[baseline], strict=True)])
                        for baseline in BASELINES
                    },
                }
            summary[regime][str(budget)] = metrics
    return summary


def verify(directory, split, freeze):
    def read(name):
        return json.loads((directory / name).read_bytes())

    seeds = SEEDS[split]
    require(read('freeze-receipt.json') == {
        'freeze': freeze, 'split': split, 'clean_before': True, 'clean_after': True, 'exit_code': 0,
    }, 'invalid freeze receipt')
    protocol = read('protocol.json')
    require(
        protocol['freeze'] == freeze and protocol['split'] == split and protocol['device'] == 'cpu'
        and tuple(protocol['seeds']) == seeds and tuple(protocol['regimes']) == tuple(REGIMES)
        and tuple(protocol['arms']) == ARMS and tuple(protocol['budgets']) == BUDGETS
        and (protocol['focus_epochs'], protocol['warmup_epochs']) == (12, 6)
        and protocol['candidate'] == asdict(STABLE_CONTENT_SETTINGS) and protocol['legacy_r10'] == asdict(R10_SETTINGS)
        and (split == 'dev' or protocol['fresh_comparators']), 'invalid matrix protocol',
    )
    audit = read('audit.json')
    check_audit(audit, seeds)
    matrix = {}
    for seed in seeds:
        for regime in REGIMES:
            cell = read(f'matrix-{seed}-{regime}.json')
            require(cell['regime'] == regime, 'incorrect benchmark regime')
            rows = check_rows(cell['run'], seed, ARMS)
            for (arm, budget), row in rows.items():
                reference = rows['R0', budget]
                require(reference['arrivals'] == row['arrivals'], 'unpaired arrivals')
                if budget == 0:
                    require(reference['metrics'] == row['metrics'], f'unpaired 0x metrics for {arm}')
                elif arm == CANDIDATE:
                    trace = audit['seeds'][str(seed)][regime]['reference'][str(budget)]
                    check_trace_row(trace, row)
            matrix[seed, regime] = rows
    detection = check_control(read('first-token-control.json'), seeds[0])
    return {'seed_order': seeds, 'first_token_control_detected': detection, 'checkpoints': summarize(matrix, seeds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=SEEDS)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--freeze', required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = verify(args.directory, args.split, args.freeze)
    if args.output:
        write_json(args.output, summary)
    for path in sorted(args.directory.glob('*.json')):
        print(f'{sha256(path.read_bytes()).hexdigest()}  {path.name}')


if __name__ == '__main__':
    main()
