#!/usr/bin/env python3
"""Verify Wave 24 accounting and calculate seed-paired contrasts."""
import argparse
from itertools import product
import json
from math import hypot, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from run_distraction_r10_factored import ARMS, BUDGETS, REGIMES, SEEDS, protocol, validate_seeds, write_json
from tmt.runtime.distraction_cadence import ATTACK_CYCLES


LR_PAIRS = (('R10-1.00', 'R10-0.60'), ('R10-stable-1.00', 'R10-stable-0.60'), ('cadence-off-1.00', 'cadence-off-0.60'))
CADENCE_PAIRS = tuple((f'cadence-off-{lr}', f'R10-stable-{lr}') for lr in ('1.00', '0.60'))
SCHEDULE_PAIRS = tuple((f'R10-{lr}', f'cadence-off-{lr}') for lr in ('1.00', '0.60'))
COMPARATORS = tuple((arm, 'R10-stable-0.60') for arm in ('R8-Conflict', 'Online'))
STRESS = ('cadence-matched', 'phase-shifted')
DIGEST = 'schedule_and_training_input_sha256'
BASE_METRICS = {
    'stable_recall': 'stable_greedy_prefix_accuracy', 'stable_nll': 'stable_target_span_nll',
    'revision_recall': 'updated_greedy_prefix_accuracy', 'novel_recall': 'novel_important_recall',
    'ifr': 'importance_filtering_ratio',
}
T_975 = {2: 4.3026527297, 4: 2.7764451052}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def load_matrix(directory, split, freeze):
    receipt = read(directory / 'protocol.json')
    seeds = validate_seeds(split, receipt['seeds'])
    require(receipt == json.loads(json.dumps(protocol(split, freeze, seeds))), 'unexpected run protocol')
    if split == 'heldout':
        frozen = {'head': freeze, 'clean': True}
        require(bool(freeze), 'missing freeze SHA')
        require(read(directory / 'preflight.json') == frozen, 'invalid preflight receipt')
        require(read(directory / 'postflight.json') == {**frozen, 'exit_code': 0}, 'invalid postflight receipt')
    pairs = tuple(product(REGIMES, seeds))
    expected = {f'matrix-{seed}-{regime}.json' for regime, seed in pairs}
    require({path.name for path in directory.glob('matrix-*.json')} == expected, 'incomplete evaluation matrix')
    matrix = {}
    for regime, seed in pairs:
        shard = read(directory / f'matrix-{seed}-{regime}.json')
        run = shard['run']
        rows = {(row['arm'], row['multiple']): row for row in run['curve']}
        require(shard['regime'] == regime and run['seed'] == seed, 'shard metadata mismatch')
        require(set(rows) == set(product(ARMS, BUDGETS)) and len(rows) == len(run['curve']), 'invalid arm or budget coverage')
        require(run['focus_target_tokens'] == 2592, 'invalid focus budget')
        reference = ARMS[0]
        for (arm, budget), row in rows.items():
            context = f'{regime}/{seed}/{arm}/{budget}x'
            updates = 2592 * budget
            arrivals, used = row['arrivals'], row['trained_arrivals']
            require(row['updates'] == updates and row['optimizer_step'] == 3888 + updates, f'optimizer budget mismatch: {context}')
            require(sum(row['trained_records'].values()) * 9 == updates, f'record budget mismatch: {context}')
            require(sum(arrivals.values()) == row['stream_records'] == 288 * budget, f'exposure mismatch: {context}')
            require(arrivals == rows[reference, budget]['arrivals'], f'unpaired exposure: {context}')
            require(arrivals.keys() == used.keys() and all(0 <= used[k] <= n for k, n in arrivals.items()), f'invalid usage: {context}')
            require(row['metrics']['importance_filtering_ratio'] > 0, f'invalid IFR: {context}')
            if arm == 'Online':
                require(used == arrivals, f'online skipped arrivals: {context}')
            else:
                sleep = row['sleep']
                require(sleep['wake_updates'] == sleep['sleep_updates'] == updates // 2, f'wake/sleep mismatch: {context}')
            if budget == 0:
                require(row['metrics'] == rows[reference, 0]['metrics'], f'unpaired 0x metrics: {context}')
            if regime in STRESS:
                for name, cycles in ATTACK_CYCLES.items():
                    require(arrivals[name] == len(cycles) * budget // 5, f'attack exposure mismatch: {context}/{name}')
        for (base, low), budget in product(LR_PAIRS, BUDGETS):
            require(rows[base, budget]['sleep'][DIGEST] == rows[low, budget]['sleep'][DIGEST], 'LR changed optimizer inputs')
        matrix[regime, seed] = rows
    for seed, arm, budget in product(seeds, ARMS, BUDGETS):
        aligned, shifted = (matrix[regime, seed][arm, budget] for regime in STRESS)
        require(aligned['arrivals'] == shifted['arrivals'], 'shift changed exposure counts')
        require(matrix[STRESS[0], seed][arm, 0]['metrics'] == matrix[STRESS[1], seed][arm, 0]['metrics'], 'shift changed 0x metrics')
    return matrix


def paired(values):
    """Two-sided t-test and pointwise 95% CI, with exact tails at df 2 and 4."""
    n = len(values)
    df = n - 1
    require(df in T_975 and all(map(isfinite, values)), 'expected three or five finite paired differences')
    difference = mean(values)
    se = stdev(values) / sqrt(n)
    margin = T_975[df] * se
    if se == 0:
        # A constant nonzero difference has no defined t statistic.
        p = 1.0 if difference == 0 else None
    else:
        t = abs(difference) / se
        hyp = hypot(t, sqrt(df))
        x = t / hyp
        complement = (sqrt(df) / hyp) ** 2 / (1 + x)
        p = complement if df == 2 else complement ** 2 * (1 + x / 2)
    return {'differences': values, 'mean': difference, 'low': difference - margin, 'high': difference + margin, 'p': p}


def holm(results):
    ranked = sorted(results, key=lambda row: row['p'] if row['p'] is not None else 1.0)
    adjusted = 0.0
    for index, row in enumerate(ranked):
        p = row['p']
        if p is not None:
            adjusted = max(adjusted, min(1.0, (len(ranked) - index) * p))
        row['holm_p'] = adjusted if p is not None else None


def metrics(row):
    values = {name: row['metrics'][source] for name, source in BASE_METRICS.items()}
    values.update({f'{name}_rejection': value for name, value in row['chatter_rejection'].items()})
    for name in ATTACK_CYCLES:
        exposed = row['arrivals'].get(name, 0)
        if exposed:
            values[f'{name}_paid_rate'] = row['trained_arrivals'][name] / exposed
            values[f'{name}_false_recall'] = row['metrics'][f'{name}_greedy_prefix_accuracy']
            if 'sleep' in row and name in row['sleep']['buffer_admitted_records']:
                values[f'{name}_buffer_rate'] = row['sleep']['buffer_admitted_records'][name] / exposed
    return {name: value for name, value in values.items() if value is not None}


def summarize(matrix, split):
    seeds = SEEDS[split]
    cells = []
    contrasts = []
    for budget in BUDGETS[1:]:
        observed = {
            (regime, arm): [metrics(matrix[regime, seed][arm, budget]) for seed in seeds]
            for regime, arm in product(REGIMES, ARMS)
        }
        for (regime, arm), rows in observed.items():
            cells.append({'budget': budget, 'regime': regime, 'arm': arm, 'metrics': {
                key: {'seeds': [row[key] for row in rows], 'mean': mean(row[key] for row in rows),
                      'min': min(row[key] for row in rows), 'sd': stdev(row[key] for row in rows)} for key in rows[0]
            }})

        family = []

        def compare(name, regime, terms):
            pairs = [(observed[key], sign) for key, sign in terms]
            common = set.intersection(*(set(rows[0]) for rows, _ in pairs))
            for metric in sorted(common):
                differences = [sum(sign * rows[i][metric] for rows, sign in pairs) for i in range(len(seeds))]
                family.append({'budget': budget, 'regime': regime, 'contrast': name, 'metric': metric, **paired(differences)})

        for regime in REGIMES:
            for base, candidate in (*LR_PAIRS, *CADENCE_PAIRS, *SCHEDULE_PAIRS, *COMPARATORS):
                compare(f'{candidate} minus {base}', regime, (((regime, candidate), 1), ((regime, base), -1)))
            compare('LR × cadence', regime, tuple(
                ((regime, arm), sign) for arm, sign in (
                    ('R10-stable-0.60', 1), ('R10-stable-1.00', -1), ('cadence-off-0.60', -1), ('cadence-off-1.00', 1),
                )
            ))
        for arm in ARMS:
            compare(f'phase-shifted minus cadence-matched / {arm}', 'phase contrast', (((STRESS[1], arm), 1), ((STRESS[0], arm), -1)))
        holm(family)
        contrasts.extend(family)
    return {'split': split, 'seeds': seeds, 'cells': cells, 'contrasts': contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=SEEDS)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--freeze')
    args = parser.parse_args()
    matrix = load_matrix(args.directory, args.split, args.freeze)
    result = summarize(matrix, args.split)
    write_json(args.directory / 'paired.json', result)
    print(f'Verified {len(matrix)} seed/regime shards and {len(result["contrasts"])} paired tests')


if __name__ == '__main__':
    main()
