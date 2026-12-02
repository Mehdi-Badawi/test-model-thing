"""Freeze verification and paired reporting for the Wave 22 runner."""
from base64 import b64encode
from hashlib import sha256
from itertools import product
import json
from math import exp, isfinite, sqrt
from pathlib import Path
import re
from statistics import mean, stdev
from subprocess import run

from tmt.runtime.distraction_conflict import ARMS, AUDIT_CYCLES, BASE_COMMIT, BUDGETS, HELD_OUT_SEEDS, MINIMUM_SUPPORT, SEEDS
from tmt.runtime.distraction_conflict_data import PARTITIONS, SINGLE, WAVE_REGIMES, WRONG
from tmt.runtime.distraction_prose import summarize_ifr
from tmt.runtime.distraction_prose_data import PANEL_SIZE


PREREGISTRATION = Path('docs/distraction-bpe-general-conflict-preregistration.md')
# Two-sided 95% Student-t critical value for six paired seed differences (df=5).
T_975_DF5 = 2.570581835636314


def git_snapshot(repository):
    # WSL interop runs native Windows PowerShell and Windows Git in this
    # checkout. Encode PowerShell itself to preserve the script's quoting.
    script = """
    $ErrorActionPreference = 'Stop'
    git rev-list --parents -n 1 HEAD
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    git status --porcelain=v1 --untracked-files=all --ignore-submodules=none
    exit $LASTEXITCODE
    """
    encoded = b64encode(script.encode('utf-16-le')).decode('ascii')
    result = run(
        ('powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded),
        cwd=repository, text=True, capture_output=True, check=True,
    )
    history, *changes = result.stdout.splitlines()
    head, *parents = history.split()
    return head, parents, changes


def verify_freeze(freeze_commit, repository, *, snapshot=git_snapshot):
    if not isinstance(freeze_commit, str) or not re.fullmatch(r'[0-9a-f]{40}', freeze_commit):
        raise ValueError('provide the complete lowercase 40-character freeze SHA')
    head, parents, changes = snapshot(repository)
    if head != freeze_commit:
        raise ValueError('freeze SHA does not match checkout HEAD')
    if parents != [BASE_COMMIT] or not (repository / PREREGISTRATION).is_file():
        raise ValueError('the freeze must include the preregistration and directly descend from the Wave 22 base')
    if changes:
        raise ValueError('the freeze checkout must be clean outside ignored paths')


def paired_interval(values, baseline):
    deltas = [value - control for value, control in zip(values, baseline, strict=True)]
    if len(deltas) != len(HELD_OUT_SEEDS):
        raise ValueError('the paired interval requires all six seeds')
    center = mean(deltas)
    radius = T_975_DF5 * stdev(deltas) / sqrt(len(deltas))
    return center, center - radius, center + radius


def recall(row, panel):
    score = row['panels'][panel]
    return score['hits'] / score['probes']


def wrong_count(row, field):
    return sum(row[field][partition] for partition in WRONG)


def validate_run(result, *, cases=None, partitions=PARTITIONS):
    if cases is None:
        cases = dict.fromkeys(WAVE_REGIMES, ARMS)
    rows = {(row['regime'], row['arm'], row['multiple']): row for row in result['rows']}
    expected = {(regime, arm, budget) for regime, arms in cases.items() for arm, budget in product(arms, BUDGETS)}
    if len(rows) != len(result['rows']) or set(rows) != expected:
        raise ValueError('missing, duplicate or unexpected experiment cells')
    for (regime, arm, multiple), row in rows.items():
        if not all(isfinite(row[name]) for name in ('ifr', 'log_ifr')) or row['ifr'] != exp(row['log_ifr']):
            raise ValueError('invalid IFR')
        if row['updates'] != 960 * multiple or row['optimizer_step'] != result['focus_step'] + row['updates']:
            raise ValueError('incorrect optimizer budget')
        if sum(row['arrivals'].values()) != 192 * multiple or any(
            set(row[field]) != set(partitions) for field in ('writes', 'arrivals')
        ) or any(not 0 <= row['writes'][part] <= row['arrivals'][part] for part in partitions):
            raise ValueError('invalid arrival counts')
        invariance = result['invariance'][regime][arm]
        if invariance['cycles'] != AUDIT_CYCLES or invariance['changed_labels'] < 1:
            raise ValueError('missing partition invariance audit')
        sleep = row['sleep']
        if sleep['wake_updates'] != sleep['sleep_updates'] or sleep['wake_updates'] * 2 != row['updates']:
            raise ValueError('incorrect wake/sleep totals')
        for panel in ('unchanged', 'revised', 'novel', 'familiar_chatter', 'novel_chatter'):
            score = row['panels'][panel]
            if score['probes'] != PANEL_SIZE * (2 if panel == 'unchanged' else 1) or not (
                0 <= score['hits'] <= score['probes'] and 0 <= score['alternative_hits'] <= score['probes']
            ):
                raise ValueError('invalid probe counts')
    return rows


def report(paths):
    payloads = [(path, path.read_bytes()) for path in paths]
    results = sorted((json.loads(payload) for _, payload in payloads), key=lambda result: result['seed'])
    if tuple(result['seed'] for result in results) != SEEDS['held-out']:
        raise ValueError('expected exactly the six held-out seed artifacts')
    freeze = results[0]['freeze_commit']
    if not re.fullmatch(r'[0-9a-f]{40}', freeze) or any(
        (result['split'], result['freeze_commit'], result['minimum_support'], result['settings'])
        != ('held-out', freeze, MINIMUM_SUPPORT, results[0]['settings']) for result in results
    ):
        raise ValueError('inconsistent held-out metadata')
    curves = [validate_run(result) for result in results]
    print(f'Frozen commit: `{freeze}`\n')
    print('| Regime | Budget | Arm | IFR mean | Median | Geometric | Unchanged % | Revised % | Novel % | Obsolete % | Wrong writes | Stale writes |')
    print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for regime, multiple, arm in product(WAVE_REGIMES, BUDGETS, ARMS):
        rows = [curve[regime, arm, multiple] for curve in curves]
        ifr = summarize_ifr(rows)
        rates = [mean(recall(row, name) for row in rows) * 100 for name in ('unchanged', 'revised', 'novel')]
        obsolete = mean(row['panels']['revised']['alternative_hits'] / PANEL_SIZE for row in rows) * 100
        wrong = '/'.join(str(sum(wrong_count(row, field) for row in rows)) for field in ('writes', 'arrivals'))
        stale = '/'.join(str(sum(row[field]['stale'] for row in rows)) for field in ('writes', 'arrivals'))
        print(f'| {regime} | {multiple}x | {arm} | {ifr["arithmetic"]:.3f} | {ifr["median"]:.3f} | '
              f'{ifr["geometric"]:.3f} | {" | ".join(f"{rate:.1f}" for rate in rates)} | {obsolete:.1f} | {wrong} | {stale} |')

    print('\n| Same-prompt attack | Budget | Arm | Wrong top-1 probes | Wrong same-prompt writes |')
    print('| --- | ---: | --- | ---: | ---: |')
    for regime, multiple, arm in product(('persistent-answer', SINGLE), BUDGETS, ARMS):
        rows = [curve[regime, arm, multiple] for curve in curves]
        hits = sum(row['panels']['familiar_chatter']['hits'] for row in rows)
        writes, arrivals = (sum(row[field]['familiar_noise'] for row in rows) for field in ('writes', 'arrivals'))
        print(f'| {regime} | {multiple}x | {arm} | {hits}/{len(rows) * PANEL_SIZE} | {writes}/{arrivals} |')

    print('\n| Regime | Budget | Comparator | Δ IFR mean | Geometric IFR ratio | Δ Unchanged pp | Δ Revised pp | Δ Novel pp | Δ Wrong writes/seed |')
    print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    metrics = (
        lambda row: row['ifr'], lambda row: row['log_ifr'],
        *(lambda row, panel=panel: 100 * recall(row, panel) for panel in ('unchanged', 'revised', 'novel')),
        lambda row: wrong_count(row, 'writes'),
    )
    for regime, multiple, baseline in product(WAVE_REGIMES, BUDGETS, ARMS[:-1]):
        cells = []
        for index, metric in enumerate(metrics):
            interval = paired_interval(
                [metric(curve[regime, 'R11', multiple]) for curve in curves],
                [metric(curve[regime, baseline, multiple]) for curve in curves],
            )
            center, low, high = map(exp, interval) if index == 1 else interval
            cells.append(f'{center:.3f} [{low:.3f}, {high:.3f}]')
        print(f'| {regime} | {multiple}x | {baseline} | {" | ".join(cells)} |')

    print('\n### Held-out raw JSON SHA-256\n')
    for path, payload in sorted(payloads):
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')
