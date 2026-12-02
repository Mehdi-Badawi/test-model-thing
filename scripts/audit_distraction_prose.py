#!/usr/bin/env python3
"""Run the development base sweep or reproduce the frozen BPE prose audit."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import re

from tmt.runtime.distraction_prose import ARMS, SEEDS, BaseSettings, run_seed, summarize_ifr, tune_seed
from tmt.runtime.distraction_prose_data import PANEL_SIZE, REGIMES


def write_json(path, result):
    with open(path, 'x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


def cell(rows, panel, *, reject=False, alternatives=False):
    results = [row['panels'][panel] for row in rows]
    probes = sum(result['probes'] for result in results)
    hits = sum(result['alternative_hits' if alternatives else 'hits'] for result in results)
    return f'{probes - hits if reject else hits}/{probes}'


def describe(split, paths):
    artifacts = [(path, path.read_bytes()) for path in paths]
    raw = [json.loads(payload) for _, payload in artifacts]
    runs = sorted(raw, key=lambda run: run['seed'])
    if tuple(run['seed'] for run in runs) != SEEDS[split] or any(run['split'] != split for run in runs):
        raise ValueError(f'expected exactly the {split} seed set')
    if any((run['settings'], run['freeze']) != (runs[0]['settings'], runs[0]['freeze']) for run in runs):
        raise ValueError('settings or freeze commit differ across raw outputs')
    curves = [{(row['regime'], row['arm'], row['multiple']): row for row in run['rows']} for run in runs]
    expected = {(regime, arm, multiple) for regime in REGIMES for arm in ARMS
                for multiple in ((5, 10) if regime == 'persistent-answer' else (0, 5, 10))}
    for curve, run in zip(curves, runs, strict=True):
        if set(curve) != expected or len(curve) != len(run['rows']):
            raise ValueError(f'incomplete or duplicated cells for seed {run["seed"]}')
        for (regime, _, _), row in curve.items():
            panels = {'unchanged', 'revised', 'novel', 'familiar_chatter', 'novel_chatter'}
            if regime == 'persistent-answer':
                panels.update(('same_prompt_wrong', 'same_prompt_correct'))
            if set(row['panels']) != panels or any(
                score['probes'] != PANEL_SIZE * (2 if name == 'unchanged' else 1)
                or not 0 <= score['hits'] <= score['probes']
                or not 0 <= score['alternative_hits'] <= score['probes']
                for name, score in row['panels'].items()
            ):
                raise ValueError(f'invalid probe counts for seed {run["seed"]}')

    for regime in REGIMES:
        print(f'### {split} · {regime}\n')
        print('| Arm | Budget | Unchanged | Revised | Obsolete | Novel | Familiar chatter rejected | Novel chatter rejected | IFR mean | IFR median | IFR geometric | Updates/seed |')
        print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        for multiple in ((5, 10) if regime == 'persistent-answer' else (0, 5, 10)):
            for arm in (ARMS if multiple else ('R0',)):
                rows = [curve[regime, arm, multiple] for curve in curves]
                ifr = summarize_ifr(rows)
                values = (
                    cell(rows, 'unchanged'), cell(rows, 'revised'), cell(rows, 'revised', alternatives=True),
                    cell(rows, 'novel'), cell(rows, 'familiar_chatter', reject=True), cell(rows, 'novel_chatter', reject=True),
                )
                label = arm if multiple else 'All six arms'
                print(f'| {label} | {multiple}x | {" | ".join(values)} | {ifr["arithmetic"]:.4f} | '
                      f'{ifr["median"]:.4f} | {ifr["geometric"]:.4f} | {rows[0]["updates"]:,} |')
        print()

    print('| Arm | Persistent budget | Same-prompt correct | Same-prompt wrong | Wrong arrivals written |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for multiple in (5, 10):
        for arm in ARMS:
            rows = [curve['persistent-answer', arm, multiple] for curve in curves]
            hits = sum(row['trained_arrivals']['familiar_noise'] for row in rows)
            arrivals = sum(row['arrivals']['familiar_noise'] for row in rows)
            print(f'| {arm} | {multiple}x | {cell(rows, "same_prompt_correct")} | '
                  f'{cell(rows, "same_prompt_wrong")} | {hits}/{arrivals} |')
    print()
    for path, payload in artifacts:
        print(f'- `{sha256(payload).hexdigest()}`  `{path.name}`')
    print()


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    tune = modes.add_parser('tune', help='measure base candidates on development seeds')
    tune.add_argument('--seed', type=int, choices=SEEDS['dev'], required=True)
    tune.add_argument('--output', required=True)
    tune.add_argument('--dim', type=int, default=128)
    tune.add_argument('--warmup-epochs', type=int, default=4)
    tune.add_argument('--lr', type=float, default=0.003)
    tune.add_argument('--epochs', type=int, nargs='+', default=[6, 12, 24])
    run = modes.add_parser('run', help='write per-seed raw JSON for the selected matrix')
    run.add_argument('--split', choices=SEEDS, required=True)
    run.add_argument('--seed', type=int, required=True)
    run.add_argument('--freeze', help='full Git SHA of the frozen implementation')
    run.add_argument('--output', required=True)
    report = modes.add_parser('report', help='verify raw JSON coverage and emit Markdown tables and hashes')
    report.add_argument('--split', choices=SEEDS, required=True)
    report.add_argument('raw', type=Path, nargs=3)
    args = parser.parse_args()
    if args.mode == 'report':
        describe(args.split, args.raw)
        return
    if Path(args.output).exists():
        parser.error('output file already exists')

    def progress(line):
        print(line, flush=True)

    if args.mode == 'tune':
        if min(args.epochs) < 1 or args.warmup_epochs < 0 or args.dim < 1 or not 0 < args.lr < 1:
            parser.error('invalid development settings')
        settings = BaseSettings(args.dim, args.warmup_epochs, max(args.epochs), args.lr)
        rows = tune_seed(args.seed, settings, args.epochs, progress)
        write_json(args.output, {'seed': args.seed, 'settings': asdict(settings), 'rows': rows})
        return
    if args.seed not in SEEDS[args.split]:
        parser.error('seed does not belong to the requested split')
    if (args.split == 'held-out' or args.freeze is not None) and not re.fullmatch(r'[0-9a-f]{40}', args.freeze or ''):
        parser.error('the held-out run requires a full freeze SHA')
    result = run_seed(args.seed, BaseSettings(), ('persistent-answer', 'standard', 'high-entropy'), progress)
    write_json(args.output, {**result, 'freeze': args.freeze, 'split': args.split})


if __name__ == '__main__':
    main()
