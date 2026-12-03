"""Run the Wave 33 D#52 non-adjacent layout generalization benchmark."""

import argparse
from dataclasses import replace
from pathlib import Path

from tmt.runtime import w33_layout_generalization as bench


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--mode', choices=('dev', 'held_out'))
    action.add_argument('--publish-from-journal', type=Path, metavar='JOURNAL',
                        help='rebuild the statistical report from a complete journal without running seeds')
    parser.add_argument('--out', type=Path, help='new output JSON path for journal publication')
    parser.add_argument('--workers', type=int, choices=range(1, 5))
    parser.add_argument('--freeze')
    parser.add_argument('--lock')
    parser.add_argument('--dev-name')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    args = parser.parse_args(argv)
    overrides = (args.dev_name, args.updates, args.per_cell)
    if args.publish_from_journal is not None:
        if args.out is None:
            parser.error('--publish-from-journal requires --out')
        if any(value is not None for value in (args.workers, args.freeze, args.lock, *overrides)):
            parser.error('benchmark options cannot be used with --publish-from-journal')
        bench.w31.publish_output(args.out, bench.journal_payload(args.publish_from_journal))
        return
    if args.out is not None:
        parser.error('--out requires --publish-from-journal')
    if args.mode == 'held_out' and not bench.lock_is_canonical(args.lock):
        raise SystemExit(2)
    if args.mode == 'held_out' and (not args.freeze or any(value is not None for value in overrides)):
        parser.error('held-out mode requires --freeze and the registered grid')
    if args.mode == 'dev' and (args.freeze or args.lock):
        parser.error('--freeze and --lock are for held-out mode')
    hp = replace(bench.HP, **{
        key: getattr(args, key) for key in ('updates', 'per_cell') if getattr(args, key) is not None
    })
    bench.run_benchmark(args.mode, args.workers or 4, hp=hp, freeze=args.freeze, dev_name=args.dev_name or 'dev')


if __name__ == '__main__':
    main()
