"""Run the Wave 32b D#52 retention and neural reader benchmark."""

import argparse
from dataclasses import replace

from tmt.runtime.w32b_retention_neural import BANK, HP, run_benchmark


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--freeze')
    parser.add_argument('--dev-name')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    parser.add_argument('--cutoff', type=float)
    args = parser.parse_args(argv)
    overrides = (args.dev_name, args.updates, args.per_cell, args.cutoff)
    if args.mode == 'held_out' and (not args.freeze or any(value is not None for value in overrides)):
        parser.error('held-out mode requires --freeze and the registered grid')
    if args.mode == 'dev' and args.freeze:
        parser.error('--freeze is for held-out mode')
    hp = replace(HP, **{
        key: getattr(args, key) for key in ('updates', 'per_cell') if getattr(args, key) is not None
    })
    bank = BANK if args.cutoff is None else replace(BANK, cutoff=args.cutoff)
    run_benchmark(args.mode, args.workers, hp=hp, bank=bank,
                  freeze=args.freeze, dev_name=args.dev_name or 'dev')


if __name__ == '__main__':
    main()
