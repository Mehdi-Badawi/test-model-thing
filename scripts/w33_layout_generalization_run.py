"""Run the Wave 33 D#52 non-adjacent layout generalization benchmark."""

import argparse
from dataclasses import replace

from tmt.runtime.w33_layout_generalization import BANK, HP, lock_is_canonical, run_benchmark


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', choices=('dev', 'held_out'), required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--freeze')
    parser.add_argument('--lock')
    parser.add_argument('--dev-name')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    args = parser.parse_args(argv)
    if args.mode == 'held_out' and not lock_is_canonical(args.lock):
        raise SystemExit(2)
    overrides = (args.dev_name, args.updates, args.per_cell)
    if args.mode == 'held_out' and (not args.freeze or any(value is not None for value in overrides)):
        parser.error('held-out mode requires --freeze and the registered grid')
    if args.mode == 'dev' and (args.freeze or args.lock):
        parser.error('--freeze and --lock are for held-out mode')
    hp = replace(HP, **{
        key: getattr(args, key) for key in ('updates', 'per_cell') if getattr(args, key) is not None
    })
    run_benchmark(args.mode, args.workers, hp=hp, bank=BANK, freeze=args.freeze, dev_name=args.dev_name or 'dev')


if __name__ == '__main__':
    main()
