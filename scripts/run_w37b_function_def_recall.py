"""Run the Wave 37b D#52 x D#41 function-definition AST recall benchmark."""

import argparse
from dataclasses import replace

from tmt.runtime import w37b_function_def_recall as bench
from tmt.util.validation import ValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--mode', choices=('dev', 'held_out'))
    action.add_argument('--publish-from-journal', metavar='JOURNAL')
    parser.add_argument('--out', metavar='JSON')
    parser.add_argument('--pinned-lock', metavar='LOCK')
    parser.add_argument('--workers', type=int, choices=range(1, 5))
    parser.add_argument('--freeze')
    parser.add_argument('--dev-name')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    args = parser.parse_args(argv)
    overrides = (args.dev_name, args.updates, args.per_cell)
    try:
        if args.publish_from_journal is not None:
            if not args.out or any(value is not None for value in (args.workers, args.freeze, *overrides)):
                parser.error('--publish-from-journal requires --out and takes no run options')
            lock = str(bench.resolve_pinned_lock(args.pinned_lock if args.pinned_lock is not None else bench.CANONICAL_LOCK))
            bench.publish_from_journal(args.publish_from_journal, args.out, lock)
            return
        if args.mode == 'held_out':
            if not args.freeze or not args.out or args.pinned_lock is None or any(value is not None for value in overrides):
                parser.error('held-out mode requires --freeze, --out, --pinned-lock and the registered grid')
            lock = str(bench.resolve_pinned_lock(args.pinned_lock))
            bench.reject_unsafe_out_path(args.out, lock)
        elif args.freeze or args.pinned_lock is not None:
            parser.error('--freeze and --pinned-lock are for held-out mode')
        else:
            lock = bench.CANONICAL_LOCK
        hp = replace(bench.HP, **{
            key: getattr(args, key) for key in ('updates', 'per_cell') if getattr(args, key) is not None
        })
        bench.run_benchmark(
            args.mode, args.workers or 4, hp=hp, bank=bench.BANK, freeze=args.freeze,
            dev_name=args.dev_name or 'dev', lock=lock, out=args.out,
        )
    except (OSError, ValueError, ValidationError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
