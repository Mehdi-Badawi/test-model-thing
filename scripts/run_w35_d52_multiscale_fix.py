"""Run the Wave 35 D#52 multi-scale teacher and overlap-admission benchmark."""

import argparse
from dataclasses import replace

from tmt.util.validation import ValidationError
from tmt.runtime.w35_multiscale_layout import BANK, HP, check_lock_text, lock_is_canonical, publish_from_journal, run_benchmark


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--mode', choices=('dev', 'held_out'))
    action.add_argument('--publish-from-journal', metavar='JOURNAL')
    parser.add_argument('--out', metavar='JSON')
    parser.add_argument('--workers', type=int, choices=range(1, 5))
    parser.add_argument('--freeze')
    parser.add_argument('--lock')
    parser.add_argument('--dev-name')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-cell', type=int)
    args = parser.parse_args(argv)
    overrides = (args.dev_name, args.updates, args.per_cell)
    if args.publish_from_journal is not None:
        if not args.out or any(value is not None for value in (args.workers, args.freeze, args.lock, *overrides)):
            parser.error('--publish-from-journal requires --out and takes no run options')
        try:
            publish_from_journal(args.publish_from_journal, args.out)
        except (OSError, ValueError, ValidationError) as exc:
            parser.error(str(exc))
        return
    if args.out is not None:
        parser.error('--out requires --publish-from-journal')
    if args.mode == 'held_out':
        try:
            check_lock_text(args.lock)
        except ValidationError as exc:
            parser.error(str(exc))
    if args.mode == 'held_out' and not lock_is_canonical(args.lock):
        parser.error('held-out mode requires the canonical --lock path')
    if args.mode == 'held_out' and (not args.freeze or any(value is not None for value in overrides)):
        parser.error('held-out mode requires --freeze and the registered grid')
    if args.mode == 'dev' and (args.freeze or args.lock):
        parser.error('--freeze and --lock are for held-out mode')
    hp = replace(HP, **{
        key: getattr(args, key) for key in ('updates', 'per_cell') if getattr(args, key) is not None
    })
    try:
        run_benchmark(
            args.mode, args.workers or 4, hp=hp, bank=BANK, freeze=args.freeze,
            dev_name=args.dev_name or 'dev', lock=args.lock,
        )
    except (OSError, ValueError, ValidationError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
