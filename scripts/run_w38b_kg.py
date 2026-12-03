"""Run Wave 38b dev calibration, the pinned held-out cohort, or journal publication."""

import argparse
from subprocess import CalledProcessError

from tmt.runtime.w38b_kg_benchmark import publish_from_journal, run_dev, run_held_out
from tmt.util.validation import ValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--mode', choices=('dev', 'held_out'))
    action.add_argument('--publish-from-journal', metavar='JSONL')
    parser.add_argument('--pinned-lock')
    parser.add_argument('--out')
    parser.add_argument('--freeze')
    args = parser.parse_args(argv)
    try:
        if args.publish_from_journal is not None:
            if not args.out or args.pinned_lock is not None or args.freeze is not None:
                parser.error('journal publication requires only --out')
            publish_from_journal(args.publish_from_journal, args.out)
        elif args.mode == 'held_out':
            if not all((args.pinned_lock, args.out, args.freeze)):
                parser.error('held-out mode requires --pinned-lock, --out, and --freeze')
            run_held_out(args.pinned_lock, args.out, args.freeze)
        else:
            if any(value is not None for value in (args.pinned_lock, args.out, args.freeze)):
                parser.error('dev mode takes no run options')
            run_dev()
    except (ValidationError, OSError, ValueError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
