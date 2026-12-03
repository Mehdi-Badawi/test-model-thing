"""Run or audit the Wave 44 recall and prose experiment."""

import argparse
from dataclasses import replace
import json

from tmt.runtime.w44_overload_selectivity import SETTINGS, audit_journal, run, run_controls
from tmt.util.validation import ValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w44_overload_selectivity.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held_out', 'controls', 'audit'))
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=range(1, 5))
    parser.add_argument('--controls')
    parser.add_argument('--dev-artifact')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args(argv)
    if args.mode != 'dev' and args.updates is not None:
        parser.error('--updates requires dev mode')
    settings = replace(SETTINGS, updates=args.updates) if args.updates is not None else SETTINGS
    try:
        if args.mode == 'audit':
            if any((args.out, args.workers, args.lock, args.freeze, args.controls, args.dev_artifact)):
                parser.error('audit reads the pinned lock and journal')
            print(json.dumps(audit_journal(), sort_keys=True, allow_nan=False))
            return
        if args.out is None or args.workers is None:
            parser.error('run requires --out and --workers')
        if args.mode == 'controls':
            if any((args.lock, args.freeze, args.controls, args.dev_artifact)):
                parser.error('controls require only --out and --workers')
            maximum = run_controls(args.workers, args.out)
            print(f'Published {args.out} with maximum untrained recall {maximum:.2%}', flush=True)
            return
        if args.controls is None:
            parser.error('training runs require --controls')
        result = run(args.mode, args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     controls=args.controls, dev_artifact=args.dev_artifact, settings=settings)
    except (ValidationError, OSError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
