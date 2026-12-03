"""Run or audit the Wave 43 recall and prose experiment."""

import argparse
from dataclasses import replace
import json

from tmt.runtime.w43_gdn_kv_prose import DEV_SEEDS, SETTINGS, audit_journal, run, run_controls
from tmt.util.validation import ValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(prog='run_w43_gdn_kv_prose.py', description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held_out', 'controls', 'audit'))
    parser.add_argument('--out')
    parser.add_argument('--workers', type=int, choices=range(1, 5))
    parser.add_argument('--journal')
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--dev-seed', type=int, choices=DEV_SEEDS)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-lag', type=int)
    args = parser.parse_args(argv)
    overrides = {name: getattr(args, name) for name in ('updates', 'per_lag') if getattr(args, name) is not None}
    if args.mode != 'dev' and (overrides or args.dev_seed is not None):
        parser.error('development overrides require dev mode')
    try:
        if args.mode == 'audit':
            if not args.journal or not args.freeze or any((args.out, args.workers, args.lock)):
                parser.error('audit requires --journal and --freeze')
            print(json.dumps(audit_journal(args.journal, args.freeze), sort_keys=True, allow_nan=False))
            return
        if args.journal or args.out is None or args.workers is None:
            parser.error('run requires --out and --workers')
        if args.mode == 'controls':
            if args.lock is not None or args.freeze is not None:
                parser.error('controls accept no lock or freeze')
            maximum = run_controls(args.workers, args.out)
            print(f'Published {args.out} with maximum untrained recall {maximum:.2%}', flush=True)
            return
        result = run(args.mode, args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     dev_seed=args.dev_seed or DEV_SEEDS[0], settings=replace(SETTINGS, **overrides))
    except (ValidationError, OSError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
