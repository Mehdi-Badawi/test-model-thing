"""Run the Wave 41 attention-alternatives experiment."""

import argparse
from dataclasses import replace

from tmt.runtime.w41_swa_alternatives import DEV_SEEDS, SETTINGS, run
from tmt.util.validation import ValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('dev', 'held_out'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', required=True, type=int, choices=range(1, 5))
    parser.add_argument('--lock')
    parser.add_argument('--freeze')
    parser.add_argument('--dev-seed', type=int, choices=DEV_SEEDS)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--per-lag', type=int)
    args = parser.parse_args(argv)
    overrides = {name: getattr(args, name) for name in ('updates', 'per_lag') if getattr(args, name) is not None}
    if args.mode == 'held_out' and (overrides or args.dev_seed is not None):
        parser.error('development overrides cannot be used for held-out mode')
    try:
        result = run(args.mode, args.workers, args.out, lock=args.lock, freeze=args.freeze,
                     dev_seed=args.dev_seed or DEV_SEEDS[0], settings=replace(SETTINGS, **overrides))
    except (ValidationError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Published {args.out} after {result['wall_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
