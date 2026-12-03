"""Host R launcher for the frozen Wave 36 hard-span benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

source = str(Path(__file__).resolve().parents[1] / 'src')
if source not in sys.path:
    sys.path.insert(0, source)

from tmt.runtime import w36_d49_hard_span_kv_starvation as wave
from tmt.util.validation import ValidationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('mode', choices = ('dev', 'held_out'))
    parser.add_argument('output')
    parser.add_argument('--lock', default = str(wave.LOCK_PATH))
    parser.add_argument('--workers', type = int, default = 4)
    parser.add_argument('--freeze-sha')
    parser.add_argument('--seeds', type = int, nargs = '+')
    parser.add_argument('--arms', choices = wave.ARMS, nargs = '+')
    args = parser.parse_args(argv)

    try:
        canonical_lock = wave.resolve_pinned_lock(args.lock)
        wave.reject_out_path_overlapping_lock(args.output, canonical_lock)
        seeds = args.seeds
        if seeds is None:
            seeds = wave.HELDOUT_SEEDS if args.mode == 'held_out' else wave.DEV_SEEDS
        arms = wave.ARMS if args.arms is None else args.arms
        cells = tuple((arm, seed) for seed in seeds for arm in arms)
        result = wave.run(
            args.mode, seeds, cells, args.output, canonical_lock,
            workers = args.workers, freeze_sha = args.freeze_sha,
        )
    except ValidationError as error:
        parser.exit(2, f'{parser.prog}: error: {error}\n')
    print(f"Published {len(result['rows'])} cells at {args.output}", flush = True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
