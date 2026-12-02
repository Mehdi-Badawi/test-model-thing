"""Run Wave 30 from the root of the checkout in the Host R MLX CPU venv."""

import argparse

from tmt.runtime.w30_salience_backend_benchmark import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('dev', 'held_out'))
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--freeze')
    args = parser.parse_args()
    run(args.mode, workers=args.workers, freeze=args.freeze)
