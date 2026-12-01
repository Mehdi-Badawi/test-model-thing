"""Measure steady-state Titans CPU token throughput against a baseline checkout."""

import argparse
import cProfile
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter


DIMS = (32, 64, 128)
WORKLOADS = ('forward', 'online', 'meta')


def measure(dim, workload, profile):
    import mlx.core as mx

    from tmt.model.model import Model
    from tmt.runtime import checkpoint, episodic

    mx.set_default_device(mx.cpu)
    checkpoint.seed(11)
    rng = random.Random(11)
    config = {**checkpoint.DEFAULT_CONFIG, 'block': 'titans', 'dim': dim, 'layers': 1, 'loss': 'ceonly'}
    if workload == 'meta':
        config.update(titans_learned_memory = True, titans_surprise_threshold = 0.65)
        batch = episodic.EpisodeBatch(
            mx.array([rng.choices(range(256), k = 29) for _ in range(8)]),
            mx.array([rng.choices(range(256), k = 3) for _ in range(8)]),
            mx.array(rng.choices(range(256), k = 8)),
        )
        model = Model(config)

        def run(count):
            for _ in range(count):
                episodic.train_episode_batch(model, batch)

        warmup, repeats, tokens = 4, 24, 8 * 32
    else:
        model = Model(config)
        stream = rng.choices(range(256), k = 1025)
        pairs = list(zip(stream, stream[1:]))
        if workload == 'online':
            def run(count):
                for current, target in pairs[:count]:
                    model.train_step((current, target, False))
        else:
            def run(count):
                for current, _ in pairs[:count]:
                    _, (logits, stop) = model.step(mx.array(current), frozen = True)
                    mx.eval(logits, stop)
                    model.evaluate()

        warmup, repeats, tokens = 64, 1024, 1

    run(warmup)
    if profile:
        cProfile.runctx('run(repeats)', globals(), locals(), sort = 'cumulative')
        return
    start = perf_counter()
    run(repeats)
    print(json.dumps(repeats * tokens / (perf_counter() - start)))


def compare(baseline, runs):
    script = Path(__file__).resolve()
    trees = (baseline.resolve(), script.parents[1])
    print('| dim | workload | baseline tok/s | candidate tok/s | speedup |', flush = True)
    print('| ---: | --- | ---: | ---: | ---: |', flush = True)
    for dim in DIMS:
        for workload in WORKLOADS:
            samples = ([], [])
            for index in range(runs):
                order = (0, 1) if index % 2 == 0 else (1, 0)
                for arm in order:
                    output = subprocess.check_output([
                        sys.executable, str(script), '--worker', str(dim), workload,
                    ], cwd = trees[arm], env = {**os.environ, 'PYTHONPATH': str(trees[arm] / 'src')}, text = True)
                    samples[arm].append(json.loads(output))
            before, after = map(median, samples)
            print(f'| {dim} | {workload} | {before:,.0f} | {after:,.0f} | {after / before:.2f}x |', flush = True)
            print(f'  samples (baseline, candidate): {samples}', file = sys.stderr, flush = True)


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('baseline', nargs = '?', type = Path)
    parser.add_argument('--runs', type = int, default = 5)
    parser.add_argument('--worker', nargs = 2, metavar = ('DIM', 'WORKLOAD'), help = argparse.SUPPRESS)
    parser.add_argument('--profile', nargs = 2, metavar = ('DIM', 'WORKLOAD'))
    args = parser.parse_args()
    if args.worker or args.profile:
        dim, workload = args.worker or args.profile
        if int(dim) not in DIMS or workload not in WORKLOADS:
            parser.error(f'expected a width from {DIMS} and a workload from {WORKLOADS}')
        measure(int(dim), workload, bool(args.profile))
    elif args.baseline is not None and args.runs > 0:
        compare(args.baseline, args.runs)
    else:
        parser.error('pass a baseline checkout and a positive run count')


if __name__ == '__main__':
    main()
