"""Synchronized native Metal recurrence and multi-night scaling benchmarks.

Results contain synthetic metrics and portable runtime metadata only. Run with
PYTHONPATH=./src; keep output/checkpoints outside the checkout.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model import blocks
from tmt.model.model import Model
from tmt.runtime import checkpoint, consolidation, three_tier_benchmark as bench, titans_multisession as multi


SEEDS = (11, 22, 33, 44, 55)
CACHE_LIMIT = 256 * 1024 ** 2


def max_error(actual, expected):
    """Compare every tensor leaf, rejecting structural changes and NaNs."""
    errors = []
    for (name, value), (reference_name, reference) in zip(
        tree_flatten(actual), tree_flatten(expected), strict = True,
    ):
        if name != reference_name or value.shape != reference.shape or value.dtype != reference.dtype:
            raise AssertionError(f'tensor structure differs at {name}')
        error = mx.max(mx.abs(value - reference)).item() if value.size else 0.0
        if not 0 <= error <= 1e-6:
            raise AssertionError(f'{name}: absolute error {error} exceeds 1e-6')
        errors.append(error)
    return {'leaves': len(errors), 'max_abs_error': max(errors, default = 0.0)}


def timed_variants(functions, repeats):
    values, timings = {}, {}

    def evaluate(name):
        mx.synchronize()
        start = perf_counter()
        value = functions[name]()
        mx.eval(value)
        mx.synchronize()
        elapsed = perf_counter() - start
        values[name] = value
        return elapsed

    for name in functions:
        timings[name] = {'first_call_s': evaluate(name), 'samples_s': []}
    # Alternate order each round to reduce drift from load and thermal changes.
    for index in range(repeats):
        order = list(functions) if index % 2 == 0 else list(reversed(functions))
        for name in order:
            timings[name]['samples_s'].append(evaluate(name))
    for timing in timings.values():
        timing['median_s'] = median(timing['samples_s'])
    return values, timings


def timed(function, repeats):
    values, timings = timed_variants({'value': function}, repeats)
    return values['value'], timings['value']


def kernels(dims, chunks, repeats):
    results = []
    for dim in dims:
        checkpoint.seed(11)
        model = Model({**checkpoint.DEFAULT_CONFIG, 'block': 'titans', 'dim': dim, 'layers': 1,
                       'loss': 'ceonly', 'titans_learned_memory': True, 'titans_surprise_threshold': 0.65})
        block = model.blocks[0]
        # A nonzero incoming state and 65 tokens exercise all bucket remainders.
        batch, length = 16, 65
        x = mx.random.normal((batch, length, dim))
        projected = block._project(x)
        incoming = (mx.random.normal((batch, dim, dim)) * 0.001,
                    mx.random.normal((batch, dim, dim)) * 0.001,
                    block._unit(mx.random.normal((batch, dim))))
        options = block._gate_options(False)
        mx.eval(projected, incoming, options)

        def run(chunk_size):
            state, reads = incoming, []
            for start in range(0, length, chunk_size or 1):
                if chunk_size:
                    read, state = blocks._titans_chunk(state, tuple(
                        part[:, start : start + chunk_size] for part in projected
                    ), *options, False)
                else:
                    read, state, _ = blocks._titans_advance(
                        state, tuple(part[:, start] for part in projected), *options,
                    )
                    read = read[:, None]
                reads.append(read)
            return mx.concatenate(reads, axis = 1), state

        values, timings = timed_variants({size: lambda size = size: run(size) for size in (0, *chunks)}, repeats)
        reference, eager = values[0], timings[0]
        rows = []
        for chunk_size in chunks:
            actual, timing = values[chunk_size], timings[chunk_size]
            rows.append({'chunk_size': chunk_size, **timing, **max_error(actual, reference),
                         'speedup': eager['median_s'] / timing['median_s']})
        records = multi.sessions(11)['disjoint'][0]
        wrappers = bench.training_wrappers(100_012)
        # Time and compare every teacher logit, not the discarded intervention arms.
        def wake(batch_size):
            if batch_size == 0:
                result = []
                for index, pairs in enumerate(wrappers):
                    replay, context = bench.presentations(records, pairs, noise_seed = 130_011 + index)
                    result.append(consolidation.wake(model, context, replay.query)['live'])
                return tuple(result)
            replay = bench._wake_cache(model, records, wrappers, 130_011, batch_presentations = batch_size)
            return tuple(row.targets for row in replay)

        values, timings = timed_variants({size: lambda size = size: wake(size) for size in (0, 1, 2, 4, 8)}, repeats)
        serial, serial_timing = values[0], timings[0]
        wake_rows = []
        for size in (1, 2, 4, 8):
            actual, timing = values[size], timings[size]
            wake_rows.append({'batch_presentations': size, **timing, **max_error(actual, serial),
                              'speedup': serial_timing['median_s'] / timing['median_s']})
        results.append({'dim': dim, 'batch': batch, 'tokens': length, 'eager': eager, 'chunks': rows,
                        'wake': {'all_interventions_serial': serial_timing, 'live_only': wake_rows}})
        print(json.dumps(results[-1]), flush = True)
    return results


@contextmanager
def execution_mode(execution):
    # Disable compilation during eager graph construction AND evaluation. This
    # leaves the identical projection, update algebra and batching policy intact.
    if execution == 'eager':
        mx.disable_compile()
    try:
        yield
    finally:
        mx.enable_compile()


def scaling(args):
    results = []
    for dim in args.dims:
        times = []
        pretrain = multi.pretrain
        night = multi._night

        def timed_pretrain(*values, **options):
            mx.synchronize()
            start = perf_counter()
            result = pretrain(*values, **options)
            mx.synchronize()
            times.append({'phase': 'pretrain', 'seed': values[0], 'seconds': perf_counter() - start})
            return result

        def timed_night(source, arm, seen, seed, **options):
            mx.synchronize()
            start = perf_counter()
            model, row = night(source, arm, seen, seed, **options)
            mx.synchronize()
            # Neither the persisted model nor any morning probe may carry Wake M.
            if any(mx.any(block.M != 0).item() for block in model.blocks if isinstance(block, blocks.TitansBlock)):
                raise AssertionError('nonzero persisted morning M')
            times.append({'phase': 'night', 'seed': seed, 'arm': arm, 'night': len(seen),
                          'seconds': perf_counter() - start})
            return model, row

        mx.synchronize()
        start = perf_counter()
        with execution_mode(args.execution), \
                patch.object(multi, 'pretrain', timed_pretrain), patch.object(multi, '_night', timed_night):
            report = multi.run(
                tuple(args.seeds), dim = dim, chunk_size = args.chunk_size,
                pretrain_steps = args.pretrain_steps, batch_size = args.batch_size,
                through_night = args.through_night, arms = tuple(args.arms),
                wake_batch_size = args.wake_batch_size,
                checkpoint_chunks = args.checkpoint_chunks,
                progress = lambda line: print(line, flush = True),
            )
        mx.synchronize()
        results.append({'dim': dim, 'execution': args.execution, 'wake_batch_size': args.wake_batch_size,
                        'wall_s': perf_counter() - start, 'phase_timings': times, 'report': report})
        # Save completed dimensions even if a later dimension is interrupted.
        write(args.output, {'runtime': runtime(), 'scaling': results})
    return results


def runtime():
    info = mx.device_info()
    return {'device': str(mx.default_device()), 'mlx_version': mx.__version__,
            'architecture': info['architecture'], 'memory_bytes': info['memory_size'],
            'cache_limit_bytes': CACHE_LIMIT, 'peak_active_bytes': mx.get_peak_memory()}


def write(path, value):
    path.write_text(json.dumps(value, indent = 2, allow_nan = False) + '\n')


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('mode', choices = ('kernels', 'scaling'))
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--dims', type = int, nargs = '+', default = (128, 256))
    parser.add_argument('--chunks', type = int, nargs = '+', choices = blocks.TITANS_CHUNK_SIZES,
                        default = blocks.TITANS_CHUNK_SIZES)
    parser.add_argument('--repeats', type = int, default = 5)
    parser.add_argument('--seeds', type = int, nargs = '+', default = SEEDS)
    parser.add_argument('--execution', choices = ('eager', 'compiled'), default = 'compiled')
    parser.add_argument('--wake-batch-size', type = int, choices = (1, 2, 4, 8), default = 2)
    parser.add_argument('--chunk-size', type = int, choices = blocks.TITANS_CHUNK_SIZES, default = 8)
    parser.add_argument('--checkpoint-chunks', action = argparse.BooleanOptionalAction, default = True)
    parser.add_argument('--pretrain-steps', type = int, default = bench.DEFAULT_PRETRAIN_STEPS)
    parser.add_argument('--batch-size', type = int, default = bench.DEFAULT_PRETRAIN_BATCH)
    parser.add_argument('--through-night', type = int, choices = range(1, 9), default = 8)
    parser.add_argument('--arms', nargs = '+', choices = multi.ARMS, default = multi.SCOPED_ARMS)
    args = parser.parse_args()
    if args.repeats <= 0 or any(dim <= 0 for dim in args.dims):
        parser.error('repeats and dimensions must be positive')
    if not mx.metal.is_available():
        parser.error('native Metal GPU is required; this benchmark has no CPU fallback')
    mx.set_default_device(mx.gpu)
    # Avoid retaining multi-GB free pools between bucket/batch variants on small
    # unified-memory GPUs. Apply the identical limit to every measured variant.
    mx.set_cache_limit(CACHE_LIMIT)
    result = kernels(args.dims, args.chunks, args.repeats) if args.mode == 'kernels' else scaling(args)
    write(args.output, {'runtime': runtime(), args.mode: result})


if __name__ == '__main__':
    main()
