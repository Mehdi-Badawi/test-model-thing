"""Eight sequential revisions using the frozen Metal matrix training arms."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, metal_matrix as matrix, scaled_archs as scaled

NIGHTS = 8
SEEDS = (44, 55, 66, 77, 88)
ARCHS = ('tmt0', 'tmt1', 'gdn', 'cms')
METHODS = ('Online', 'Plain LwF', 'Selective Conflict-Masked LwF', '10%-Buffer Hybrid', '1:1 CE Replay')


def night_corpus(original, seed, night):
    """Return current and previous versions without exposing targets to training routing."""
    if not 0 <= night < NIGHTS:
        raise ValueError('night outside protocol')
    choices = scaled.CHOICES
    def value(fact, shift):
        return choices[(choices.index(fact.alternative) + shift) % len(choices)]
    updated = tuple(cl.Fact(f.name, value(f, night + 1), value(f, night)) for f in original.updated)
    previous = tuple(cl.Fact(f.name, f.alternative, f.target) for f in updated)
    rng = random.Random(f'{seed}:night:{night}')
    def docs(facts):
        result = []
        for label in ('Save', 'Read'):
            group = list(facts)
            rng.shuffle(group)
            result.extend(f'{label} code -> {f.name}{f.target}.'.encode('ascii') for f in group)
        return tuple(result)
    return replace(original, updated=updated, base=docs(original.unchanged + previous),
                   shift=docs(original.new + updated))


def run_one(arch, seed, warmup=32, updates=16):
    corpus = scaled.make_corpus(seed)
    checkpoint.seed(seed)
    model = Model(matrix.config(arch, 256))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    arms = {}
    for method in METHODS:
        cl.restore_training(model, *initial)
        nights = []
        for night in range(NIGHTS):
            current = night_corpus(corpus, seed, night)
            state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
            before = scaled.evaluate(model, current)
            step = model.optimizer.opt.state['step'].item()
            training = matrix.train_method(model, state, current, seed + night, method, updates, None)
            observed = model.optimizer.opt.state['step'].item() - step
            if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
                raise RuntimeError('optimizer update/target budget mismatch')
            training['observed_optimizer_updates'] = observed
            training['logical_retained_payload_bytes'] = training['anchor_bytes'] + training['peak_buffer_payload_bytes']
            nights.append(cl.arm_result(training, *before, *scaled.evaluate(model, current)))
        arms[method] = nights
    return {'dim': 256, 'architecture': arch, 'seed': seed, 'parameters': model.count(), 'arms': arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--architectures', nargs='+', choices=(*ARCHS, 'titans'), default=ARCHS)
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    with checkpoint.preserve_seed(), args.output.open('a', encoding='utf-8') as out:
        for seed in benchmark.validate_seeds(None, args.seeds):
            for arch in args.architectures:
                start = perf_counter()
                result = run_one(arch, seed)
                result.update(device=str(mx.default_device()), mlx_version=mx.__version__,
                              wall_seconds=perf_counter() - start)
                out.write(json.dumps(result, allow_nan=False) + '\n')
                out.flush()
                print(f'{seed} {arch}: {result["wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
