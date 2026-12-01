"""Frozen eight-night contrastive adapter and matched-budget Metal experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_adapter_recall as recall
from tmt.runtime import metal_eight_night as eight, metal_frontier as frontier
from tmt.runtime import metal_matrix as matrix, metal_ood as ood, scaled_archs as scaled

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (231, 242, 253)
SEEDS = DEV_SEEDS + HELDOUT_SEEDS


def ood_pools():
    """Sample once without replacement so every seed has its own unseen bytes."""
    available = list(range(128, 256))
    random.Random(180018).shuffle(available)
    return {seed: tuple(available[16 * i:16 * (i + 1)]) for i, seed in enumerate(SEEDS)}


def check_freeze(freeze):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], text=True)
    if head != freeze or status:
        raise RuntimeError('held-out evaluation requires HEAD == --freeze and a clean working tree')


def run_one(dim, seed, warmup=32, budgets=(16, 64), nights=eight.NIGHTS):
    if seed not in SEEDS or not 1 <= nights <= eight.NIGHTS:
        raise ValueError('invalid seed or night count')
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(matrix.config('tmt0', dim))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(initial[0]); mx.eval(reference.parameters())
    first = eight.night_corpus(corpus, seed, 0)
    unchanged = {ord(f.name) for f in corpus.unchanged}
    negatives = [row for row in corpus.base if row[13] in unchanged]
    router = ood.OODRouter(model, 4, first.shift[:len(first.shift) // 2], negatives,
                           threshold=recall.THRESHOLD)
    keys = ood_pools()[seed]
    enrolled = {row[13] for row in first.shift}
    background = {row[13] for row in negatives}
    if len(keys) != 16 or len(set(keys)) != 16 or set(keys) & (enrolled | background):
        raise RuntimeError('OOD pool overlaps training keys')
    rows = [b'Rave code -> ' + bytes([key]) + b'1' for key in keys]
    bg_rows = [f'Rave code -> {f.name}1'.encode() for f in corpus.unchanged]
    stress = ood.stress(router, first)
    stress['fresh_untrained_bytes'] = {'keys': list(keys), 'total': len(keys),
                                       'active': int(mx.sum(router.gates(rows)).item())}
    stress['trained_background'] = {'total': len(bg_rows),
                                    'active': int(mx.sum(router.gates(bg_rows)).item())}
    arms = {}
    for updates in budgets:
        for label, method in [('Adapter', 'Online'), ('Online', 'Online'),
                              ('Selective LwF', 'Selective Conflict-Masked LwF')]:
            cl.restore_training(model, *initial)
            adapter = (recall.Adapter(model, router, 32, seed, 'readout', .003, 0, 'zero',
                                      fact_weight=32., contrast=True) if label == 'Adapter' else None)
            results = []
            for night in range(nights):
                current = eight.night_corpus(corpus, seed, night)
                state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
                before = frontier.evaluate(model, current, adapter)
                step = adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()
                active = adapter._active_targets if adapter else 0
                training = matrix.train_method(model, state, current, seed + night, method, updates, adapter)
                observed = (adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()) - step
                if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
                    raise RuntimeError('optimizer update/target budget mismatch')
                training['observed_optimizer_updates'] = observed
                if adapter:
                    training['adapter_active_targets'] = adapter._active_targets - active
                    prompts = [list(f'Rave code -> {f.name}{f.target}'.encode())
                               for part in cl.PARTITIONS for f in getattr(current, part)]
                    training['detach_max_abs_logit_difference'] = ood.assert_detached(model, reference, prompts)
                results.append(cl.arm_result(training, *before, *frontier.evaluate(model, current, adapter)))
            arms[f'{label} {updates}'] = results
    return {'dim': dim, 'seed': seed, 'slots': 4, 'stress': stress, 'arms': arms,
            'model_parameters': model.count()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dims', type=int, nargs='+', choices=(256, 512), default=(256, 512))
    parser.add_argument('--freeze', help='full frozen commit SHA, required for held-out seeds')
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(s not in SEEDS for s in args.seeds):
        parser.error('seeds must be distinct declared development or held-out seeds')
    if set(args.seeds) & set(HELDOUT_SEEDS):
        if set(args.seeds) & set(DEV_SEEDS) or not args.freeze:
            parser.error('held-out seeds require --freeze and cannot be mixed with development seeds')
        check_freeze(args.freeze)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    try:
        with checkpoint.preserve_seed(), args.output.open('x', encoding='utf-8') as out:
            for dim in args.dims:
                for seed in args.seeds:
                    start = perf_counter()
                    result = run_one(dim, seed)
                    result.update(device=str(mx.default_device()), mlx_version=mx.__version__,
                                  freeze=args.freeze, wall_seconds=perf_counter() - start)
                    out.write(json.dumps(result, allow_nan=False) + '\n'); out.flush()
                    print(f'{dim} {seed}: {result["wall_seconds"]:.1f}s', flush=True)
    finally:
        if set(args.seeds) & set(HELDOUT_SEEDS):
            check_freeze(args.freeze)


if __name__ == '__main__':
    main()
