"""Eight-night experiment with trained, unenrolled OOD byte keys."""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import cycle, islice
import json
from pathlib import Path
import random
import string
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_adapter_8night as previous
from tmt.runtime import metal_adapter_recall as recall, metal_eight_night as eight
from tmt.runtime import metal_frontier as frontier, metal_matrix as matrix, metal_ood as ood, scaled_archs as scaled

DEV_SEEDS = (11, 22)
HELDOUT_SEEDS = (275, 286, 297)
SEEDS = DEV_SEEDS + HELDOUT_SEEDS
# Equal three-candidate grids per baseline; values selected separately per dimension.
CANDIDATES = {'Online': ((.0015, 0.), (.003, 0.), (.006, 0.)),
              'Selective LwF': ((.0015, .25), (.003, 1.), (.006, 4.))}
# Selected by mean all-night updated recall on the two development seeds.
ADAPTER_LRS = {256: .006, 512: .003}
SELECTED = {256: {'Online': (.006, 0.), 'Selective LwF': (.003, 1.)},
            512: {'Online': (.003, 0.), 'Selective LwF': (.003, 1.)}}


def pools():
    # Held-out names are pairwise disjoint. Dev names are independently sampled;
    # the 52-letter alphabet cannot give all five seeds 16 globally unique names.
    held = list(string.ascii_letters)
    random.Random(190019).shuffle(held)
    dev = list(string.ascii_letters)
    random.Random(190011).shuffle(dev)
    trained = {seed: tuple(map(ord, dev[16*i:16*(i+1)])) for i, seed in enumerate(DEV_SEEDS)}
    trained.update({seed: tuple(map(ord, held[16*i:16*(i+1)])) for i, seed in enumerate(HELDOUT_SEEDS)})
    controls = list(range(128, 256))
    random.Random(190020).shuffle(controls)
    untrained = {seed: tuple(controls[16*i:16*(i+1)]) for i, seed in enumerate(SEEDS)}
    return trained, untrained


def warmup_corpus(seed):
    original = scaled.make_corpus(seed)
    trained, _ = pools()
    # Keep 48 one-byte active/background names while reserving 16 letters for
    # warmup-only entities. Preserve the original fact/value assignment order.
    available = [c for c in string.ascii_letters + string.digits + '!#$%&()*+,-/:;<=>@[]^_`{|}~'
                 if ord(c) not in trained[seed]]
    random.Random(f'{seed}:names').shuffle(available)
    old_names = [f.name for f in original.unchanged + original.new + original.updated]
    mapping = dict(zip(old_names, available[:48], strict=True))
    def facts(group):
        return tuple(replace(f, name=mapping[f.name]) for f in group)
    def docs(rows):
        return tuple(row[:13] + mapping[chr(row[13])].encode('ascii') + row[14:] for row in rows)
    extra = tuple(label + b' code -> ' + bytes([key]) + b'1.'
                  for label in (b'Save', b'Read') for key in trained[seed])
    return replace(original, unchanged=facts(original.unchanged), new=facts(original.new),
                   updated=facts(original.updated), base=docs(original.base) + extra,
                   shift=docs(original.shift), control=docs(original.control))


class CanonicalRouter(ood.OODRouter):
    """Contrast fixed-format key positions after normalizing the query template.

    This synthetic protocol uses one-byte keys at the penultimate position (or
    before the target and period). Normalization is a parser, not a key lookup.
    """
    def embed(self, rows):
        canonical = []
        for row in rows:
            row = list(row)
            pos = len(row) - (3 if row[-1] == ord('.') else 2)
            if pos < 0:
                raise ValueError('row must include a symbol and target')
            canonical.append(b'Save code -> ' + bytes(row[pos:pos + 2]))
        return super().embed(canonical)


def prepare(dim, seed, warmup):
    checkpoint.seed(seed)
    corpus = warmup_corpus(seed)
    model = Model(matrix.config('tmt0', dim))
    schedule = tuple(scaled.batches(corpus.base, stop=True))
    presented = list(islice(cycle(schedule), warmup))
    counts = {key: sum(row[13] == key for current, _ in presented for row in current)
              for key in pools()[0][seed]}
    if any(count == 0 for count in counts.values()):
        raise ValueError('warmup did not present every trained OOD key')
    original_embeddings = model.encoder.embed.weight
    mx.eval(original_embeddings)
    scaled.train(model, schedule, warmup)
    indices = mx.array(list(counts))
    control = pools()[1][seed][0]
    before_control, after_control = original_embeddings[control], model.encoder.embed.weight[control]
    decay = mx.sum(before_control * after_control) / mx.sum(before_control * before_control)
    # Subtract the shared AdamW decay measured on a never-presented byte.
    changes = mx.max(mx.abs(model.encoder.embed.weight[indices] - original_embeddings[indices] * decay), axis=1).tolist()
    if any(change < 1e-7 for change in changes):
        raise RuntimeError('a trained OOD embedding has no detectable update beyond weight decay')
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(initial[0]); mx.eval(reference.parameters())
    first = eight.night_corpus(corpus, seed, 0)
    unchanged = {ord(f.name) for f in corpus.unchanged}
    negatives = [row for row in corpus.base[:64] if row[13] in unchanged]
    trained, untrained = pools()
    enrolled = {row[13] for row in first.shift}
    background = {row[13] for row in negatives}
    if set(trained[seed]) & (enrolled | background) or set(untrained[seed]) & (enrolled | background | set(trained[seed])):
        raise RuntimeError('OOD pool overlaps enrollment or warmup pool')
    router = CanonicalRouter(model, 4, first.shift[:32], negatives, threshold=.99)
    return corpus, model, initial, reference, router, counts, changes


def run_one(dim, seed, *, warmup=32, updates=64, nights=8, sweep=False, adapter_lr=None, include_baselines=True):
    if seed not in SEEDS or not 1 <= nights <= 8:
        raise ValueError('invalid seed or night count')
    if adapter_lr is None:
        adapter_lr = ADAPTER_LRS[dim]
    corpus, model, initial, reference, router, counts, changes = prepare(dim, seed, warmup)
    first = eight.night_corpus(corpus, seed, 0)
    reference_gates = router.gates(first.shift[:32]).tolist()
    expected = {row[13]: gate.index(1.) for row, gate in zip(first.shift[:32], reference_gates, strict=True) if 1. in gate}
    routes = {}
    for label, rows in (('Save', first.shift[:32]), ('Read', first.shift[32:])):
        gates = router.gates(rows).tolist()
        routes[label] = {'total': len(rows), 'active': sum(any(g) for g in gates),
                         'correct_slot': sum(row[13] in expected and g[expected[row[13]]] == 1. for row, g in zip(rows, gates, strict=True))}
    stress = ood.stress(router, first)
    for name, keys in zip(('trained_ood', 'untrained_ood'), (pools()[0][seed], pools()[1][seed]), strict=True):
        rows = [b'Rave code -> ' + bytes([key]) + b'1' for key in keys]
        stress[name] = {'keys': list(keys), 'total': len(rows), 'active': int(mx.sum(router.gates(rows)).item())}
    stress['warmup_key_counts'] = counts
    stress['warmup_embedding_max_abs_changes_beyond_decay'] = changes
    # Diagnostic threshold sweep uses development runs only; held-out uses the frozen choice.
    if sweep:
        sensitivity = {}
        for threshold in (.90, .94, .96, .98, .99):
            router.threshold = threshold
            sensitivity[str(threshold)] = {
                'trained_active': int(mx.sum(router.gates([b'Rave code -> ' + bytes([k]) + b'1' for k in pools()[0][seed]])).item()),
                'untrained_active': int(mx.sum(router.gates([b'Rave code -> ' + bytes([k]) + b'1' for k in pools()[1][seed]])).item()),
                'save_active': int(mx.sum(router.gates(first.shift[:32])).item()),
                'read_active': int(mx.sum(router.gates(first.shift[32:])).item())}
        router.threshold = .99
        stress['threshold_sensitivity'] = sensitivity
    arms = {}
    specs = [('Adapter', None, None)]
    for name, choices in (CANDIDATES.items() if include_baselines else ()):
        specs.extend((name, lr, weight) for lr, weight in (choices if sweep else (SELECTED[dim][name],)))
    for name, lr, weight in specs:
        cl.restore_training(model, *initial)
        if lr is not None:
            model.optimizer.config = {**model.config, 'lr': (10000, 20000, lr)}
        adapter = recall.Adapter(model, router, 32, seed, 'readout', adapter_lr, 0, 'zero', fact_weight=32., contrast=True) if name == 'Adapter' else None
        adapter_parameters = sum(v.size for _, v in tree_flatten(adapter.trainable_parameters())) if adapter else 0
        results = []
        for night in range(nights):
            current = eight.night_corpus(corpus, seed, night)
            state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
            before = frontier.evaluate(model, current, adapter)
            step = adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()
            active = adapter._active_targets if adapter else 0
            method = 'Selective Conflict-Masked LwF' if name == 'Selective LwF' else 'Online'
            training = matrix.train_method(model, state, current, seed + night, method, updates, adapter, lwf_weight=weight if weight is not None else 1.)
            observed = (adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()) - step
            if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
                raise RuntimeError('optimizer update/target budget mismatch')
            training['observed_optimizer_updates'] = observed
            training['adapter_parameters'] = adapter_parameters
            if not adapter:
                actual_lr = model.optimizer.opt.learning_rate.item()
                if abs(actual_lr - lr) > 1e-7:
                    raise RuntimeError('baseline learning rate did not match the chosen candidate')
                training['observed_learning_rate'] = actual_lr
                training['lwf_weight'] = weight
            if adapter:
                training['adapter_active_targets'] = adapter._active_targets - active
                prompts = [list(f'Rave code -> {f.name}{f.target}'.encode()) for part in cl.PARTITIONS for f in getattr(current, part)]
                training['detach_max_abs_logit_difference'] = ood.assert_detached(model, reference, prompts)
            results.append(cl.arm_result(training, *before, *frontier.evaluate(model, current, adapter)))
        label = name if lr is None else f'{name} lr={lr:g} weight={weight:g}'
        arms[label] = results
    return {'dim': dim, 'seed': seed, 'slots': 4, 'adapter_lr': adapter_lr, 'stress': stress, 'routes': routes, 'arms': arms, 'model_parameters': model.count()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dims', type=int, nargs='+', choices=(256, 512), default=(256, 512))
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--adapter-only', action='store_true', help='development-only adapter LR comparison')
    parser.add_argument('--adapter-lrs', type=float, nargs='+')
    parser.add_argument('--freeze')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s not in SEEDS for s in args.seeds):
        parser.error('seeds must be distinct declared seeds')
    if (args.adapter_lrs and (any(lr <= 0 for lr in args.adapter_lrs) or not args.adapter_only)) or (args.adapter_only and args.sweep):
        parser.error('adapter LR overrides require --adapter-only and cannot be mixed with --sweep')
    heldout = bool(set(args.seeds) & set(HELDOUT_SEEDS))
    if heldout:
        if set(args.seeds) & set(DEV_SEEDS) or not args.freeze or args.sweep or args.adapter_only:
            parser.error('held-out evaluation requires a freeze and cannot include dev seeds or a sweep')
        previous.check_freeze(args.freeze)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    try:
        with checkpoint.preserve_seed(), args.output.open('x', encoding='utf-8') as out:
            for dim in args.dims:
                for seed in args.seeds:
                    for adapter_lr in (args.adapter_lrs or (ADAPTER_LRS[dim],)):
                        start = perf_counter()
                        result = run_one(dim, seed, sweep=args.sweep, adapter_lr=adapter_lr, include_baselines=not args.adapter_only)
                        result.update(device=str(mx.default_device()), mlx_version=mx.__version__, freeze=args.freeze, wall_seconds=perf_counter()-start)
                        out.write(json.dumps(result, allow_nan=False) + '\n'); out.flush()
                        print(f'{dim} {seed} adapter_lr={adapter_lr:g}: {result["wall_seconds"]:.1f}s', flush=True)
    finally:
        if heldout:
            previous.check_freeze(args.freeze)


if __name__ == '__main__':
    main()
