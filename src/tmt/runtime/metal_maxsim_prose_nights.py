"""Eight-night matched-budget comparison for the MaxSim prose router."""
from __future__ import annotations

import argparse
from itertools import cycle, islice
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_adapter_8night as previous
from tmt.runtime import metal_matrix as matrix, metal_ood as ood, metal_router
from tmt.runtime import metal_maxsim_prose as prose
from tmt.runtime.metal_maxsim import MaxSimRouter

# The three paired dev candidates use the same update and token budgets.
CANDIDATES = {'Adapter': ((.0015, 0.), (.003, 0.), (.006, 0.)),
              'Online': ((.0015, 0.), (.003, 0.), (.006, 0.)),
              'Selective LwF': ((.0015, .25), (.003, 1.), (.006, 4.))}
# Mean current-value recall over both dev seeds and all nights; ties use the lower LR.
SELECTED = {256: {'Adapter': (.0015, 0.), 'Online': (.0015, 0.), 'Selective LwF': (.0015, .25)},
            512: {'Adapter': (.003, 0.), 'Online': (.0015, 0.), 'Selective LwF': (.0015, .25)}}
SUPPRESSION, THRESHOLD = .9, .8


def value(index, night):
    return str((index + night) % 4 + 1)


def prompt(name, kind, index):
    return prose.prose(name, kind, index) + b' Value '


def documents(tokenizer, names, night):
    rows = []
    for kind in ('Save', 'Read'):
        for i, name in enumerate(names):
            text = prompt(name, kind, i) + value(i, night).encode() + b'.'
            rows.append(tokenizer.encode(text))
    return rows


def evaluate(model, adapter, router, tokenizer, names, night):
    rows = [tokenizer.encode(prompt(name, 'Paraphrase', i + 1)) for i, name in enumerate(names)]
    features, logits = model.rollout_window(rows, reset=True, fast=False)
    if adapter is not None:
        logits = adapter(features, logits, router.gates(rows))
    choices = mx.array([ord(c) for c in '1234'])
    predictions = [int(mx.argmax(logits[i, len(row) - 1, choices]).item()) + 1 for i, row in enumerate(rows)]
    return {'correct': sum(pred == int(value(i, night)) for i, pred in enumerate(predictions)),
            'previous_correct': sum(pred == int(value(i, night - 1)) for i, pred in enumerate(predictions)),
            'total': len(names)}


def train_adapter(model, adapter, current, target, gates):
    features, logits = model.rollout_window(current, reset=True, fast=False)
    width = max(map(len, current))
    dest = mx.array([row + [0] * (width - len(row)) for row in target])
    mask = mx.arange(width)[None, :] < mx.array(list(map(len, current)))[:, None]
    def objective():
        output = adapter(features, logits, gates)
        losses = mx.logsumexp(output, axis=-1) - mx.take_along_axis(output, dest[..., None], axis=-1)[..., 0]
        # Normalize each occupied slot over its real, unpadded tokens.
        weights = mask[:, :, None] * gates[:, None, :]
        return mx.sum(mx.sum(losses[:, :, None] * weights, axis=(0, 1)) /
                      mx.maximum(mx.sum(weights, axis=(0, 1)), 1.))
    loss, grads = nn.value_and_grad(adapter, objective)()
    if not mx.isfinite(loss).item():
        raise RuntimeError('non-finite adapter loss')
    adapter._optimizer.update(adapter, grads)
    mx.eval(adapter.parameters(), adapter._optimizer.state)


def routing_report(router, tokenizer, pools):
    reports = {}
    for kind in ('Save', 'Read', 'Paraphrase', 'trained_ood', 'untrained_ood'):
        members = pools[kind] if kind.endswith('_ood') else pools['enrolled']
        template = 'Paraphrase' if kind.endswith('_ood') else kind
        rows = [tokenizer.encode(prose.prose(name, template, i + (kind != 'Save'))) for i, name in enumerate(members)]
        values = router.scores(rows)
        active = [item['active'] for item in values]
        item = {'total': len(values), 'active': sum(active)}
        if kind.endswith('_ood'):
            cosines = sorted(max(v for v in item['slot_cosines'] if v is not None)
                             for item in values if any(v is not None for v in item['slot_cosines']))
            pos = .95 * (len(cosines) - 1)
            lo, hi = math.floor(pos), math.ceil(pos)
            item.update(max_cosine=max(cosines, default=None),
                        p95_cosine=(cosines[lo] + (cosines[hi] - cosines[lo]) * (pos - lo)) if cosines else None,
                        missing_cosines=len(values) - len(cosines))
        else:
            item['correct_slot'] = sum(on and score['slot'] == slot for on, score, slot in
                                       zip(active, values, router.assignments, strict=True))
            cosines = sorted(cosine for score, slot in zip(values, router.assignments, strict=True)
                             if (cosine := score['slot_cosines'][slot]) is not None)
            item.update(min_in_slot_cosine=min(cosines, default=None),
                        median_in_slot_cosine=statistics.median(cosines) if cosines else None,
                        missing_cosines=len(values) - len(cosines))
        reports[kind] = item
    return reports


def run_one(dim, seed, *, warmup=32, updates=16, nights=8, sweep=False):
    if seed not in prose.SEEDS or not 1 <= nights <= 8 or updates < 1:
        raise ValueError('invalid experiment arguments')
    tokenizer, model, background, audit = prose.prepare(dim, seed, warmup)
    names = prose.pools()[seed]['enrolled']
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config, prose.merges())
    reference.update(initial[0]); mx.eval(reference.parameters())
    enrollment = [tokenizer.encode(prose.prose(name, 'Save', i)) for i, name in enumerate(names)]
    router = MaxSimRouter(reference, 4, enrollment, background, top_tokens=4,
                          suppression=SUPPRESSION, background_weight=.25,
                          threshold=THRESHOLD, representation='embedding_contrast')
    routes = routing_report(router, tokenizer, prose.pools()[seed])
    query_rows = [tokenizer.encode(prompt(name, 'Paraphrase', i + 1)) for i, name in enumerate(names)]
    schedules = []
    for night in range(nights):
        rows = documents(tokenizer, names, night)
        batches = []
        for i in range(0, len(rows), 16):
            current = rows[i:i + 16]
            if len(current) != 16 or max(map(len, current)) > model.seq_len:
                raise RuntimeError('invalid training window')
            target = [row[1:] + [256] for row in current]
            batches.append((current, target, router.gates(current)))
        schedules.append(batches)
    specs = [(arm, lr, weight) for arm, candidates in CANDIDATES.items()
             for lr, weight in (candidates if sweep else (SELECTED[dim][arm],))]
    arms = {}
    for arm, lr, weight in specs:
        cl.restore_training(model, *initial)
        model.optimizer.config = {**model.config, 'lr': (10000, 20000, lr)}
        adapter = None
        if arm == 'Adapter':
            adapter = metal_router.SlotAdapter(model, router.slots, seed)
            adapter._optimizer = optim.AdamW(learning_rate=lr)
        results = []
        for night in range(nights):
            before = evaluate(model, adapter, router, tokenizer, names, night)
            anchor = None
            if arm == 'Selective LwF':
                anchor = Model(model.config, prose.merges())
                anchor.update(model.trainable_parameters()); mx.eval(anchor.parameters())
            tokens = 0
            active_tokens = 0
            step = adapter._optimizer.state['step'].item() if adapter else model.optimizer.opt.state['step'].item()
            for current, target, gates in islice(cycle(schedules[night]), updates):
                tokens += sum(map(len, target))
                if adapter is not None:
                    active_tokens += sum(len(row) for row, gate in zip(target, gates.tolist(), strict=True) if any(gate))
                    train_adapter(model, adapter, current, target, gates)
                else:
                    extra = None
                    if anchor is not None:
                        _, teacher = anchor.rollout_window(current, reset=True, fast=False)
                        width = teacher.shape[1]
                        dest = mx.array([row + [0] * (width - len(row)) for row in target])
                        keep = mx.argmax(teacher, axis=-1) == dest
                        extra = lambda logits, teacher=teacher, keep=keep: {'lwf': weight * mx.where(keep, matrix.kl(teacher, logits), 0.)}
                    model.train_window(current, target, reset=(True,) * 16, logit_loss=extra, check_finite=True)
            observed = (adapter._optimizer.state['step'].item() if adapter else model.optimizer.opt.state['step'].item()) - step
            if observed != updates:
                raise RuntimeError('optimizer update budget mismatch')
            if adapter is None and abs(model.optimizer.opt.learning_rate.item() - lr) > 1e-7:
                raise RuntimeError('observed baseline learning rate differs from candidate')
            parity = ood.assert_detached(model, reference, query_rows) if adapter else None
            results.append({'before': before, 'after': evaluate(model, adapter, router, tokenizer, names, night),
                            'updates': observed, 'optimized_tokens': tokens, 'adapter_active_tokens': active_tokens if adapter else None,
                            'detach_max_abs_logit_difference': parity})
        arms[f'{arm} lr={lr:g} weight={weight:g}'] = results
    expected_budget = [row['optimized_tokens'] for row in next(iter(arms.values()))]
    if any([row['optimized_tokens'] for row in result] != expected_budget for result in arms.values()):
        raise RuntimeError('arms processed different token budgets')
    return {'dim': dim, 'seed': seed, 'device': str(mx.default_device()), 'mlx_version': mx.__version__,
            'warmup_min_embedding_movement': min(audit['movements'].values()),
            'warmup_min_presentations': min(audit['counts'].values()), 'model_parameters': model.count(),
            'routes': routes, 'arms': arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--dims', nargs='+', type=int, choices=(256, 512), default=(256, 512))
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--freeze')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in prose.SEEDS for seed in args.seeds):
        parser.error('unknown or repeated seed')
    heldout = bool(set(args.seeds) & set(prose.HELDOUT_SEEDS))
    if heldout:
        if set(args.seeds) & set(prose.DEV_SEEDS) or not args.freeze or args.sweep:
            parser.error('held-out runs require a freeze and cannot include dev or sweep')
        previous.check_freeze(args.freeze)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    try:
        with checkpoint.preserve_seed(), args.output.open('x') as out:
            for dim in args.dims:
                for seed in args.seeds:
                    start = perf_counter()
                    result = run_one(dim, seed, sweep=args.sweep)
                    result.update(freeze=args.freeze, wall_seconds=perf_counter() - start)
                    out.write(json.dumps(result, allow_nan=False) + '\n'); out.flush()
                    print(dim, seed, result['wall_seconds'], flush=True)
    finally:
        if heldout:
            previous.check_freeze(args.freeze)


if __name__ == '__main__':
    main()
