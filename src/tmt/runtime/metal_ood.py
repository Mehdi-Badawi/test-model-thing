"""Frozen-base contrastive OOD routing and matched continual-learning comparison."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_frontier as frontier
from tmt.runtime import metal_matrix as matrix, metal_router, scaled_archs as scaled

# Selected on development seeds 11 and 22, before held-out evaluation.
THRESHOLD = 0.94
MARGIN = 0.0


class OODRouter:
    """Route using same-context neutral-token contrasts, without identity lookup.

    Each row contains one symbol followed by a target and optional final period.
    Base negatives are known non-slot training documents, never held-out queries.
    """
    def __init__(self, model, slots, rows, negatives):
        self.model, self.slots = model, slots
        self.prototypes = self.embed(rows)
        self.negatives = self.embed(negatives)
        centers = [self.prototypes[0]]
        for _ in range(1, slots):
            similarities = self.prototypes @ mx.stack(centers).T
            centers.append(self.prototypes[mx.argmin(mx.max(similarities, axis=1)).item()])
        self.assignments = mx.argmax(self.prototypes @ mx.stack(centers).T, axis=1)
        mx.eval(self.prototypes, self.negatives, self.assignments)

    def embed(self, rows):
        rows = [list(row) for row in rows]
        positions = [len(row) - (3 if row[-1] == ord('.') else 2) for row in rows]
        if any(i < 0 for i in positions):
            raise ValueError('row must include a symbol and target')
        neutral = [row[:] for row in rows]
        for row, i in zip(neutral, positions, strict=True):
            row[i] = ord('?')
        features, _ = self.model.rollout_window(rows, reset=True, fast=False)
        background, _ = self.model.rollout_window(neutral, reset=True, fast=False)
        vectors = mx.stack([features[i, pos] - background[i, pos] for i, pos in enumerate(positions)])
        return vectors / mx.maximum(mx.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    def gates(self, rows):
        vectors = self.embed(rows)
        similarity = vectors @ self.prototypes.T
        best = mx.max(similarity, axis=1)
        background = mx.max(vectors @ self.negatives.T, axis=1)
        active = (best >= THRESHOLD) & (best > background + MARGIN)
        assignments = self.assignments[mx.argmax(similarity, axis=1)]
        return (active[:, None] & (assignments[:, None] == mx.arange(self.slots))).astype(mx.float32)


def active_slot_loss(losses, gates):
    """Sum each nonempty slot's mean token loss; an empty slot contributes zero."""
    counts = mx.sum(gates, axis=0) * losses.shape[1]
    return mx.sum(mx.sum(losses[:, :, None] * gates[:, None, :], axis=(0, 1)) / mx.maximum(counts, 1))


class Adapter(frontier.RoutedAdapter):
    def __init__(self, model, slots, seed, router, normalized):
        super().__init__(model, slots, seed, router)
        self._normalized = normalized

    def train_window(self, model, current, target, *, reset=True, logit_loss=None):
        if not self._normalized:
            return super().train_window(model, current, target, reset=reset, logit_loss=logit_loss)
        features, logits = model.rollout_window(current, reset=reset, fast=False)
        dest = mx.array(target)
        embeddings = model.encoder(dest)
        gates = self._router.gates(current)
        self._active_targets += int(mx.sum(gates).item()) * len(target[0])
        def objective():
            output = metal_router.SlotAdapter.__call__(self, features, logits, gates)
            losses = model.loss.token_losses({'x': features, 'output': output, 'target': dest,
                                              'target_emb': embeddings}, {})
            if logit_loss is not None:
                losses += sum(logit_loss(output).values())
            return active_slot_loss(losses, gates)
        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)


def stress(router, corpus):
    facts = corpus.new + corpus.updated
    enrolled = [f'Save code -> {f.name}{f.target}.'.encode() for f in facts]
    reference = router.gates(enrolled).tolist()
    if any(not any(row) for row in reference):
        raise RuntimeError('enrollment failed to route itself')
    expected = [row.index(1.) for row in reference]
    result = {}
    for name, prefix in [('exact', 'Rave code -> '), ('altered', 'Give code -> '),
                         ('typo', 'Save c0de -> '), ('shifted', 'Please Save code -> ')]:
        gates = router.gates([f'{prefix}{f.name}{f.target}'.encode() for f in facts]).tolist()
        result[name] = {'total': len(facts), 'active': sum(any(row) for row in gates),
                        'correct_slot': sum(row[slot] == 1 for row, slot in zip(gates, expected, strict=True))}
    seen = {f.name for f in facts}
    warm = {f.name for f in corpus.unchanged}
    off = [chr(k) for k in range(65, 123) if chr(k).isalpha() and chr(k) not in seen]
    for name, keys in [('off_key', off), ('warmup_only', [k for k in off if k in warm]),
                       ('never_seen', [k for k in off if k not in warm])]:
        result[name] = {'total': len(keys), 'active': int(mx.sum(router.gates(
            [f'Rave code -> {key}1'.encode() for key in keys])).item())}
    return result


def run_one(dim, seed, slots, warmup=32, updates=16):
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(matrix.config('tmt0', dim))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(state[0]); mx.eval(reference.parameters())
    # Corpus membership is used only to prepare base-stream non-slot negatives.
    unchanged = {ord(f.name) for f in corpus.unchanged}
    negatives = [row for row in corpus.base if row[13] in unchanged]
    router = OODRouter(model, slots, corpus.shift[:len(corpus.shift) // 2], negatives)
    route_metrics = stress(router, corpus)
    before = frontier.evaluate(model, corpus)
    arms = {}
    for name, method, normalized in [('Active-Normalized OOD Multi-Slot', 'Online', True),
                                      ('Zero-Gated Baseline Multi-Slot', 'Online', False),
                                      ('Online', 'Online', None),
                                      ('Selective LwF', 'Selective Conflict-Masked LwF', None),
                                      ('1:1 Replay', '1:1 CE Replay', None)]:
        cl.restore_training(model, *state)
        adapter = Adapter(model, slots, seed, router, normalized) if normalized is not None else None
        step = adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()
        training = matrix.train_method(model, state, corpus, seed, method, updates, adapter)
        observed = (adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()) - step
        if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
            raise RuntimeError('optimizer update/target budget mismatch')
        training['observed_optimizer_updates'] = observed
        if adapter:
            training['adapter_active_targets'] = adapter._active_targets
            prompts = [list(f'Rave code -> {f.name}{f.target}'.encode()) for part in cl.PARTITIONS for f in getattr(corpus, part)]
            diff = 0.0
            for offset in range(0, len(prompts), scaled.BATCH):
                rows = prompts[offset:offset + scaled.BATCH]
                _, a = model.rollout_window(rows, reset=True, fast=False)
                _, b = reference.rollout_window(rows, reset=True, fast=False)
                diff = max(diff, mx.max(mx.abs(a - b)).item())
            if diff != 0.0 or any(not mx.array_equal(a, b).item() for (_, a), (_, b) in zip(
                    tree_flatten(model.trainable_parameters()), tree_flatten(state[0]), strict=True)):
                raise RuntimeError('detached model differs from reference')
            training['detach_max_abs_logit_difference'] = diff
        arms[name] = cl.arm_result(training, *before, *frontier.evaluate(model, corpus, adapter))
    return {'dim': dim, 'seed': seed, 'slots': slots, 'stress': route_metrics, 'arms': arms,
            'prototype_bytes': router.prototypes.nbytes + router.negatives.nbytes + router.assignments.nbytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dims', type=int, nargs='+', choices=(256, 512), default=(256, 512))
    parser.add_argument('--slots', type=int, nargs='+', choices=(2, 4), default=(2, 4))
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    with checkpoint.preserve_seed(), args.output.open('a', encoding='utf-8') as out:
        for dim in args.dims:
            for seed in args.seeds:
                for slots in args.slots:
                    start = perf_counter()
                    result = run_one(dim, seed, slots)
                    result.update(device=str(mx.default_device()), mlx_version=mx.__version__, wall_seconds=perf_counter()-start)
                    out.write(json.dumps(result, allow_nan=False) + '\n'); out.flush()
                    print(f'{dim} {seed} K={slots}: {result["wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
