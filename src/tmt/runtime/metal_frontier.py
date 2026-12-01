"""Matched Metal scaling and prototype-router experiments.

The router embeds contextual representations at the fixed query position; it
stores vector prototypes, never a key-to-slot mapping. The corpus is synthetic.
"""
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
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_eight_night as nights
from tmt.runtime import metal_matrix as matrix, metal_router, scaled_archs as scaled

ARCHS = ('tmt0', 'tmt1', 'gdn', 'cms', 'tmt0 + Multi-Slot Adapter')
METHODS = ('Online', 'Selective Conflict-Masked LwF', '10%-Buffer Hybrid', '1:1 CE Replay')
THRESHOLD = 0.99


class PrototypeRouter:
    """Cosine nearest-prototype routing using learned contextual embeddings.

    Enrollment is unsupervised: input embeddings are clustered by their
    nearest deterministic, farthest-first centers. Only vectors and integer
    cluster assignments are retained; inference never consults key labels.
    """
    def __init__(self, model, slots, rows):
        self.model = model
        self.slots = slots
        vectors = self.embed(rows)
        unique = []
        for vector in vectors:
            if not unique or max(float(mx.sum(vector * old).item()) for old in unique) < 0.99999:
                unique.append(vector)
        self.prototypes = mx.stack(unique)
        centers = [unique[0]]
        for _ in range(1, slots):
            similarities = mx.stack([self.prototypes @ center for center in centers])
            index = mx.argmin(mx.max(similarities, axis=0)).item()
            centers.append(unique[index])
        self.assignments = mx.argmax(self.prototypes @ mx.stack(centers).T, axis=1)
        mx.eval(self.prototypes, self.assignments)

    def embed(self, rows):
        # The synthetic protocol fixes the queried symbol at index 13.
        features, _ = self.model.rollout_window([list(row) for row in rows], reset=True, fast=False)
        vectors = features[:, 13, :]
        return vectors / mx.maximum(mx.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    def gates(self, rows):
        similarity = self.embed(rows) @ self.prototypes.T
        closest = mx.argmax(similarity, axis=1)
        active = mx.max(similarity, axis=1) >= THRESHOLD
        assignments = self.assignments[closest]
        return (active[:, None] & (assignments[:, None] == mx.arange(self.slots))).astype(mx.float32)


class RoutedAdapter(metal_router.SlotAdapter):
    def __init__(self, model, slots, seed, router):
        super().__init__(model, slots, seed)
        self._router = router
        self._active_targets = 0

    @property
    def optimizer_step(self):
        return self._optimizer.state['step'].item()

    def apply(self, features, logits, rows):
        return super().__call__(features, logits, self._router.gates(rows))

    def train_window(self, model, current, target, *, reset=True, logit_loss=None):
        features, logits = model.rollout_window(current, reset=reset, fast=False)
        dest = mx.array(target)
        embeddings = model.encoder(dest)
        gates = self._router.gates(current)
        self._active_targets += int(mx.sum(gates).item()) * len(target[0])
        def objective():
            output = super(RoutedAdapter, self).__call__(features, logits, gates)
            losses = model.loss.token_losses({'x': features, 'output': output, 'target': dest,
                                              'target_emb': embeddings}, {})
            if logit_loss is not None:
                losses += sum(logit_loss(output).values())
            return mx.mean(losses)
        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)


def evaluate(model, corpus, adapter=None):
    scores, margins = {}, []
    choices = mx.array(list(scaled.CHOICES.encode('ascii')))
    for part in cl.PARTITIONS:
        facts = getattr(corpus, part)
        rows = [list(f'Rave code -> {f.name}{f.target}'.encode()) for f in facts]
        target = mx.array([row[1:] + [ord('.')] for row in rows])
        features, logits = model.rollout_window(rows, reset=True, fast=False)
        if adapter is not None:
            logits = adapter.apply(features, logits, rows)
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
        probe = logits[:, 13]
        actual = mx.array([ord(f.target) for f in facts])
        previous = mx.array([ord(f.alternative) for f in facts])
        scores[f'{part}_target_span_nll'] = mx.mean(nll[:, 13]).item()
        scores[f'{part}_recall_pct'] = 100 * mx.mean(choices[mx.argmax(probe[:, choices], axis=-1)] == actual).item()
        scores[f'{part}_bpb'] = mx.mean(nll).item() / math.log(2)
        if part == 'updated':
            row = mx.arange(len(facts))
            margins = (probe[row, actual] - probe[row, previous]).tolist()
    return scores, margins


def count_parameters(dim):
    counts = {}
    for arch in ARCHS:
        model = Model(matrix.config('tmt0' if arch == ARCHS[-1] else arch, dim))
        counts[arch] = model.count()
        if arch == ARCHS[-1]:
            counts[arch] += matrix.array_bytes(metal_router.SlotAdapter(model, 4, 11).parameters()) // 4
    if max(counts.values()) > 1.05 * min(counts.values()):
        raise RuntimeError(f'parameter spread exceeds 5%: {counts}')
    return counts


def run_matrix(dim, arch, seed, warmup=32, updates=16):
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(matrix.config('tmt0' if arch == ARCHS[-1] else arch, dim))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    before = evaluate(model, corpus)
    arms = {}
    for method in METHODS:
        cl.restore_training(model, *state)
        router = PrototypeRouter(model, 4, corpus.shift) if arch == ARCHS[-1] else None
        adapter = RoutedAdapter(model, 4, seed, router) if router is not None else None
        step = adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()
        training = matrix.train_method(model, state, corpus, seed, method, updates, adapter)
        observed = (adapter.optimizer_step if adapter else model.optimizer.opt.state['step'].item()) - step
        if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
            raise RuntimeError('optimizer update/target budget mismatch')
        training['observed_optimizer_updates'] = observed
        if router is not None:
            training['router_prototype_bytes'] = router.prototypes.nbytes + router.assignments.nbytes
            training['adapter_active_targets'] = adapter._active_targets
            reference = Model(model.config)
            reference.update(state[0])
            prompts = [list(f'Rave code -> {f.name}{f.target}'.encode()) for part in cl.PARTITIONS for f in getattr(corpus, part)]
            diff = 0.0
            for offset in range(0, len(prompts), scaled.BATCH):
                _, a = model.rollout_window(prompts[offset:offset + scaled.BATCH], reset=True, fast=False)
                _, b = reference.rollout_window(prompts[offset:offset + scaled.BATCH], reset=True, fast=False)
                diff = max(diff, mx.max(mx.abs(a - b)).item())
            if diff != 0.0 or any(not mx.array_equal(a, b).item() for (_, a), (_, b) in zip(
                    tree_flatten(model.trainable_parameters()), tree_flatten(state[0]), strict=True)):
                raise RuntimeError('detached model differs from reference')
            training['detach_max_abs_logit_difference'] = diff
        arms[method] = cl.arm_result(training, *before, *evaluate(model, corpus, adapter))
    return {'dim': dim, 'architecture': arch, 'seed': seed, 'parameters': count_parameters(dim)[arch], 'arms': arms}


def route_stress(router, corpus):
    # Evaluation uses known identities only to score results, never as router input.
    facts = corpus.new + corpus.updated
    variants = ('Rave code -> ', 'Read code -> ', 'Save c0de -> ', 'Give code -> ')
    rows = lambda prefix, fact: list(f'{prefix}{fact.name}{fact.target}'.encode())
    enrolled_rows = [list(f'Save code -> {f.name}{f.target}.'.encode()) for f in facts]
    enrolled_gates = router.gates(enrolled_rows)
    if int(mx.sum(enrolled_gates).item()) != len(facts):
        raise RuntimeError('enrollment prototype failed to route itself')
    expected = mx.argmax(enrolled_gates, axis=1).tolist()
    records = {}
    for prefix in variants:
        gates = router.gates([rows(prefix, f) for f in facts]).tolist()
        active = sum(any(row) for row in gates)
        correct = sum(bool(row) and row[slot] == 1 for row, slot in zip(gates, expected))
        records[prefix] = {'total': len(facts), 'active': active, 'correct_slot': correct}
    seen = {f.name for f in facts}
    off = [chr(k) for k in range(65, 123) if chr(k).isalpha() and chr(k) not in seen]
    warmup = {fact.name for fact in corpus.unchanged}
    for name, keys in (('off_key', off), ('off_key_warmup', [k for k in off if k in warmup]),
                       ('off_key_never_seen', [k for k in off if k not in warmup])):
        rows_off = [list(f'Rave code -> {key}1'.encode()) for key in keys]
        records[name] = {'total': len(keys), 'active': int(mx.sum(router.gates(rows_off)).item())}
    return records


def run_router(dim, seed, slots, warmup=32, updates=16):
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(matrix.config('tmt0', dim))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    reference = Model(model.config)
    reference.update(model.trainable_parameters())
    mx.eval(reference.parameters())
    router = PrototypeRouter(model, slots, corpus.shift)
    adapter = RoutedAdapter(model, slots, seed, router)
    records = []
    for night in range(nights.NIGHTS):
        current = nights.night_corpus(corpus, seed, night)
        state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
        before = evaluate(model, current, adapter)
        step = adapter.optimizer_step
        training = matrix.train_method(model, state, current, seed + night, 'Online', updates, adapter)
        observed = adapter.optimizer_step - step
        if observed != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
            raise RuntimeError('optimizer update/target budget mismatch')
        training['observed_optimizer_updates'] = observed
        training['adapter_active_targets'] = adapter._active_targets - sum(r['training']['adapter_active_targets'] for r in records)
        records.append(cl.arm_result(training, *before, *evaluate(model, current, adapter)))
    diff = 0.0
    for part in cl.PARTITIONS:
        rows = [list(f'Rave code -> {f.name}{f.target}'.encode()) for f in getattr(current, part)]
        _, a = model.rollout_window(rows, reset=True, fast=False)
        _, b = reference.rollout_window(rows, reset=True, fast=False)
        diff = max(diff, mx.max(mx.abs(a - b)).item())
    if diff != 0.0 or any(not mx.array_equal(a, b).item() for (_, a), (_, b) in zip(
            tree_flatten(model.trainable_parameters()), tree_flatten(reference.trainable_parameters()), strict=True)):
        raise RuntimeError('detached model differs from reference')
    return {'dim': dim, 'seed': seed, 'slots': slots, 'nights': records,
            'stress': route_stress(router, current), 'detach_max_abs_logit_difference': diff,
            'prototype_bytes': router.prototypes.nbytes + router.assignments.nbytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--dims', type=int, nargs='+', choices=(128, 256, 512), default=(128, 256, 512))
    parser.add_argument('--mode', choices=('matrix', 'router'), required=True)
    parser.add_argument('--architectures', nargs='+', choices=ARCHS, default=ARCHS)
    parser.add_argument('--slots', type=int, nargs='+', choices=(2, 4), default=(2, 4))
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    with checkpoint.preserve_seed(), args.output.open('a', encoding='utf-8') as out:
        for dim in args.dims:
            for seed in args.seeds:
                for choice in (args.architectures if args.mode == 'matrix' else args.slots):
                    start = perf_counter()
                    result = (run_matrix(dim, choice, seed) if args.mode == 'matrix'
                              else run_router(dim, seed, choice))
                    result.update(device=str(mx.default_device()), mlx_version=mx.__version__, wall_seconds=perf_counter()-start)
                    out.write(json.dumps(result, allow_nan=False) + '\n')
                    out.flush()
                    print(f'{args.mode} {dim} {seed} {choice}: {result["wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
