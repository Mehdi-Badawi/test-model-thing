"""Exact-key routed, independent decoder slots for the eight-night experiment."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, metal_eight_night as nights, metal_matrix as matrix, scaled_archs as scaled

RANK = 8


def document_key(row):
    # Both training templates and the held-out query template put the key here.
    return row[13]


class KeyRouter:
    """Public write policy: enroll even-byte keys; hash enrolled keys to slots."""
    def __init__(self, slots):
        if slots not in (1, 2, 4):
            raise ValueError('slots must be 1, 2 or 4')
        self.slots = slots
        self.table = {}

    def observe(self, documents):
        for row in documents:
            key = document_key(row)
            if key % 2 == 0:
                self.table[key] = (key // 2) % self.slots

    def route(self, key):
        return self.table.get(key)

    def gates(self, rows):
        return mx.array([[float(self.route(document_key(row)) == slot)
                          for slot in range(self.slots)] for row in rows])


class SlotAdapter(nn.Module):
    def __init__(self, model, slots, seed):
        super().__init__()
        self.down = mx.random.normal((slots, RANK, model.config['dim']), key=mx.random.key(seed)) / math.sqrt(model.config['dim'])
        self.up = mx.zeros((slots, model.aux['vocab'], RANK))
        self._optimizer = opt.AdamW(learning_rate=model.optimizer.lr)
        self._optimizer.state['step'] = model.optimizer.opt.state['step']
        mx.eval(self.parameters())

    def __call__(self, features, logits, gates):
        hidden = mx.einsum('btd,krd->btkr', features, self.down)
        residual = mx.einsum('btkr,kvr->btkv', hidden, self.up)
        return logits + mx.sum(residual * gates[:, None, :, None], axis=2)

    def train_window(self, model, current, target, gates):
        features, logits = model.rollout_window(current, reset=True, fast=False)
        dest = mx.array(target)
        embeddings = model.encoder(dest)
        def objective():
            output = self(features, logits, gates)
            return mx.mean(model.loss.token_losses({'x': features, 'output': output, 'target': dest,
                                                     'target_emb': embeddings}, {}))
        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)


def oracle_gates(rows, enrolled, slots):
    # Only the oracle arm is passed the known set and expected slot assignments.
    return mx.array([[float(document_key(row) in enrolled and
                            (document_key(row) // 2) % slots == slot)
                      for slot in range(slots)] for row in rows])


def evaluate(model, corpus, adapter, router, oracle=False):
    results = {}
    choices = mx.array(list(scaled.CHOICES.encode('ascii')))
    enrolled = {ord(f.name) for f in corpus.new + corpus.updated if ord(f.name) % 2 == 0}
    for name in cl.PARTITIONS:
        facts = getattr(corpus, name)
        rows = [list(f'Rave code -> {fact.name}{fact.target}'.encode('ascii')) for fact in facts]
        features, base = model.rollout_window(rows, reset=True, fast=False)
        gates = oracle_gates(rows, enrolled, router.slots) if oracle else router.gates(rows)
        output = adapter(features, base, gates) if adapter is not None else base
        predictions = choices[mx.argmax(output[:, 13, choices], axis=-1)]
        correct = (predictions == mx.array([ord(f.target) for f in facts])).tolist()
        on = [router.route(ord(f.name)) is not None for f in facts]
        results[name] = {'accuracy_pct': 100 * sum(correct) / len(correct),
                         'on_count': sum(on),
                         'on_accuracy_pct': (100 * sum(c for c, gate in zip(correct, on) if gate) / sum(on)
                                             if any(on) else None),
                         'off_accuracy_pct': (100 * sum(c for c, gate in zip(correct, on) if not gate) / (len(on) - sum(on))
                                              if not all(on) else None)}
    return results


def run_one(seed, slots, warmup=32, updates=16):
    corpus = scaled.make_corpus(seed)
    checkpoint.seed(seed)
    model = Model(matrix.config('tmt0', 256))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    from mlx.utils import tree_map
    initial = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(initial[0])
    mx.eval(reference.parameters())
    arms = {}
    for arm in ('Single-Slot Adapter', 'Multi-Slot Key-Routed Adapter', 'Oracle Multi-Slot', 'Base + Selective LwF'):
        cl.restore_training(model, *initial)
        active_slots = 1 if arm == 'Single-Slot Adapter' else slots
        router = KeyRouter(active_slots)
        adapter = None if arm == 'Base + Selective LwF' else SlotAdapter(model, active_slots, seed)
        records = []
        for night in range(nights.NIGHTS):
            current = nights.night_corpus(corpus, seed, night)
            state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
            router.observe(current.shift)
            start = perf_counter()
            mx.reset_peak_memory()
            if adapter is None:
                before = model.optimizer.opt.state['step'].item()
                training = matrix.train_method(model, state, current, seed + night,
                                               'Selective Conflict-Masked LwF', updates, None)
                observed = model.optimizer.opt.state['step'].item() - before
                active_targets = None
            else:
                before = adapter._optimizer.state['step'].item()
                batches = tuple(scaled.batches(current.shift, stop=True))
                enrolled = {ord(f.name) for f in current.new + current.updated if ord(f.name) % 2 == 0}
                active_targets = 0
                for step in range(updates):
                    x, y = batches[step % len(batches)]
                    gates = oracle_gates(x, enrolled, active_slots) if arm == 'Oracle Multi-Slot' else router.gates(x)
                    active_targets += int(mx.sum(gates).item()) * scaled.WIDTH
                    adapter.train_window(model, x, y, gates)
                observed = adapter._optimizer.state['step'].item() - before
                training = {'updates': updates, 'optimized_tokens': updates * scaled.BATCH * scaled.WIDTH,
                            'elapsed_seconds': perf_counter() - start, 'peak_mlx_active_bytes': mx.get_peak_memory(),
                            'logical_retained_payload_bytes': matrix.array_bytes(adapter.parameters()) + len(router.table) * 2}
            if observed != updates:
                raise RuntimeError('optimizer budget mismatch')
            training['observed_optimizer_updates'] = observed
            training['adapter_active_targets'] = active_targets
            if adapter is None:
                training['logical_retained_payload_bytes'] = training['anchor_bytes'] + training['peak_buffer_payload_bytes']
            metrics = evaluate(model, current, adapter, router, arm == 'Oracle Multi-Slot')
            records.append({'training': training, 'after': metrics})
        if adapter is not None:
            facts = corpus.unchanged + corpus.new + corpus.updated
            diff = 0.0
            for offset in range(0, len(facts), scaled.BATCH):
                rows = [list(f'Rave code -> {f.name}{f.target}'.encode('ascii'))
                        for f in facts[offset:offset + scaled.BATCH]]
                _, base_logits = model.rollout_window(rows, reset=True, fast=False)
                _, reference_logits = reference.rollout_window(rows, reset=True, fast=False)
                diff = max(diff, mx.max(mx.abs(base_logits - reference_logits)).item())
            same = all(mx.array_equal(a, b).item() for (_, a), (_, b) in
                       zip(tree_flatten(model.trainable_parameters()), tree_flatten(initial[0]), strict=True))
            if diff != 0.0 or not same:
                raise RuntimeError('detached model differs from warmup')
        else:
            diff = None
        seen = {document_key(d) for d in current.shift}
        off = [key for key in seen if key % 2]
        unseen = [key for key in range(65, 123) if key not in seen and key % 2 == 0]
        occupancy = [sum(slot == i for slot in router.table.values()) for i in range(active_slots)]
        off_unseen_difference = None
        if adapter is not None:
            off_unseen_difference = 0.0
            for offset in range(0, len(off + unseen), scaled.BATCH):
                keys = (off + unseen)[offset:offset + scaled.BATCH]
                rows = [list(f'Rave code -> {chr(key)}1'.encode('ascii')) for key in keys]
                features, logits = model.rollout_window(rows, reset=True, fast=False)
                routed = adapter(features, logits, router.gates(rows))
                off_unseen_difference = max(off_unseen_difference, mx.max(mx.abs(routed - logits)).item())
            if off_unseen_difference != 0.0:
                raise RuntimeError('off/unseen query activated an adapter')
        arms[arm] = {'nights': records, 'detach_max_abs_logit_difference': diff,
                     'off_unseen_max_abs_logit_difference': off_unseen_difference,
                     'written_off_count': len(off), 'written_off_false_positives': sum(router.route(k) is not None for k in off),
                     'unseen_count': len(unseen), 'unseen_false_positives': sum(router.route(k) is not None for k in unseen),
                     'slot_occupancy': occupancy}
    return {'seed': seed, 'slots': slots, 'dim': 256, 'parameters': model.count(), 'arms': arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=nights.SEEDS)
    parser.add_argument('--slots', nargs='+', choices=(2, 4), type=int, default=(2, 4))
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    with checkpoint.preserve_seed(), args.output.open('a', encoding='utf-8') as out:
        for seed in benchmark.validate_seeds(None, args.seeds):
            for slots in args.slots:
                start = perf_counter()
                result = run_one(seed, slots)
                result.update(device=str(mx.default_device()), mlx_version=mx.__version__, wall_seconds=perf_counter() - start)
                out.write(json.dumps(result, allow_nan=False) + '\n')
                out.flush()
                print(f'{seed} K={slots}: {result["wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
