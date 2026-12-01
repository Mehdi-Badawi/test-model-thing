"""Controlled frozen-trunk routed LoRA experiments on the synthetic fact task."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_frontier as frontier
from tmt.runtime import metal_matrix as matrix, metal_ood as ood, scaled_archs as scaled

THRESHOLD = 0.96  # Selected using the two development seeds and expanded off-key set.
DEV_SEEDS = (11, 22)
HELDOUT_SEEDS = (132, 143, 154)


def unseen_byte_stress(router, seed):
    """Disjoint byte-symbol names for development and untouched held-out checks."""
    if seed not in DEV_SEEDS + HELDOUT_SEEDS:
        raise ValueError('seed is outside the declared development and held-out sets')
    start = 128 if seed in DEV_SEEDS else 144
    rows = [b'Rave code -> ' + bytes([key]) + b'1' for key in range(start, start + 16)]
    return {'total': len(rows), 'active': int(mx.sum(router.gates(rows)).item()),
            'first_byte': start, 'last_byte': start + 15}


class LowRank(nn.Module):
    def __init__(self, slots, inputs, outputs, rank, seed, init):
        super().__init__()
        self.down = mx.random.normal((slots, rank, inputs), key=mx.random.key(seed)) / math.sqrt(inputs)
        self.up = (mx.zeros((slots, outputs, rank)) if init == 'zero' else
                   mx.random.normal((slots, outputs, rank), key=mx.random.key(seed + 1000)) * 0.001)

    def __call__(self, x, gates):
        hidden = mx.einsum('btd,krd->btkr', x, self.down)
        return mx.sum(mx.einsum('btkr,kvr->btkv', hidden, self.up) * gates[:, None, :, None], axis=2)


def weighted_fact_losses(losses, fact_weight):
    weights = mx.where(mx.arange(losses.shape[1]) == 13, fact_weight, 1.)
    return losses * weights * (losses.shape[1] / mx.sum(weights))


class Adapter(nn.Module):
    def __init__(self, model, router, rank, seed, placement, lr, warmup, init, inherit_step=False, fact_weight=1., contrast=False):
        super().__init__()
        dim, slots = model.config['dim'], router.slots
        self.readout = LowRank(slots, dim, model.aux['vocab'], rank, seed, init)
        indices = [] if placement == 'readout' else ([len(model.blocks) - 1] if placement == 'final-ffn' else range(len(model.blocks)))
        self.layers = [LowRank(slots, dim, model.config['ffn_dim'], rank, seed + i + 1, init) for i in indices]
        self._indices = list(indices)
        self._router = router
        self._model = model
        self._active_targets = 0
        self._fact_weight = fact_weight
        self._contrast = contrast
        schedule = (lambda step: lr * mx.minimum((step.astype(mx.float32) + 1) / warmup, 1.)) if warmup else lr
        self._optimizer = optim.AdamW(learning_rate=schedule)
        if inherit_step:
            self._optimizer.state['step'] = model.optimizer.opt.state['step']
        mx.eval(self.parameters())

    @property
    def optimizer_step(self):
        return self._optimizer.state['step'].item()

    def forward(self, rows, gates):
        model = self._model
        tokens = mx.array([list(row) for row in rows])
        enc = model.encoder(tokens)
        x = enc
        for index, block in enumerate(model.blocks):
            state = mx.zeros((len(rows), model.config['dim']))
            history = []
            decay = mx.sigmoid(block.decay)
            for position in range(tokens.shape[1]):
                state = decay * state + enc[:, position]
                history.append(state)
            history = mx.stack(history, axis=1)
            norm = block.norm(history)
            pre = block.weights(norm)
            if index in self._indices:
                pre = pre + self.layers[self._indices.index(index)](norm, gates)
            features = block.silu(pre)
            x = x + (block.ffn_out(features) if 'ffn_out' in block else features)
        logits, _ = model.decoder(x)
        if self._contrast:
            neutral = [list(row) for row in rows]
            for row in neutral:
                row[len(row) - (3 if row[-1] == ord('.') else 2)] = ord('?')
            background, _ = model.rollout_window(neutral, reset=True, fast=False)
            x = x - background
        return logits + self.readout(x, gates)

    def apply(self, features, logits, rows):
        return self.forward(rows, self._router.gates(rows))

    def train_window(self, model, current, target, *, reset=True, logit_loss=None):
        if not reset or logit_loss is not None:
            raise ValueError('only reset CE training is supported')
        gates = self._router.gates(current)
        self._active_targets += int(mx.sum(gates).item()) * len(target[0])
        dest = mx.array(target)
        def objective():
            logits = self.forward(current, gates)
            losses = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, dest[..., None], axis=-1)[..., 0]
            losses = weighted_fact_losses(losses, self._fact_weight)
            return ood.active_slot_loss(losses, gates)
        loss, grads = nn.value_and_grad(self, objective)()
        if not math.isfinite(loss.item()):
            raise RuntimeError('non-finite adapter loss')
        self._optimizer.update(self, grads)
        mx.eval(self.parameters(), self._optimizer.state)


def run_one(dim, seed, slots, rank, placement, lr, warmup, init, updates, base_warmup=32, inherit_step=False, fact_weight=1., contrast=False):
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(matrix.config('tmt0', dim))
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), base_warmup)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    reference = Model(model.config)
    reference.update(state[0]); mx.eval(reference.parameters())
    unchanged = {ord(f.name) for f in corpus.unchanged}
    router = ood.OODRouter(model, slots, corpus.shift[:len(corpus.shift) // 2],
                           [row for row in corpus.base if row[13] in unchanged], threshold=THRESHOLD)
    stress = ood.stress(router, corpus)
    stress['disjoint_never_seen_bytes'] = unseen_byte_stress(router, seed)
    adapter = Adapter(model, router, rank, seed, placement, lr, warmup, init, inherit_step, fact_weight, contrast)
    count = sum(v.size for _, v in tree_flatten(adapter.trainable_parameters()))
    prompts = [list(f'Rave code -> {f.name}{f.target}'.encode()) for part in cl.PARTITIONS for f in getattr(corpus, part)]
    before = frontier.evaluate(model, corpus)
    start_step = adapter.optimizer_step
    training = matrix.train_method(model, state, corpus, seed, 'Online', updates, adapter)
    if adapter.optimizer_step - start_step != updates or training['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
        raise RuntimeError('adapter budget mismatch')
    training.update(observed_optimizer_updates=adapter.optimizer_step - start_step, optimizer_start_step=start_step,
                    adapter_active_targets=adapter._active_targets,
                    detach_max_abs_logit_difference=ood.assert_detached(model, reference, prompts))
    after = frontier.evaluate(model, corpus, adapter)
    cl.restore_training(model, *state)
    online = matrix.train_method(model, state, corpus, seed, 'Online', updates, None)
    online_start = state[1]['step'].item()
    observed = model.optimizer.opt.state['step'].item() - online_start
    if observed != updates or online['optimized_tokens'] != updates * scaled.BATCH * scaled.WIDTH:
        raise RuntimeError('online budget mismatch')
    online.update(observed_optimizer_updates=observed, optimizer_start_step=online_start)
    online_after = frontier.evaluate(model, corpus)
    return {'dim': dim, 'seed': seed, 'slots': slots, 'rank': rank, 'placement': placement, 'lr': lr,
            'warmup': warmup, 'init': init, 'inherit_step': inherit_step, 'fact_weight': fact_weight, 'contrast': contrast,
            'threshold': THRESHOLD,
            'model_parameters': reference.count(), 'adapter_parameters': count,
            'stress': stress, 'adapter': cl.arm_result(training, *before, *after),
            'online': cl.arm_result(online, *before, *online_after)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--dims', type=int, nargs='+', choices=(256, 512), default=(256, 512))
    p.add_argument('--slots', type=int, nargs='+', choices=(2, 4), default=(2, 4))
    p.add_argument('--rank', type=int, choices=(8, 16, 32, 64), default=8)
    p.add_argument('--placement', choices=('readout', 'final-ffn', 'all-ffn'), default='readout')
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--warmup', type=int, default=0)
    p.add_argument('--init', choices=('zero', 'random'), default='zero')
    p.add_argument('--updates', type=int, default=16)
    p.add_argument('--inherit-step', action='store_true')
    p.add_argument('--fact-weight', type=float, default=1.)
    p.add_argument('--contrast', action='store_true')
    a = p.parse_args()
    if a.lr <= 0 or a.fact_weight <= 0 or a.warmup < 0 or a.updates <= 0:
        p.error('learning rate, fact weight and updates must be positive; warmup cannot be negative')
    if any(seed not in DEV_SEEDS + HELDOUT_SEEDS for seed in a.seeds):
        p.error('seeds must belong to the declared development or held-out sets')
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        p.error('requires Metal GPU')
    with checkpoint.preserve_seed(), a.output.open('a', encoding='utf-8') as out:
        for dim in a.dims:
            for seed in a.seeds:
                for slots in a.slots:
                    start = perf_counter()
                    result = run_one(dim, seed, slots, a.rank, a.placement, a.lr, a.warmup, a.init, a.updates,
                                     inherit_step=a.inherit_step, fact_weight=a.fact_weight, contrast=a.contrast)
                    result.update(device=str(mx.default_device()), mlx_version=mx.__version__, wall_seconds=perf_counter()-start)
                    out.write(json.dumps(result, allow_nan=False) + '\n'); out.flush()
                    print(f'{dim} {seed} K={slots}: {result["wall_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
