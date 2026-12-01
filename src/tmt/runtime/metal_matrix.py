"""Fixed-budget, matched-parameter continual-learning matrix for MLX Metal."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import cycle, islice
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.blocks import CEOnlyLoss
from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, scaled_archs as scaled
from tmt.runtime.consolidation import ConsolidationConfig, replay_schedule

SEEDS = (11, 22, 33, 44, 55)
ARCHS = (*scaled.BLOCKS, 'tmt0 + Modular Adapter')
METHODS = ('Online', '1:1 CE Replay', 'Wake-to-Sleep Uniform KL', 'Plain LwF',
           'Selective Conflict-Masked LwF', '10%-Buffer Hybrid')
WIDTHS = {128: (191, 190, 182, 177, 126), 256: (384, 382, 375, 370, 255)}
RANK = 8


def config(arch, dim):
    block = 'tmt0' if arch == ARCHS[-1] else arch
    return {**scaled.model_config(block, 4), 'dim': dim,
            'ffn_dim': WIDTHS[dim][scaled.BLOCKS.index(block)]}


def array_bytes(tree):
    return sum(a.nbytes for _, a in tree_flatten(tree))


def kl(teacher, student):
    p = teacher.astype(mx.float32)
    p = p - mx.logsumexp(p, axis=-1, keepdims=True)
    q = student - mx.logsumexp(student, axis=-1, keepdims=True)
    return mx.sum(mx.exp(p) * (p - q), axis=-1)


def lwf_mask(teacher, targets, selective, replay_lanes=0):
    mask = mx.argmax(teacher, axis=-1) == targets if selective else mx.ones(targets.shape, dtype=mx.bool_)
    if replay_lanes:
        mask = mx.concatenate([mx.zeros((replay_lanes, targets.shape[1]), dtype=mx.bool_),
                               mask[replay_lanes:]], axis=0)
    return mask


def train_window(model, adapter, current, target, extra=None, *, reset=True):
    if adapter is None:
        model.train_window(current, target, reset=(reset,) * len(current), logit_loss=extra, check_finite=True)
    else:
        adapter.train_window(model, current, target, reset=reset, logit_loss=extra)


def episode_bytes(episodes):
    # Encoded, variable-length token payload plus resident float16 logit arrays.
    return sum(4 * (len(e.context) + 1) + e.arrival.nbytes + e.teacher.nbytes for e in episodes)


def train_method(model, state, corpus, seed, method, updates, adapter):
    if method == METHODS[2] and type(model.loss) is not CEOnlyLoss:
        raise ValueError('Wake-to-Sleep requires ceonly loss for cross-entropy cancellation')
    shift = tuple(scaled.batches(corpus.shift, stop=True))
    replay = ()
    if method == METHODS[1]:
        base = tuple(scaled.batches(corpus.base, stop=True))
        replay = tuple(x for pair in zip(shift, base, strict=True) for x in pair)
    prior = tuple(random.Random(seed).sample(corpus.base, 6)) if method == METHODS[-1] else ()
    anchor = None
    anchor_bytes = 0
    prior_buffer_bytes = sum(map(len, corpus.base)) if method == METHODS[1] else sum(map(len, prior))
    mx.reset_peak_memory()
    if method in METHODS[3:]:
        anchor = Model(model.config)
        anchor.update(state[0])
        mx.eval(anchor.parameters())
        anchor_bytes = array_bytes(anchor.trainable_parameters())
    peak_buffer = prior_buffer_bytes
    wake_tokens = replay_tokens = optimized_tokens = 0
    start = perf_counter()
    if method == METHODS[2]:
        # Identical warmup weights produce the wake teacher for the initially zero adapter.
        options = ConsolidationConfig(capacity=sum(map(len, corpus.base[:32] + corpus.shift[:32])),
                                      sleep_steps=updates, seed=seed)
        worker = Model({**model.config, 'consolidation': asdict(options)})
        worker.update(state[0])
        memory = worker.consolidation
        wake_tokens += memory.wake_documents(worker, corpus.base[:32])
        prior_buffer_bytes = episode_bytes(memory.memory.episodes)
        memory.clear_fast()
        wake_tokens += memory.wake_documents(worker, corpus.shift[:32])
        episodes = memory.memory.episodes
        peak_buffer = episode_bytes(episodes)
        schedule = replay_schedule(episodes, updates * scaled.BATCH, seed)
        for _ in range(updates):
            batch = [next(schedule) for _ in range(scaled.BATCH)]
            prefixes = [e.context[:-1] for e in batch]
            model.reset(batch_size=scaled.BATCH)
            if any(prefixes): model.rollout_window(prefixes, fast=False)
            teacher = mx.stack([e.teacher for e in batch])[:, None]
            arrival = mx.stack([e.arrival for e in batch])[:, None]
            targets = [[e.target] for e in batch]
            def loss(logits):
                dest = mx.array(targets)
                ce = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, dest[..., None], axis=-1)[..., 0]
                return {'uniform_kl': kl(teacher, logits) + kl(arrival, logits) - ce}
            train_window(model, adapter, [[e.context[-1]] for e in batch], targets, loss, reset=False)
            optimized_tokens += scaled.BATCH
    else:
        for step, (current, target) in enumerate(islice(cycle(replay if method == METHODS[1] else shift), updates)):
            current = [row[:] for row in current]
            target = [row[:] for row in target]
            if method == METHODS[-1]:
                count = 2 if step % 2 else 1
                for lane in range(count):
                    doc = prior[(step * 2 + lane) % len(prior)]
                    current[lane] = list(doc)
                    target[lane] = list(doc[1:]) + [256]
                replay_tokens += count * scaled.WIDTH
            if method == METHODS[1] and step % 2: replay_tokens += scaled.BATCH * scaled.WIDTH
            extra = None
            if anchor is not None:
                _, logits = anchor.rollout_window(current, reset=True, fast=False)
                mx.eval(logits)
                dest = mx.array(target)
                mask = lwf_mask(logits, dest, method != METHODS[3], count if method == METHODS[-1] else 0)
                extra = lambda out, teacher=logits, keep=mask: {'lwf': mx.where(keep, kl(teacher, out), 0.0)}
            train_window(model, adapter, current, target, extra)
            optimized_tokens += scaled.BATCH * scaled.WIDTH
    elapsed = perf_counter() - start
    return {'updates': updates, 'optimized_tokens': optimized_tokens, 'wake_tokens': wake_tokens,
            'replay_tokens': replay_tokens, 'elapsed_seconds': elapsed,
            'tokens_per_second': (optimized_tokens + wake_tokens) / elapsed,
            'anchor_bytes': anchor_bytes, 'prior_buffer_bytes': prior_buffer_bytes,
            'peak_buffer_payload_bytes': max(peak_buffer, prior_buffer_bytes),
            'peak_mlx_active_bytes': mx.get_peak_memory()}


def check_detach_parity(model, warmup_params, corpus):
    """Run the base decoder alone and verify exact warmup logits and parameters."""
    # Exact comparison of all logits on held-out query prompts and all base parameters.
    prompts = [list(f'Rave code -> {f.name}{f.target}'.encode('ascii'))
               for part in cl.PARTITIONS for f in getattr(corpus, part)]
    reference = Model(model.config)
    reference.update(warmup_params)
    for offset in range(0, len(prompts), scaled.BATCH):
        rows = prompts[offset:offset + scaled.BATCH]
        _, a = model.rollout_window(rows, reset=True, fast=False)
        _, b = reference.rollout_window(rows, reset=True, fast=False)
        difference = mx.max(mx.abs(a - b)).item()
        if difference != 0.0:
            raise RuntimeError('adapter detach changed baseline logits')
    actual = tree_flatten(model.trainable_parameters())
    expected = tree_flatten(warmup_params)
    if any(name != key or not mx.array_equal(a, b).item()
           for (name, a), (key, b) in zip(actual, expected, strict=True)):
        raise RuntimeError('adapter detach changed baseline parameters')
    return 0.0


def run_one(dim, arch, seed, warmup, updates):
    cfg = config(arch, dim)
    checkpoint.seed(seed)
    corpus = scaled.make_corpus(seed)
    model = Model(cfg)
    lm = scaled.train(model, scaled.lm_schedule(seed), scaled.LM_UPDATES).report()
    checkpoint.seed(seed)
    model = Model(cfg)
    scaled.train(model, tuple(scaled.batches(corpus.base, stop=True)), warmup)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    before = scaled.evaluate(model, corpus)
    params = model.count()
    if arch == ARCHS[-1]:
        params += array_bytes(cl.DecoderAdapter(model, RANK, seed).parameters()) // 4
    arms = {}
    for method in METHODS:
        cl.restore_training(model, *state)
        adapter = cl.DecoderAdapter(model, RANK, seed) if arch == ARCHS[-1] else None
        training = train_method(model, state, corpus, seed, method, updates, adapter)
        after = scaled.evaluate(model, corpus, adapter)
        result = cl.arm_result(training, *before, *after)
        if adapter is not None:
            result['detach_max_abs_logit_difference'] = check_detach_parity(model, state[0], corpus)
        arms[method] = result
    return {'dim': dim, 'architecture': arch, 'seed': seed, 'parameters': params, 'lm': lm,
            'before': before[0], 'arms': arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='append completed runs as JSON lines')
    parser.add_argument('--dim', type=int, choices=WIDTHS, default=256)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--architectures', nargs='+', choices=ARCHS, default=ARCHS)
    parser.add_argument('--warmup-updates', type=int, default=32)
    parser.add_argument('--updates', type=int, default=16)
    args = parser.parse_args()
    if args.warmup_updates <= 0 or args.warmup_updates % 4 or args.updates <= 0 or args.updates % 8:
        parser.error('warmup must be a positive multiple of 4 and updates a positive multiple of 8')
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('this benchmark requires the Metal GPU')
    counts = []
    for arch in ARCHS:
        m = Model(config(arch, args.dim))
        count = m.count() + (array_bytes(cl.DecoderAdapter(m, RANK, 11).parameters()) // 4 if arch == ARCHS[-1] else 0)
        counts.append(count)
    if max(counts) > 1.05 * min(counts): raise RuntimeError('parameter match exceeds 5%')
    with checkpoint.preserve_seed(), args.output.open('a', encoding='utf-8') as out:
        for seed in benchmark.validate_seeds(None, args.seeds):
            for arch in args.architectures:
                start = perf_counter()
                result = run_one(args.dim, arch, seed, args.warmup_updates, args.updates)
                result.update({'mlx_version': mx.__version__, 'device': str(mx.default_device()),
                               'warmup_updates': args.warmup_updates, 'shift_updates': args.updates,
                               'wall_seconds': perf_counter() - start})
                out.write(json.dumps(result, allow_nan=False) + '\n')
                out.flush()
                print(f'{args.dim} {seed} {arch}: {result["wall_seconds"]:.1f}s', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
