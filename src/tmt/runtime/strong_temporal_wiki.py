"""Development harness for disjoint synthetic temporal-fact replay experiments.

Held-out evaluation is intentionally unavailable until calibration and protocol
are frozen.  The data and measurements are synthetic, not Wikipedia results.
"""
from __future__ import annotations

from dataclasses import asdict
from itertools import cycle
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import checkpoint, cl_benchmark as cl, metal_matrix as matrix, metal_temporal_wiki as wiki
from tmt.runtime import strong_temporal_wiki_calibrate as calibration, strong_temporal_wiki_data as data
from tmt.runtime.consolidation import ConsolidationConfig
from tmt.runtime.salience_replay import SalienceReplay, mean_surprisal
from tmt.runtime.temporal_wiki_data import VALUES

HELD_SEEDS = (308, 319, 330)
# The final selection is frozen in source after the dev calibration.
HELD_CONFIGS = ((256, 'tmt0'), (256, 'tmt1'), (256, 'cms'),
                (512, 'tmt0'), (512, 'tmt1'))

METHODS = ('Joint CE Online', 'Online', 'CE Replay (1:1)', 'Selective Rolling LwF',
           'Salience Micro-Replay', 'Full Sleep Uniform KL')


def accuracy(model, facts, templates, target):
    rows, specifications = [], []
    for fact in facts:
        for template in templates:
            prompt = template.format(name=fact.name, value='').encode()
            prefix = model.tokenizer.encode(prompt)
            for value in VALUES:
                suffix = model.tokenizer.encode(value.encode())
                if model.tokenizer.encode(prompt + value.encode()) != prefix + suffix:
                    raise ValueError('BPE merged across a probe completion boundary')
                rows.append(prefix + suffix[:-1])
                specifications.append((len(prefix) - 1, suffix, getattr(fact, target)))
    scores = []
    for offset in range(0, len(rows), wiki.BATCH):
        _, logits = model.rollout_window(rows[offset:offset + wiki.BATCH], reset=True, fast=False)
        for lane, (position, suffix, _) in enumerate(specifications[offset:offset + wiki.BATCH]):
            selected = logits[lane, position:position + len(suffix)]
            dest = mx.array(suffix)
            scores.append(mx.sum(mx.logsumexp(selected, axis=-1)
                                 - selected[mx.arange(len(suffix)), dest]).item())
    correct = sum(VALUES[min(range(len(VALUES)), key=lambda j: scores[i + j])] == specifications[i][2]
                  for i in range(0, len(scores), len(VALUES)))
    return 100.0 * correct / (len(scores) // len(VALUES))


def prose_bpb(model, documents):
    nll = 0.0
    byte_count = 0
    for text in documents:
        tokens = model.tokenizer.encode(text.encode())
        _, logits = model.rollout_window([tokens[:-1]], reset=True, fast=False)
        target = mx.array(tokens[1:])
        nll += mx.sum(mx.logsumexp(logits[0], axis=-1)
                      - logits[0, mx.arange(len(target)), target]).item()
        byte_count += sum(len(model.tokenizer.decode(token)) for token in tokens[1:])
    return nll / (math.log(2) * byte_count)


def evaluate(model, unchanged, revised, templates, revised_target):
    return {'unchanged_pct': accuracy(model, unchanged, templates, 'old'),
            'revised_pct': accuracy(model, revised, templates, revised_target),
            'unseen_prose_bpb': prose_bpb(model, data.UNSEEN_PROSE),
            'learned_prose_bpb': prose_bpb(model, data.BACKGROUND)}


def populate_memory(model, memory, documents):
    """Score observed training documents with the current model, including stop."""
    rows = [tuple(model.tokenizer.encode(doc)) for doc in documents]
    for offset in range(0, len(rows), wiki.BATCH):
        chunk = rows[offset:offset + wiki.BATCH]
        _, logits = model.rollout_window(chunk, reset=True, fast=False)
        for lane, tokens in enumerate(chunk):
            targets = mx.array((*tokens[1:], 256))
            score = mean_surprisal(logits[lane, :len(tokens)], targets).item()
            memory.observe(tokens, score)


def run_method(model, state, prior, arriving, seed, method, updates):
    if method not in METHODS[:-1] or updates <= 0 or updates % 2:
        raise ValueError('unknown method or non-positive/odd update budget')
    cl.restore_training(model, *state)
    memory = SalienceReplay(4, seed + 43) if method == 'Salience Micro-Replay' else None
    if memory is not None:
        populate_memory(model, memory, prior)
    anchor = None
    if method == 'Selective Rolling LwF':
        anchor = Model(model.config, model.tokenizer.mergelist())
        anchor.update(state[0])
        mx.eval(anchor.parameters())
    retained_prior = tuple(prior) if method in ('Joint CE Online', 'CE Replay (1:1)') else ()
    prior_stream, new_stream = cycle(prior), cycle(arriving)
    replay_rows = stream_rows = token_count = 0
    peak_resident = memory.resident_bytes() if memory else (
        sys.getsizeof(retained_prior) + sum(map(sys.getsizeof, retained_prior)) if retained_prior else 0)
    start = perf_counter()
    mx.reset_peak_memory()
    for step in range(updates):
        if method == 'Joint CE Online':
            docs = [next(prior_stream) for _ in range(wiki.BATCH // 2)]
            docs += [next(new_stream) for _ in range(wiki.BATCH // 2)]
            replay_lanes = wiki.BATCH // 2
        elif method == 'CE Replay (1:1)' and step % 2:
            docs = [next(prior_stream) for _ in range(wiki.BATCH)]
            replay_lanes = wiki.BATCH
        else:
            docs = [next(new_stream) for _ in range(wiki.BATCH)]
            replay_lanes = 2 if memory else 0
        rows = [list(model.tokenizer.encode(doc)) for doc in docs]
        if memory:
            rows[:replay_lanes] = [list(memory.sample()) for _ in range(replay_lanes)]
        targets = [row[1:] + [256] for row in rows]
        width = max(map(len, targets))
        extra = None
        if anchor is not None:
            _, teacher = anchor.rollout_window(rows, reset=True, fast=False)
            mx.eval(teacher)
            dest = mx.array([row + [0] * (width - len(row)) for row in targets])
            mask = matrix.lwf_mask(teacher, dest, True)
            extra = lambda out, teacher=teacher, mask=mask: {'lwf': mx.where(mask, matrix.kl(teacher, out), 0.0)}
        _, (logits, _) = model.train_window(rows, targets, reset=(True,) * wiki.BATCH,
                                            logit_loss=extra, check_finite=True)
        if memory:
            for lane in range(replay_lanes, wiki.BATCH):
                score = mean_surprisal(logits[lane, :len(rows[lane])], mx.array(targets[lane])).item()
                memory.observe(rows[lane], score)
            peak_resident = max(peak_resident, memory.resident_bytes())
        replay_rows += replay_lanes
        stream_rows += wiki.BATCH - replay_lanes
        token_count += sum(map(len, targets))
    return {'updates': updates, 'optimized_rows': updates * wiki.BATCH,
            'stream_rows': stream_rows, 'replay_rows': replay_rows, 'optimized_tokens': token_count,
            'buffer_resident_bytes': peak_resident,
            'anchor_bytes': matrix.array_bytes(anchor.trainable_parameters()) if anchor else 0,
            'peak_mlx_active_bytes': mx.get_peak_memory(), 'seconds': perf_counter() - start}


def run_sleep(cfg, merges, state, prior, arriving, updates, seed, unchanged, revised, templates):
    tok = BPE(merges)
    capacity = sum(len(tok.encode(doc)) for doc in (*prior, *arriving))
    options = ConsolidationConfig(capacity=capacity, context_length=wiki.SEQ_LEN,
                                  sleep_steps=updates, seed=seed)
    worker = Model({**cfg, 'consolidation': asdict(options)}, merges)
    cl.restore_training(worker, *state)
    mx.reset_peak_memory()
    start = perf_counter()
    worker.consolidation.wake_documents(worker, prior)
    worker.consolidation.wake_documents(worker, arriving)
    episodes = worker.consolidation.memory.episodes
    if len(episodes) != capacity:
        raise RuntimeError('sleep memory did not retain all wake tokens')
    payload = matrix.episode_bytes(episodes)
    worker.consolidation.sleep(worker, batched=True)
    metrics = evaluate(worker, unchanged, revised, templates, 'new')
    return {'after': metrics, 'training': {
        'updates': updates, 'optimized_rows': updates * wiki.BATCH,
        'rows_are_token_contexts': True, 'wake_episodes': len(episodes),
        'buffer_resident_bytes': payload, 'peak_mlx_active_bytes': mx.get_peak_memory(),
        'seconds': perf_counter() - start}}


def _run_one(dim, arch, seed, templates, pretrain_updates=32, fact_updates=1536,
             updates=32, lr=0.0005, fact_weight=8.0):
    data.validate_disjoint()
    prior, arriving, unchanged, revised, _ = data.make_corpus(seed)
    examples = tuple((t.format(name=f.name, value=f.old).encode(), f.old)
                     for t in data.TRAIN for f in (*unchanged, *revised))
    tok = calibration.make_tokenizer(prior)
    cfg = {**wiki.config(arch, dim), 'lr': (10000, 20000, lr)}
    checkpoint.seed(seed)
    model = Model(cfg, tok.mergelist())
    wiki.train(model, tuple(line.encode() for line in data.BACKGROUND), pretrain_updates)
    schedule = cycle(examples)
    for _ in range(fact_updates):
        calibration.weighted_batch(model, [next(schedule) for _ in range(wiki.BATCH)], fact_weight)
    state = model.trainable_parameters(), tree_map(lambda x: x, model.optimizer.opt.state)
    before = evaluate(model, unchanged, revised, templates, 'old')
    arms = {}
    for method in METHODS[:-1]:
        training = run_method(model, state, prior, arriving, seed, method, updates)
        arms[method] = {'training': training, 'after': evaluate(model, unchanged, revised, templates, 'new')}
    arms[METHODS[-1]] = run_sleep(cfg, tok.mergelist(), state, prior, arriving, updates, seed,
                                  unchanged, revised, templates)
    return {'dim': dim, 'architecture': arch, 'seed': seed,
            'parameters': model.count(), 'vocab': tok.size,
            'pretrain_updates': pretrain_updates, 'fact_updates': fact_updates,
            'updates': updates, 'lr': lr, 'fact_extra_weight': fact_weight,
            'before': before, 'arms': arms}


def run_development(dim, arch, seed, **kwargs):
    if seed not in calibration.DEV_SEEDS:
        raise ValueError('this harness is restricted to development seeds')
    return _run_one(dim, arch, seed, data.DEV, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--freeze', required=True)
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        parser.error('requires Metal GPU')
    freeze = wiki.check_freeze(args.freeze)
    # The result file is opened exclusively so an interrupted held-out run is
    # visible and cannot silently be overwritten by another run.
    ignored = subprocess.run(['git', 'check-ignore', '-q', str(args.output)], check=False)
    if ignored.returncode != 0:
        parser.error('held-out output must be git-ignored')
    if args.output.exists():
        parser.error('held-out output already exists')
    # One held-out attempt per worktree, including an interrupted attempt.
    # The ignored marker must not be removed to rerun after inspecting results.
    marker = Path('runs/strong-t0/heldout-started')
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open('x', encoding='utf-8') as started:
        started.write(freeze + '\n')
    with checkpoint.preserve_seed(), args.output.open('x', encoding='utf-8') as out:
        for dim, arch in HELD_CONFIGS:
            for seed in HELD_SEEDS:
                start = perf_counter()
                result = _run_one(dim, arch, seed, data.HELD_OUT)
                result.update(freeze=freeze, device=str(mx.default_device()),
                              mlx_version=mx.__version__, wall_seconds=perf_counter() - start)
                out.write(json.dumps(result, allow_nan=False) + '\n')
                out.flush()
                print(f'{dim} {arch} {seed}: {result["wall_seconds"]:.1f}s', file=sys.stderr, flush=True)
    wiki.check_freeze(freeze)


if __name__ == '__main__':
    main()
