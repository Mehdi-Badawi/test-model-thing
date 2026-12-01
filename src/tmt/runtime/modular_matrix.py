"""Compare recurrent byte probes and revocable adaptation at matched optimizer budgets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import batched
import json
import math
from pathlib import Path
import random
import statistics
import sys

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, scaled_archs as scaled
from tmt.util import validation


SEEDS = (11, 22, 33, 44, 55)
K = 8
RANK = 8
UPDATES = 120
EVAL_EXAMPLES = 256
ANSWER_WEIGHT = 8
KEYS = b'ABCDEFGH'
CHOICES = b'12345678'
TBPTT = 'tmt0 + TBPTT (K=8)'
ADAPTER = 'tmt0 + Modular Adapter'
DETACHED = 'Modular Adapter detached'
ARMS = (*scaled.BLOCKS, TBPTT, ADAPTER)
PROBES = ('Track 2', 'Track 4', 'Track 8', 'Recall 6b', 'Recall 16b')
CL_ARMS = ('Online', '1:1 CE Replay', scaled.SLEEP_TOKEN, ADAPTER, DETACHED)


@dataclass(frozen=True)
class Episode:
    prompt: bytes
    answer: int


def make_episode(rng: random.Random, probe: str) -> Episode:
    if probe.startswith('Track'):
        size = int(probe.split()[1])
        keys = rng.sample(list(KEYS), size)
        first = {key: rng.choice(CHOICES) for key in keys}
        latest = {key: rng.choice([value for value in CHOICES if value != first[key]]) for key in keys}
        second_order = rng.sample(keys, size)
        query = rng.choice(keys)
        prompt = bytes(byte for key in keys for byte in (key, first[key]))
        prompt += bytes(byte for key in second_order for byte in (key, latest[key]))
        prompt += bytes((ord('?'), query))
    else:
        span = int(probe.split()[1][:-1])
        keys = rng.sample(list(KEYS), 2)
        latest = {key: rng.choice(CHOICES) for key in keys}
        query = rng.choice(keys)
        prompt = bytes(byte for key in keys for byte in (key, latest[key]))
        prompt += bytes(rng.choices(b'xyz', k=span)) + bytes((ord(':'), query))
    return Episode(b'+' * (-len(prompt) % K) + prompt, latest[query])


def probe_data(seed: int, probe: str, updates: int, eval_examples: int):
    train_rng = random.Random(f'{seed}:{probe}:train')
    eval_rng = random.Random(f'{seed}:{probe}:eval')
    windows = len(make_episode(train_rng, probe).prompt) // K
    validation.require(updates > 0 and updates % (2 * windows) == 0,
                       f'{probe} requires updates divisible by {2 * windows} for whole-episode phases')
    train = tuple(make_episode(train_rng, probe) for _ in range(updates // windows * scaled.BATCH))
    seen = {row.prompt for row in train}
    heldout = []
    while len(heldout) < eval_examples:
        row = make_episode(eval_rng, probe)
        if row.prompt not in seen:
            heldout.append(row)
            seen.add(row.prompt)
    return train, heldout


def optimizer_budget(updates: int, tokens: int, observed: int, expected_updates: int, expected_tokens: int):
    if (updates, tokens, observed) != (expected_updates, expected_tokens, expected_updates):
        raise RuntimeError('optimizer update/token budget was not met')
    return {'opt_updates': observed, 'opt_tokens': tokens}


def train_probe(model: Model, episodes, *, adapter: cl.DecoderAdapter | None = None):
    validation.require(len(episodes) % scaled.BATCH == 0, 'probe training requires full batches')

    def optimizer_step():
        return model.optimizer.opt.state['step'].item() if adapter is None else adapter.optimizer_step

    start = optimizer_step()
    updates = tokens = answers = 0
    for batch in batched(episodes, scaled.BATCH):
        width = len(batch[0].prompt)
        for pos in range(0, width, K):
            end = pos + K
            current = [list(row.prompt[pos:end]) for row in batch]
            target = [list(row.prompt[pos + 1:end + 1]) + ([row.answer] if end == width else []) for row in batch]

            def answer_loss(logits):
                labels = mx.array([row[-1] for row in target])
                last = logits[:, -1]
                nll = mx.logsumexp(last, axis=-1) - last[mx.arange(len(labels)), labels]
                return {'answer_weight': mx.zeros(last.shape[:1] + (K,)).at[:, -1].add((ANSWER_WEIGHT - 1) * nll)}

            extra = answer_loss if end == width else None
            if adapter is None:
                model.train_window(current, target, reset=(pos == 0,) * scaled.BATCH,
                                   logit_loss=extra, check_finite=True)
            else:
                adapter.train_window(model, current, target, reset=pos == 0, logit_loss=extra)
            updates += 1
            tokens += sum(map(len, target))
            answers += len(batch) if end == width else 0
    expected_tokens = sum(len(row.prompt) for row in episodes)
    budget = optimizer_budget(updates, tokens, optimizer_step() - start, expected_tokens // (K * scaled.BATCH),
                              expected_tokens)
    return {**budget, 'answer_targets': answers}


def evaluate_probe(model: Model, episodes, adapter: cl.DecoderAdapter | None = None):
    choices = mx.array(list(CHOICES))
    correct = 0
    losses = []
    for batch in batched(episodes, scaled.BATCH):
        features, logits = model.rollout_window([list(row.prompt) for row in batch], reset=True, fast=False)
        output = logits[:, -1]
        if adapter is not None:
            output = adapter(features[:, -1], output)
        targets = mx.array([row.answer for row in batch])
        predictions = choices[mx.argmax(output[:, choices], axis=-1)]
        correct += mx.sum(predictions == targets).item()
        nll = mx.logsumexp(output, axis=-1) - output[mx.arange(len(batch)), targets]
        losses.extend(nll.tolist())
    if not all(map(math.isfinite, losses)):
        raise RuntimeError('non-finite held-out probe loss')
    return {'accuracy_pct': 100 * correct / len(episodes), 'answer_nll': statistics.mean(losses)}


def run_probe(seed: int, probe: str, episodes, heldout, updates: int, progress):
    first, second = episodes[:len(episodes) // 2], episodes[len(episodes) // 2:]
    rows = {}
    for arm in ARMS[:-1]:
        block = 'tmt0' if arm == TBPTT else arm
        config = {**scaled.model_config(block, scaled.LAYERS), 'seq_len': K}
        if arm == TBPTT:
            config['tbptt_window'] = K
        checkpoint.seed(seed)
        model = Model(config)
        warmup = train_probe(model, first)
        if arm == 'tmt0':
            # The adapter starts at the exact midpoint weights of the online run.
            adapter_model = Model(config)
            adapter_model.update(model.trainable_parameters())
            adapter_model.optimizer.opt.state['step'] = model.optimizer.opt.state['step']
        training = train_probe(model, second)
        rows[arm] = {
            **evaluate_probe(model, heldout),
            'parameters': model.count(),
            'phase_1': warmup,
            'phase_2': training,
        }
        if progress is not None:
            progress(f'{seed} {probe} {arm}')

    adapter = cl.DecoderAdapter(adapter_model, RANK, seed)
    rows[ADAPTER] = {
        'parameters': adapter_model.count() + sum(value.size for _, value in tree_flatten(adapter.parameters())),
        'phase_1': rows['tmt0']['phase_1'],
        'phase_2': train_probe(adapter_model, second, adapter=adapter),
    }
    rows[ADAPTER].update(evaluate_probe(adapter_model, heldout, adapter))
    counts = [row['parameters'] for row in rows.values()]
    if max(counts) > 1.05 * min(counts):
        raise RuntimeError('parameter gap exceeds 5%')
    for row in rows.values():
        phases = row['phase_1'], row['phase_2']
        completed = sum(p['opt_updates'] for p in phases)
        row.update(optimizer_budget(completed, sum(p['opt_tokens'] for p in phases),
                                    completed, updates, updates * scaled.BATCH * K))
        row['answer_targets'] = sum(p['answer_targets'] for p in phases)
    if progress is not None:
        progress(f'{seed} {probe} {ADAPTER}')
    return rows


def run_shift(seed: int, warmup_updates: int, updates: int):
    config = scaled.model_config('tmt0', scaled.LAYERS)
    corpus = scaled.make_corpus(seed)
    base, shift = [tuple(scaled.batches(docs, stop=True)) for docs in (corpus.base, corpus.shift)]
    replay = tuple(batch for pair in zip(shift, base, strict=True) for batch in pair)
    checkpoint.seed(seed)
    model = Model(config)
    scaled.train(model, base, warmup_updates)
    state = model.trainable_parameters(), tree_map(lambda value: value, model.optimizer.opt.state)
    before = scaled.evaluate(model, corpus)
    rows = {}
    budget = updates * scaled.BATCH * scaled.WIDTH

    def record(arm, after, training):
        metrics = (*after[0].values(), *after[1])
        if not all(map(math.isfinite, metrics)):
            raise RuntimeError('non-finite held-out shift loss or margin')
        rows[arm] = cl.arm_result(training, *before, *after)

    for arm in CL_ARMS[:-1]:
        cl.restore_training(model, *state)
        adapter = cl.DecoderAdapter(model, RANK, seed) if arm == ADAPTER else None
        if arm == scaled.SLEEP_TOKEN:
            worker, timed = scaled.sleep_arm(config, state, corpus, seed, updates,
                                            sleep_batch_size=scaled.BATCH * scaled.WIDTH)
        else:
            worker = model
            timed = scaled.train(worker, replay if arm == CL_ARMS[1] else shift, updates, adapter=adapter)
        training = {**optimizer_budget(timed.updates, timed.optimized_tokens, timed.updates, updates, budget),
                    'wake_tokens': timed.wake_tokens, 'replay_tokens': budget // 2 if arm == CL_ARMS[1] else 0}
        record(arm, scaled.evaluate(worker, corpus, adapter), training)

    # Drop the residual from the evaluation call on the same frozen base.
    detached = scaled.evaluate(model, corpus)
    same_weights = all(mx.array_equal(current, original).item()
                       for (_, current), (_, original) in zip(tree_flatten(model.trainable_parameters()),
                                                               tree_flatten(state[0]), strict=True))
    if detached != before or not same_weights or model.optimizer.opt.state['step'].item() != warmup_updates:
        raise RuntimeError('adapter detachment changed the frozen baseline')
    record(DETACHED, detached, rows[ADAPTER]['training'])
    return {'before': before[0], 'arms': rows}


def run(seeds=SEEDS, updates=UPDATES, eval_examples=EVAL_EXAMPLES, *, progress=None):
    seeds = benchmark.validate_seeds(None, seeds)
    validation.require(type(updates) is int and updates > 0 and updates % 60 == 0,
                       'probe updates must be a positive multiple of 60')
    validation.require(type(eval_examples) is int and 0 < eval_examples <= 1024,
                       'eval_examples must be from 1 to 1024')
    runs = {}
    with checkpoint.preserve_seed():
        for seed in seeds:
            probes = {}
            for probe in PROBES:
                episodes, heldout = probe_data(seed, probe, updates, eval_examples)
                probes[probe] = run_probe(seed, probe, episodes, heldout, updates, progress)
            runs[seed] = {'probes': probes, 'shift': run_shift(seed, scaled.WARMUP_UPDATES, scaled.SHIFT_UPDATES)}
            if progress is not None:
                progress(f'{seed} shift complete')
    return {'seeds': seeds, 'dim': 128, 'layers': scaled.LAYERS, 'eval_examples': eval_examples, 'runs': runs}


def markdown(report):
    def table(headers, rows):
        return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                          *('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)])

    def number(value):
        return f'{value:.3f}'

    seeds, runs = report['seeds'], report['runs']
    sections = []
    for probe in PROBES:
        rows = []
        for arm in ARMS:
            cells = [runs[seed]['probes'][probe][arm] for seed in seeds]
            accuracy = [cell['accuracy_pct'] for cell in cells]
            nll = [cell['answer_nll'] for cell in cells]
            row = cells[0]
            rows.append((arm, row['parameters'], row['opt_updates'], row['opt_tokens'], row['answer_targets'],
                         *(f'{a:.1f} / {l:.3f}' for a, l in zip(accuracy, nll, strict=True)),
                         f'{statistics.mean(accuracy):.1f} / {statistics.mean(nll):.3f}'))
        headers = ('Arm', 'Parameters', 'Opt updates', 'Opt tokens', 'Answers', *map(str, seeds), 'Mean')
        sections.append(f'### {probe}\n\n' + table(headers, rows))

    for arm in CL_ARMS:
        rows = []
        for seed in seeds:
            row = runs[seed]['shift']['arms'][arm]
            training, scores = row['training'], row['after']
            reversal = row['obsolete_reversal_rate']
            rows.append((seed, training['opt_updates'], training['opt_tokens'], training['wake_tokens'],
                         number(row['forgetting_delta']),
                         *(f"{scores[f'{part}_recall_pct']:.1f} / {scores[f'{part}_target_span_nll']:.3f}"
                           for part in cl.PARTITIONS),
                         'N/A' if reversal is None else f'{100 * reversal:.1f}'))
        headers = ('Seed', 'Opt updates', 'Opt tokens', 'Wake tokens', 'Unchanged BPB delta', *cl.PARTITIONS, 'Reversal %')
        sections.append(f'### {arm}\n\n' + table(headers, rows))
    return '\n\n'.join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--probe-updates', type=int, default=UPDATES)
    parser.add_argument('--eval-examples', type=int, default=EVAL_EXAMPLES)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = run(args.seeds, args.probe_updates, args.eval_examples,
                 progress=lambda message: print(message, file=sys.stderr, flush=True))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(markdown(report))
