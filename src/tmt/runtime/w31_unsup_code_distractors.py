"""Wave 31 synthetic function-definition recall on Host R."""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import math
import multiprocessing
import os
import random
import statistics
import subprocess
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import log_sigmoid, salience_selection
from tmt.model.salience_kv_v2 import OverwriteKVSWABlock, overwrite_selection
from tmt.model.w31_unsup_salience_sparse import (
    BLOCK_KIND,
    UnsupervisedSparseOverwriteKVSWABlock,
    sparse_selection,
    write_budget_loss,
)
from tmt.runtime import w30_kv_overload_benchmark as w30
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    FILLER_WORDS,
    _clip_grads,
    holm_bonferroni,
    paired_t_summary,
)

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (33101, 33112, 33123, 33134, 33145, 33156, 33167, 33178)
RATIOS = (0.0, 0.15, 0.40)
SPANS = (48, 80, 128)
CELLS = ('K8', 'K16', 'revised', 'unrevised')
ARMS = ('dense_swa', 'salience_kv', 'salience_kv_overwrite', 'salience_kv_unsup_sparse_overwrite')
METRICS = ('K8', 'K16', 'revised', 'obsolete', 'unrevised')
PARENT_ARMS = dict(zip(ARMS, (w30.DENSE_ARM, w30.SALIENCE_ARM, w30.OVERWRITE_ARM, w30.OVERWRITE_ARM)))
ROOT = Path(__file__).resolve().parents[3]
BASE = '9b991119da2fec77838c964c96e6377b0a075ab1'
RUN_ROOT = Path('/var/tmp/tmt-w31-d52-unsupervised')
HELDOUT_LOCK = RUN_ROOT / 'runs/held_out_w31_d52_unsupervised_code_distractors.lock'
FROZEN_FILES = (
    'src/tmt/model/w31_unsup_salience_sparse.py',
    'src/tmt/runtime/w31_unsup_code_distractors.py',
    'scripts/run_w31_unsup_code_distractors.py',
    'test/runtime/test_w31_unsup_code_distractors.py',
    'docs/w31-d52-unsupervised-code-distractors-prereg.md',
)


@dataclass(frozen=True)
class Hyperparams:
    updates: int = 800
    batch_mult: int = 6
    lr: float = 0.008
    per_cell: int = 64
    budget_weight: float = 4.0
    target_rate: float = 0.12
    hard_budget: bool = True
    cache_weight: float = 0.5
    aligned_init: bool = False
    cutoff_milli: int = 0
    threshold_milli: int = 925
    margin_milli: int = 35


@dataclass(frozen=True)
class Episode:
    text: bytes
    code: tuple[bool, ...]
    definitions: tuple[int, ...]
    queries: tuple[int, ...]
    answers: tuple[int, ...]
    value: int
    old_value: int = -1
    obsolete: int = -1


def distractor(rng, length, ratio):
    """Use Wave 30's per-piece code probability and retain byte provenance."""
    pieces, marks = [], []
    while len(marks) < length:
        use_code = rng.random() < ratio
        source = w30.CODE_SNIPPETS if use_code else FILLER_WORDS
        piece = rng.choice(source)
        if pieces:
            piece = ' ' + piece
        piece = piece[:length - len(marks)]
        pieces.append(piece)
        marks.extend([use_code] * len(piece))
    return ''.join(pieces).encode('ascii'), marks


def episode(rng, noise, span, cell, ratio, *, answer=None, query_count=1):
    """Encode each `def A():return 1\n` as `~A1\n`, retaining its key and value."""
    k = {'K4': 4, 'K16': 16}.get(cell, 8)
    keys = rng.sample(w30.SYMBOLS, k)
    revised = rng.sample(keys, 4) if cell in ('revised', 'unrevised') else []
    query_pool = revised if cell == 'revised' else [key for key in keys if key not in revised]
    query = rng.choice(query_pool)
    original = {key: rng.choice(ANSWER_CHARS) for key in keys}
    latest = {**original, **{
        key: rng.choice([value for value in ANSWER_CHARS if value != original[key]]) for key in revised
    }}
    if answer is not None:
        latest[query] = answer
        if query not in revised:
            original[query] = answer
        elif original[query] == answer:
            original[query] = rng.choice([value for value in ANSWER_CHARS if value != answer])
    gap = rng.randint(8, min(24, span - 19)) if revised else 0
    before_query = revised if cell == 'revised' else keys
    after_max = (span - 3 - (gap + 4 * len(revised) if cell == 'unrevised' else 0)) // 4
    after = rng.randint(0, min(len(before_query) - 1, after_max))
    others = [key for key in before_query if key != query]
    rng.shuffle(others)
    ordered = others[:len(others) - after] + [query] + others[len(others) - after:]
    initial = rng.sample(keys, k) if cell == 'revised' else ordered
    redefs = ordered if cell == 'revised' else revised

    text = bytearray()
    marks, definitions, positions = [], [], {}

    def emit(data, provenance=None):
        text.extend(data)
        marks.extend([False] * len(data) if provenance is None else provenance)

    def define(key, value):
        pos = len(text) + 2
        definitions.append(pos)
        positions[key] = pos
        emit(f'~{key}{value}\n'.encode('ascii'))

    for key in initial:
        define(key, original[key])
    old = positions[query] if cell == 'revised' else -1
    emit(*distractor(noise, gap, ratio))
    for key in redefs:
        define(key, latest[key])
    value = positions[query]
    padding = value + span - len(text) - 1
    emit(*distractor(noise, padding, ratio))
    queries, answers = [], []
    rest = [key for key in keys if key != query]
    rng.shuffle(rest)
    for key in [query, *rest[:query_count - 1]]:
        emit(f'?{key}'.encode('ascii'))
        queries.append(len(text) - 1)
        answers.append(ANSWER_CHARS.index(latest[key]))
        emit(latest[key].encode('ascii'))
    obsolete = ANSWER_CHARS.index(original[query]) if old >= 0 else -1
    return Episode(bytes(text), tuple(marks), tuple(definitions), tuple(queries), tuple(answers), value, old, obsolete)


def arm_configs(hp):
    parent_hp = w30.Hyperparams(updates=hp.updates, lr=hp.lr)
    configs = w30.build_arm_configs(parent_hp, tuple(dict.fromkeys(PARENT_ARMS.values())))
    result = {arm: dict(configs[parent]) for arm, parent in PARENT_ARMS.items()}
    sparse = result[ARMS[-1]]
    sparse.update(
        block_stack=(*sparse['block_stack'][:-1], BLOCK_KIND),
        kv_ow_milli=hp.threshold_milli,
        kv_unsup_cutoff_milli=hp.cutoff_milli,
        kv_unsup_margin_milli=hp.margin_milli,
    )
    return result


def causal_states(enc, decay):
    """Inclusive prefix scan of s[t] = enc[t] + decay * s[t-1]."""
    states = enc
    offset = 1
    while offset < enc.shape[1]:
        tail = states[:, offset:] + decay * states[:, :-offset]
        states = mx.concatenate((states[:, :offset], tail), axis=1)
        decay = decay * decay
        offset *= 2
    return states


def bank_state(block, score, previous):
    stopped = mx.stop_gradient(score)
    if isinstance(block, OverwriteKVSWABlock):
        address = mx.stop_gradient(block.address(previous))
        if isinstance(block, UnsupervisedSparseOverwriteKVSWABlock):
            return sparse_selection(stopped, address, block)
        return overwrite_selection(stopped, address, block.window, block.slots, block.threshold)[:2]
    return salience_selection(stopped, block.window, block.slots)


def forward(model, tokens, positions, *, capture=False, relaxed=False):
    """Compute logits only at requested positions of the final causal SWA layer."""
    enc = model.encoder.embed(tokens)
    x = enc
    for trunk in model.blocks[:-1]:
        states = causal_states(enc, mx.sigmoid(trunk.decay))
        x = x + trunk.silu(trunk.weights(trunk.norm(states)))

    block = model.blocks[-1]
    batch, length, _ = x.shape
    heads, width = block.num_heads, block.head_dim
    rows = mx.arange(batch)[:, None]
    normed = block.norm(x)
    previous = mx.concatenate([mx.zeros_like(normed[:, :1]), normed[:, :-1]], axis=1)
    q = block.q_proj(normed[rows, positions]).reshape(batch, -1, heads, width)
    k = (block.k_proj(normed) + block.k_prev_proj(previous)).reshape(batch, length, heads, width)
    v = block.v_proj(normed).reshape(batch, length, heads, width)

    if relaxed and not isinstance(block, UnsupervisedSparseOverwriteKVSWABlock):
        raise ValueError('relaxed admission is only defined for the sparse arm')
    dense = not hasattr(block, 'slots')
    window = block.window_size if dense else block.window
    lag = positions[..., None] - mx.arange(length)
    relative = block.rel_bias[:, ::-1] if dense else block.rel_bias
    bias = relative.T[mx.clip(lag, 0, window - 1)]
    valid = (lag >= 0) & (lag < window)
    info = {}
    if not dense:
        score = block.salience(normed, previous)
        info['score'] = score
        if relaxed:
            gate = 2.0 * (score - block.cutoff)
            memory_valid = lag >= window
        else:
            gate = score
            bank, filled = bank_state(block, score, previous)
            selected = mx.where(filled[rows, positions], bank[rows, positions], length)
            # Route invalid slots to a sentinel so they cannot unmask position zero.
            memory_valid = mx.put_along_axis(
                mx.zeros((*positions.shape, length + 1), dtype=mx.bool_),
                selected, mx.ones_like(selected, dtype=mx.bool_), axis=-1,
            )[..., :-1]
            if capture:
                info.update(index=bank, valid=filled)
        memory_bias = block.mem_bias + log_sigmoid(gate)[..., None]
        bias = mx.where(memory_valid[..., None], memory_bias[:, None], bias)
        valid = valid | memory_valid

    dot = q.transpose(0, 2, 1, 3) @ k.transpose(0, 2, 3, 1)
    score = dot * width**-0.5 + bias.transpose(0, 3, 1, 2)
    weights = mx.softmax(mx.where(valid[:, None], score, -1e9), axis=-1)
    context = (weights @ v.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    return decode(model, x[rows, positions], context), info


def decode(model, residual, context):
    block = model.blocks[-1]
    pred = residual + block.out_proj(context.reshape(*residual.shape[:2], -1))
    return model.decoder.decode(pred + block.silu(block.ffn(block.ffn_norm(pred))))


def pad_tokens(streams: list[bytes]) -> mx.array:
    if any(type(stream) is not bytes or b'\0' in stream for stream in streams):
        raise TypeError('expected raw non-NUL byte streams')
    size = max(map(len, streams))
    return mx.array([list(stream) + [0] * (size - len(stream)) for stream in streams])


def byte_weights(targets):
    """Weight by raw frequency and smoothly emphasize the end of the stream."""
    counts = mx.maximum(mx.sum(targets[..., None] == mx.arange(256), axis=(0, 1)), 1)
    tail_distance = mx.sum(targets != 0, axis=-1, keepdims=True) - 1 - mx.arange(targets.shape[1])
    continuation = 1.0 + 32.0 * mx.exp(-mx.maximum(tail_distance, 0) / 12.0)
    return mx.where(targets != 0, continuation * counts[targets].astype(mx.float32) ** -0.5, 0.0)


def next_byte_loss(logits, tokens):
    """Use the observed successor byte at each position as the prediction target."""
    targets = tokens[:, 1:]
    weights = byte_weights(targets)
    picked = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return mx.sum(weights * (mx.logsumexp(logits, axis=-1) - picked)) / mx.sum(weights)


def raw_cache_loss(scores, tokens, window, cutoff):
    """Predict raw successors using earlier occurrences of each current byte."""
    current, target = tokens[:, :-1], tokens[:, 1:]
    previous = mx.concatenate([mx.zeros_like(current[:, :1]), current[:, :-1]], axis=1)
    positions = mx.arange(current.shape[1])
    lag = positions[:, None] - positions[None, :]
    matches = (lag >= window) & (current[..., None] == previous[:, None, :]) & (current[..., None] != 0)
    correct = target[..., None] == current[:, None, :]
    recency = mx.exp(-mx.maximum(lag, 0) / 32.0)
    cache = mx.where(matches, recency * mx.sigmoid(2.0 * (scores[:, None, :] - cutoff)), 0.0)
    correct_mass = mx.where(correct, cache, 0.0).sum(axis=-1)
    prior_mass = 0.10
    predictive = (correct_mass + prior_mass / 256) / (cache.sum(axis=-1) + prior_mass)
    weights = byte_weights(target) * mx.any(matches, axis=-1)
    return -mx.sum(weights * mx.log(predictive)) / mx.maximum(mx.sum(weights), 1e-12)


def train_update(model, streams: list[bytes], hp, *, relaxed=False):
    tokens = pad_tokens(streams)
    positions = mx.broadcast_to(mx.arange(tokens.shape[1] - 1), tokens[:, :-1].shape)
    block = model.blocks[-1]
    params = model.trainable_parameters()

    def loss_fn(current):
        model.update(current)
        logits, info = forward(model, tokens[:, :-1], positions, relaxed=relaxed)
        loss = next_byte_loss(logits, tokens)
        if isinstance(block, UnsupervisedSparseOverwriteKVSWABlock):
            eligible = positions + block.window < mx.sum(tokens != 0, axis=1)[:, None] - 1
            loss = loss + hp.budget_weight * write_budget_loss(
                info['score'], eligible, block.cutoff, hp.target_rate, hard_budget=hp.hard_budget,
            )
            if hp.cache_weight:
                loss = loss + hp.cache_weight * raw_cache_loss(info['score'], tokens, block.window, block.cutoff)
        return loss

    loss, grad = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError('non-finite training loss')
    model.optimizer.apply(model, _clip_grads(grad, 2.0))
    return value


def train_batches(seed, hp):
    rng = random.Random(seed * 100003 + 1)
    noise = random.Random(seed * 100003 + 2)
    for step in range(hp.updates):
        progress = min(step / max(hp.updates * 0.4, 1), 1.0)
        maximum = 32 + round(96 * progress)
        if progress < 0.25:
            pool = ('K4', 'K8')
        elif progress < 0.5:
            pool = ('K8', 'revised')
        else:
            pool = CELLS
        yield [
            episode(rng, noise, rng.randint(32, maximum), rng.choice(pool),
                    RATIOS[(step * hp.batch_mult + i) % len(RATIOS)], query_count=4).text
            for i in range(hp.batch_mult)
        ]


def predict(model, prefixes: list[bytes]):
    """Frozen inference uses raw prefixes and predicts at their final byte."""
    tokens = pad_tokens(prefixes)
    queries = mx.array([[len(prefix) - 1] for prefix in prefixes])
    logits, info = forward(model, tokens, queries, capture=True)
    return logits[:, 0], info, queries[:, 0]


def probe_cell(model, episodes):
    prefixes = [ep.text[:ep.queries[0] + 1] for ep in episodes]
    logits, info, query = predict(model, prefixes)
    answer_tokens = mx.array(ANSWER_TOKENS)
    choice_logits = logits[:, answer_tokens]
    pred = mx.argmax(choice_logits, axis=-1)
    answers = mx.array([ep.answers[0] for ep in episodes])
    out = {
        'recall': float(mx.mean(pred == answers).item()),
        'unrestricted_recall': float(mx.mean(mx.argmax(logits, axis=-1) == answer_tokens[answers]).item()),
        'answer_mass': float(mx.mean(mx.exp(mx.logsumexp(choice_logits, axis=-1) - mx.logsumexp(logits, axis=-1))).item()),
        'acc_given_hit': None,
        'acc_given_miss': None,
    }
    if episodes[0].obsolete >= 0:
        out['obsolete'] = float(mx.mean(pred == mx.array([ep.obsolete for ep in episodes])).item())
    if 'index' in info:
        rows = mx.arange(len(episodes))
        index, valid, score = info['index'], info['valid'], info['score']
        length = index.shape[1]
        code = mx.array([
            list(ep.code[:len(prefix)]) + [False] * (length - len(prefix))
            for ep, prefix in zip(episodes, prefixes)
        ])
        at, filled = index[rows, query], valid[rows, query]
        value = mx.array([ep.value for ep in episodes])
        hit = mx.any(filled & (at == value[:, None]), axis=-1)
        correct = pred == answers
        hits = int(hit.sum().item())
        misses = len(episodes) - hits
        hit_correct = int((correct & hit).sum().item())
        miss_correct = int((correct & ~hit).sum().item())
        out['bank_hit'] = hits / len(episodes)
        out['hits'] = hits
        out['misses'] = misses
        out['hit_correct'] = hit_correct
        out['miss_correct'] = miss_correct
        out['acc_given_hit'] = hit_correct / hits if hits else None
        out['acc_given_miss'] = miss_correct / misses if misses else None
        if episodes[0].old_value >= 0:
            old = mx.array([ep.old_value for ep in episodes])
            old_hit = mx.any(filled & (at == old[:, None]), axis=-1)
            out['old_hit'] = float(mx.mean(old_hit).item())
            out['latest_without_old'] = float(mx.mean(hit & ~old_hit).item())
        out['bank_code'] = int((filled & code[rows[:, None], at]).sum().item())
        out['bank_slots_used'] = int(filled.sum().item())

        window = model.blocks[-1].window
        offers = mx.arange(length - window)
        eligible = offers[None, :] + window <= query[:, None]
        code_offers = eligible & code[:, :offers.size]
        definition_positions = [set(ep.definitions) for ep in episodes]
        definitions = mx.array([[i in positions for i in range(length)] for positions in definition_positions])
        writes = mx.any(valid[:, window:] & (index[:, window:] == offers[None, :, None]), axis=-1)
        before, after = index[:, window - 1:-1], index[:, window:]
        stayed = mx.any((before[..., None] == after[:, :, None, :]) & valid[:, window:, None, :], axis=-1)
        lost_value = valid[:, window - 1:-1] & definitions[rows[:, None, None], before] & ~stayed
        out['code_offers'] = int(code_offers.sum().item())
        out['code_writes'] = int((writes & code_offers).sum().item())
        out['code_displaced_defs'] = int((lost_value & code_offers[..., None]).sum().item())
        out['code_gate_positive'] = int(((score[:, :offers.size] >= 0) & code_offers).sum().item())
        out['code_gate_mass'] = float(mx.where(code_offers, mx.sigmoid(score[:, :offers.size]), 0.0).sum().item())
        out['writes'] = int((writes & eligible).sum().item())
        out['offers'] = int(eligible.sum().item())
        definition_offers = definitions[:, :offers.size] & eligible
        out['definition_offers'] = int(definition_offers.sum().item())
        out['definition_writes'] = int((writes & definition_offers).sum().item())
    return out


def build_arm_model(config, seed, hp):
    model = build_stack_model(config, model_seed=seed)
    if hp.aligned_init:
        block = model.blocks[-1]
        initial_key = block.k_prev_proj.weight
        block.q_proj.weight = 2.5 * initial_key
        block.k_prev_proj.weight = 2.5 * initial_key
        block.k_proj.weight = 0.25 * block.k_proj.weight
    return model


def run_job(job):
    seed, arm, config, hp = job
    start = time.monotonic()
    model = build_arm_model(config, seed, hp)
    count = model.count()
    token_count = 0
    for step, batch in enumerate(train_batches(seed, hp)):
        relaxed = arm == ARMS[-1] and (step < hp.updates // 5 or step % 4 == 0)
        loss = train_update(model, batch, hp, relaxed=relaxed)
        token_count += sum(len(text) - 1 for text in batch)
    finite = [mx.all(mx.isfinite(value)) for _, value in tree_flatten(model.trainable_parameters())]
    if not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite trained parameters for {arm} seed {seed}')
    training_sec = time.monotonic() - start
    cells = {}
    for ratio in RATIOS:
        by_cell = {}
        for cell_id, cell in enumerate(CELLS):
            by_span = {}
            for span in SPANS:
                rng_seed = seed * 100003 + 1000 * cell_id + span
                rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
                probes = [
                    episode(rng, noise, span, cell, ratio, answer=ANSWER_CHARS[i % 4])
                    for i in range(hp.per_cell)
                ]
                by_span[str(span)] = probe_cell(model, probes)
            by_cell[cell] = by_span
        cells[str(ratio)] = by_cell
    return dict(seed=seed, arm=arm, params=count, train_tokens=token_count, loss=loss,
                train_sec=training_sec, seconds=time.monotonic() - start, cells=cells)


def metrics(row, ratio):
    cells = row['cells'][str(ratio)]
    results = {name: statistics.mean(x['recall'] for x in spans.values()) for name, spans in cells.items()}
    results['obsolete'] = statistics.mean(x['obsolete'] for x in cells['revised'].values())
    return results


def paired_contrast(av, bv, a, b, ratio):
    summary = paired_t_summary(av, bv)
    summary['greater'] = summary.pop('wins')
    summary['less'] = summary.pop('losses')
    return dict(summary, arm_a=a, arm_b=b, ratio=ratio)


def holm_p_values(family):
    for result in holm_bonferroni(family):
        for key in ('holm_ci_low', 'holm_ci_high', 'holm_alpha'):
            result.pop(key)
    return family


def contrasts(rows, seeds, arms):
    by_job = {(row['arm'], row['seed']): row for row in rows}
    pairs = tuple(itertools.combinations((arm for arm in ARMS if arm in arms), 2))
    result = {}
    for metric in METRICS:
        family = []
        for ratio in RATIOS:
            for b, a in pairs:
                av = [metrics(by_job[a, seed], ratio)[metric] for seed in seeds]
                bv = [metrics(by_job[b, seed], ratio)[metric] for seed in seeds]
                family.append(paired_contrast(av, bv, a, b, ratio))
        result[metric] = holm_p_values(family)
    return result


def load_contrasts(rows, seeds, arms):
    """Compare each bank baseline's response to code load with the sparse bank."""
    sparse = ARMS[-1]
    if sparse not in arms:
        return {}
    by_job = {(row['arm'], row['seed']): row for row in rows}
    result = {}
    for metric in METRICS:
        family = []
        for ratio in RATIOS[1:]:
            for baseline in (arm for arm in ARMS[1:-1] if arm in arms):
                def effects(arm):
                    return [metrics(by_job[arm, seed], ratio)[metric] -
                            metrics(by_job[arm, seed], 0.0)[metric] for seed in seeds]

                family.append(paired_contrast(effects(sparse), effects(baseline), sparse, baseline, ratio))
        result[metric] = holm_p_values(family)
    return result


def summarize_practical(rows, arms):
    """Compute the frozen joint recall and code-write criterion from per-seed measurements."""
    if not set(ARMS[1:]) <= set(arms):
        return {}
    result = {}
    sparse = ARMS[-1]
    for ratio in RATIOS[1:]:
        by_arm = {}
        for arm in ARMS[1:]:
            fits = [row for row in rows if row['arm'] == arm]
            by_seed = {}
            for row in fits:
                cells = [c for spans in row['cells'][str(ratio)].values() for c in spans.values()]
                offers = sum(c['code_offers'] for c in cells)
                writes = sum(c['code_writes'] for c in cells)
                by_seed[row['seed']] = {'offers': offers, 'writes': writes, 'rate': writes / offers if offers else None}
            offers = sum(entry['offers'] for entry in by_seed.values())
            writes = sum(entry['writes'] for entry in by_seed.values())
            rates = [entry['rate'] for entry in by_seed.values() if entry['rate'] is not None]
            interval = paired_t_summary(rates, [0.0] * len(rates)) if len(rates) >= 2 else None
            by_arm[arm] = {
                'offers': offers,
                'writes': writes,
                'pooled_rate': writes / offers if offers else None,
                'max_seed_rate': max(rates, default=None),
                'seed_mean_ci95': None if interval is None else [interval['ci95_low'], interval['ci95_high']],
                'by_seed': by_seed,
                'K16': statistics.mean(metrics(row, ratio)['K16'] for row in fits),
                'revised': statistics.mean(metrics(row, ratio)['revised'] for row in fits),
            }
        sparse_stats = by_arm[sparse]
        sparse_rate = sparse_stats['pooled_rate']
        control_rates = [by_arm[arm]['pooled_rate'] for arm in ARMS[1:-1]]
        passes = (
            min(sparse_stats['K16'], sparse_stats['revised']) >= 0.90
            and sparse_rate is not None and sparse_rate <= 0.01
            and all(rate is not None and sparse_rate < rate for rate in control_rates)
        )
        result[str(ratio)] = {'passes': passes, 'arms': by_arm}
    return result


def frozen_identity(commit):
    """Verify the committed experimental inputs before consuming the run lock."""
    pointer = ROOT / '.git'
    git_bin = 'git'
    if pointer.is_file():
        gitdir = pointer.read_text(encoding='utf-8').removeprefix('gitdir: ').strip()
        if len(gitdir) >= 3 and gitdir[1:3] == ':/':
            # The Host R worktree was created by Windows Git and has a drive-letter pointer.
            git_bin = 'git.exe'

    def git(*args):
        return subprocess.check_output((git_bin, *args), cwd=ROOT, text=True).strip()

    if commit != git('rev-parse', 'HEAD') or git('rev-parse', 'HEAD^') != BASE:
        raise ValueError('held-out execution requires HEAD to be the direct freeze commit on the requested base')
    additions = {f'A\t{name}' for name in FROZEN_FILES}
    if set(git('diff', '--no-renames', '--name-status', BASE, commit).splitlines()) != additions:
        raise ValueError('freeze must add exactly the five preregistered files')
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('frozen inputs have uncommitted changes')
    return {
        'commit': commit,
        'lf_sha256': {
            name: sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name in FROZEN_FILES
        },
    }


def exclusive_file(path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    return os.fdopen(fd, 'w', encoding='utf-8', newline='\n')


def write_json(handle, payload):
    json.dump(payload, handle, indent=2, allow_nan=False)
    handle.write('\n')
    handle.flush()
    os.fsync(handle.fileno())


def acquire_heldout_lock(path, freeze):
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file(path) as handle:
        write_json(handle, dict(
            pid=os.getpid(), host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
            seeds=HELDOUT_SEEDS, freeze=freeze, started_unix=time.time(),
        ))


def publish_output(out, payload):
    """Write under O_EXCL, then publish the complete JSON atomically without clobbering."""
    with tempfile.TemporaryDirectory(prefix='.w31-json-', dir=out.parent) as folder:
        staged = Path(folder) / 'result.json'
        with exclusive_file(staged) as handle:
            write_json(handle, payload)
        os.link(staged, out)


def heldout_host(out_path):
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('held-out execution requires Host R WSL1 Ubuntu')
    if not out_path.resolve().is_relative_to(RUN_ROOT.resolve()):
        raise ValueError('held-out output must be within the external host run root')


def write_row(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + '\n')
    handle.flush()
    os.fsync(handle.fileno())


def run_benchmark(mode, out_path, workers, *, hp=Hyperparams(), arms=ARMS, freeze=None):
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f'output already exists: {out_path}')
    if mode not in ('dev', 'held_out'):
        raise ValueError(f'unknown mode {mode}')
    if not 1 <= workers <= 4:
        raise ValueError('workers must be between 1 and 4')
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError('arms must be unique and drawn from the registered arms')
    if min(hp.updates, hp.batch_mult, hp.per_cell) < 1 or hp.per_cell % 4:
        raise ValueError('positive updates, batch size and per-cell count required, with per-cell divisible by four')
    if not 0 < hp.target_rate < 1 or not math.isfinite(hp.budget_weight) or hp.budget_weight <= 0:
        raise ValueError('invalid sparse write budget')
    if not math.isfinite(hp.cache_weight) or hp.cache_weight < 0:
        raise ValueError('invalid raw cache weight')
    if not 0 < hp.threshold_milli < 1000 or not 0 <= hp.margin_milli <= 2000:
        raise ValueError('invalid cosine threshold or margin')
    if os.nice(0) < 10:
        raise ValueError('invoke with nice -n 10')

    claim = out_path.with_name(out_path.name + '.claim')
    raw_path = out_path.with_suffix('.rows.jsonl')
    seeds = DEV_SEEDS
    identity = None
    if mode == 'held_out':
        if hp != Hyperparams() or arms != ARMS or not freeze:
            raise ValueError('held-out execution requires the frozen grid and freeze commit')
        heldout_host(out_path)
        if HELDOUT_LOCK.resolve() in (out_path.resolve(), claim.resolve(), raw_path.resolve()):
            raise ValueError('held-out output, journal, claim and lock must have distinct paths')
        if raw_path.exists() or raw_path.is_symlink():
            raise FileExistsError(f'raw row journal already exists: {raw_path}')
        identity = frozen_identity(freeze)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file(claim):
        pass
    try:
        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError(f'output already exists: {out_path}')
        configs = arm_configs(hp)
        params = {arm: build_arm_model(config, DEV_SEEDS[0], hp).count() for arm, config in configs.items()}
        spread = (max(params.values()) - min(params.values())) / min(params.values())
        if spread > 0.02:
            raise ValueError(f'actual parameter spread exceeds 2%: {spread}')
        if mode == 'held_out':
            acquire_heldout_lock(HELDOUT_LOCK, identity)
            seeds = HELDOUT_SEEDS

        start = time.monotonic()
        jobs = [(seed, arm, configs[arm], hp) for arm in reversed(ARMS) if arm in arms for seed in seeds]
        rows = []
        journal = exclusive_file(raw_path) if mode == 'held_out' else nullcontext(None)
        with journal as raw, concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
        ) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            try:
                for future in concurrent.futures.as_completed(futures):
                    row = future.result()
                    if raw is not None:
                        write_row(raw, row)
                    rows.append(row)
                    summary = ' '.join(f'{r}: {metrics(row, r)}' for r in RATIOS)
                    print(f"{row['seed']} {row['arm']} {row['seconds']:.1f}s {summary}", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

        if any(row['params'] != params[row['arm']] for row in rows):
            raise ValueError('worker parameter counts differ from preflight')
        for seed in seeds:
            if len({row['train_tokens'] for row in rows if row['seed'] == seed}) != 1:
                raise ValueError(f'training token budgets differ for seed {seed}')
        rows.sort(key=lambda row: (row['seed'], arms.index(row['arm'])))
        payload = dict(
            status='complete', mode=mode, seeds=seeds, arms=arms, workers=workers, hp=asdict(hp),
            niceness=os.nice(0), freeze=identity, rows=rows, wall_sec=time.monotonic() - start,
            param_spread=spread, contrasts=contrasts(rows, seeds, arms),
            load_contrasts=load_contrasts(rows, seeds, arms),
            practical=summarize_practical(rows, arms),
        )
        publish_output(out_path, payload)
        return payload
    finally:
        claim.unlink()
