from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model
from tmt.model.hybrid import estimate_block_params as estimate_hybrid_block_params
from tmt.model.model import Model
from tmt.model.salience_kv import MAX_SLOTS, MODES, SalienceKVSWABlock, stride_selection
from tmt.model.salience_kv import batched_forward as kv_forward
from tmt.model.salience_kv import estimate_block_params as estimate_kv_params
from tmt.model.salience_kv_v2 import DEFAULT_OW_MILLI, OverwriteKVSWABlock, bank_selection
from tmt.model.salience_kv_v2 import batched_forward as ow_forward
from tmt.model.salience_kv_v2 import estimate_block_params as estimate_ow_params
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    FILLER_WORDS,
    _clip_grads,
    _pad_batch,
    _weighted_example,
    generate_prose_doc,
    holm_bonferroni,
    paired_t_summary,
)
from tmt.runtime.w26_benchmark import collect_halflives, max_after
from tmt.runtime.w28_benchmark import CHANCE, SWA_WINDOW
from tmt.runtime.w28_benchmark import forward_logits as w28_forward_logits

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (27901, 27912, 27923, 27934, 27945)

SPANS: tuple[int, ...] = (16, 48, 80, 128)  # 16 is in-window; 48/80/128 are beyond the W = 24 window
BEYOND_SPANS: tuple[int, ...] = (48, 80, 128)
KS: tuple[int, ...] = (4, 8, 16, 24)  # bindings per episode vs M = 16 slots: under-, at-, over-capacity
REVISION_K = 8
REVISION_R = 4  # of the 8 definitions, 4 are re-defined (a different value) later in the episode
UNREVISED_SPANS: tuple[int, ...] = BEYOND_SPANS

SYMBOLS: tuple[str, ...] = tuple('ABCDEFGHIJKLMNOPQRSTUVWXYZ')  # made-up symbol names; uppercase never occurs in the distractor spans
CODE_PROB = 0.0  # share of distractor pieces that are code snippets: dev showed 0.15-0.4 makes the task unlearnable at the training budget, see the prereg
CODE_SNIPPETS: tuple[str, ...] = (
    'def f(x): return x + y', 'for i in xs: s += i', 'if n > p: n -= k', 'x = f(y) * z', 'while p: p = p.nx',
    'return a if b else c', 'import os, sys', 'class t: pass', 'y = [u for u in v]', 'try: g() except: h()', 'lambda q: q * q',
    'del m[k]', 'print(a, b)', 'with f as g: g.w(s)',
)

# arm -> (block stack, TMT0 `spread` half-life ceiling, bank variant)
ARM_SPECS: dict[str, tuple[tuple[str, ...], int, str | None]] = {
    'tmt0_multiscalex3+swa': (('tmt0',) * 3 + ('swa',), 96, None),
    'tmt0_multiscalex3+swa+stride_kv': (('tmt0',) * 3 + ('salience_kv',), 96, 'stride'),
    'tmt0_multiscalex3+swa+salience_kv': (('tmt0',) * 3 + ('salience_kv',), 96, 'salience'),
    'tmt0_multiscalex3+swa+salience_kv_overwrite': (('tmt0',) * 3 + ('salience_kv_ow',), 96, 'overwrite'),
}
ARM_ORDER: tuple[str, ...] = tuple(ARM_SPECS)

DENSE_ARM, STRIDE_ARM, SALIENCE_ARM, OVERWRITE_ARM = ARM_ORDER

# (arm_a, arm_b), each reported as `a - b`: the Holm family size is `len(COMPARISONS) = 6` for every metric
COMPARISONS: tuple[tuple[str, str], ...] = (
    (SALIENCE_ARM, DENSE_ARM),
    (SALIENCE_ARM, STRIDE_ARM),
    (OVERWRITE_ARM, DENSE_ARM),
    (OVERWRITE_ARM, STRIDE_ARM),
    (OVERWRITE_ARM, SALIENCE_ARM),
    (STRIDE_ARM, DENSE_ARM),
)

HOLM_METRICS: tuple[str, ...] = (
    *(f'recall_K{k}_beyond' for k in KS),
    *(f'recall_K{k}_inwin' for k in KS),
    'rev_latest_beyond',
    'rev_obsolete_beyond',
    'rev_latest_inwin',
    'unrev_beyond',
    'prose_bpb',
    'train_tokens_per_sec',
    'eval_tokens_per_sec',
    'probe_tokens_per_sec',
)
CHANCE_METRICS: tuple[str, ...] = (*(f'recall_K{k}_beyond' for k in KS), 'rev_latest_beyond', 'unrev_beyond')

# preregistered thresholds (docs/w30-d52-salience-kv-overload-multibind-prereg.md)
CRITERION_ALPHA = 0.05
HOLDS_MIN = 0.90
SATURATED_MAX = 0.60
NON_INFERIORITY_MARGIN = 0.05
CRITERION_BPB_MARGIN = 0.10

@dataclass(frozen = True)
class Hyperparams:
    base_dim: int = 56
    swa_window: int = SWA_WINDOW
    swa_heads: int = 4
    swa_head_dim: int = 8
    kv_slots: int = MAX_SLOTS
    kv_stride: int = 8
    kv_ow_milli: int = DEFAULT_OW_MILLI
    lr: float = 8e-3
    updates: int = 800
    batch_mult: int = 8
    train_span_min: int = 8
    train_span_max: int = 128
    curriculum_frac: float = 0.4
    train_queries: int = 4
    train_ks: tuple[int, ...] = KS
    k_curriculum: bool = True  # the pool of K grows 4 -> 24 along the span curriculum (cheap short episodes first)
    revision_frac: float = 0.25
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 3
    grad_clip: float = 2.0
    eval_spans: tuple[int, ...] = SPANS
    eval_per_cell: int = 128
    eval_chunk: int = 64
    eval_prose_docs: int = 8
    eval_prose_sentences: int = 6
    max_param_spread: float = 0.02

# Guards

def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked: validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')
    validation.require(set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & set(HELDOUT_SEEDS))
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(checked == HELDOUT_SEEDS, f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}')
    return checked

def acquire_heldout_lock(path: Path) -> Path:
    """Create the single-attempt lock with `O_EXCL`. A second attempt fails even after a crash."""

    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise validation.ValidationError(f'single-attempt held-out lock already exists at {path}') from error

    with os.fdopen(fd, 'w') as handle:
        json.dump({'pid': os.getpid(), 'seeds': list(HELDOUT_SEEDS), 'created_unix': time.time()}, handle)
        handle.write('\n')
    return path

# Parameter matching

def estimate_block(kind: str, config: Config) -> int:
    if kind == 'salience_kv': return estimate_kv_params(config)
    if kind == 'salience_kv_ow': return estimate_ow_params(config)
    return estimate_hybrid_block_params(kind, config)

def estimate_params(config: Config, vocab: int = 257) -> int:
    dim = int(config['dim'])
    return 2 * vocab * dim + vocab + sum(estimate_block(kind, config) for kind in config['block_stack'])

def arm_config(arm: str, dim: int, hp: Hyperparams, lr: tuple[int, int, float]) -> Config:
    stack, spread, variant = ARM_SPECS[arm]
    config: Config = {
        'dim': dim, 'layers': len(stack), 'spread': spread, 'block': stack[0], 'block_stack': stack,
        'loss': 'ceonly', 'temp': 0.75, 'lr': lr,
        'swa_heads': hp.swa_heads, 'swa_head_dim': hp.swa_head_dim, 'swa_window': hp.swa_window,
    }
    if variant is not None:
        config['kv_slots'] = hp.kv_slots
        config['kv_stride'] = hp.kv_stride
        config['kv_mode'] = MODES['salience' if variant == 'overwrite' else variant]
    if variant == 'overwrite': config['kv_ow_milli'] = hp.kv_ow_milli
    return config

def reference_params(hp: Hyperparams, lr: tuple[int, int, float]) -> int:
    """Target count: the 4-layer pure `tmt0` model at `base_dim` (the Wave 25-29 parity anchor)."""

    config: Config = {
        'dim': hp.base_dim, 'layers': 4, 'spread': 4, 'block': 'tmt0', 'block_stack': ('tmt0',) * 4,
        'loss': 'ceonly', 'temp': 0.75, 'lr': lr,
    }
    return estimate_params(config)

def build_arm_configs(hp: Hyperparams, arms: Sequence[str] = ARM_ORDER) -> dict[str, Config]:
    """Parameter-matched 4-layer configs for every arm (within `hp.max_param_spread`)."""

    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)
    target = reference_params(hp, lr)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for arm in arms:
        best: Config | None = None
        best_err = float('inf')
        for dim in range(max(8, hp.base_dim - 24), hp.base_dim + 25):
            candidate = arm_config(arm, dim, hp, lr)
            err = abs(estimate_params(candidate) - target)
            if err < best_err: best, best_err = candidate, err

        assert best is not None
        configs[arm] = best
        counts[arm] = estimate_params(best)

    spread = (max(counts.values()) - min(counts.values())) / float(min(counts.values()))
    validation.require(spread <= hp.max_param_spread, f'parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}')
    return configs

# Multi-binding definition episodes: `<Symbol><digit>;` definitions, distractor prose/code spans, `?<Symbol>` query

def distractor(rng: random.Random, length: int) -> str:
    """Prose words and code snippets (no digits, uppercase letters, `;` or `?`): exactly `length` characters."""

    if length <= 0: return ''

    parts: list[str] = []
    while len(' '.join(parts)) < length:
        parts.append(rng.choice(CODE_SNIPPETS) if rng.random() < CODE_PROB else rng.choice(FILLER_WORDS))
    return ' '.join(parts)[:length]

def multibind_prefix(rng: random.Random, span: int, k: int, query: int | None = None, value: str | None = None):
    """`k` definitions, the queried value exactly `span` tokens before the query-symbol token. Returns `(prefix, keys, vals, q)`."""

    validation.require(1 <= k <= len(SYMBOLS), 'bindings out of range')
    validation.require(span >= 3, 'span must be >= 3')

    keys = rng.sample(SYMBOLS, k)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(k)]
    q = rng.randrange(k) if query is None else query % k
    if value is not None: vals[q] = value

    after = rng.randint(0, max_after(span, k))
    others = [i for i in range(k) if i != q]
    rng.shuffle(others)
    order = others[:len(others) - after] + [q] + others[len(others) - after:]

    fill = span - 3 - 3 * after
    prefix = ''.join(f'{keys[i]}{vals[i]};' for i in order) + distractor(rng, fill) + '?'
    return prefix, keys, vals, q

def multibind_episode(rng: random.Random, span: int, k: int, query: int | None = None, value: str | None = None):
    """`(full_bytes, prompt_bytes, answer_char, meta)`; `meta['value_pos']` is the absolute position of the queried value token."""

    prefix, keys, vals, q = multibind_prefix(rng, span, k, query, value)
    prompt = f'{prefix}{keys[q]}'
    meta = {'value_pos': len(prompt) - 1 - span, 'old_pos': -1}
    return (prompt + vals[q]).encode('ascii'), prompt.encode('ascii'), vals[q], meta

def multibind_train(rng: random.Random, span: int, k: int, queries: int) -> tuple[bytes, list[int]]:
    prefix, keys, vals, q = multibind_prefix(rng, span, k)
    seq = prefix + keys[q]
    answers = [len(seq) - 1]
    seq += f'{vals[q]};'

    rest = [i for i in range(k) if i != q]
    rng.shuffle(rest)
    for i in rest[:max(0, queries - 1)]:
        seq += f'?{keys[i]}'
        answers.append(len(seq) - 1)
        seq += f'{vals[i]};'
    return seq.encode('ascii'), answers

def revision_layout(rng: random.Random, span: int, k: int, r: int, query_revised: bool, new_char: str | None = None):
    """`k` definitions, then `r` of them re-defined with a different value; the query asks for the *latest* value.

    Returns `(prompt, keys, latest, old, q_key, meta)`. Revised query: the latest value token sits exactly `span` tokens before the
    query-symbol token and the obsolete one further back. Unrevised query: the only definition sits exactly `span` tokens back.
    """

    validation.require(1 <= r <= k <= len(SYMBOLS) and span >= 6, 'revision layout out of range')
    keys = rng.sample(SYMBOLS, k)
    revised = rng.sample(keys, r)
    fixed = [key for key in keys if key not in revised]
    q_key = rng.choice(revised if query_revised else fixed)

    old = {key: rng.choice(ANSWER_CHARS) for key in keys}
    latest = dict(old)
    for key in revised:
        if key == q_key and new_char is not None:
            latest[key] = new_char
            if old[key] == new_char: old[key] = rng.choice([c for c in ANSWER_CHARS if c != new_char])
        else:
            latest[key] = rng.choice([c for c in ANSWER_CHARS if c != old[key]])

    gap = rng.randint(8, min(40, max(8, span - 3 - 3 * r)))
    if query_revised:
        after = rng.randint(0, min(r - 1, (span - 3) // 3))
        orig_order = rng.sample(keys, k)
        rest = [key for key in revised if key != q_key]
        rng.shuffle(rest)
        rev_order = rest[:len(rest) - after] + [q_key] + rest[len(rest) - after:]
        fill = span - 3 - 3 * after
    else:
        remain = span - 3 - gap - 3 * r
        validation.require(remain >= 0, 'span too short for the unrevised control layout')
        after = rng.randint(0, min(k - 1, remain // 3))
        rest = [key for key in keys if key != q_key]
        rng.shuffle(rest)
        orig_order = rest[:len(rest) - after] + [q_key] + rest[len(rest) - after:]
        rev_order = rng.sample(revised, r)
        fill = remain - 3 * after

    head = ''.join(f'{key}{old[key]};' for key in orig_order)
    mid = distractor(rng, gap)
    tail = ''.join(f'{key}{latest[key]};' for key in rev_order)
    prompt = head + mid + tail + distractor(rng, fill) + '?' + q_key
    old_pos = head.index(f'{q_key}{old[q_key]};') + 1 if query_revised else -1
    meta = {'value_pos': len(prompt) - 1 - span, 'old_pos': old_pos}
    return prompt, keys, latest, old, q_key, meta

def revision_episode(rng: random.Random, span: int, query_revised: bool = True, new_char: str | None = None, k: int = REVISION_K, r: int = REVISION_R):
    """`(full_bytes, prompt_bytes, latest_char, meta)` with `meta['old_char']` the obsolete value of the queried symbol (revised queries)."""

    prompt, _, latest, old, q_key, meta = revision_layout(rng, span, k, r, query_revised, new_char)
    meta['old_char'] = old[q_key] if query_revised else ''
    return (prompt + latest[q_key]).encode('ascii'), prompt.encode('ascii'), latest[q_key], meta

def revision_train(rng: random.Random, span: int, queries: int, k: int = REVISION_K, r: int = REVISION_R) -> tuple[bytes, list[int]]:
    prompt, keys, latest, _, q_key, _ = revision_layout(rng, span, k, r, True)
    seq = prompt
    answers = [len(seq) - 1]
    seq += f'{latest[q_key]};'

    rest = [key for key in keys if key != q_key]
    rng.shuffle(rest)
    for key in rest[:max(0, queries - 1)]:
        seq += f'?{key}'
        answers.append(len(seq) - 1)
        seq += f'{latest[key]};'
    return seq.encode('ascii'), answers

def build_seed_datasets(seed: int, hp: Hyperparams) -> dict[str, Any]:
    validation.seed(seed)
    rng_train = random.Random(seed * 100003 + 1)
    rng_prose = random.Random(seed * 100003 + 2)
    rng_eval = random.Random(seed * 100003 + 3)

    batches = []
    for step in range(hp.updates):
        progress = min(1.0, step / max(1.0, hp.curriculum_frac * hp.updates)) if hp.curriculum_frac > 0.0 else 1.0
        top = int(round(hp.train_span_min + progress * (hp.train_span_max - hp.train_span_min)))
        pool = hp.train_ks[:max(1, math.ceil(progress * len(hp.train_ks)))] if hp.k_curriculum else hp.train_ks

        batch = []
        for _ in range(hp.batch_mult):
            span = rng_train.randint(hp.train_span_min, top)
            if rng_train.random() < hp.revision_frac: seq, answers = revision_train(rng_train, span, hp.train_queries)
            else: seq, answers = multibind_train(rng_train, span, rng_train.choice(pool), hp.train_queries)
            batch.append(_weighted_example(seq, answers, hp.context_loss_weight))
            batch.append(_weighted_example(generate_prose_doc(rng_prose, 'train', hp.prose_train_sentences), (), 1.0))
        batches.append(batch)

    eval_multibind: dict[tuple[int, int], list] = {}
    for k in KS:
        for span in hp.eval_spans:
            rng_cell = random.Random(seed * 100003 + 10 + 1000 * k + span)
            eval_multibind[(k, span)] = [
                multibind_episode(rng_cell, span, k, query = (i // 4) % k, value = ANSWER_CHARS[i % 4]) for i in range(hp.eval_per_cell)
            ]

    eval_revision = {
        span: [revision_episode(random.Random(seed * 100003 + 50000 + 997 * span + i), span, True, ANSWER_CHARS[i % 4]) for i in range(hp.eval_per_cell)]
        for span in hp.eval_spans
    }
    eval_unrevised = {
        span: [revision_episode(random.Random(seed * 100003 + 90000 + 997 * span + i), span, False, ANSWER_CHARS[i % 4]) for i in range(hp.eval_per_cell)]
        for span in UNREVISED_SPANS if span in hp.eval_spans
    }
    eval_prose = [generate_prose_doc(rng_eval, 'eval', hp.eval_prose_sentences) for _ in range(hp.eval_prose_docs)]
    return {'batches': batches, 'eval_multibind': eval_multibind, 'eval_revision': eval_revision, 'eval_unrevised': eval_unrevised, 'eval_prose': eval_prose}

# Batched causal forward (train + frozen probe evaluation)

def forward_logits(model: Model, token_ids: mx.array, capture: list[tuple[SalienceKVSWABlock, mx.array]] | None = None) -> mx.array:
    """`tmt0` + bank-block batched forward (`salience_kv` / `salience_kv_ow`); anything else defers to the Wave 28 code."""

    from tmt.model.blocks import TMT0Block

    if not any(isinstance(block, SalienceKVSWABlock) for block in model.blocks): return w28_forward_logits(model, token_ids)

    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    x = enc

    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(enc.dtype)

    for block in model.blocks:
        if isinstance(block, TMT0Block):
            decay = mx.sigmoid(block.decay)
            log_d = mx.log(mx.maximum(decay, 1e-12))
            kernel = mx.where(causal_mask[:, :, None], mx.exp(nonneg_dist[:, :, None] * log_d[None, None, :]), mx.array(0.0, dtype = enc.dtype))
            all_states = mx.transpose(mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(enc, (2, 1, 0))), (2, 1, 0))
            x = x + block.silu(block.weights(block.norm(all_states)))
        elif isinstance(block, SalienceKVSWABlock):
            if capture is not None: capture.append((block, x))
            x = ow_forward(block, x) if isinstance(block, OverwriteKVSWABlock) else kv_forward(block, x)
        else:
            raise validation.ValidationError(f'unsupported block type in kv forward: {type(block).__name__}')

    return model.decoder.decode(x)

def train_update(model: Model, batch: Sequence[Any], *, grad_clip: float) -> tuple[float, int]:
    """One vectorized BPTT optimizer update through `forward_logits`."""

    in_ids, tgt_ids, weights, token_count = _pad_batch(batch)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    params = model.trainable_parameters()

    def loss_fn(current_params):
        model.update(current_params)
        logits = forward_logits(model, in_ids)
        nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, tgt_ids]
        return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)

    model.optimizer.apply(model, _clip_grads(grads, grad_clip))
    mx.eval(loss)
    return float(loss.item()), token_count

# Evaluation with clean bank diagnostics

def _contains(index: mx.array, valid: mx.array, target: mx.array) -> mx.array:
    """Per episode: is token position `target` one of the valid bank slots at the answer position? `index/valid (B, M)`, `target (B,)`."""

    return mx.any(valid & (index == target[:, None]), axis = -1)

def bank_membership(block: SalienceKVSWABlock, hidden: mx.array, answer_pos: mx.array, targets: dict[str, mx.array]) -> dict[str, mx.array]:
    """Membership of each named position array in the bank used at the answer position of every episode (one selection per batch)."""

    bsz, seq_len = int(hidden.shape[0]), int(hidden.shape[1])
    if block.mode == MODES['stride']:
        index, valid = stride_selection(seq_len, block.window, block.slots, block.stride)
        index, valid = mx.broadcast_to(index[None], (bsz, *index.shape)), mx.broadcast_to(valid[None], (bsz, *valid.shape))
    else:
        index, valid = bank_selection(block, hidden)

    rows = mx.arange(bsz, dtype = mx.int32)
    at_index, at_valid = index[rows, answer_pos], valid[rows, answer_pos]
    return {name: _contains(at_index, at_valid, pos) for name, pos in targets.items()}

def run_probes(model: Model, probes: Sequence[tuple[bytes, bytes, str, dict]], chunk: int) -> dict[str, Any]:
    """Batched frozen probe evaluation: per-episode predictions + bank membership. Only the forward pass is timed."""

    order: list[int] = []
    pred: list[int] = []
    flags: dict[str, list[bool]] = {}
    tokens = 0
    forward_sec = 0.0
    for start in range(0, len(probes), chunk):
        part = probes[start:start + chunk]
        max_len = max(len(prompt) for _, prompt, _, _ in part)
        rows = mx.array([list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _, _ in part], dtype = mx.int32)
        capture: list[tuple[SalienceKVSWABlock, mx.array]] = []

        t0 = time.perf_counter()
        logits = forward_logits(model, rows, capture)
        mx.eval(logits)
        forward_sec += time.perf_counter() - t0
        tokens += sum(len(prompt) for _, prompt, _, _ in part)

        answer_pos = mx.array([len(prompt) - 1 for _, prompt, _, _ in part], dtype = mx.int32)
        picked = logits[mx.arange(len(part), dtype = mx.int32), answer_pos][:, mx.array(ANSWER_TOKENS, dtype = mx.int32)]
        pred += [int(i) for i in mx.argmax(picked, axis = -1).tolist()]

        if capture:
            block, hidden = capture[-1]
            value = mx.array([meta['value_pos'] for _, _, _, meta in part], dtype = mx.int32)
            targets = {'value': value, 'key': value - 1, 'sep': value + 1, 'old': mx.array([meta['old_pos'] for _, _, _, meta in part], dtype = mx.int32)}
            member = bank_membership(block, hidden, answer_pos, targets)
            mx.eval(*member.values())
            for name, hit in member.items(): flags.setdefault(name, []).extend(bool(h) for h in hit.tolist())
        order.extend(range(start, start + len(part)))

    truth = [ANSWER_CHARS.index(answer) for _, _, answer, _ in probes]
    return {'pred': pred, 'truth': truth, 'flags': flags, 'tokens': tokens, 'forward_sec': forward_sec}

def _rate(values: Sequence[bool]) -> float: return sum(values) / len(values) if values else 0.0

def score_cell(result: dict[str, Any], probes: Sequence[tuple[bytes, bytes, str, dict]], *, revised: bool) -> dict[str, float | None]:
    pred, truth = result['pred'], result['truth']
    correct = [p == t for p, t in zip(pred, truth)]
    out = {'acc': _rate(correct)}
    flags = result['flags']
    if revised:
        old = [ANSWER_CHARS.index(meta['old_char']) for _, _, _, meta in probes]
        out['obsolete'] = _rate([p == o for p, o in zip(pred, old)])
    if flags:
        out['bank_hit_value'] = _rate(flags['value'])
        out['bank_hit_any3'] = _rate([a or b or c for a, b, c in zip(flags['value'], flags['key'], flags['sep'])])  # definition neighbourhood
        hit = [c for c, h in zip(correct, flags['value']) if h]
        miss = [c for c, h in zip(correct, flags['value']) if not h]
        out['acc_given_hit'] = _rate(hit) if hit else None  # undefined (not 0.0) when the conditioning set is empty
        out['acc_given_miss'] = _rate(miss) if miss else None
        out['n_hit'], out['n_miss'] = float(len(hit)), float(len(miss))
        if revised:
            out['new_in_bank'] = out['bank_hit_value']
            out['old_in_bank'] = _rate(flags['old'])
            out['overwrite_hit'] = _rate([v and not o for v, o in zip(flags['value'], flags['old'])])  # latest present, obsolete evicted
    return out

# Single arm + seed

def run_arm_seed(arm: str, config: Config, seed: int, datasets: dict[str, Any], hp: Hyperparams) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    param_count = model.count()
    init_halflives = collect_halflives(model)

    tokens = 0
    losses: list[float] = []
    t0 = time.perf_counter()
    for batch in datasets['batches']:
        loss, n_tok = train_update(model, batch, grad_clip = hp.grad_clip)
        losses.append(loss)
        tokens += n_tok
    train_sec = max(time.perf_counter() - t0, 1e-9)

    metrics: dict[str, float] = {}
    diagnostics: dict[str, float] = {}
    probe_tokens, probe_sec = 0, 0.0
    cells_k: dict[tuple[int, int], dict[str, float]] = {}

    for (k, span), probes in datasets['eval_multibind'].items():
        res = run_probes(model, probes, hp.eval_chunk)
        probe_tokens, probe_sec = probe_tokens + res['tokens'], probe_sec + res['forward_sec']
        cell = score_cell(res, probes, revised = False)
        cells_k[(k, span)] = cell
        metrics[f'recall_K{k}_span{span}'] = cell['acc']
        for name in ('bank_hit_value', 'bank_hit_any3', 'acc_given_hit', 'acc_given_miss', 'n_hit', 'n_miss'):
            if name in cell: diagnostics[f'{name}_K{k}_span{span}'] = cell[name]

    for k in KS:
        beyond = [metrics[f'recall_K{k}_span{s}'] for s in hp.eval_spans if s in BEYOND_SPANS]
        inwin = [metrics[f'recall_K{k}_span{s}'] for s in hp.eval_spans if s < hp.swa_window]
        metrics[f'recall_K{k}_beyond'] = sum(beyond) / len(beyond)
        metrics[f'recall_K{k}_inwin'] = sum(inwin) / len(inwin)
        hits = [cells_k[(k, s)]['bank_hit_value'] for s in BEYOND_SPANS if s in hp.eval_spans and 'bank_hit_value' in cells_k[(k, s)]]
        if hits: diagnostics[f'bank_hit_value_K{k}_beyond'] = sum(hits) / len(hits)

    for span, probes in datasets['eval_revision'].items():
        res = run_probes(model, probes, hp.eval_chunk)
        probe_tokens, probe_sec = probe_tokens + res['tokens'], probe_sec + res['forward_sec']
        cell = score_cell(res, probes, revised = True)
        metrics[f'rev_latest_span{span}'], metrics[f'rev_obsolete_span{span}'] = cell['acc'], cell['obsolete']
        for name in ('new_in_bank', 'old_in_bank', 'overwrite_hit', 'bank_hit_any3'):
            if name in cell: diagnostics[f'rev_{name}_span{span}'] = cell[name]

    for span, probes in datasets['eval_unrevised'].items():
        res = run_probes(model, probes, hp.eval_chunk)
        probe_tokens, probe_sec = probe_tokens + res['tokens'], probe_sec + res['forward_sec']
        cell = score_cell(res, probes, revised = False)
        metrics[f'unrev_span{span}'] = cell['acc']
        if 'bank_hit_value' in cell: diagnostics[f'unrev_bank_hit_value_span{span}'] = cell['bank_hit_value']

    def mean(names: Sequence[str]) -> float: return sum(metrics[n] for n in names) / len(names)

    beyond_rev = [s for s in hp.eval_spans if s in BEYOND_SPANS]
    metrics['rev_latest_beyond'] = mean([f'rev_latest_span{s}' for s in beyond_rev])
    metrics['rev_obsolete_beyond'] = mean([f'rev_obsolete_span{s}' for s in beyond_rev])
    metrics['rev_latest_inwin'] = mean([f'rev_latest_span{s}' for s in hp.eval_spans if s < hp.swa_window])
    metrics['unrev_beyond'] = mean([f'unrev_span{s}' for s in UNREVISED_SPANS if s in hp.eval_spans])
    for name in ('overwrite_hit', 'new_in_bank', 'old_in_bank'):
        vals = [diagnostics[f'rev_{name}_span{s}'] for s in beyond_rev if f'rev_{name}_span{s}' in diagnostics]
        if vals: diagnostics[f'rev_{name}_beyond'] = sum(vals) / len(vals)

    t1 = time.perf_counter()
    prose = benchmark.bpb_score(model, datasets['eval_prose'])
    bpb_sec = max(time.perf_counter() - t1, 1e-9)

    metrics['prose_bpb'] = float(prose['full']['bpb'])
    metrics['train_tokens_per_sec'] = tokens / train_sec
    metrics['eval_tokens_per_sec'] = float(prose['full']['targets']) / bpb_sec  # streaming (`model.step`) throughput
    metrics['probe_tokens_per_sec'] = probe_tokens / max(probe_sec, 1e-9)  # batched frozen forward throughput
    metrics['train_sec'] = train_sec
    metrics['final_loss'] = float(sum(losses[-10:]) / max(1, len(losses[-10:])))

    return {
        'arm': arm, 'seed': seed, 'dim': config['dim'], 'block_stack': list(config['block_stack']), 'param_count': param_count,
        'train_tokens_total': tokens, 'train_updates_total': len(datasets['batches']),
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'metrics': metrics, 'diagnostics': diagnostics,
        'halflives_init': init_halflives, 'halflives_final': collect_halflives(model),
    }

def _run_job(args: tuple[int, str, Config, Hyperparams]) -> dict[str, Any]:
    seed, arm, config, hp = args
    row = run_arm_seed(arm, config, seed, build_seed_datasets(seed, hp), hp)
    m = row['metrics']
    print(
        f"[seed={seed} arm={arm:44s}] " + ' '.join(f"K{k}={m[f'recall_K{k}_beyond'] * 100:5.1f}%" for k in KS)
        + f" rev={m['rev_latest_beyond'] * 100:5.1f}/{m['rev_obsolete_beyond'] * 100:5.1f}% bpb={m['prose_bpb']:.3f}"
        + f" tok/s={m['train_tokens_per_sec']:.0f} ({m['train_sec']:.0f}s)",
        flush = True,
    )
    return row

# Statistics + preregistered criterion

def summarize(runs: list[dict[str, Any]], seeds: Sequence[int], arms: Sequence[str]) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    for row in runs: by_arm[row['arm']][row['seed']] = row

    for seed in seeds:  # identical token/update budget for every arm of a seed
        budgets = {(by_arm[a][seed]['train_tokens_total'], by_arm[a][seed]['train_updates_total']) for a in arms}
        validation.require(len(budgets) == 1, f'training budget mismatch on seed {seed}: {budgets}')

    names = list(runs[0]['metrics'])
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'dim': ordered[0]['dim'], 'block_stack': ordered[0]['block_stack'], 'param_count': ordered[0]['param_count'],
            'train_tokens_total': ordered[0]['train_tokens_total'], 'metrics': {}, 'diagnostics': {},
        }
        for name in names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        for name in ordered[0].get('diagnostics', {}):
            vals = [row['diagnostics'][name] for row in ordered]
            defined = [v for v in vals if v is not None]  # conditional accuracies are None on seeds whose conditioning set is empty
            entry: dict[str, Any] = {'mean': sum(defined) / len(defined) if defined else None, 'values': vals}
            if name.startswith(('acc_given_hit_', 'acc_given_miss_')):
                count_name = name.replace('acc_given_hit_', 'n_hit_').replace('acc_given_miss_', 'n_miss_')
                counts = [row['diagnostics'].get(count_name) for row in ordered]
                if all(c is not None for c in counts):
                    entry['n_total'] = int(round(sum(counts)))  # probes in the conditioning set, summed over seeds
                    entry['n_seeds_defined'] = len(defined)
            stats['diagnostics'][name] = entry
        arm_summaries[arm] = stats

    metrics = [m for m in HOLM_METRICS if m in runs[0]['metrics']] if len(seeds) >= 2 else []
    paired: dict[str, list[dict[str, Any]]] = {}
    for metric in metrics:
        family = []
        for a, b in COMPARISONS:
            if a not in by_arm or b not in by_arm: continue
            summary = paired_t_summary([by_arm[a][s]['metrics'][metric] for s in seeds], [by_arm[b][s]['metrics'][metric] for s in seeds])
            summary.update({'comparison': f'{a} - {b}', 'arm_a': a, 'arm_b': b, 'metric': metric})
            family.append(summary)
        paired[metric] = holm_bonferroni(family)

    versus_chance: dict[str, list[dict[str, Any]]] = {}
    for metric in (m for m in CHANCE_METRICS if m in runs[0]['metrics'] and len(seeds) >= 2):
        family = []
        for arm in arms:
            summary = paired_t_summary([by_arm[arm][s]['metrics'][metric] for s in seeds], [CHANCE] * len(seeds))
            summary.update({'comparison': f'{arm} - chance', 'arm_a': arm, 'arm_b': 'chance', 'metric': metric})
            family.append(summary)
        versus_chance[metric] = holm_bonferroni(family)

    counts = {arm: arm_summaries[arm]['param_count'] for arm in arms}
    return {
        'seeds': list(seeds),
        'param_counts': counts,
        'param_spread': (max(counts.values()) - min(counts.values())) / float(min(counts.values())),
        'holm_family_size': len(COMPARISONS),
        'arms': arm_summaries,
        'paired_holm': paired,
        'vs_chance_holm': versus_chance,
        'criterion': evaluate_criterion({'arms': arm_summaries, 'paired_holm': paired}),
    }

def bank_reference(k: int, slots: int = MAX_SLOTS) -> float:
    """Bank-only capacity reference (not a hard ceiling: the TMT0 trunk can add recall) for a bank keeping exactly `min(k, slots)` of `k` queried-uniform definitions."""

    kept = min(k, slots) / k
    return kept + (1.0 - kept) * CHANCE

def classify(value: float) -> str:
    if value >= HOLDS_MIN: return 'holds'
    return 'saturated' if value < SATURATED_MAX else 'degraded'

def evaluate_criterion(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Preregistered verdicts (all Holm-adjusted p come from the per-metric family of `len(COMPARISONS) = 6` contrasts, `df = n - 1`).

    Capacity (descriptive, per `K`): each bank arm's mean beyond-window recall is classified `holds` (>= 90%), `degraded` or
    `saturated` (< 60%), compared with the capacity reference `min(K, M)/K + (1 - min(K, M)/K) * 25%`, and contrasted with dense SWA / stride.

    `overwrite_wins` (the `D#52` revision claim) iff ALL hold for `salience_kv_overwrite`:
    1. latest-definition recall beyond the window beats `salience_kv` (positive diff, Holm p < 0.05);
    2. obsolete-value intrusion beyond the window is lower than `salience_kv` (negative diff, Holm p < 0.05);
    3. latest recall beats BOTH dense SWA and stride (positive diff, Holm p < 0.05);
    4. no collateral damage: unrevised-definition beyond recall >= `salience_kv` - 5 pp;
    5. no capacity regression: beyond recall at K = 4, 8, 16 each >= `salience_kv` - 5 pp;
    6. prose BPB <= dense SWA + 0.10.
    Returns `None` unless all four arms were run. Throughput is reported, never gating.
    """

    arms, holm = summary['arms'], summary['paired_holm']
    if any(arm not in arms for arm in ARM_ORDER) or 'rev_latest_beyond' not in holm: return None

    def contrast(metric: str, a: str, b: str) -> dict[str, Any]:
        return next(row for row in holm[metric] if row['arm_a'] == a and row['arm_b'] == b)

    def mean(arm: str, metric: str) -> float: return arms[arm]['metrics'][metric]['mean']

    capacity: dict[str, Any] = {}
    for k in KS:
        metric = f'recall_K{k}_beyond'
        entry: dict[str, Any] = {'bank_reference': bank_reference(k)}
        for arm in (SALIENCE_ARM, OVERWRITE_ARM):
            vs_dense, vs_stride = contrast(metric, arm, DENSE_ARM), contrast(metric, arm, STRIDE_ARM)
            entry[arm] = {
                'beyond_mean': mean(arm, metric), 'class': classify(mean(arm, metric)), 'of_reference': mean(arm, metric) / bank_reference(k),
                'in_window_mean': mean(arm, f'recall_K{k}_inwin'),
                'diff_vs_dense': vs_dense['mean_diff'], 'p_holm_vs_dense': vs_dense['p_holm'],
                'diff_vs_stride': vs_stride['mean_diff'], 'p_holm_vs_stride': vs_stride['p_holm'],
            }
        entry[DENSE_ARM], entry[STRIDE_ARM] = mean(DENSE_ARM, metric), mean(STRIDE_ARM, metric)
        capacity[f'K{k}'] = entry

    latest_sal = contrast('rev_latest_beyond', OVERWRITE_ARM, SALIENCE_ARM)
    obsolete_sal = contrast('rev_obsolete_beyond', OVERWRITE_ARM, SALIENCE_ARM)
    latest_dense, latest_stride = contrast('rev_latest_beyond', OVERWRITE_ARM, DENSE_ARM), contrast('rev_latest_beyond', OVERWRITE_ARM, STRIDE_ARM)
    checks = {
        'latest_beats_salience_holm': latest_sal['mean_diff'] > 0.0 and latest_sal['p_holm'] < CRITERION_ALPHA,
        'obsolete_below_salience_holm': obsolete_sal['mean_diff'] < 0.0 and obsolete_sal['p_holm'] < CRITERION_ALPHA,
        'latest_beats_dense_and_stride_holm': all(c['mean_diff'] > 0.0 and c['p_holm'] < CRITERION_ALPHA for c in (latest_dense, latest_stride)),
        'no_collateral_damage': mean(OVERWRITE_ARM, 'unrev_beyond') >= mean(SALIENCE_ARM, 'unrev_beyond') - NON_INFERIORITY_MARGIN,
        'no_capacity_regression': all(
            mean(OVERWRITE_ARM, f'recall_K{k}_beyond') >= mean(SALIENCE_ARM, f'recall_K{k}_beyond') - NON_INFERIORITY_MARGIN for k in (4, 8, 16)
        ),
        'bpb_not_collapsed': mean(OVERWRITE_ARM, 'prose_bpb') <= mean(DENSE_ARM, 'prose_bpb') + CRITERION_BPB_MARGIN,
    }
    return {
        'capacity': capacity,
        'overwrite': {
            'checks': checks, 'passes': all(checks.values()),
            'latest_beyond': {a: mean(a, 'rev_latest_beyond') for a in ARM_ORDER},
            'obsolete_beyond': {a: mean(a, 'rev_obsolete_beyond') for a in ARM_ORDER},
            'unrevised_beyond': {a: mean(a, 'unrev_beyond') for a in ARM_ORDER},
            'diff_latest_vs_salience': latest_sal['mean_diff'], 'p_holm_latest_vs_salience': latest_sal['p_holm'],
            'diff_obsolete_vs_salience': obsolete_sal['mean_diff'], 'p_holm_obsolete_vs_salience': obsolete_sal['p_holm'],
        },
        'overwrite_wins': all(checks.values()),
    }

# Driver

MAX_WORKERS = 4  # shared Host R machine cap on seed workers (also enforced by scripts/w30_kv_overload_run.py)

def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: Hyperparams = Hyperparams(),
    workers: int = 1,
    arms: Sequence[str] = ARM_ORDER,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked = verify_seed_split(seeds, mode)
    arms = tuple(arms)
    validation.require(all(a in ARM_SPECS for a in arms), f'unknown arm in {arms}')
    validation.positive(workers, 'workers')
    validation.require(isinstance(workers, int) and 1 <= workers <= MAX_WORKERS, f'workers must be an integer in [1, {MAX_WORKERS}], got {workers!r}')
    if mode == 'held_out': validation.require(arms == ARM_ORDER, 'held-out mode requires all arms')

    dest = Path(output_path)
    configs = build_arm_configs(hp, ARM_ORDER if mode == 'held_out' else arms)  # parity gate before the lock

    if mode == 'held_out':
        validation.require(not dest.exists(), f'single-attempt held-out guard: output artifact already exists at {dest}')
        acquire_heldout_lock(lock_path if lock_path is not None else dest.with_suffix('.lock'))
    dest.parent.mkdir(parents = True, exist_ok = True)

    t_start = time.perf_counter()
    jobs = [(seed, arm, configs[arm], hp) for seed in checked for arm in arms]
    if workers == 1 or len(jobs) == 1:
        runs = [_run_job(job) for job in jobs]
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            runs = list(pool.map(_run_job, jobs))

    payload = {
        'wave': 30,
        'issue': 'D#52xI#48',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'configs': {arm: {k: (list(v) if isinstance(v, tuple) else v) for k, v in configs[arm].items()} for arm in arms},
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summarize(runs, checked, arms),
        'runs': runs,
    }
    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload

def format_summary_table(payload: dict[str, Any]) -> str:
    hp = payload['hyperparams']
    arms = payload['summary']['arms']
    head = f"{'arm':45s} {'dim':>3s} {'params':>7s} " + ' '.join(f'{"K" + str(k) + "bey":>7s}' for k in KS) + f" {'revL':>6s} {'revO':>6s} {'unrev':>6s} {'bpb':>6s} {'tok/s':>7s}"
    lines = [f"mode={payload['mode']} seeds={payload['seeds']} tau={hp['kv_ow_milli'] / 1000:.3f} spread={payload['summary']['param_spread'] * 100:.2f}% wall={payload['wall_sec']:.1f}s", head]
    for arm, info in arms.items():
        m = info['metrics']
        lines.append(
            f"{arm:45s} {info['dim']:3d} {info['param_count']:7d} " + ' '.join(f"{m[f'recall_K{k}_beyond']['mean'] * 100:6.1f}%" for k in KS)
            + f" {m['rev_latest_beyond']['mean'] * 100:5.1f}% {m['rev_obsolete_beyond']['mean'] * 100:5.1f}% {m['unrev_beyond']['mean'] * 100:5.1f}%"
            + f" {m['prose_bpb']['mean']:6.3f} {m['train_tokens_per_sec']['mean']:7.0f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    d = Hyperparams()
    parser = argparse.ArgumentParser(allow_abbrev = False, description = 'Wave 30 D#52 salience-KV overload / multi-binding / overwrite benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--arms', nargs = '+', default = list(ARM_ORDER))
    parser.add_argument('--workers', type = int, default = 1)
    parser.add_argument('--kv-ow-milli', type = int, default = d.kv_ow_milli)
    parser.add_argument('--base-dim', type = int, default = d.base_dim)
    parser.add_argument('--lr', type = float, default = d.lr)
    parser.add_argument('--updates', type = int, default = d.updates)
    parser.add_argument('--batch-mult', type = int, default = d.batch_mult)
    parser.add_argument('--train-span-max', type = int, default = d.train_span_max)
    parser.add_argument('--curriculum-frac', type = float, default = d.curriculum_frac)
    parser.add_argument('--revision-frac', type = float, default = d.revision_frac)
    parser.add_argument('--train-queries', type = int, default = d.train_queries)
    parser.add_argument('--no-k-curriculum', action = 'store_true')
    parser.add_argument('--train-ks', type = int, nargs = '+', default = list(d.train_ks))
    parser.add_argument('--eval-per-cell', type = int, default = d.eval_per_cell)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS)
    if args.mode == 'held_out':
        hp = d  # frozen defaults only
    else:
        hp = replace(
            d, kv_ow_milli = args.kv_ow_milli, base_dim = args.base_dim, lr = args.lr, updates = args.updates, batch_mult = args.batch_mult,
            train_span_max = args.train_span_max, curriculum_frac = args.curriculum_frac, revision_frac = args.revision_frac, train_queries = args.train_queries, k_curriculum = not args.no_k_curriculum, train_ks = tuple(args.train_ks),
            eval_per_cell = args.eval_per_cell,
        )

    payload = run_benchmark(mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers, arms = tuple(args.arms))
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
