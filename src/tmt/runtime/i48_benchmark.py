from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.utils as util

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.hybrid import (
    ARM_ORDER,
    HYBRID_ARMS,
    build_matched_stack_configs,
    build_stack_model,
)
from tmt.model.model import Model

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELD_OUT_SEEDS: tuple[int, ...] = (7301, 7312, 7323, 7334, 7345)

ANSWER_CHARS: tuple[str, ...] = ('1', '2', '3', '4')
ANSWER_TOKENS: tuple[int, ...] = tuple(ord(ch) for ch in ANSWER_CHARS)

ASSOC_KEYS: tuple[str, ...] = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h')
MULTIHOP_KEYS: tuple[str, ...] = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h')
MULTIHOP_BRIDGES: tuple[str, ...] = ('p', 'q', 'r', 's', 'u', 'v', 'w', 'z')
FILLER_WORDS: tuple[str, ...] = (
    'the', 'calm', 'wind', 'moved', 'soft', 'leaf', 'over', 'gray',
    'hill', 'near', 'blue', 'dock', 'warm', 'rain', 'fell', 'slow',
)

PROSE_ADJS: tuple[str, ...] = (
    'small', 'quiet', 'silver', 'wooden', 'narrow', 'steady', 'warm', 'bright',
)
PROSE_NOUNS: tuple[str, ...] = (
    'boat', 'train', 'lantern', 'ferry', 'barge', 'crew', 'beacon', 'compass',
)
PROSE_VERBS: tuple[str, ...] = (
    'crossed', 'reached', 'passed', 'followed', 'cleared', 'tracked',
)
PROSE_PLACES: tuple[str, ...] = (
    'the calm lake', 'the dark shore', 'the stone pier', 'the wide bay',
    'the old bridge', 'the blue channel', 'the fog ridge', 'the gray dock',
)

PROSE_SHIFT_SUBS: tuple[str, ...] = (
    'Each clerk', 'The smith', 'A welder', 'The baker', 'Each mason', 'The weaver',
)
PROSE_SHIFT_VERBS: tuple[str, ...] = (
    'sorted', 'measured', 'stamped', 'packed', 'checked', 'stacked',
)
PROSE_SHIFT_OBJS: tuple[str, ...] = (
    'iron rods by noon.', 'dry grain at dusk.', 'tin plates in rows.',
    'heavy gears on oak.', 'fresh crates by hand.', 'warm bricks in clay.',
)

@dataclass(frozen = True)
class BenchmarkHyperparams:
    base_dim: int = 56
    spread: int = 16
    gdn_heads: int = 2
    gdn_rank: int = 4
    cms_rank: int = 4
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    lr: float = 5e-3
    phase1_updates: int = 260
    phase2_updates: int = 60
    batch_mult: int = 3
    assoc_pairs: int = 4
    assoc_filler_len: int = 10
    assoc_train_queries: int = 4
    multihop_chains: int = 4
    multihop_filler_len: int = 4
    multihop_train_queries: int = 2
    context_loss_weight: float = 0.05
    grad_clip: float = 2.0
    eval_assoc_count: int = 64
    eval_multihop_count: int = 64
    eval_prose_docs: int = 8
    cl_domain_size: int = 16
    max_param_spread: float = 0.05

# Guards

def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(DEV_SEEDS)
    held_set = set(HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {HELD_OUT_SEEDS}, got {checked}'
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked

def guard_output_path(path: Path, mode: Literal['dev', 'held_out']) -> Path:
    path = Path(path)
    if mode == 'held_out':
        validation.require(
            not path.exists(),
            f'single-attempt held-out guard: output artifact already exists at {path}'
        )
    path.parent.mkdir(parents = True, exist_ok = True)
    return path

# Data generators

def _make_filler(rng: random.Random, target_len: int) -> str:
    if target_len <= 0:
        return ''
    parts: list[str] = []
    while len(' '.join(parts)) < target_len:
        parts.append(rng.choice(FILLER_WORDS))
    text = ' '.join(parts)[:target_len].strip()
    if not text:
        return ''
    return text + ';'

def generate_assoc_train_mqar(
    rng: random.Random,
    num_pairs: int = 4,
    filler_len: int = 10,
    num_queries: int = 4,
) -> tuple[bytes, list[int]]:
    """Multi-query associative recall with i.i.d. uniform values in {1..4}.

    Values are sampled independently with replacement so process-of-elimination
    across queries is impossible (exact 25% chance floor on every query).
    """

    validation.require(1 <= num_pairs <= len(ASSOC_KEYS), 'num_pairs out of range')
    keys = rng.sample(ASSOC_KEYS, num_pairs)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(num_pairs)]
    bindings = ''.join(f'{k}{v};' for k, v in zip(keys, vals))
    filler = _make_filler(rng, filler_len)

    q_order = list(range(num_pairs))
    rng.shuffle(q_order)
    seq = bindings + filler
    ans_positions: list[int] = []
    for idx in q_order[:num_queries]:
        seq += f'?{keys[idx]}'
        ans_positions.append(len(seq) - 1)
        seq += f'{vals[idx]};'
    return seq.encode('ascii'), ans_positions

def generate_assoc_episode(
    rng: random.Random,
    num_pairs: int = 4,
    filler_len: int = 10,
    query_slot: int | None = None,
) -> tuple[bytes, bytes, str]:
    """Return `(full_bytes, prompt_bytes, answer_char)` for 1-hop associative recall."""

    validation.require(1 <= num_pairs <= len(ASSOC_KEYS), 'num_pairs out of range')
    keys = rng.sample(ASSOC_KEYS, num_pairs)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(num_pairs)]

    slot = rng.randrange(num_pairs) if query_slot is None else (query_slot % num_pairs)
    bindings = ''.join(f'{k}{v};' for k, v in zip(keys, vals))
    filler = _make_filler(rng, filler_len)
    prompt = f'{bindings}{filler}?{keys[slot]}'
    answer = vals[slot]
    return (prompt + answer).encode('ascii'), prompt.encode('ascii'), answer

def generate_multihop_train_mqar(
    rng: random.Random,
    num_chains: int = 4,
    filler_len: int = 4,
    num_queries: int = 2,
) -> tuple[bytes, list[int]]:
    """Multi-query 2-hop recall (`ap;bq;...;r3;p1;...;<filler>?bq2;?ap1;`).

    Hop-2 pairs are shuffled independently of Hop-1 and values are i.i.d. in {1..4}.
    """

    validation.require(1 <= num_chains <= len(MULTIHOP_KEYS), 'num_chains out of range')
    keys = rng.sample(MULTIHOP_KEYS, num_chains)
    bridges = rng.sample(MULTIHOP_BRIDGES, num_chains)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(num_chains)]

    hop1 = [f'{k}{b};' for k, b in zip(keys, bridges)]
    hop2_pairs = list(zip(bridges, vals))
    rng.shuffle(hop2_pairs)
    hop2 = [f'{b}{v};' for b, v in hop2_pairs]
    filler = _make_filler(rng, filler_len)

    q_order = list(range(num_chains))
    rng.shuffle(q_order)
    seq = f'{"".join(hop1)}{"".join(hop2)}{filler}'
    ans_positions: list[int] = []
    for idx in q_order[:num_queries]:
        seq += f'?{keys[idx]}'
        ans_positions.append(len(seq) - 1)  # predicts bridge
        seq += f'{bridges[idx]}'
        ans_positions.append(len(seq) - 1)  # predicts value
        seq += f'{vals[idx]};'
    return seq.encode('ascii'), ans_positions

def generate_multihop_episode(
    rng: random.Random,
    num_chains: int = 4,
    filler_len: int = 4,
    query_slot: int | None = None,
) -> tuple[bytes, bytes, str, str]:
    """Return `(full_bytes, prompt_bytes, bridge_char, answer_char)` for live 2-hop recall.

    Format: `ap;bq;cr;ds;r3;p1;s4;q2;<filler>?bq2`
    Hop-2 pairs are shuffled independently of Hop-1 so positional shortcuts fail.
    """

    validation.require(1 <= num_chains <= len(MULTIHOP_KEYS), 'num_chains out of range')
    keys = rng.sample(MULTIHOP_KEYS, num_chains)
    bridges = rng.sample(MULTIHOP_BRIDGES, num_chains)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(num_chains)]

    hop1 = [f'{k}{b};' for k, b in zip(keys, bridges)]
    hop2_pairs = list(zip(bridges, vals))
    rng.shuffle(hop2_pairs)
    hop2 = [f'{b}{v};' for b, v in hop2_pairs]

    slot = rng.randrange(num_chains) if query_slot is None else (query_slot % num_chains)
    filler = _make_filler(rng, filler_len)
    prompt = f'{"".join(hop1)}{"".join(hop2)}{filler}?{keys[slot]}'
    bridge = bridges[slot]
    answer = vals[slot]
    full = f'{prompt}{bridge}{answer}'
    return full.encode('ascii'), prompt.encode('ascii'), bridge, answer

def generate_prose_doc(
    rng: random.Random,
    split: Literal['train', 'eval', 'shift'],
    sentences: int = 1,
) -> bytes:
    """Generate compact (~38-byte) natural English prose with strictly disjoint
    train vs eval sentence combinations (zero exact sentence overlap)."""

    parts: list[str] = []
    for _ in range(sentences):
        if split == 'shift':
            s = rng.choice(PROSE_SHIFT_SUBS)
            v = rng.choice(PROSE_SHIFT_VERBS)
            o = rng.choice(PROSE_SHIFT_OBJS)
            parts.append(f'{s} {v} {o}')
        else:
            while True:
                ia = rng.randrange(len(PROSE_ADJS))
                inoun = rng.randrange(len(PROSE_NOUNS))
                iv = rng.randrange(len(PROSE_VERBS))
                ip = rng.randrange(len(PROSE_PLACES))
                is_eval = ((ia + inoun + iv + ip) % 4 == 0)
                if (split == 'eval') == is_eval:
                    parts.append(f'The {PROSE_ADJS[ia]} {PROSE_NOUNS[inoun]} {PROSE_VERBS[iv]} {PROSE_PLACES[ip]}.')
                    break
    return (' '.join(parts) + '\n').encode('ascii')

def build_cl_domain(
    rng: random.Random,
    prefix: str,
    size: int = 16,
) -> list[tuple[bytes, bytes, str]]:
    """Return balanced `(full_bytes, prompt_bytes, answer_char)` fixed facts."""

    validation.require(size % len(ANSWER_CHARS) == 0, 'cl_domain_size must be divisible by 4')
    vals = list(ANSWER_CHARS) * (size // len(ANSWER_CHARS))
    rng.shuffle(vals)

    rows = []
    for idx, val in enumerate(vals):
        prompt = f'fact:{prefix}{idx:02d}='
        full = f'{prompt}{val}.'
        rows.append((full.encode('ascii'), prompt.encode('ascii'), val))
    return rows

def _weighted_example(
    seq: bytes,
    answer_positions: Sequence[int],
    context_weight: float,
    *,
    answer_total_weight: float = 1.0,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Normalize per-example weights so every task contributes balanced gradient."""

    tokens = tuple(seq)
    inputs = tokens[:-1]
    targets = tokens[1:]
    n = len(targets)
    ans_set = set(answer_positions)
    n_ans = len(ans_set)
    n_ctx = n - n_ans
    w_ans = (answer_total_weight / n_ans) if n_ans > 0 else 0.0
    w_ctx = (context_weight / n_ctx) if n_ctx > 0 else 0.0
    weights = tuple(w_ans if idx in ans_set else w_ctx for idx in range(n))
    return inputs, targets, weights

# Differentiable batched BPTT forward (mathematically equivalent to Block.__call__)

def _unit_batched(x: mx.array) -> mx.array:
    square = mx.sum(x * x, axis = -1, keepdims = True)
    return x / mx.sqrt(mx.maximum(square, 1e-12))

def forward_batched_logits(model: Model, token_ids: mx.array) -> mx.array:
    """Vectorized causal forward over `(B, T)` int32 token IDs -> logits `(B, T, vocab)`."""

    from tmt.model.blocks import TMT0Block
    from tmt.model.complex_rot import ComplexRotBlock, batched_forward as complex_rot_forward
    from tmt.model.hybrid import CausalSWABlock
    from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock

    bsz, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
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
            kernel = mx.where(
                causal_mask[:, :, None],
                mx.exp(nonneg_dist[:, :, None] * log_d[None, None, :]),
                mx.array(0.0, dtype = enc.dtype),
            )
            # (dim, T, T) @ (dim, T, B) -> (dim, T, B) -> (B, T, dim)
            all_states = mx.transpose(
                mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(enc, (2, 1, 0))),
                (2, 1, 0),
            )
            x = x + block.silu(block.weights(block.norm(all_states)))

        elif isinstance(block, GatedDeltaNetBlock):
            heads, rank, _ = block.memory.shape
            hidden = block.norm(enc)
            q_all = _unit_batched(block.q_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            k_all = _unit_batched(block.k_proj(hidden).reshape((bsz, seq_len, heads, rank)))
            v_all = block.v_proj(hidden).reshape((bsz, seq_len, heads, rank))
            beta_all = mx.sigmoid(block.beta_proj(hidden))
            decay = mx.sigmoid(block.decay_logit)

            memory = mx.zeros((bsz, heads, rank, rank), dtype = enc.dtype)
            d_scale = decay[None, :, None, None]
            d_vec = decay[None, :, None]
            reads = []
            for t in range(seq_len):
                k = k_all[:, t]
                v = v_all[:, t]
                q = q_all[:, t]
                b = beta_all[:, t, :, None]
                mk = mx.sum(memory * k[:, :, None, :], axis = -1)
                update_v = b * (v - d_vec * mk)
                memory = d_scale * memory + update_v[:, :, :, None] * k[:, :, None, :]
                read = mx.sum(memory * q[:, :, None, :], axis = -1).reshape((bsz, heads * rank))
                reads.append(read)

            all_reads = mx.stack(reads, axis = 1)
            readout = block.out_proj(all_reads)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, ContinuumMemoryBlock):
            features = block.norm(enc)
            decay = mx.sigmoid(block.decay_logit)
            beta_all = mx.sigmoid(block.beta_proj(features))
            log_d = mx.log(mx.maximum(decay, 1e-12))
            kernels = mx.where(
                causal_mask[None, :, :],
                mx.exp(nonneg_dist[None, :, :] * log_d[:, None, None]),
                mx.array(0.0, dtype = enc.dtype),
            )  # (3, T, T)

            zero_step = mx.zeros((bsz, 1, enc.shape[-1]), dtype = enc.dtype)

            u2 = (1.0 - decay[2]) * (beta_all[:, :, 2:3] * features)
            s2 = mx.matmul(kernels[2], u2)
            s2_prev = mx.concatenate([zero_step, s2[:, :-1, :]], axis = 1)

            u1 = (1.0 - decay[1]) * (beta_all[:, :, 1:2] * (features - mx.stop_gradient(s2_prev)))
            s1 = mx.matmul(kernels[1], u1)
            s1_prev = mx.concatenate([zero_step, s1[:, :-1, :]], axis = 1)

            u0 = (1.0 - decay[0]) * (beta_all[:, :, 0:1] * (features - mx.stop_gradient(s2_prev + s1_prev)))
            s0 = mx.matmul(kernels[0], u0)

            readout = (
                block.down_fast(block.silu(block.up_fast(s0)))
                + block.down_medium(block.silu(block.up_medium(s1)))
                + block.down_slow(block.silu(block.up_slow(s2)))
            )
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))

        elif isinstance(block, CausalSWABlock):
            w = block.window_size
            heads = block.num_heads
            head_dim = block.head_dim
            normed = block.norm(x)
            normed_prev = mx.concatenate(
                [mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]],
                axis = 1,
            )
            q = mx.transpose(block.q_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))
            k = mx.transpose(
                (block.k_proj(normed) + block.k_prev_proj(normed_prev)).reshape((bsz, seq_len, heads, head_dim)),
                (0, 2, 1, 3),
            )
            v = mx.transpose(block.v_proj(normed).reshape((bsz, seq_len, heads, head_dim)), (0, 2, 1, 3))

            scale = 1.0 / math.sqrt(float(head_dim))
            scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * scale

            valid = causal_mask & (dist < w)
            slot_idx = mx.clip((w - 1) - dist, 0, w - 1)
            bias = block.rel_bias[:, slot_idx]
            scores = scores + bias[None, :, :, :]

            masked = mx.where(valid[None, None, :, :], scores, mx.array(-1e9, dtype = scores.dtype))
            weights = mx.softmax(masked, axis = -1) * valid.astype(scores.dtype)[None, None, :, :]
            weights = weights / mx.maximum(mx.sum(weights, axis = -1, keepdims = True), 1e-12)

            ctx = mx.transpose(mx.matmul(weights, v), (0, 2, 1, 3)).reshape((bsz, seq_len, heads * head_dim))
            readout = block.out_proj(ctx)
            pred = x + readout
            x = pred + block.silu(block.ffn(block.ffn_norm(pred)))
        elif isinstance(block, ComplexRotBlock):
            x = complex_rot_forward(block, x, enc)
        else:
            raise validation.ValidationError(f'unsupported block type in batched forward: {type(block).__name__}')

    return model.decoder.decode(x)

def forward_sequence_logits(
    model: Model,
    inputs: Sequence[int],
    *,
    differentiable: bool = True,
) -> mx.array:
    """Unroll `model` from zeroed state over `inputs`, returning logits `(T, vocab)`."""

    if differentiable:
        tokens = mx.array([list(inputs)], dtype = mx.int32)
        return forward_batched_logits(model, tokens)[0]

    model.reset()
    logits_list: list[mx.array] = []
    for token in inputs:
        _, (logits, _) = model.step(mx.array(token), frozen = True)
        logits_list.append(logits)
    return mx.stack(logits_list, axis = 0)

def _clip_grads(grads: Any, max_norm: float) -> Any:
    if max_norm <= 0.0:
        return grads
    flat = util.tree_flatten(grads)
    sq_sum = mx.array(0.0)
    for _, arr in flat:
        sq_sum = sq_sum + mx.sum(arr * arr)
    norm = mx.sqrt(mx.maximum(sq_sum, 1e-12))
    scale = mx.minimum(mx.array(1.0), mx.array(max_norm) / norm)
    return util.tree_map(lambda g: g * scale, grads)

def _pad_batch(
    batch: Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]],
) -> tuple[mx.array, mx.array, mx.array, int]:
    max_len = max(len(item[0]) for item in batch)
    token_count = sum(len(item[0]) for item in batch)
    in_rows, tgt_rows, w_rows = [], [], []
    for inputs, targets, weights in batch:
        pad = max_len - len(inputs)
        in_rows.append(list(inputs) + [0] * pad)
        tgt_rows.append(list(targets) + [0] * pad)
        w_rows.append(list(weights) + [0.0] * pad)
    return (
        mx.array(in_rows, dtype = mx.int32),
        mx.array(tgt_rows, dtype = mx.int32),
        mx.array(w_rows, dtype = mx.float32),
        token_count,
    )

def bptt_batch_update(
    model: Model,
    batch: Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]],
    *,
    grad_clip: float = 2.0,
) -> tuple[float, int]:
    """Run one matched vectorized BPTT optimizer update over a batch of sequences.

    Right-padding carries 0.0 loss weight and cannot influence earlier causal positions.
    Returns `(loss_value, token_count)`.
    """

    in_ids, tgt_ids, weights, token_count = _pad_batch(batch)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    params = model.trainable_parameters()

    def loss_fn(current_params):
        model.update(current_params)
        logits = forward_batched_logits(model, in_ids)
        lse = mx.logsumexp(logits, axis = -1)
        picked = logits[b_idx, t_idx, tgt_ids]
        nll = lse - picked
        return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)

    grads = _clip_grads(grads, grad_clip)
    model.optimizer.apply(model, grads)
    mx.eval(loss)
    return float(loss.item()), token_count

# Frozen evaluation (strictly uses Model.step(..., frozen=True))

def _eval_prompt_logits(model: Model, prompt: bytes) -> tuple[mx.array, int]:
    model.reset()
    logits = None
    for tok in prompt:
        _, (logits, _) = model.step(mx.array(tok), frozen = True)
    assert logits is not None
    model.evaluate()
    mx.eval(logits)
    return logits, len(prompt)

def _choice_correct(logits: mx.array, answer: str) -> tuple[bool, bool]:
    target_tok = ord(answer)
    ans_logits = mx.array([float(logits[tok].item()) for tok in ANSWER_TOKENS])
    choice_idx = int(mx.argmax(ans_logits).item())
    choice_ok = (ANSWER_CHARS[choice_idx] == answer)
    exact_ok = (int(mx.argmax(logits).item()) == target_tok)
    return choice_ok, exact_ok

def evaluate_assoc_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    tokens = sum(len(prompt) for _, prompt, _ in probes)

    logits = forward_batched_logits(model, mx.array(rows, dtype = mx.int32))
    mx.eval(logits)

    choice_hits = 0
    exact_hits = 0
    for i, (_, prompt, answer) in enumerate(probes):
        c_ok, e_ok = _choice_correct(logits[i, len(prompt) - 1], answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    total = len(probes)
    return {
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'choice_hits': choice_hits,
        'exact_hits': exact_hits,
        'total': total,
        'eval_tokens': tokens,
        'eval_sec': elapsed,
    }

def evaluate_multihop_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str, str]],
) -> dict[str, Any]:
    """Evaluate live autoregressive 2-hop recall with ZERO teacher forcing on hop-1."""

    bridge_tokens = tuple(ord(ch) for ch in MULTIHOP_BRIDGES)
    t0 = time.perf_counter()
    max_len = max(len(prompt) for _, prompt, _, _ in probes)
    rows1 = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _, _ in probes]
    lg1 = forward_batched_logits(model, mx.array(rows1, dtype = mx.int32))
    mx.eval(lg1)

    pred_bridges: list[str] = []
    hop1_hits = 0
    for i, (_, prompt, true_bridge, _) in enumerate(probes):
        row_l = lg1[i, len(prompt) - 1]
        bridge_scores = mx.array([float(row_l[tok].item()) for tok in bridge_tokens])
        pred_b = MULTIHOP_BRIDGES[int(mx.argmax(bridge_scores).item())]
        pred_bridges.append(pred_b)
        hop1_hits += int(pred_b == true_bridge)

    # Hop 2: append model's OWN predicted bridge token (zero teacher forcing!)
    rows2 = [
        list(prompt) + [ord(pb)] + [0] * (max_len - len(prompt))
        for (_, prompt, _, _), pb in zip(probes, pred_bridges)
    ]
    lg2 = forward_batched_logits(model, mx.array(rows2, dtype = mx.int32))
    mx.eval(lg2)

    choice_hits = 0
    exact_hits = 0
    for i, (_, prompt, _, true_answer) in enumerate(probes):
        c_ok, e_ok = _choice_correct(lg2[i, len(prompt)], true_answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)

    tokens = sum(len(prompt) + 1 for _, prompt, _, _ in probes)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    total = len(probes)
    return {
        'hop1_acc': hop1_hits / total,
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'choice_hits': choice_hits,
        'exact_hits': exact_hits,
        'total': total,
        'eval_tokens': tokens,
        'eval_sec': elapsed,
    }

def evaluate_cl_facts(
    model: Model,
    facts: Sequence[tuple[bytes, bytes, str]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    max_len = max(len(prompt) for _, prompt, _ in facts)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in facts]
    tokens = sum(len(prompt) for _, prompt, _ in facts)

    logits = forward_batched_logits(model, mx.array(rows, dtype = mx.int32))
    mx.eval(logits)

    choice_hits = 0
    exact_hits = 0
    for i, (_, prompt, answer) in enumerate(facts):
        c_ok, e_ok = _choice_correct(logits[i, len(prompt) - 1], answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    total = len(facts)
    return {
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'choice_hits': choice_hits,
        'exact_hits': exact_hits,
        'total': total,
        'eval_tokens': tokens,
        'eval_sec': elapsed,
    }

# Deterministic seed dataset builder (shared identically across all 6 arms!)

def build_seed_datasets(seed: int, hp: BenchmarkHyperparams) -> dict[str, Any]:
    validation.seed(seed)
    rng_p1 = random.Random(seed * 100003 + 1)
    rng_p2 = random.Random(seed * 100003 + 2)
    rng_eval = random.Random(seed * 100003 + 3)
    rng_cl = random.Random(seed * 100003 + 4)

    cl_domain_a = build_cl_domain(rng_cl, 'fa', hp.cl_domain_size)
    cl_domain_b = build_cl_domain(rng_cl, 'fb', hp.cl_domain_size)

    # Phase 1 training batches: every batch has exact same composition (mult x [assoc, multihop, prose, Domain A fact])
    mult = max(1, int(hp.batch_mult))
    phase1_batches: list[list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]] = []
    for step_idx in range(hp.phase1_updates):
        batch = []
        for sub in range(mult):
            # 1-hop associative recall (i.i.d. MQAR)
            seq_a, ans_a = generate_assoc_train_mqar(
                rng_p1, hp.assoc_pairs, hp.assoc_filler_len, hp.assoc_train_queries,
            )
            batch.append(_weighted_example(seq_a, ans_a, hp.context_loss_weight))

            # 2-hop multi-hop recall (i.i.d. MQAR)
            seq_m, ans_m = generate_multihop_train_mqar(
                rng_p1, hp.multihop_chains, hp.multihop_filler_len, hp.multihop_train_queries,
            )
            batch.append(_weighted_example(seq_m, ans_m, hp.context_loss_weight))

            # Prose LM document (normalized uniform weight summing to 1.0)
            prose_doc = generate_prose_doc(rng_p1, 'train', sentences = 1)
            batch.append(_weighted_example(prose_doc, (), 1.0))

            # Domain A fact (parametric CL knowledge)
            fact_full, fact_prompt, _ = cl_domain_a[(step_idx * mult + sub) % len(cl_domain_a)]
            batch.append(_weighted_example(fact_full, [len(fact_prompt) - 1], hp.context_loss_weight))

        phase1_batches.append(batch)

    # Phase 2 continual shift batches (NO Phase-1 replay!): mult x (2 Domain B facts + 2 shifted prose sentences)
    phase2_batches: list[list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]] = []
    for step_idx in range(hp.phase2_updates):
        batch = []
        for sub in range(2 * mult):
            fact_full, fact_prompt, _ = cl_domain_b[(step_idx * 2 * mult + sub) % len(cl_domain_b)]
            batch.append(_weighted_example(fact_full, [len(fact_prompt) - 1], hp.context_loss_weight))
        for _ in range(2 * mult):
            shift_doc = generate_prose_doc(rng_p2, 'shift', sentences = 1)
            batch.append(_weighted_example(shift_doc, (), 1.0))
        phase2_batches.append(batch)

    # Balanced held-out evaluation probes for this seed
    eval_assoc = [
        generate_assoc_episode(rng_eval, hp.assoc_pairs, hp.assoc_filler_len, query_slot = i % hp.assoc_pairs)
        for i in range(hp.eval_assoc_count)
    ]
    eval_multihop = [
        generate_multihop_episode(rng_eval, hp.multihop_chains, hp.multihop_filler_len, query_slot = i % hp.multihop_chains)
        for i in range(hp.eval_multihop_count)
    ]
    eval_prose = [generate_prose_doc(rng_eval, 'eval', sentences = 2) for _ in range(hp.eval_prose_docs)]

    return {
        'phase1_batches': phase1_batches,
        'phase2_batches': phase2_batches,
        'cl_domain_a': cl_domain_a,
        'cl_domain_b': cl_domain_b,
        'eval_assoc': eval_assoc,
        'eval_multihop': eval_multihop,
        'eval_prose': eval_prose,
    }

# Single arm + seed runner

def run_arm_seed(
    arm: str,
    config: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: BenchmarkHyperparams,
) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    param_count = model.count()

    # Phase 1 training
    p1_tokens = 0
    p1_losses: list[float] = []
    t_p1 = time.perf_counter()
    for batch in datasets['phase1_batches']:
        loss_val, n_tok = bptt_batch_update(model, batch, grad_clip = hp.grad_clip)
        p1_losses.append(loss_val)
        p1_tokens += n_tok
    p1_train_sec = max(time.perf_counter() - t_p1, 1e-9)

    # Phase 1 frozen evaluation
    p1_assoc = evaluate_assoc_probes(model, datasets['eval_assoc'])
    p1_multihop = evaluate_multihop_probes(model, datasets['eval_multihop'])
    p1_cl_prior = evaluate_cl_facts(model, datasets['cl_domain_a'])
    t_bpb1 = time.perf_counter()
    p1_prose = benchmark.bpb_score(model, datasets['eval_prose'])
    p1_bpb_sec = max(time.perf_counter() - t_bpb1, 1e-9)

    p1_live_choice = 0.5 * (p1_assoc['choice_acc'] + p1_multihop['choice_acc'])
    p1_live_exact = 0.5 * (p1_assoc['exact_acc'] + p1_multihop['exact_acc'])

    # Phase 2 continual learning shift (zero Phase-1 replay)
    p2_tokens = 0
    p2_losses: list[float] = []
    t_p2 = time.perf_counter()
    for batch in datasets['phase2_batches']:
        loss_val, n_tok = bptt_batch_update(model, batch, grad_clip = hp.grad_clip)
        p2_losses.append(loss_val)
        p2_tokens += n_tok
    p2_train_sec = max(time.perf_counter() - t_p2, 1e-9)

    # Post-Phase-2 frozen evaluation
    p2_cl_prior = evaluate_cl_facts(model, datasets['cl_domain_a'])
    p2_cl_new = evaluate_cl_facts(model, datasets['cl_domain_b'])
    p2_assoc = evaluate_assoc_probes(model, datasets['eval_assoc'])
    p2_multihop = evaluate_multihop_probes(model, datasets['eval_multihop'])
    t_bpb2 = time.perf_counter()
    p2_prose = benchmark.bpb_score(model, datasets['eval_prose'])
    p2_bpb_sec = max(time.perf_counter() - t_bpb2, 1e-9)

    p2_live_choice = 0.5 * (p2_assoc['choice_acc'] + p2_multihop['choice_acc'])
    p2_live_exact = 0.5 * (p2_assoc['exact_acc'] + p2_multihop['exact_acc'])

    total_train_tokens = p1_tokens + p2_tokens
    total_train_sec = p1_train_sec + p2_train_sec
    total_updates = len(datasets['phase1_batches']) + len(datasets['phase2_batches'])
    total_eval_tokens = (
        p1_assoc['eval_tokens'] + p1_multihop['eval_tokens'] + p1_cl_prior['eval_tokens']
        + p2_cl_prior['eval_tokens'] + p2_cl_new['eval_tokens']
        + p2_assoc['eval_tokens'] + p2_multihop['eval_tokens']
        + int(p1_prose['full']['targets']) + int(p2_prose['full']['targets'])
    )
    total_eval_sec = (
        p1_assoc['eval_sec'] + p1_multihop['eval_sec'] + p1_cl_prior['eval_sec']
        + p2_cl_prior['eval_sec'] + p2_cl_new['eval_sec']
        + p2_assoc['eval_sec'] + p2_multihop['eval_sec']
        + p1_bpb_sec + p2_bpb_sec
    )

    return {
        'arm': arm,
        'seed': seed,
        'dim': config['dim'],
        'block_stack': list(config['block_stack']),
        'param_count': param_count,
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'train_tokens_p1': p1_tokens,
        'train_tokens_p2': p2_tokens,
        'train_tokens_total': total_train_tokens,
        'train_updates_p1': len(datasets['phase1_batches']),
        'train_updates_p2': len(datasets['phase2_batches']),
        'train_updates_total': total_updates,
        'p1_final_loss': p1_losses[-1],
        'p2_final_loss': p2_losses[-1],
        'metrics': {
            'p1_live_recall_choice': p1_live_choice,
            'p1_live_recall_exact': p1_live_exact,
            'p1_assoc_choice': p1_assoc['choice_acc'],
            'p1_assoc_exact': p1_assoc['exact_acc'],
            'p1_multihop_hop1': p1_multihop['hop1_acc'],
            'p1_multihop_choice': p1_multihop['choice_acc'],
            'p1_multihop_exact': p1_multihop['exact_acc'],
            'p1_prose_bpb': float(p1_prose['full']['bpb']),
            'p1_cl_prior_choice': p1_cl_prior['choice_acc'],
            'p1_cl_prior_exact': p1_cl_prior['exact_acc'],
            'p2_cl_prior_choice': p2_cl_prior['choice_acc'],
            'p2_cl_prior_exact': p2_cl_prior['exact_acc'],
            'p2_cl_new_choice': p2_cl_new['choice_acc'],
            'p2_cl_new_exact': p2_cl_new['exact_acc'],
            'cl_forgetting_choice': p1_cl_prior['choice_acc'] - p2_cl_prior['choice_acc'],
            'cl_retention_ratio': (
                p2_cl_prior['choice_acc'] / p1_cl_prior['choice_acc']
                if p1_cl_prior['choice_acc'] > 0 else 0.0
            ),
            'p2_live_recall_choice': p2_live_choice,
            'p2_live_recall_exact': p2_live_exact,
            'p2_assoc_choice': p2_assoc['choice_acc'],
            'p2_multihop_choice': p2_multihop['choice_acc'],
            'p2_prose_bpb': float(p2_prose['full']['bpb']),
            'prose_bpb_drift': float(p2_prose['full']['bpb']) - float(p1_prose['full']['bpb']),
            'train_updates_per_sec': total_updates / total_train_sec,
            'train_tokens_per_sec': total_train_tokens / total_train_sec,
            'eval_tokens_per_sec': total_eval_tokens / max(total_eval_sec, 1e-9),
            'train_sec': total_train_sec,
            'eval_sec': total_eval_sec,
        },
        'raw_counts': {
            'p1_assoc': {k: p1_assoc[k] for k in ('choice_hits', 'exact_hits', 'total')},
            'p1_multihop': {k: p1_multihop[k] for k in ('choice_hits', 'exact_hits', 'total')},
            'p1_cl_prior': {k: p1_cl_prior[k] for k in ('choice_hits', 'exact_hits', 'total')},
            'p2_cl_prior': {k: p2_cl_prior[k] for k in ('choice_hits', 'exact_hits', 'total')},
            'p2_cl_new': {k: p2_cl_new[k] for k in ('choice_hits', 'exact_hits', 'total')},
        },
    }

# Exact Student-t statistics & Holm-Bonferroni correction (zero external deps)

def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h

def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def student_t_two_sided_p(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _reg_inc_beta(0.5 * df, 0.5, x)))

def student_t_critical(alpha: float, df: int) -> float:
    """Two-sided critical value t_{1 - alpha/2, df} via bisection."""

    validation.require(0.0 < alpha < 1.0, 'alpha must be in (0, 1)')
    validation.positive(df, 'df')
    lo, hi = 0.0, 100.0
    while student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def paired_t_summary(a: Sequence[float], b: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    validation.require(len(a) == len(b) and len(a) >= 2, 'paired comparison requires >= 2 paired seeds')
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    df = n - 1
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / df
    sd = math.sqrt(max(var, 0.0))
    se = sd / math.sqrt(n)
    t_crit = student_t_critical(alpha, df)
    half = t_crit * se

    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.copysign(float('inf'), mean)
        p_raw = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / se
        p_raw = student_t_two_sided_p(t_stat, df)

    return {
        'n': n,
        'df': df,
        'mean_diff': mean,
        'sd_diff': sd,
        'se_diff': se,
        't_stat': t_stat if math.isfinite(t_stat) else ('inf' if t_stat > 0 else '-inf'),
        't_crit_95': t_crit,
        'ci95_low': mean - half,
        'ci95_high': mean + half,
        'p_raw': p_raw,
        'per_seed_diffs': diffs,
        'wins': sum(1 for d in diffs if d > 0.0),
        'losses': sum(1 for d in diffs if d < 0.0),
        'ties': sum(1 for d in diffs if d == 0.0),
    }

def holm_bonferroni(rows: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Annotate paired test summaries with Holm-Bonferroni adjusted p-values & CIs."""

    m = len(rows)
    if m == 0:
        return rows

    order = sorted(range(m), key = lambda i: rows[i]['p_raw'])
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        p_adj = min(1.0, max(running_max, rows[idx]['p_raw'] * mult))
        running_max = p_adj

        alpha_step = alpha / mult
        t_holm = student_t_critical(alpha_step, rows[idx]['df'])
        half_holm = t_holm * rows[idx]['se_diff']
        rows[idx]['holm_rank'] = rank + 1
        rows[idx]['holm_multiplier'] = mult
        rows[idx]['p_holm'] = p_adj
        rows[idx]['holm_alpha'] = alpha_step
        rows[idx]['holm_ci_low'] = rows[idx]['mean_diff'] - half_holm
        rows[idx]['holm_ci_high'] = rows[idx]['mean_diff'] + half_holm
        rows[idx]['holm_significant'] = (p_adj < alpha)

    return rows

def summarize_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARM_ORDER}
    for row in runs:
        by_arm[row['arm']][row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'dim': ordered[0]['dim'],
            'block_stack': ordered[0]['block_stack'],
            'param_count': ordered[0]['param_count'],
            'train_tokens_total': ordered[0]['train_tokens_total'],
            'train_updates_total': ordered[0]['train_updates_total'],
            'metrics': {},
        }
        for name in metric_names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    pairs = (
        ('tmt0x3+swa', 'tmt0'),
        ('gdnx3+swa', 'gdn'),
        ('cmsx3+swa', 'cms'),
        ('cms', 'tmt0'),
        ('gdn', 'tmt0'),
        ('cms', 'gdn'),
    )
    key_metrics = (
        'p1_live_recall_choice',
        'p1_assoc_choice',
        'p1_multihop_choice',
        'p1_prose_bpb',
        'p2_cl_prior_choice',
        'cl_forgetting_choice',
        'p2_cl_new_choice',
        'p2_live_recall_choice',
        'p2_prose_bpb',
        'train_tokens_per_sec',
    )

    paired: dict[str, list[dict[str, Any]]] = {}
    for metric in key_metrics:
        family = []
        for arm_a, arm_b in pairs:
            vals_a = [by_arm[arm_a][s]['metrics'][metric] for s in seeds]
            vals_b = [by_arm[arm_b][s]['metrics'][metric] for s in seeds]
            summary = paired_t_summary(vals_a, vals_b)
            summary['comparison'] = f'{arm_a} - {arm_b}'
            summary['arm_a'] = arm_a
            summary['arm_b'] = arm_b
            summary['metric'] = metric
            family.append(summary)
        paired[metric] = holm_bonferroni(family)

    param_counts = {arm: arm_summaries[arm]['param_count'] for arm in ARM_ORDER}
    min_p, max_p = min(param_counts.values()), max(param_counts.values())
    return {
        'seeds': list(seeds),
        'param_counts': param_counts,
        'param_spread': (max_p - min_p) / float(min_p),
        'arms': arm_summaries,
        'paired_holm': paired,
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def _run_seed_worker(args: tuple[int, dict[str, dict[str, Any]], BenchmarkHyperparams]) -> list[dict[str, Any]]:
    seed, configs, hp = args
    datasets = build_seed_datasets(seed, hp)
    rows: list[dict[str, Any]] = []
    expected_tokens = None
    expected_updates = None
    for arm in ARM_ORDER:
        row = run_arm_seed(arm, configs[arm], seed, datasets, hp)
        if expected_tokens is None:
            expected_tokens = row['train_tokens_total']
            expected_updates = row['train_updates_total']
        else:
            validation.require(
                row['train_tokens_total'] == expected_tokens,
                f'token budget mismatch on seed {seed}: {arm}'
            )
            validation.require(
                row['train_updates_total'] == expected_updates,
                f'update budget mismatch on seed {seed}: {arm}'
            )
        rows.append(row)
        print(
            f"[seed={seed} arm={arm:10s}] p1_rec={row['metrics']['p1_live_recall_choice']*100:5.1f}% "
            f"(1h={row['metrics']['p1_assoc_choice']*100:5.1f}% 2h={row['metrics']['p1_multihop_choice']*100:5.1f}%) "
            f"bpb1={row['metrics']['p1_prose_bpb']:.3f} cl={row['metrics']['p1_cl_prior_choice']*100:4.0f}%->{row['metrics']['p2_cl_prior_choice']*100:4.0f}% "
            f"new={row['metrics']['p2_cl_new_choice']*100:4.0f}% ({row['metrics']['train_sec']:.1f}s)",
            flush = True,
        )
    return rows

def run_wave25_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: BenchmarkHyperparams = BenchmarkHyperparams(),
    workers: int = 1,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked_seeds = verify_seed_split(seeds, mode)
    dest = guard_output_path(Path(output_path), mode)
    validation.positive(workers, 'workers')

    total_updates = hp.phase1_updates + hp.phase2_updates
    lr_lower = max(1, int(total_updates * 0.70))
    lr_upper = max(lr_lower + 1, total_updates)
    configs = build_matched_stack_configs(
        base_dim = hp.base_dim,
        spread = hp.spread,
        loss = 'ceonly',
        lr = (lr_lower, lr_upper, hp.lr),
        gdn_heads = hp.gdn_heads,
        gdn_rank = hp.gdn_rank,
        cms_rank = hp.cms_rank,
        swa_window = hp.swa_window,
        swa_heads = hp.swa_heads,
        swa_head_dim = hp.swa_head_dim,
        max_spread = hp.max_param_spread,
    )

    runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    jobs = [(seed, configs, hp) for seed in checked_seeds]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for seed_rows in pool.map(_run_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_benchmark(runs, checked_seeds)
    payload = {
        'wave': 25,
        'issue': 'I#48/I#7',
        'mode': mode,
        'seeds': list(checked_seeds),
        'hyperparams': asdict(hp),
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summary,
        'runs': runs,
    }

    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload

def format_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} spread={payload['summary']['param_spread']*100:.2f}% wall={payload['wall_sec']:.1f}s",
        f"{'arm':12s} {'dim':>3s} {'params':>7s} {'p1_rec':>7s} {'1hop':>7s} {'2hop':>7s} {'bpb1':>6s} {'cl_p1':>6s} {'cl_p2':>6s} {'cl_new':>6s} {'p2_rec':>7s} {'tok/s':>7s}",
    ]
    for arm in ARM_ORDER:
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"{arm:12s} {info['dim']:3d} {info['param_count']:7d} "
            f"{m['p1_live_recall_choice']['mean']*100:6.2f}% "
            f"{m['p1_assoc_choice']['mean']*100:6.2f}% "
            f"{m['p1_multihop_choice']['mean']*100:6.2f}% "
            f"{m['p1_prose_bpb']['mean']:6.3f} "
            f"{m['p1_cl_prior_choice']['mean']*100:5.1f}% "
            f"{m['p2_cl_prior_choice']['mean']*100:5.1f}% "
            f"{m['p2_cl_new_choice']['mean']*100:5.1f}% "
            f"{m['p2_live_recall_choice']['mean']*100:6.2f}% "
            f"{m['train_tokens_per_sec']['mean']:7.1f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    defaults = BenchmarkHyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 25 I#48/I#7 Hybrid Recurrent-Attention Benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--base-dim', type = int, default = defaults.base_dim)
    parser.add_argument('--spread', type = int, default = defaults.spread)
    parser.add_argument('--swa-window', type = int, default = defaults.swa_window)
    parser.add_argument('--swa-heads', type = int, default = defaults.swa_heads)
    parser.add_argument('--swa-head-dim', type = int, default = defaults.swa_head_dim)
    parser.add_argument('--lr', type = float, default = defaults.lr)
    parser.add_argument('--phase1-updates', type = int, default = defaults.phase1_updates)
    parser.add_argument('--phase2-updates', type = int, default = defaults.phase2_updates)
    parser.add_argument('--batch-mult', type = int, default = defaults.batch_mult)
    parser.add_argument('--assoc-filler-len', type = int, default = defaults.assoc_filler_len)
    parser.add_argument('--multihop-filler-len', type = int, default = defaults.multihop_filler_len)
    parser.add_argument('--context-loss-weight', type = float, default = defaults.context_loss_weight)
    parser.add_argument('--eval-assoc-count', type = int, default = defaults.eval_assoc_count)
    parser.add_argument('--eval-multihop-count', type = int, default = defaults.eval_multihop_count)
    parser.add_argument('--workers', type = int, default = 1)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELD_OUT_SEEDS)
    if args.mode == 'held_out':
        # Held-out mode strictly uses frozen BenchmarkHyperparams defaults
        hp = defaults
    else:
        hp = BenchmarkHyperparams(
            base_dim = args.base_dim,
            spread = args.spread,
            swa_window = args.swa_window,
            swa_heads = args.swa_heads,
            swa_head_dim = args.swa_head_dim,
            lr = args.lr,
            phase1_updates = args.phase1_updates,
            phase2_updates = args.phase2_updates,
            batch_mult = args.batch_mult,
            assoc_filler_len = args.assoc_filler_len,
            multihop_filler_len = args.multihop_filler_len,
            context_loss_weight = args.context_loss_weight,
            eval_assoc_count = args.eval_assoc_count,
            eval_multihop_count = args.eval_multihop_count,
        )

    payload = run_wave25_benchmark(
        mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers,
    )
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
