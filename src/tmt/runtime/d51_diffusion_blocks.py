from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import tmt.runtime.benchmark as benchmark
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.blocks import BLOCKS, Config
from tmt.model.hybrid import (
    CausalSWABlock,
    build_stack_model,
    estimate_stack_params,
)
from tmt.model.model import Model
from tmt.model.modern_blocks import ContinuumMemoryBlock, GatedDeltaNetBlock
from tmt.model.blocks import TMT0Block

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (26101, 26112, 26123, 26134, 26145)

D51_ARCH_ORDER: tuple[str, ...] = (
    'tmt0',
    'gdn',
    'tmt0x3+swa',
    'swax4',
)

D51_ARCH_STACKS: dict[str, tuple[str, ...]] = {
    'tmt0': ('tmt0', 'tmt0', 'tmt0', 'tmt0'),
    'gdn': ('gdn', 'gdn', 'gdn', 'gdn'),
    'tmt0x3+swa': ('tmt0', 'tmt0', 'tmt0', 'swa'),
    'swax4': ('swa', 'swa', 'swa', 'swa'),
}

D51_REGIME_ORDER: tuple[str, ...] = (
    'e2e_bptt',
    'diffusion_blocks_k2',
    'greedy_local_ce_k2',
    'diloco_int8',
)

@dataclass(frozen = True)
class D51Hyperparams:
    base_dim: int = 56
    spread: int = 16
    gdn_heads: int = 2
    gdn_rank: int = 4
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    max_param_spread: float = 0.03
    lr: float = 5e-3
    updates: int = 160
    batch_mult: int = 2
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
    # DiffusionBlocks (K=2) bridge hyperparameters
    diff_bridge_weight: float = 1.0
    diff_local_ce_weight: float = 0.25
    diff_noise_min: float = 0.05
    diff_noise_max: float = 0.95
    # DiLoCo int8 hyperparameters
    diloco_inner_steps: int = 10
    diloco_outer_lr: float = 0.8
    diloco_outer_momentum: float = 0.5

# ---------------------------------------------------------------------------
# Guards & Lock
# ---------------------------------------------------------------------------

def verify_d51_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(DEV_SEEDS)
    held_set = set(HELDOUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == HELDOUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked

def acquire_heldout_lock(lock_path: Path) -> Path:
    """Create an exclusive O_EXCL lock file for single-attempt held-out execution."""

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents = True, exist_ok = True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt held-out lock already exists at {lock_path}'
        ) from exc
    try:
        payload = json.dumps({'pid': os.getpid(), 'created_at': time.time()}) + '\n'
        os.write(fd, payload.encode('utf-8'))
    finally:
        os.close(fd)
    return lock_path

# ---------------------------------------------------------------------------
# Parameter-Matched 4-Layer Stacks (<= 3% spread)
# ---------------------------------------------------------------------------

def build_d51_stack_configs(hp: D51Hyperparams | None = None) -> dict[str, Config]:
    """Build parameter-matched 4-layer configs for tmt0, gdn, tmt0x3+swa, and swax4."""

    if hp is None:
        hp = D51Hyperparams()

    lr_tuple = (1, max(2, hp.updates), hp.lr)
    ref_cfg: Config = {
        'dim': hp.base_dim,
        'layers': 4,
        'spread': hp.spread,
        'block': 'tmt0',
        'block_stack': D51_ARCH_STACKS['tmt0'],
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr_tuple,
    }
    target_params = estimate_stack_params(ref_cfg, vocab = 257)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}

    for arch in D51_ARCH_ORDER:
        stack = D51_ARCH_STACKS[arch]
        best_cfg: Config | None = None
        best_count = 0
        best_err = float('inf')

        low = max(8, hp.base_dim - 32)
        high = hp.base_dim + 24
        for candidate_dim in range(low, high + 1):
            cfg: Config = {
                'dim': candidate_dim,
                'layers': len(stack),
                'spread': hp.spread,
                'block': stack[0],
                'block_stack': stack,
                'loss': 'ceonly',
                'temp': 0.75,
                'lr': lr_tuple,
            }
            if 'gdn' in stack:
                cfg['heads'] = hp.gdn_heads
                cfg['rank'] = hp.gdn_rank
            if 'swa' in stack:
                cfg['swa_window'] = hp.swa_window
                cfg['swa_heads'] = hp.swa_heads
                cfg['swa_head_dim'] = hp.swa_head_dim

            count = estimate_stack_params(cfg, vocab = 257)
            err = abs(count - target_params)
            if err < best_err:
                best_err = err
                best_cfg = cfg
                best_count = count

        assert best_cfg is not None
        configs[arch] = best_cfg
        counts[arch] = best_count

    min_p, max_p = min(counts.values()), max(counts.values())
    spread_ratio = (max_p - min_p) / float(min_p)
    validation.require(
        spread_ratio <= hp.max_param_spread,
        f'parameter spread {spread_ratio:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
    )
    return configs

# ---------------------------------------------------------------------------
# Staged Causal Forward (supports K=2 stop_gradient decoupling)
# ---------------------------------------------------------------------------

def _forward_block_batched(
    block: Any,
    x: mx.array,
    enc: mx.array,
    causal_mask: mx.array,
    dist: mx.array,
    nonneg_dist: mx.array,
) -> mx.array:
    bsz, seq_len = int(x.shape[0]), int(x.shape[1])

    if isinstance(block, TMT0Block):
        decay = mx.sigmoid(block.decay)
        log_d = mx.log(mx.maximum(decay, 1e-12))
        kernel = mx.where(
            causal_mask[:, :, None],
            mx.exp(nonneg_dist[:, :, None] * log_d[None, None, :]),
            mx.array(0.0, dtype = enc.dtype),
        )
        all_states = mx.transpose(
            mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(enc, (2, 1, 0))),
            (2, 1, 0),
        )
        return x + block.silu(block.weights(block.norm(all_states)))

    if isinstance(block, GatedDeltaNetBlock):
        heads, rank, _ = block.memory.shape
        hidden = block.norm(enc)
        q_all = i48._unit_batched(block.q_proj(hidden).reshape((bsz, seq_len, heads, rank)))
        k_all = i48._unit_batched(block.k_proj(hidden).reshape((bsz, seq_len, heads, rank)))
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
        return pred + block.silu(block.ffn(block.ffn_norm(pred)))

    if isinstance(block, CausalSWABlock):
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
        return pred + block.silu(block.ffn(block.ffn_norm(pred)))

    raise validation.ValidationError(f'unsupported block type: {type(block).__name__}')

def forward_stage1_batched(
    model: Model,
    token_ids: mx.array,
    *,
    split_idx: int = 2,
) -> tuple[mx.array, mx.array]:
    """Run Stage 1 (`encoder` + `blocks[:split_idx]`) -> `(enc, h1)`."""

    validation.require(0 < split_idx < len(model.blocks), 'split_idx must partition blocks into 2 non-empty stages')
    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)

    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(enc.dtype)

    x = enc
    for block in model.blocks[:split_idx]:
        x = _forward_block_batched(block, x, enc, causal_mask, dist, nonneg_dist)
    return enc, x

def forward_stage2_batched(
    model: Model,
    h1: mx.array,
    enc: mx.array,
    *,
    split_idx: int = 2,
) -> tuple[mx.array, mx.array]:
    """Run Stage 2 (`blocks[split_idx:]` + `decoder`) -> `(h2, logits)`."""

    seq_len = int(h1.shape[1])
    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(enc.dtype)

    x2 = h1
    for block in model.blocks[split_idx:]:
        x2 = _forward_block_batched(block, x2, enc, causal_mask, dist, nonneg_dist)
    return x2, model.decoder.decode(x2)

def forward_staged_batched(
    model: Model,
    token_ids: mx.array,
    *,
    split_idx: int = 2,
    detach_stage1: bool = False,
) -> dict[str, mx.array]:
    """Run 4-layer model in two stages with optional strict `stop_gradient` boundary."""

    enc, h1 = forward_stage1_batched(model, token_ids, split_idx = split_idx)
    if detach_stage1:
        x_in = mx.stop_gradient(h1)
        enc_in = mx.stop_gradient(enc)
    else:
        x_in = h1
        enc_in = enc
    h2, logits = forward_stage2_batched(model, x_in, enc_in, split_idx = split_idx)
    return {'enc': enc, 'h1': h1, 'h2': h2, 'logits': logits}

# ---------------------------------------------------------------------------
# Auxiliary Heads: DiffusionBlocks Bridge & Greedy Local CE
# ---------------------------------------------------------------------------

class DiffusionBridgeHead(nn.Module):
    """Noise/score-conditioned blockwise bridge head (arXiv:2506.14202)."""

    def __init__(self, dim: int, time_dim: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.time_dim = time_dim
        self.cond_norm = nn.LayerNorm(dim)
        self.noisy_norm = nn.LayerNorm(dim)
        self.cond_proj = nn.Linear(dim, dim, bias = False)
        self.noisy_proj = nn.Linear(dim, dim, bias = False)
        self.time_proj = nn.Linear(time_dim, dim, bias = True)
        self.out_proj = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    def _timestep_emb(self, tau: mx.array) -> mx.array:
        half = self.time_dim // 2
        freqs = mx.exp(
            -math.log(1000.0) * mx.arange(half, dtype = mx.float32) / max(half - 1, 1)
        )
        args = tau[:, None] * freqs[None, :]
        return mx.concatenate([mx.sin(args), mx.cos(args)], axis = -1)

    def __call__(self, h_cond: mx.array, z_tau: mx.array, tau: mx.array) -> mx.array:
        # h_cond: (B, T, D), z_tau: (B, T, D), tau: (B,)
        t_emb = self.time_proj(self._timestep_emb(tau))[:, None, :]
        hidden = self.silu(
            self.cond_proj(self.cond_norm(h_cond))
            + self.noisy_proj(self.noisy_norm(z_tau))
            + t_emb
        )
        return self.out_proj(hidden)

class LocalCEHead(nn.Module):
    """Stage-local cross-entropy decoder for greedy_local_ce_k2 control."""

    def __init__(self, dim: int, vocab: int = 257) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.decode = nn.Linear(dim, vocab)

    def __call__(self, h: mx.array) -> mx.array:
        return self.decode(self.norm(h))

def _weighted_ce(logits: mx.array, tgt_ids: mx.array, weights: mx.array) -> mx.array:
    bsz, seq_len = int(tgt_ids.shape[0]), int(tgt_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    lse = mx.logsumexp(logits, axis = -1)
    picked = logits[b_idx, t_idx, tgt_ids]
    nll = lse - picked
    return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

def _diffusion_bridge_loss(
    bridge: DiffusionBridgeHead,
    h_cond: mx.array,
    target_clean: mx.array,
    weights: mx.array,
    tau: mx.array,
    eps: mx.array,
) -> mx.array:
    """Noise-conditioned score/x0 denoising bridge objective with zero cross-stage grad."""

    target_sg = mx.stop_gradient(target_clean)
    alpha = mx.cos(tau * (math.pi * 0.5)) ** 2
    sigma = mx.sqrt(mx.maximum(1.0 - alpha, 1e-6))
    sqrt_alpha = mx.sqrt(mx.maximum(alpha, 1e-6))

    z_tau = sqrt_alpha[:, None, None] * target_sg + sigma[:, None, None] * eps
    pred_x0 = bridge(h_cond, z_tau, tau)
    sq_err = mx.mean((pred_x0 - target_sg) ** 2, axis = -1)
    # SNR-balanced weighting (min-SNR-like bounded weight)
    snr_weight = alpha / mx.maximum(1.0 - alpha, 0.05)
    loss_weight = mx.minimum(snr_weight, 5.0)[:, None] * weights
    return mx.sum(sq_err * loss_weight) / mx.maximum(mx.sum(weights), 1e-8)

# ---------------------------------------------------------------------------
# DiLoCo int8 Quantization & 2-Peer Sync
# ---------------------------------------------------------------------------

def quantize_int8_delta(delta: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric per-tensor int8 quantization of a parameter delta."""

    max_abs = mx.max(mx.abs(delta))
    scale = mx.maximum(max_abs / 127.0, mx.array(1e-12, dtype = mx.float32))
    q = mx.clip(mx.round(delta / scale), -127.0, 127.0).astype(mx.int8)
    return q, scale.astype(mx.float32)

def dequantize_int8_delta(q: mx.array, scale: mx.array) -> mx.array:
    return q.astype(mx.float32) * scale

def int8_delta_comm_bytes(params_tree: Any) -> tuple[int, int]:
    """Return `(payload_bytes, num_tensors)` for one peer's int8 delta + fp32 scales."""

    flat = util.tree_flatten(params_tree)
    num_params = sum(int(arr.size) for _, arr in flat)
    num_tensors = len(flat)
    return num_params + num_tensors * 4, num_tensors

# ---------------------------------------------------------------------------
# Dataset & Training Loops
# ---------------------------------------------------------------------------

def build_d51_datasets(seed: int, hp: D51Hyperparams) -> dict[str, Any]:
    """Build deterministic Phase-1 style datasets (1-hop, 2-hop, prose) per seed."""

    i48_hp = i48.BenchmarkHyperparams(
        base_dim = hp.base_dim,
        spread = hp.spread,
        gdn_heads = hp.gdn_heads,
        gdn_rank = hp.gdn_rank,
        swa_window = hp.swa_window,
        swa_heads = hp.swa_heads,
        swa_head_dim = hp.swa_head_dim,
        lr = hp.lr,
        phase1_updates = hp.updates,
        phase2_updates = 1,
        batch_mult = hp.batch_mult,
        assoc_pairs = hp.assoc_pairs,
        assoc_filler_len = hp.assoc_filler_len,
        assoc_train_queries = hp.assoc_train_queries,
        multihop_chains = hp.multihop_chains,
        multihop_filler_len = hp.multihop_filler_len,
        multihop_train_queries = hp.multihop_train_queries,
        context_loss_weight = hp.context_loss_weight,
        grad_clip = hp.grad_clip,
        eval_assoc_count = hp.eval_assoc_count,
        eval_multihop_count = hp.eval_multihop_count,
        eval_prose_docs = hp.eval_prose_docs,
    )
    return i48.build_seed_datasets(seed, i48_hp)

def _split_stage_params(model: Model, split_idx: int = 2) -> tuple[dict[str, Any], dict[str, Any]]:
    params = model.trainable_parameters()
    stage1 = {
        'encoder': params['encoder'],
        'blocks': params['blocks'][:split_idx],
    }
    stage2 = {
        'blocks': params['blocks'][split_idx:],
        'decoder': params['decoder'],
    }
    return stage1, stage2

def _merge_stage_params(stage1: dict[str, Any], stage2: dict[str, Any]) -> dict[str, Any]:
    return {
        'encoder': stage1['encoder'],
        'blocks': list(stage1['blocks']) + list(stage2['blocks']),
        'decoder': stage2['decoder'],
    }

def _run_e2e_bptt(
    model: Model,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: D51Hyperparams,
) -> dict[str, Any]:
    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    dim = int(model.config['dim'])

    t0 = time.perf_counter()
    for batch in batches:
        max_bsz = max(max_bsz, len(batch))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))
        loss_val, toks = i48.bptt_batch_update(model, batch, grad_clip = hp.grad_clip)
        total_tokens += toks
        last_loss = loss_val
    elapsed = max(time.perf_counter() - t0, 1e-9)

    # Inter-stage communication: forward h1 (+ enc) and backward dh1 (+ denc) across split_idx=2
    comm_bytes = 2 * total_tokens * dim * 4
    act_mem_proxy = 4 * max_bsz * max_seq_len * dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'final_loss': last_loss,
        'comm_bytes': comm_bytes,
        'act_mem_proxy_bytes': act_mem_proxy,
    }

def _run_decoupled_k2(
    model: Model,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: D51Hyperparams,
    regime: Literal['diffusion_blocks_k2', 'greedy_local_ce_k2'],
    seed: int,
) -> dict[str, Any]:
    dim = int(model.config['dim'])
    split_idx = 2
    lr_fn = model.optimizer.lr

    if regime == 'diffusion_blocks_k2':
        bridge1 = DiffusionBridgeHead(dim)
        bridge2 = DiffusionBridgeHead(dim)
        aux_head1: Any = bridge1
        aux_head2: Any = bridge2
        local_ce1 = LocalCEHead(dim, vocab = model.aux['vocab'])
    else:
        local_ce1 = LocalCEHead(dim, vocab = model.aux['vocab'])
        aux_head1 = local_ce1
        aux_head2 = None

    opt1 = opt.AdamW(learning_rate = lr_fn)
    opt2 = opt.AdamW(learning_rate = lr_fn)

    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    mx.random.seed(seed + 9001)

    t0 = time.perf_counter()
    for batch in batches:
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        max_bsz = max(max_bsz, bsz)
        max_seq_len = max(max_seq_len, seq_len)
        total_tokens += toks

        stage1_params, stage2_params = _split_stage_params(model, split_idx = split_idx)
        bundle1: dict[str, Any] = {'model1': stage1_params, 'aux1': aux_head1.trainable_parameters()}
        bundle2: dict[str, Any] = {'model2': stage2_params}
        if regime == 'diffusion_blocks_k2':
            bundle1['local_ce1'] = local_ce1.trainable_parameters()
            bundle2['aux2'] = aux_head2.trainable_parameters()
            tau1 = mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,))
            tau2 = mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,))
            eps1 = mx.random.normal((bsz, seq_len, dim))
            eps2 = mx.random.normal((bsz, seq_len, dim))
            tgt_emb_sg = mx.stop_gradient(model.encoder.embed(tgt_ids))

        def loss1_fn(b1):
            m1 = b1['model1']
            _, s2 = _split_stage_params(model, split_idx = split_idx)
            model.update(_merge_stage_params(m1, s2))
            aux_head1.update(b1['aux1'])
            enc, h1 = forward_stage1_batched(model, in_ids, split_idx = split_idx)
            if regime == 'diffusion_blocks_k2':
                local_ce1.update(b1['local_ce1'])
                l_bridge = _diffusion_bridge_loss(aux_head1, h1, tgt_emb_sg, weights, tau1, eps1)
                l_ce1 = _weighted_ce(local_ce1(h1), tgt_ids, weights)
                return hp.diff_bridge_weight * l_bridge + hp.diff_local_ce_weight * l_ce1
            logits1 = aux_head1(h1)
            return _weighted_ce(logits1, tgt_ids, weights)

        l1, g1 = mx.value_and_grad(loss1_fn)(bundle1)
        # Recompute detached stage-1 output for stage 2 (zero cross-stage grad)
        model.update(_merge_stage_params(bundle1['model1'], stage2_params))
        enc_s1, h1_s1 = forward_stage1_batched(model, in_ids, split_idx = split_idx)
        h1_sg = mx.stop_gradient(h1_s1)
        enc_sg = mx.stop_gradient(enc_s1)

        def loss2_fn(b2):
            m2 = b2['model2']
            s1, _ = _split_stage_params(model, split_idx = split_idx)
            model.update(_merge_stage_params(s1, m2))
            h2, logits2 = forward_stage2_batched(model, h1_sg, enc_sg, split_idx = split_idx)
            l_ce2 = _weighted_ce(logits2, tgt_ids, weights)
            if regime == 'diffusion_blocks_k2':
                aux_head2.update(b2['aux2'])
                l_bridge2 = _diffusion_bridge_loss(aux_head2, h2, tgt_emb_sg, weights, tau2, eps2)
                return l_ce2 + 0.5 * hp.diff_bridge_weight * l_bridge2
            return l_ce2

        l2, g2 = mx.value_and_grad(loss2_fn)(bundle2)

        g1 = i48._clip_grads(g1, hp.grad_clip)
        g2 = i48._clip_grads(g2, hp.grad_clip)

        new_b1 = opt1.apply_gradients(g1, bundle1)
        new_b2 = opt2.apply_gradients(g2, bundle2)

        model.update(_merge_stage_params(new_b1['model1'], new_b2['model2']))
        aux_head1.update(new_b1['aux1'])
        if regime == 'diffusion_blocks_k2':
            local_ce1.update(new_b1['local_ce1'])
            aux_head2.update(new_b2['aux2'])

        mx.eval(model.parameters(), opt1.state, opt2.state, l1, l2)
        last_loss = float(l2.item())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    # Forward-only activation h1 across stage boundary (0 backward gradient bytes)
    comm_bytes = total_tokens * dim * 4
    # Only K/2 = 2 layers active in backward graph at a time
    act_mem_proxy = 2 * max_bsz * max_seq_len * dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'final_loss': last_loss,
        'comm_bytes': comm_bytes,
        'act_mem_proxy_bytes': act_mem_proxy,
    }

def _run_diloco_int8(
    model: Model,
    config: Config,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: D51Hyperparams,
    seed: int,
) -> dict[str, Any]:
    """2-peer DiLoCo with H inner AdamW steps and quantized int8 outer delta sync."""

    peer0 = model
    peer1 = build_stack_model(config, model_seed = seed)
    peer1.update(util.tree_map(lambda x: mx.array(x), peer0.trainable_parameters()))
    mx.eval(peer1.parameters())

    outer_params = util.tree_map(lambda x: mx.array(x), peer0.trainable_parameters())
    outer_vel = util.tree_map(lambda x: mx.zeros_like(x), outer_params)

    dim = int(config['dim'])
    h_steps = max(1, int(hp.diloco_inner_steps))
    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    num_syncs = 0

    peer_bytes_per_sync, _ = int8_delta_comm_bytes(outer_params)

    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        # Split batch across the 2 peers (each peer processes half the batch per step)
        mid = max(1, len(batch) // 2)
        b0 = batch[:mid]
        b1 = batch[mid:] if len(batch) > mid else batch[:mid]

        max_bsz = max(max_bsz, len(b0), len(b1))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))

        l0, t0_tok = i48.bptt_batch_update(peer0, b0, grad_clip = hp.grad_clip)
        l1, t1_tok = i48.bptt_batch_update(peer1, b1, grad_clip = hp.grad_clip)
        total_tokens += t0_tok + t1_tok
        last_loss = 0.5 * (l0 + l1)

        is_sync = ((step_idx + 1) % h_steps == 0) or (step_idx + 1 == len(batches))
        if is_sync:
            p0_params = peer0.trainable_parameters()
            p1_params = peer1.trainable_parameters()

            d0 = util.tree_map(lambda p, o: p - o, p0_params, outer_params)
            d1 = util.tree_map(lambda p, o: p - o, p1_params, outer_params)

            # Quantize to int8, dequantize, average
            q0 = util.tree_map(lambda d: quantize_int8_delta(d), d0, is_leaf = lambda x: isinstance(x, mx.array))
            q1 = util.tree_map(lambda d: quantize_int8_delta(d), d1, is_leaf = lambda x: isinstance(x, mx.array))

            dq0 = util.tree_map(lambda qs: dequantize_int8_delta(qs[0], qs[1]), q0, is_leaf = lambda x: isinstance(x, tuple))
            dq1 = util.tree_map(lambda qs: dequantize_int8_delta(qs[0], qs[1]), q1, is_leaf = lambda x: isinstance(x, tuple))

            avg_delta = util.tree_map(lambda a, b: 0.5 * (a + b), dq0, dq1)

            # Outer momentum SGD step (EMA velocity keeps gain bounded by outer_lr)
            outer_vel = util.tree_map(
                lambda v, d: hp.diloco_outer_momentum * v + (1.0 - hp.diloco_outer_momentum) * d,
                outer_vel,
                avg_delta,
            )
            outer_params = util.tree_map(
                lambda o, v: o + hp.diloco_outer_lr * v,
                outer_params,
                outer_vel,
            )

            peer0.update(util.tree_map(lambda x: mx.array(x), outer_params))
            peer1.update(util.tree_map(lambda x: mx.array(x), outer_params))
            mx.eval(peer0.parameters(), peer1.parameters(), outer_params, outer_vel)
            num_syncs += 1

    elapsed = max(time.perf_counter() - t0, 1e-9)
    comm_bytes = num_syncs * 2 * peer_bytes_per_sync
    act_mem_proxy = 4 * max_bsz * max_seq_len * dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'final_loss': last_loss,
        'comm_bytes': comm_bytes,
        'act_mem_proxy_bytes': act_mem_proxy,
        'num_syncs': num_syncs,
    }

# ---------------------------------------------------------------------------
# Evaluation & Suite Runner
# ---------------------------------------------------------------------------

def run_d51_arm_seed(
    arch: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: D51Hyperparams,
) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    batches = datasets['phase1_batches']

    if regime == 'e2e_bptt':
        train_stats = _run_e2e_bptt(model, batches, hp)
    elif regime in ('diffusion_blocks_k2', 'greedy_local_ce_k2'):
        train_stats = _run_decoupled_k2(model, batches, hp, regime, seed)
    elif regime == 'diloco_int8':
        train_stats = _run_diloco_int8(model, config, batches, hp, seed)
    else:
        raise validation.ValidationError(f'unknown regime {regime!r}')

    assoc = i48.evaluate_assoc_probes(model, datasets['eval_assoc'])
    multihop = i48.evaluate_multihop_probes(model, datasets['eval_multihop'])
    prose = benchmark.bpb_score(model, datasets['eval_prose'])

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    train_tps = train_stats['train_tokens'] / max(train_stats['train_sec'], 1e-9)
    comm_bpt = train_stats['comm_bytes'] / max(train_stats['train_tokens'], 1)
    live_recall = 0.5 * (assoc['choice_acc'] + multihop['choice_acc'])

    return {
        'arm': f'{arch}__{regime}',
        'arch': arch,
        'regime': regime,
        'seed': seed,
        'dim': int(config['dim']),
        'block_stack': list(config['block_stack']),
        'param_count': model.count(),
        'train_tokens_total': train_stats['train_tokens'],
        'train_updates_total': train_stats['train_updates'],
        'metrics': {
            'prose_bpb': float(prose['full']['bpb']),
            'assoc_recall_acc': assoc['choice_acc'],
            'multihop_recall_acc': multihop['choice_acc'],
            'live_recall_acc': live_recall,
            'comm_bytes': float(train_stats['comm_bytes']),
            'comm_bytes_per_token': float(comm_bpt),
            'act_mem_proxy_kb': train_stats['act_mem_proxy_bytes'] / 1024.0,
            'peak_rss_mb': float(rss_mb),
            'train_tokens_per_sec': float(train_tps),
            'train_sec': float(train_stats['train_sec']),
            'final_loss': float(train_stats['final_loss']),
        },
    }

def summarize_d51_runs(runs: Sequence[dict[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for row in runs:
        by_arm.setdefault(row['arm'], {})[row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arch in D51_ARCH_ORDER:
        for regime in D51_REGIME_ORDER:
            arm = f'{arch}__{regime}'
            ordered = [by_arm[arm][s] for s in seeds]
            stats: dict[str, Any] = {
                'arch': arch,
                'regime': regime,
                'dim': ordered[0]['dim'],
                'block_stack': ordered[0]['block_stack'],
                'param_count': ordered[0]['param_count'],
                'metrics': {},
            }
            for name in metric_names:
                vals = [row['metrics'][name] for row in ordered]
                mean = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
                stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
            arm_summaries[arm] = stats

    # Holm-Bonferroni families:
    # 1) Within each architecture: diffusion_blocks_k2 vs e2e_bptt, diffusion_blocks_k2 vs greedy_local_ce_k2, diloco_int8 vs e2e_bptt
    # 2) Across architectures under diffusion_blocks_k2: non-transformers vs swax4
    key_metrics = ('prose_bpb', 'assoc_recall_acc', 'live_recall_acc', 'train_tokens_per_sec')
    paired_families: dict[str, dict[str, list[dict[str, Any]]]] = {
        'diffusion_vs_e2e': {},
        'diffusion_vs_greedy': {},
        'diloco_vs_e2e': {},
        'nontransformer_vs_swax4_diffusion': {},
    }

    if len(seeds) >= 2:
        for metric in key_metrics:
            fam_diff_e2e = []
            fam_diff_greedy = []
            fam_diloco_e2e = []
            for arch in D51_ARCH_ORDER:
                for fam, reg_a, reg_b in (
                    (fam_diff_e2e, 'diffusion_blocks_k2', 'e2e_bptt'),
                    (fam_diff_greedy, 'diffusion_blocks_k2', 'greedy_local_ce_k2'),
                    (fam_diloco_e2e, 'diloco_int8', 'e2e_bptt'),
                ):
                    va = [by_arm[f'{arch}__{reg_a}'][s]['metrics'][metric] for s in seeds]
                    vb = [by_arm[f'{arch}__{reg_b}'][s]['metrics'][metric] for s in seeds]
                    res = i48.paired_t_summary(va, vb)
                    res['comparison'] = f'{arch}: {reg_a} - {reg_b}'
                    res['arch'] = arch
                    res['metric'] = metric
                    fam.append(res)

            paired_families['diffusion_vs_e2e'][metric] = i48.holm_bonferroni(fam_diff_e2e)
            paired_families['diffusion_vs_greedy'][metric] = i48.holm_bonferroni(fam_diff_greedy)
            paired_families['diloco_vs_e2e'][metric] = i48.holm_bonferroni(fam_diloco_e2e)

            fam_cross = []
            for arch in ('tmt0', 'gdn', 'tmt0x3+swa'):
                va = [by_arm[f'{arch}__diffusion_blocks_k2'][s]['metrics'][metric] for s in seeds]
                vb = [by_arm['swax4__diffusion_blocks_k2'][s]['metrics'][metric] for s in seeds]
                res = i48.paired_t_summary(va, vb)
                res['comparison'] = f'{arch} - swax4 (diffusion_blocks_k2)'
                res['arch'] = arch
                res['metric'] = metric
                fam_cross.append(res)
            paired_families['nontransformer_vs_swax4_diffusion'][metric] = i48.holm_bonferroni(fam_cross)

    param_counts = {arch: arm_summaries[f'{arch}__e2e_bptt']['param_count'] for arch in D51_ARCH_ORDER}
    min_p, max_p = min(param_counts.values()), max(param_counts.values())
    return {
        'seeds': list(seeds),
        'param_counts': param_counts,
        'param_spread': (max_p - min_p) / float(min_p),
        'arms': arm_summaries,
        'paired_holm': paired_families,
    }

def _d51_seed_worker(args: tuple[int, dict[str, Any], D51Hyperparams]) -> list[dict[str, Any]]:
    seed, configs, hp = args
    datasets = build_d51_datasets(seed, hp)
    rows: list[dict[str, Any]] = []
    for arch in D51_ARCH_ORDER:
        for regime in D51_REGIME_ORDER:
            row = run_d51_arm_seed(arch, regime, configs[arch], seed, datasets, hp)
            rows.append(row)
            m = row['metrics']
            print(
                f"[seed={seed} {arch:10s} {regime:19s}] "
                f"bpb={m['prose_bpb']:.3f} assoc={m['assoc_recall_acc']*100:5.1f}% "
                f"live={m['live_recall_acc']*100:5.1f}% comm={m['comm_bytes_per_token']:.1f}B/tok "
                f"tps={m['train_tokens_per_sec']:.0f}",
                flush = True,
            )
    return rows

def run_d51_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    lock_path: Path | None = None,
    hp: D51Hyperparams | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    if hp is None:
        hp = D51Hyperparams()

    checked_seeds = verify_d51_seed_split(seeds, mode)
    output_path = i48.guard_output_path(output_path, mode)
    if mode == 'held_out':
        validation.require(lock_path is not None, 'held_out mode requires lock_path')
        acquire_heldout_lock(lock_path)  # type: ignore[arg-type]

    configs = build_d51_stack_configs(hp)
    t0 = time.perf_counter()
    worker_args = [(seed, configs, hp) for seed in checked_seeds]
    runs: list[dict[str, Any]] = []

    max_workers = max(1, min(int(workers), len(checked_seeds)))
    if max_workers == 1:
        for item in worker_args:
            runs.extend(_d51_seed_worker(item))
    else:
        mp_ctx = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(max_workers = max_workers, mp_context = mp_ctx) as pool:
            for chunk in pool.map(_d51_seed_worker, worker_args):
                runs.extend(chunk)

    wall_sec = time.perf_counter() - t0
    summary = summarize_d51_runs(runs, checked_seeds)
    payload = {
        'benchmark': 'w26_d51_diffusion_blocks_recurrent',
        'mode': mode,
        'hyperparams': asdict(hp),
        'wall_sec': wall_sec,
        'summary': summary,
        'runs': runs,
    }
    output_path.write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')
    return payload
