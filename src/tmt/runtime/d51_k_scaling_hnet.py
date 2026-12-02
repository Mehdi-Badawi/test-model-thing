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
from tmt.model.blocks import BLOCKS, Config, TMT0Block
from tmt.model.hybrid import (
    CausalSWABlock,
    build_stack_model,
    estimate_block_params,
    estimate_stack_params,
)
from tmt.model.model import Model
from tmt.model.modern_blocks import GatedDeltaNetBlock

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (26401, 26412, 26423, 26434, 26445)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w26_d51_k_hnet.lock')

K_ARCH_ORDER: tuple[str, ...] = (
    'tmt0',
    'gdn',
    'tmt0x5+swa',
    'swax6',
)

K_ARCH_STACKS: dict[str, tuple[str, ...]] = {
    'tmt0': ('tmt0', 'tmt0', 'tmt0', 'tmt0', 'tmt0', 'tmt0'),
    'gdn': ('gdn', 'gdn', 'gdn', 'gdn', 'gdn', 'gdn'),
    'tmt0x5+swa': ('tmt0', 'tmt0', 'tmt0', 'tmt0', 'tmt0', 'swa'),
    'swax6': ('swa', 'swa', 'swa', 'swa', 'swa', 'swa'),
}

K_REGIME_ORDER: tuple[str, ...] = (
    'e2e_k1',
    'diff_k2',
    'diff_k3',
    'diff_k4',
    'diff_k6',
    'local_ce_k3',
    'local_ce_k6',
)

K_PARTITIONS: dict[str, tuple[int, ...]] = {
    'e2e_k1': (6,),
    'diff_k2': (3, 3),
    'diff_k3': (2, 2, 2),
    'diff_k4': (2, 1, 1, 2),
    'diff_k6': (1, 1, 1, 1, 1, 1),
    'local_ce_k3': (2, 2, 2),
    'local_ce_k6': (1, 1, 1, 1, 1, 1),
}

HNET_MODE_ORDER: tuple[str, ...] = (
    'hnet_e2e',
    'hnet_env_adapter_k3',
    'hnet_latent_bridge_k3',
)

HNET_CORE_STACK: tuple[str, ...] = ('tmt0', 'tmt0', 'tmt0', 'tmt0', 'tmt0', 'swa')

@dataclass(frozen = True)
class KScalingHNetHyperparams:
    base_dim: int = 48
    hnet_base_dim: int = 48
    spread: int = 16
    gdn_heads: int = 2
    gdn_rank: int = 4
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    max_param_spread: float = 0.03
    lr: float = 8e-3
    updates: int = 120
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
    # DiffusionBlocks bridge hyperparameters (calibrated on DEV_SEEDS only)
    diff_bridge_weight: float = 0.5
    diff_local_ce_weight: float = 0.5
    diff_noise_min: float = 0.05
    diff_noise_max: float = 0.95

# ---------------------------------------------------------------------------
# Guards & Single-Attempt Lock
# ---------------------------------------------------------------------------

def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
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

def acquire_heldout_lock(lock_path: Path = DEFAULT_HELDOUT_LOCK) -> Path:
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

def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

def _count_trainable_params(module: nn.Module) -> int:
    return sum(int(arr.size) for _, arr in util.tree_flatten(module.trainable_parameters()))

# ---------------------------------------------------------------------------
# Part 1: Iso-Parameter 6-Layer Stack Configs
# ---------------------------------------------------------------------------

def build_k_scaling_stack_configs(hp: KScalingHNetHyperparams | None = None) -> dict[str, Config]:
    """Build parameter-matched 6-layer configs for tmt0, gdn, tmt0x5+swa, and swax6."""

    if hp is None:
        hp = KScalingHNetHyperparams()

    lr_tuple = (1, max(2, hp.updates), hp.lr)
    ref_cfg: Config = {
        'dim': hp.base_dim,
        'layers': 6,
        'spread': hp.spread,
        'block': 'tmt0',
        'block_stack': K_ARCH_STACKS['tmt0'],
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr_tuple,
    }
    target_params = estimate_stack_params(ref_cfg, vocab = 257)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}

    for arch in K_ARCH_ORDER:
        stack = K_ARCH_STACKS[arch]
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
        f'6-layer parameter spread {spread_ratio:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
    )
    return configs

# ---------------------------------------------------------------------------
# Batched Causal Forward for General K-Stage Partitions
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

def _causal_grid(seq_len: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array, mx.array]:
    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(dtype)
    return causal_mask, dist, nonneg_dist

def _partition_bounds(partition: tuple[int, ...], num_layers: int) -> list[tuple[int, int]]:
    validation.require(len(partition) >= 1, 'partition must be non-empty')
    validation.require(all(p > 0 for p in partition), f'partition sizes must be positive: {partition}')
    validation.require(
        sum(partition) == num_layers,
        f'partition {partition} sum ({sum(partition)}) != num_layers ({num_layers})',
    )
    bounds: list[tuple[int, int]] = []
    cur = 0
    for size in partition:
        bounds.append((cur, cur + size))
        cur += size
    return bounds

def forward_k_staged_batched(
    model: Model,
    token_ids: mx.array,
    partition: tuple[int, ...],
    *,
    detach_boundaries: bool = False,
) -> dict[str, Any]:
    """Run an L-layer Model partitioned into K stages with optional stop_gradient boundaries."""

    bounds = _partition_bounds(partition, len(model.blocks))
    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    causal_mask, dist, nonneg_dist = _causal_grid(seq_len, enc.dtype)

    x = enc
    stage_outputs: list[mx.array] = []
    for stage_idx, (start, end) in enumerate(bounds):
        if stage_idx > 0 and detach_boundaries:
            x = mx.stop_gradient(x)
            enc_in = mx.stop_gradient(enc)
        else:
            enc_in = enc
        for block in model.blocks[start:end]:
            x = _forward_block_batched(block, x, enc_in, causal_mask, dist, nonneg_dist)
        stage_outputs.append(x)

    logits = model.decoder.decode(stage_outputs[-1])
    return {
        'enc': enc,
        'stage_outputs': stage_outputs,
        'logits': logits,
    }

# ---------------------------------------------------------------------------
# Symmetric-I/O Validation & DiffusionBridge / LocalCE Auxiliary Heads
# ---------------------------------------------------------------------------

def validate_symmetric_stage_io(
    h_cond: mx.array,
    target_clean: mx.array,
    eps: mx.array | None = None,
) -> None:
    """Validate that DiffusionBlocks conditioning, target, and noise share identical (B, T, D) shape."""

    validation.require(
        h_cond.ndim == 3 and target_clean.ndim == 3,
        f'DiffusionBlocks requires 3D (B, T, D) stage tensors; got {h_cond.shape} and {target_clean.shape}',
    )
    validation.require(
        h_cond.shape == target_clean.shape,
        f'asymmetric stage I/O mismatch: h_cond {h_cond.shape} != target_clean {target_clean.shape} '
        f'(breaks symmetric DiffusionBlocks noise/weight sharing)',
    )
    if eps is not None:
        validation.require(
            eps.shape == target_clean.shape,
            f'symmetric noise shape mismatch: eps {eps.shape} != target_clean {target_clean.shape}',
        )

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
        validate_symmetric_stage_io(h_cond, z_tau)
        t_emb = self.time_proj(self._timestep_emb(tau))[:, None, :]
        hidden = self.silu(
            self.cond_proj(self.cond_norm(h_cond))
            + self.noisy_proj(self.noisy_norm(z_tau))
            + t_emb
        )
        return self.out_proj(hidden)

class LocalCEHead(nn.Module):
    """Stage-local cross-entropy decoder."""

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

def _diffusion_bridge_loss_and_mse(
    bridge: DiffusionBridgeHead,
    h_cond: mx.array,
    target_clean: mx.array,
    weights: mx.array,
    tau: mx.array,
    eps: mx.array,
) -> tuple[mx.array, mx.array]:
    """Noise-conditioned x0 denoising bridge objective returning `(weighted_loss, raw_mse)`.

    Standardizes `stop_gradient(target_clean)` to zero-mean unit-variance per token so that
    the cosine diffusion mixture `z_tau = sqrt(alpha) * z_0 + sigma * eps` stays variance-preserving
    across arbitrary stage depth and partition count `K`.
    """

    validate_symmetric_stage_io(h_cond, target_clean, eps)
    raw_sg = mx.stop_gradient(target_clean)
    mean = mx.mean(raw_sg, axis = -1, keepdims = True)
    var = mx.mean((raw_sg - mean) ** 2, axis = -1, keepdims = True)
    target_sg = (raw_sg - mean) / mx.sqrt(var + 1e-5)

    alpha = mx.cos(tau * (math.pi * 0.5)) ** 2
    sigma = mx.sqrt(mx.maximum(1.0 - alpha, 1e-6))
    sqrt_alpha = mx.sqrt(mx.maximum(alpha, 1e-6))

    z_tau = sqrt_alpha[:, None, None] * target_sg + sigma[:, None, None] * eps
    pred_x0 = bridge(h_cond, z_tau, tau)
    sq_err = mx.mean((pred_x0 - target_sg) ** 2, axis = -1)

    snr_weight = alpha / mx.maximum(1.0 - alpha, 0.05)
    loss_weight = mx.minimum(snr_weight, 5.0)[:, None] * weights
    w_denom = mx.maximum(mx.sum(weights), 1e-8)
    weighted_loss = mx.sum(sq_err * loss_weight) / w_denom
    raw_mse = mx.sum(sq_err * weights) / w_denom
    return weighted_loss, raw_mse

def _grad_sq_norm_mx(grads: Any) -> mx.array:
    flat = util.tree_flatten(grads)
    if not flat:
        return mx.array(0.0, dtype = mx.float32)
    acc = mx.sum(flat[0][1] * flat[0][1])
    for _, g in flat[1:]:
        acc = acc + mx.sum(g * g)
    return acc

def _variance_and_cv(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    mean = sum(values) / float(n)
    var = sum((v - mean) ** 2 for v in values) / float(n - 1)
    cv = math.sqrt(max(var, 0.0)) / max(abs(mean), 1e-12)
    return var, cv

# ---------------------------------------------------------------------------
# Part 1 Training Loops (E2E K=1 and Generalized Decoupled K Stages)
# ---------------------------------------------------------------------------

def _split_k_stage_params(model: Model, partition: tuple[int, ...]) -> list[dict[str, Any]]:
    bounds = _partition_bounds(partition, len(model.blocks))
    params = model.trainable_parameters()
    stages: list[dict[str, Any]] = []
    num_stages = len(bounds)
    for s, (start, end) in enumerate(bounds):
        entry: dict[str, Any] = {'blocks': params['blocks'][start:end]}
        if s == 0:
            entry['encoder'] = params['encoder']
        if s == num_stages - 1:
            entry['decoder'] = params['decoder']
        stages.append(entry)
    return stages

def _merge_k_stage_params(stages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    blocks: list[Any] = []
    for st in stages:
        blocks.extend(st['blocks'])
    return {
        'encoder': stages[0]['encoder'],
        'blocks': blocks,
        'decoder': stages[-1]['decoder'],
    }

def _run_e2e_k1(
    model: Model,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: KScalingHNetHyperparams,
) -> dict[str, Any]:
    dim = int(model.config['dim'])
    num_layers = len(model.blocks)
    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    grad_norms: list[float] = []

    t0 = time.perf_counter()
    for batch in batches:
        max_bsz = max(max_bsz, len(batch))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)

        def loss_fn(params: Any) -> mx.array:
            model.update(params)
            out = forward_k_staged_batched(model, in_ids, (num_layers,), detach_boundaries = False)
            return _weighted_ce(out['logits'], tgt_ids, weights)

        params = model.trainable_parameters()
        loss, grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        gnorm_sq = _grad_sq_norm_mx(grads)
        clipped = i48._clip_grads(grads, hp.grad_clip)
        model.optimizer.apply(model, clipped)
        mx.eval(loss, gnorm_sq)
        grad_norms.append(math.sqrt(max(float(gnorm_sq.item()), 0.0)))
        total_tokens += toks
        last_loss = float(loss.item())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = _variance_and_cv(grad_norms)
    act_mem_proxy = num_layers * max_bsz * max_seq_len * dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': 0.0,
        'bridge_mse_per_boundary': [],
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'act_mem_proxy_bytes': int(act_mem_proxy),
        'peak_rss_mb': _peak_rss_mb(),
    }

def _run_decoupled_k_stages(
    model: Model,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: KScalingHNetHyperparams,
    regime: str,
    seed: int,
) -> dict[str, Any]:
    partition = K_PARTITIONS[regime]
    num_stages = len(partition)
    bounds = _partition_bounds(partition, len(model.blocks))
    is_diff = regime.startswith('diff_')
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = _make_lr_schedule(hp)

    bridges: list[DiffusionBridgeHead | None] = []
    local_ces: list[LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]

    for s in range(num_stages):
        if s < num_stages - 1:
            bridges.append(DiffusionBridgeHead(dim) if is_diff else None)
            use_ce = (not is_diff) or (hp.diff_local_ce_weight > 0.0)
            local_ces.append(LocalCEHead(dim, vocab = vocab) if use_ce else None)
        else:
            bridges.append(None)
            local_ces.append(None)

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[] for _ in range(num_stages - 1)]

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        max_bsz = max(max_bsz, len(batch))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])

        # 1. Detached forward pass to obtain strict stop_gradient inputs & next-stage targets
        fwd = forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
        enc_sg = mx.stop_gradient(fwd['enc'])
        h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
        mx.eval(enc_sg, *h_sg)

        causal_mask, dist, nonneg_dist = _causal_grid(seq_len, enc_sg.dtype)
        stage_params = _split_k_stage_params(model, partition)
        new_stages: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        # 2. Independent per-stage local update (exact 0.0 cross-stage gradient)
        for s in range(num_stages):
            start, end = bounds[s]
            bridge_s = bridges[s]
            local_ce_s = local_ces[s]

            tau_s = (
                mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,))
                if (is_diff and s < num_stages - 1)
                else None
            )
            eps_s = (
                mx.random.normal((bsz, seq_len, dim))
                if (is_diff and s < num_stages - 1)
                else None
            )

            aux_params: dict[str, Any] = {}
            if bridge_s is not None:
                aux_params['bridge'] = bridge_s.trainable_parameters()
            if local_ce_s is not None:
                aux_params['local_ce'] = local_ce_s.trainable_parameters()

            bundle = {'stage': stage_params[s], 'aux': aux_params}

            def _stage_loss_fn(
                b_in: dict[str, Any],
                _s: int = s,
                _start: int = start,
                _end: int = end,
                _bridge: DiffusionBridgeHead | None = bridge_s,
                _local_ce: LocalCEHead | None = local_ce_s,
                _tau: mx.array | None = tau_s,
                _eps: mx.array | None = eps_s,
            ) -> mx.array:
                st = b_in['stage']
                if _s == 0:
                    model.encoder.update(st['encoder'])
                    enc_local = model.encoder.embed(in_ids)
                    x = enc_local
                else:
                    enc_local = enc_sg
                    x = h_sg[_s - 1]

                for offset, blk_p in enumerate(st['blocks']):
                    blk = model.blocks[_start + offset]
                    blk.update(blk_p)
                    x = _forward_block_batched(blk, x, enc_local, causal_mask, dist, nonneg_dist)

                if _s == num_stages - 1:
                    model.decoder.update(st['decoder'])
                    logits = model.decoder.decode(x)
                    return _weighted_ce(logits, tgt_ids, weights)

                if is_diff:
                    assert _bridge is not None and _tau is not None and _eps is not None
                    _bridge.update(b_in['aux']['bridge'])
                    b_loss, _ = _diffusion_bridge_loss_and_mse(
                        _bridge, x, h_sg[_s + 1], weights, _tau, _eps
                    )
                    total = hp.diff_bridge_weight * b_loss
                    if _local_ce is not None and hp.diff_local_ce_weight > 0.0:
                        _local_ce.update(b_in['aux']['local_ce'])
                        total = total + hp.diff_local_ce_weight * _weighted_ce(_local_ce(x), tgt_ids, weights)
                    return total

                assert _local_ce is not None
                _local_ce.update(b_in['aux']['local_ce'])
                return _weighted_ce(_local_ce(x), tgt_ids, weights)

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + _grad_sq_norm_mx(grads_s['stage'])

            if is_diff and s < num_stages - 1 and bridge_s is not None and step_idx >= tail_start:
                assert tau_s is not None and eps_s is not None
                _, raw_mse = _diffusion_bridge_loss_and_mse(
                    bridge_s, h_sg[s], h_sg[s + 1], weights, tau_s, eps_s
                )
                step_raw_mses.append((s, raw_mse))

            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            updated_bundle = stage_opts[s].apply_gradients(clipped_s, bundle)
            new_stages.append(updated_bundle['stage'])
            if bridge_s is not None:
                bridge_s.update(updated_bundle['aux']['bridge'])
            if local_ce_s is not None:
                local_ce_s.update(updated_bundle['aux']['local_ce'])
            if s == num_stages - 1:
                last_loss_mx = loss_s

        model.update(_merge_k_stage_params(new_stages))
        mx.eval(
            step_grad_sq_mx,
            last_loss_mx,
            *[m for _, m in step_raw_mses],
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[b.trainable_parameters() for b in bridges if b is not None],
            *[c.trainable_parameters() for c in local_ces if c is not None],
        )
        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        for s_idx, m_val in step_raw_mses:
            boundary_mse_hist[s_idx].append(float(m_val.item()))
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = _variance_and_cv(grad_norms)

    # Report mean bridge MSE over final 25% of training updates
    per_boundary_mse: list[float] = []
    if is_diff:
        for hist in boundary_mse_hist:
            per_boundary_mse.append(sum(hist) / max(len(hist), 1))
        mean_bridge_mse = sum(per_boundary_mse) / max(len(per_boundary_mse), 1)
    else:
        mean_bridge_mse = 0.0

    # Peak live activation memory per backward stage scales with max(partition)
    act_mem_proxy = max(partition) * max_bsz * max_seq_len * dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': mean_bridge_mse,
        'bridge_mse_per_boundary': per_boundary_mse,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'act_mem_proxy_bytes': int(act_mem_proxy),
        'peak_rss_mb': _peak_rss_mb(),
    }

# ---------------------------------------------------------------------------
# Part 2: Strictly Causal H-Net Downsampling/Upsampling & 3 Training Modes
# ---------------------------------------------------------------------------

class CausalStridedDownsample(nn.Module):
    """Strictly causal stride-2 chunking `(B, T, D) -> (B, ceil(T/2), D)`.

    Chunk `c` aggregates token pair `(2c, 2c+1)` so it depends ONLY on tokens `<= 2c+1`.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(2 * dim)
        self.proj = nn.Linear(2 * dim, dim, bias = False)
        self.gate = nn.Linear(2 * dim, dim, bias = True)
        self.silu = nn.SiLU()

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seq_len, dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if seq_len % 2 == 1:
            x_pad = mx.concatenate([x, mx.zeros((bsz, 1, dim), dtype = x.dtype)], axis = 1)
        else:
            x_pad = x
        even = x_pad[:, 0::2, :]
        odd = x_pad[:, 1::2, :]
        paired = mx.concatenate([even, odd], axis = -1)
        normed = self.norm(paired)
        g = mx.sigmoid(self.gate(normed))
        return g * self.silu(self.proj(normed)) + (1.0 - g) * 0.5 * (even + odd)

class CausalStridedUpsample(nn.Module):
    """Strictly causal stride-2 dechunking `(B, T_c, D) -> (B, T, D)`.

    To preserve exact `0.0` future-token leakage:
    - Even token `2c` receives chunk `c - 1` (depends only on tokens `<= 2c - 1`).
    - Odd token `2c + 1` receives chunk `c` (depends only on tokens `<= 2c + 1`).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.up_even = nn.Linear(dim, dim, bias = False)
        self.up_odd = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()

    def __call__(self, u: mx.array, target_len: int) -> mx.array:
        bsz, tc, dim = int(u.shape[0]), int(u.shape[1]), int(u.shape[2])
        u_norm = self.norm(u)
        zero_first = mx.zeros((bsz, 1, dim), dtype = u.dtype)
        u_prev = mx.concatenate([zero_first, u_norm[:, :-1, :]], axis = 1)

        even_out = self.silu(self.up_even(u_prev))
        odd_out = self.silu(self.up_odd(u_norm))

        # Interleave even and odd along time: (B, T_c, 2, D) -> (B, 2*T_c, D)
        stacked = mx.stack([even_out, odd_out], axis = 2).reshape((bsz, tc * 2, dim))
        return stacked[:, :target_len, :]

def _build_core_block(kind: str, cfg: Config, aux: Config) -> Any:
    return BLOCKS[kind](cfg, aux)

class HNetModel(nn.Module):
    """Causal H-Net supporting E2E, Symmetric-Boundary Envelope Adapter, and Latent-Space Bridge."""

    def __init__(
        self,
        mode: Literal['hnet_e2e', 'hnet_env_adapter_k3', 'hnet_latent_bridge_k3'],
        dim: int,
        *,
        hp: KScalingHNetHyperparams,
        vocab: int = 257,
    ) -> None:
        super().__init__()
        validation.require(mode in HNET_MODE_ORDER, f'unknown hnet mode {mode!r}')
        self.mode = mode
        self.dim = dim
        self.vocab = vocab

        aux: Config = {'vocab': vocab, 'seed': 0}
        blk_cfg: Config = {
            'dim': dim,
            'layers': 6,
            'spread': hp.spread,
            'block': 'tmt0',
            'swa_window': max(16, hp.swa_window // 2),
            'swa_heads': hp.swa_heads,
            'swa_head_dim': hp.swa_head_dim,
            'loss': 'ceonly',
            'temp': 0.75,
            'lr': (1, max(2, hp.updates), hp.lr),
        }

        self.embed = nn.Embedding(vocab, dim)
        self.byte_enc = TMT0Block(blk_cfg, aux)
        self.byte_dec = TMT0Block(blk_cfg, aux)
        self.decoder = nn.Linear(dim, vocab)

        if mode == 'hnet_env_adapter_k3':
            # 3 symmetric-boundary envelope stages: each wraps T -> T/2 -> T
            self.stage_downs = [CausalStridedDownsample(dim) for _ in range(3)]
            self.stage_ups = [CausalStridedUpsample(dim) for _ in range(3)]
            self.core_blocks = [_build_core_block(k, blk_cfg, aux) for k in HNET_CORE_STACK]
        else:
            # Shared outer T -> T/2 -> T around 6 compressed core blocks
            self.down = CausalStridedDownsample(dim)
            self.up = CausalStridedUpsample(dim)
            self.core_blocks = [_build_core_block(k, blk_cfg, aux) for k in HNET_CORE_STACK]

    def forward_stages(
        self,
        token_ids: mx.array,
        *,
        detach_boundaries: bool = False,
    ) -> dict[str, Any]:
        seq_len = int(token_ids.shape[1])
        enc = self.embed(token_ids)
        cm_t, d_t, nd_t = _causal_grid(seq_len, enc.dtype)
        byte_h = _forward_block_batched(self.byte_enc, enc, enc, cm_t, d_t, nd_t)

        if self.mode == 'hnet_env_adapter_k3':
            # Each stage exposes identical (B, T, D) input & output
            x = byte_h
            stage_outputs: list[mx.array] = []
            for s in range(3):
                if s > 0 and detach_boundaries:
                    x = mx.stop_gradient(x)
                c = self.stage_downs[s](x)
                tc = int(c.shape[1])
                cm_c, d_c, nd_c = _causal_grid(tc, c.dtype)
                c_enc = c
                for blk in self.core_blocks[s * 2:(s + 1) * 2]:
                    c = _forward_block_batched(blk, c, c_enc, cm_c, d_c, nd_c)
                x = x + self.stage_ups[s](c, seq_len)
                stage_outputs.append(x)

            dec_in = mx.stop_gradient(stage_outputs[-1]) if detach_boundaries else stage_outputs[-1]
            out_h = _forward_block_batched(self.byte_dec, dec_in, dec_in, cm_t, d_t, nd_t)
            logits = self.decoder(out_h)
            return {
                'enc': enc,
                'byte_h': byte_h,
                'stage_outputs': stage_outputs,
                'logits': logits,
                'bridge_space': 'full_T',
            }

        # hnet_e2e or hnet_latent_bridge_k3: outer T -> T/2 -> T, 3 stages in T/2 space
        c0 = self.down(byte_h)
        tc = int(c0.shape[1])
        cm_c, d_c, nd_c = _causal_grid(tc, c0.dtype)

        c = c0
        stage_outputs = []
        for s in range(3):
            if s > 0 and detach_boundaries:
                c = mx.stop_gradient(c)
                c_enc_in = mx.stop_gradient(c0)
            else:
                c_enc_in = c0
            for blk in self.core_blocks[s * 2:(s + 1) * 2]:
                c = _forward_block_batched(blk, c, c_enc_in, cm_c, d_c, nd_c)
            stage_outputs.append(c)

        byte_skip = mx.stop_gradient(byte_h) if detach_boundaries else byte_h
        merged = byte_skip + self.up(stage_outputs[-1], seq_len)
        out_h = _forward_block_batched(self.byte_dec, merged, merged, cm_t, d_t, nd_t)
        logits = self.decoder(out_h)
        return {
            'enc': enc,
            'byte_h': byte_h,
            'c0': c0,
            'stage_outputs': stage_outputs,
            'logits': logits,
            'bridge_space': 'latent_T_half',
        }

    def forward_logits(self, token_ids: mx.array) -> mx.array:
        return self.forward_stages(token_ids, detach_boundaries = False)['logits']

def estimate_hnet_params(
    mode: Literal['hnet_e2e', 'hnet_env_adapter_k3', 'hnet_latent_bridge_k3'],
    dim: int,
    hp: KScalingHNetHyperparams,
    vocab: int = 257,
) -> int:
    # Exact analytic count matching HNetModel trainable_parameters()
    emb_dec = vocab * dim + (dim * vocab + vocab)
    blk_cfg: Config = {
        'dim': dim,
        'swa_window': max(16, hp.swa_window // 2),
        'swa_heads': hp.swa_heads,
        'swa_head_dim': hp.swa_head_dim,
    }
    byte_blocks = 2 * estimate_block_params('tmt0', blk_cfg)
    core_blocks = sum(estimate_block_params(k, blk_cfg) for k in HNET_CORE_STACK)
    # CausalStridedDownsample: LN(2D)=4D, proj(2D->D)=2D^2, gate(2D->D+b)=2D^2+D -> 4D^2 + 5D
    down_p = 4 * dim * dim + 5 * dim
    # CausalStridedUpsample: LN(D)=2D, up_even(D->D)=D^2, up_odd(D->D)=D^2 -> 2D^2 + 2D
    up_p = 2 * dim * dim + 2 * dim
    n_adapters = 3 if mode == 'hnet_env_adapter_k3' else 1
    return emb_dec + byte_blocks + core_blocks + n_adapters * (down_p + up_p)

def build_hnet_configs(hp: KScalingHNetHyperparams | None = None) -> dict[str, dict[str, Any]]:
    """Build parameter-matched H-Net configs within `<= hp.max_param_spread` (3%)."""

    if hp is None:
        hp = KScalingHNetHyperparams()

    target = estimate_hnet_params('hnet_e2e', hp.hnet_base_dim, hp)
    configs: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}

    for mode in HNET_MODE_ORDER:
        best_dim = hp.hnet_base_dim
        best_cnt = target
        best_err = float('inf')
        for cand_dim in range(max(12, hp.hnet_base_dim - 24), hp.hnet_base_dim + 25):
            cnt = estimate_hnet_params(mode, cand_dim, hp)
            err = abs(cnt - target)
            if err < best_err:
                best_err = err
                best_dim = cand_dim
                best_cnt = cnt
        configs[mode] = {'mode': mode, 'dim': best_dim, 'params': best_cnt}
        counts[mode] = best_cnt

    min_p, max_p = min(counts.values()), max(counts.values())
    spread = (max_p - min_p) / float(min_p)
    validation.require(
        spread <= hp.max_param_spread,
        f'H-Net parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
    )
    return configs

def _make_lr_schedule(hp: KScalingHNetHyperparams) -> Any:
    return opt.join_schedules(
        [opt.linear_schedule(0.0, hp.lr, 1), opt.cosine_decay(hp.lr, max(2, hp.updates))],
        [1],
    )

def _run_hnet_e2e(
    model: HNetModel,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: KScalingHNetHyperparams,
) -> dict[str, Any]:
    optimizer = opt.AdamW(learning_rate = _make_lr_schedule(hp))
    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    grad_norms: list[float] = []

    t0 = time.perf_counter()
    for batch in batches:
        max_bsz = max(max_bsz, len(batch))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)

        def loss_fn(params: Any) -> mx.array:
            model.update(params)
            logits = model.forward_logits(in_ids)
            return _weighted_ce(logits, tgt_ids, weights)

        loss, grads = mx.value_and_grad(loss_fn)(model.trainable_parameters())
        gnorm_sq = _grad_sq_norm_mx(grads)
        clipped = i48._clip_grads(grads, hp.grad_clip)
        model.update(optimizer.apply_gradients(clipped, model.trainable_parameters()))
        mx.eval(loss, gnorm_sq, model.trainable_parameters(), optimizer.state)
        grad_norms.append(math.sqrt(max(float(gnorm_sq.item()), 0.0)))
        total_tokens += toks
        last_loss = float(loss.item())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = _variance_and_cv(grad_norms)
    # 2 full-T byte blocks + 6 compressed T/2 core blocks = (2 + 3) * B * T * D * 4
    tc_max = (max_seq_len + 1) // 2
    act_mem_proxy = (2 * max_seq_len + 6 * tc_max) * max_bsz * model.dim * 4
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': 0.0,
        'bridge_mse_per_boundary': [],
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'act_mem_proxy_bytes': int(act_mem_proxy),
        'peak_rss_mb': _peak_rss_mb(),
    }

def _run_hnet_decoupled_k3(
    model: HNetModel,
    batches: Sequence[Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]],
    hp: KScalingHNetHyperparams,
    seed: int,
) -> dict[str, Any]:
    """Train H-Net with decoupled K=3 DiffusionBlocks (Envelope Adapter OR Latent-Space Bridge)."""

    is_env = model.mode == 'hnet_env_adapter_k3'
    dim = model.dim
    lr_fn = _make_lr_schedule(hp)
    stage_opts = [opt.AdamW(learning_rate = lr_fn) for _ in range(3)]
    bridges = [DiffusionBridgeHead(dim), DiffusionBridgeHead(dim)]
    local_ces = [LocalCEHead(dim, vocab = model.vocab), LocalCEHead(dim, vocab = model.vocab)]
    # Latent-space local CE needs a lightweight causal upsampler (discarded at inference)
    latent_ce_ups = None if is_env else [CausalStridedUpsample(dim), CausalStridedUpsample(dim)]

    mx.random.seed(seed + (20011 if is_env else 30013))

    total_tokens = 0
    max_seq_len = 0
    max_bsz = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[], []]

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        max_bsz = max(max_bsz, len(batch))
        max_seq_len = max(max_seq_len, max(len(x[0]) for x in batch))
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        tc = (seq_len + 1) // 2

        fwd = model.forward_stages(in_ids, detach_boundaries = True)
        h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
        byte_h_sg = mx.stop_gradient(fwd['byte_h'])
        c0_sg = mx.stop_gradient(fwd['c0']) if not is_env else None
        if c0_sg is not None:
            mx.eval(byte_h_sg, c0_sg, *h_sg)
        else:
            mx.eval(byte_h_sg, *h_sg)

        cm_t, d_t, nd_t = _causal_grid(seq_len, byte_h_sg.dtype)
        cm_c, d_c, nd_c = _causal_grid(tc, byte_h_sg.dtype)

        # Downsample weights for latent-space bridge weighting: max weight in each 2-token chunk
        if seq_len % 2 == 1:
            w_pad = mx.concatenate([weights, mx.zeros((bsz, 1), dtype = weights.dtype)], axis = 1)
        else:
            w_pad = weights
        chunk_weights = mx.maximum(w_pad[:, 0::2], w_pad[:, 1::2])

        params = model.trainable_parameters()
        if is_env:
            stage_dicts = [
                {
                    'embed': params['embed'],
                    'byte_enc': params['byte_enc'],
                    'down': params['stage_downs'][0],
                    'up': params['stage_ups'][0],
                    'blocks': params['core_blocks'][0:2],
                },
                {
                    'down': params['stage_downs'][1],
                    'up': params['stage_ups'][1],
                    'blocks': params['core_blocks'][2:4],
                },
                {
                    'down': params['stage_downs'][2],
                    'up': params['stage_ups'][2],
                    'blocks': params['core_blocks'][4:6],
                    'byte_dec': params['byte_dec'],
                    'decoder': params['decoder'],
                },
            ]
        else:
            stage_dicts = [
                {
                    'embed': params['embed'],
                    'byte_enc': params['byte_enc'],
                    'down': params['down'],
                    'blocks': params['core_blocks'][0:2],
                },
                {
                    'blocks': params['core_blocks'][2:4],
                },
                {
                    'blocks': params['core_blocks'][4:6],
                    'up': params['up'],
                    'byte_dec': params['byte_dec'],
                    'decoder': params['decoder'],
                },
            ]

        new_stage_dicts: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(3):
            bridge_len = seq_len if is_env else tc
            tau_s = mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,)) if s < 2 else None
            eps_s = mx.random.normal((bsz, bridge_len, dim)) if s < 2 else None

            aux_p: dict[str, Any] = {}
            if s < 2:
                aux_p['bridge'] = bridges[s].trainable_parameters()
                if hp.diff_local_ce_weight > 0.0:
                    aux_p['local_ce'] = local_ces[s].trainable_parameters()
                    if latent_ce_ups is not None:
                        aux_p['ce_up'] = latent_ce_ups[s].trainable_parameters()

            bundle = {'stage': stage_dicts[s], 'aux': aux_p}

            def _hnet_stage_loss(
                b_in: dict[str, Any],
                _s: int = s,
                _tau: mx.array | None = tau_s,
                _eps: mx.array | None = eps_s,
            ) -> mx.array:
                st = b_in['stage']
                if is_env:
                    if _s == 0:
                        model.embed.update(st['embed'])
                        model.byte_enc.update(st['byte_enc'])
                        enc_l = model.embed(in_ids)
                        x_in = _forward_block_batched(model.byte_enc, enc_l, enc_l, cm_t, d_t, nd_t)
                    else:
                        x_in = h_sg[_s - 1]

                    model.stage_downs[_s].update(st['down'])
                    model.stage_ups[_s].update(st['up'])
                    c = model.stage_downs[_s](x_in)
                    c_enc_l = c
                    for offset, blk_p in enumerate(st['blocks']):
                        blk = model.core_blocks[_s * 2 + offset]
                        blk.update(blk_p)
                        c = _forward_block_batched(blk, c, c_enc_l, cm_c, d_c, nd_c)
                    h_out = x_in + model.stage_ups[_s](c, seq_len)

                    if _s == 2:
                        model.byte_dec.update(st['byte_dec'])
                        model.decoder.update(st['decoder'])
                        out_h = _forward_block_batched(model.byte_dec, h_out, h_out, cm_t, d_t, nd_t)
                        return _weighted_ce(model.decoder(out_h), tgt_ids, weights)

                    assert _tau is not None and _eps is not None
                    bridges[_s].update(b_in['aux']['bridge'])
                    b_loss, _ = _diffusion_bridge_loss_and_mse(
                        bridges[_s], h_out, h_sg[_s + 1], weights, _tau, _eps
                    )
                    total = hp.diff_bridge_weight * b_loss
                    if hp.diff_local_ce_weight > 0.0:
                        local_ces[_s].update(b_in['aux']['local_ce'])
                        total = total + hp.diff_local_ce_weight * _weighted_ce(local_ces[_s](h_out), tgt_ids, weights)
                    return total

                # Latent-Space Diffusion Bridge (K=3 inside compressed T/2 chunk space)
                if _s == 0:
                    model.embed.update(st['embed'])
                    model.byte_enc.update(st['byte_enc'])
                    model.down.update(st['down'])
                    enc_l = model.embed(in_ids)
                    bh_l = _forward_block_batched(model.byte_enc, enc_l, enc_l, cm_t, d_t, nd_t)
                    c = model.down(bh_l)
                    c_enc_l = c
                else:
                    assert c0_sg is not None
                    c = h_sg[_s - 1]
                    c_enc_l = c0_sg

                for offset, blk_p in enumerate(st['blocks']):
                    blk = model.core_blocks[_s * 2 + offset]
                    blk.update(blk_p)
                    c = _forward_block_batched(blk, c, c_enc_l, cm_c, d_c, nd_c)

                if _s == 2:
                    model.up.update(st['up'])
                    model.byte_dec.update(st['byte_dec'])
                    model.decoder.update(st['decoder'])
                    merged = byte_h_sg + model.up(c, seq_len)
                    out_h = _forward_block_batched(model.byte_dec, merged, merged, cm_t, d_t, nd_t)
                    return _weighted_ce(model.decoder(out_h), tgt_ids, weights)

                assert _tau is not None and _eps is not None
                bridges[_s].update(b_in['aux']['bridge'])
                b_loss, _ = _diffusion_bridge_loss_and_mse(
                    bridges[_s], c, h_sg[_s + 1], chunk_weights, _tau, _eps
                )
                total = hp.diff_bridge_weight * b_loss
                if hp.diff_local_ce_weight > 0.0:
                    assert latent_ce_ups is not None
                    latent_ce_ups[_s].update(b_in['aux']['ce_up'])
                    local_ces[_s].update(b_in['aux']['local_ce'])
                    up_h = byte_h_sg + latent_ce_ups[_s](c, seq_len)
                    total = total + hp.diff_local_ce_weight * _weighted_ce(local_ces[_s](up_h), tgt_ids, weights)
                return total

            loss_s, grads_s = mx.value_and_grad(_hnet_stage_loss)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + _grad_sq_norm_mx(grads_s['stage'])

            if s < 2 and step_idx >= tail_start:
                assert tau_s is not None and eps_s is not None
                w_b = weights if is_env else chunk_weights
                _, raw_mse = _diffusion_bridge_loss_and_mse(
                    bridges[s], h_sg[s], h_sg[s + 1], w_b, tau_s, eps_s
                )
                step_raw_mses.append((s, raw_mse))

            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            upd = stage_opts[s].apply_gradients(clipped_s, bundle)
            new_stage_dicts.append(upd['stage'])
            if s < 2:
                bridges[s].update(upd['aux']['bridge'])
                if hp.diff_local_ce_weight > 0.0:
                    local_ces[s].update(upd['aux']['local_ce'])
                    if latent_ce_ups is not None:
                        latent_ce_ups[s].update(upd['aux']['ce_up'])
            else:
                last_loss_mx = loss_s

        # Reassemble updated HNetModel parameters
        if is_env:
            model.update({
                'embed': new_stage_dicts[0]['embed'],
                'byte_enc': new_stage_dicts[0]['byte_enc'],
                'stage_downs': [new_stage_dicts[0]['down'], new_stage_dicts[1]['down'], new_stage_dicts[2]['down']],
                'stage_ups': [new_stage_dicts[0]['up'], new_stage_dicts[1]['up'], new_stage_dicts[2]['up']],
                'core_blocks': list(new_stage_dicts[0]['blocks'])
                + list(new_stage_dicts[1]['blocks'])
                + list(new_stage_dicts[2]['blocks']),
                'byte_dec': new_stage_dicts[2]['byte_dec'],
                'decoder': new_stage_dicts[2]['decoder'],
            })
        else:
            model.update({
                'embed': new_stage_dicts[0]['embed'],
                'byte_enc': new_stage_dicts[0]['byte_enc'],
                'down': new_stage_dicts[0]['down'],
                'up': new_stage_dicts[2]['up'],
                'core_blocks': list(new_stage_dicts[0]['blocks'])
                + list(new_stage_dicts[1]['blocks'])
                + list(new_stage_dicts[2]['blocks']),
                'byte_dec': new_stage_dicts[2]['byte_dec'],
                'decoder': new_stage_dicts[2]['decoder'],
            })

        eval_items = [
            step_grad_sq_mx,
            last_loss_mx,
            *[m for _, m in step_raw_mses],
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[b.trainable_parameters() for b in bridges],
            *[c.trainable_parameters() for c in local_ces],
        ]
        if latent_ce_ups is not None:
            eval_items.extend([u.trainable_parameters() for u in latent_ce_ups])
        mx.eval(*eval_items)

        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        for s_idx, m_val in step_raw_mses:
            boundary_mse_hist[s_idx].append(float(m_val.item()))
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = _variance_and_cv(grad_norms)
    per_boundary_mse = [
        sum(h) / max(len(h), 1)
        for h in boundary_mse_hist
    ]
    mean_bridge_mse = sum(per_boundary_mse) / 2.0

    # Peak single-stage live activation memory proxy:
    # - Envelope adapter: 1 byte block + 1 full-T bridge tensor + 2 core blocks at T/2
    # - Latent bridge: 1 byte block + 1 T/2 bridge tensor + 2 core blocks at T/2
    tc_max = (max_seq_len + 1) // 2
    if is_env:
        act_mem_proxy = (2 * max_seq_len + 2 * tc_max) * max_bsz * dim * 4
    else:
        act_mem_proxy = (max_seq_len + 3 * tc_max) * max_bsz * dim * 4

    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': mean_bridge_mse,
        'bridge_mse_per_boundary': per_boundary_mse,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'act_mem_proxy_bytes': int(act_mem_proxy),
        'peak_rss_mb': _peak_rss_mb(),
    }

# ---------------------------------------------------------------------------
# Evaluation Helpers (Model & HNetModel)
# ---------------------------------------------------------------------------

def _batch_eval_logits(logits_fn: Any, prompts: Sequence[Sequence[int]]) -> mx.array:
    """Evaluate causal last-token logits for a batch of prompts in one vectorized call."""

    max_len = max(len(p) for p in prompts)
    padded = [list(p) + [0] * (max_len - len(p)) for p in prompts]
    in_ids = mx.array(padded, dtype = mx.int32)
    all_logits = logits_fn(in_ids)
    b_idx = mx.arange(len(prompts), dtype = mx.int32)
    last_idx = mx.array([len(p) - 1 for p in prompts], dtype = mx.int32)
    out = all_logits[b_idx, last_idx, :]
    mx.eval(out)
    return out

def _evaluate_batched_assoc(logits_fn: Any, probes: Sequence[tuple[bytes, bytes, str]]) -> dict[str, float]:
    if not probes:
        return {'choice_acc': 0.0, 'exact_acc': 0.0}
    prompts = [list(p) for _, p, _ in probes]
    last_logits = _batch_eval_logits(logits_fn, prompts)
    choice_hits = 0
    exact_hits = 0
    for i, (_, _, answer) in enumerate(probes):
        c_ok, e_ok = i48._choice_correct(last_logits[i], answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)
    n = float(len(probes))
    return {'choice_acc': float(choice_hits) / n, 'exact_acc': float(exact_hits) / n}

def _evaluate_batched_multihop(logits_fn: Any, probes: Sequence[tuple[bytes, bytes, str, str]]) -> dict[str, float]:
    if not probes:
        return {'hop1_acc': 0.0, 'choice_acc': 0.0, 'exact_acc': 0.0}
    bridge_tokens = [ord(ch) for ch in i48.MULTIHOP_BRIDGES]
    prompts1 = [list(p) for _, p, _, _ in probes]
    logits1 = _batch_eval_logits(logits_fn, prompts1)

    bridge_hits = 0
    prompts2: list[list[int]] = []
    for i, (_, p, bridge_ans, _) in enumerate(probes):
        row = logits1[i]
        best_b = max(bridge_tokens, key = lambda tok: float(row[tok].item()))
        if chr(best_b) == bridge_ans:
            bridge_hits += 1
        prompts2.append(list(p) + [best_b])

    logits2 = _batch_eval_logits(logits_fn, prompts2)
    choice_hits = 0
    exact_hits = 0
    for i, (_, _, _, final_ans) in enumerate(probes):
        c_ok, e_ok = i48._choice_correct(logits2[i], final_ans)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)
    n = float(len(probes))
    return {
        'hop1_acc': float(bridge_hits) / n,
        'choice_acc': float(choice_hits) / n,
        'exact_acc': float(exact_hits) / n,
    }

def _evaluate_batched_prose_bpb(logits_fn: Any, docs: Sequence[bytes]) -> float:
    valid_docs = [d for d in docs if len(d) >= 2]
    if not valid_docs:
        return 0.0
    max_len = max(len(d) - 1 for d in valid_docs)
    in_rows = [list(d[:-1]) + [0] * (max_len - (len(d) - 1)) for d in valid_docs]
    tgt_rows = [list(d[1:]) + [0] * (max_len - (len(d) - 1)) for d in valid_docs]
    mask_rows = [[1.0] * (len(d) - 1) + [0.0] * (max_len - (len(d) - 1)) for d in valid_docs]

    in_ids = mx.array(in_rows, dtype = mx.int32)
    tgt_ids = mx.array(tgt_rows, dtype = mx.int32)
    mask = mx.array(mask_rows, dtype = mx.float32)

    logits = logits_fn(in_ids)
    lse = mx.logsumexp(logits, axis = -1)
    b_idx = mx.arange(len(valid_docs), dtype = mx.int32)[:, None]
    t_idx = mx.arange(max_len, dtype = mx.int32)[None, :]
    picked = logits[b_idx, t_idx, tgt_ids]
    total_nll = float(mx.sum((lse - picked) * mask).item())
    total_bytes = sum(len(d) - 1 for d in valid_docs)
    return total_nll / (float(total_bytes) * math.log(2.0))

# ---------------------------------------------------------------------------
# Dataset & Per-Seed Runners
# ---------------------------------------------------------------------------

def build_datasets(seed: int, hp: KScalingHNetHyperparams) -> dict[str, Any]:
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

def run_k_scaling_cell(
    arch: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: KScalingHNetHyperparams,
) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    n_params = _count_trainable_params(model)
    batches = datasets['phase1_batches']

    if regime == 'e2e_k1':
        train_stats = _run_e2e_k1(model, batches, hp)
    else:
        train_stats = _run_decoupled_k_stages(model, batches, hp, regime, seed)

    t_eval = time.perf_counter()
    num_layers = len(model.blocks)
    logits_fn = lambda ids: forward_k_staged_batched(model, ids, (num_layers,), detach_boundaries = False)['logits']
    prose_bpb = _evaluate_batched_prose_bpb(logits_fn, datasets['eval_prose'])
    assoc_res = _evaluate_batched_assoc(logits_fn, datasets['eval_assoc'])
    multihop_res = _evaluate_batched_multihop(logits_fn, datasets['eval_multihop'])
    eval_sec = max(time.perf_counter() - t_eval, 1e-9)

    live_choice = 0.5 * (assoc_res['choice_acc'] + multihop_res['choice_acc'])
    return {
        'part': 'k_scaling',
        'arch': arch,
        'regime': regime,
        'k': len(K_PARTITIONS[regime]),
        'partition': list(K_PARTITIONS[regime]),
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        'prose_bpb': float(prose_bpb),
        'assoc_recall_choice': float(assoc_res['choice_acc']),
        'multihop_recall_choice': float(multihop_res['choice_acc']),
        'multihop_bridge_acc': float(multihop_res['hop1_acc']),
        'live_recall_choice': float(live_choice),
        'eval_sec': eval_sec,
        **train_stats,
    }

def run_hnet_cell(
    mode: Literal['hnet_e2e', 'hnet_env_adapter_k3', 'hnet_latent_bridge_k3'],
    hnet_cfg: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: KScalingHNetHyperparams,
) -> dict[str, Any]:
    mx.random.seed(seed)
    model = HNetModel(mode, int(hnet_cfg['dim']), hp = hp, vocab = 257)
    n_params = _count_trainable_params(model)
    batches = datasets['phase1_batches']

    if mode == 'hnet_e2e':
        train_stats = _run_hnet_e2e(model, batches, hp)
    else:
        train_stats = _run_hnet_decoupled_k3(model, batches, hp, seed)

    t_eval = time.perf_counter()
    prose_bpb = _evaluate_batched_prose_bpb(model.forward_logits, datasets['eval_prose'])
    assoc_res = _evaluate_batched_assoc(model.forward_logits, datasets['eval_assoc'])
    multihop_res = _evaluate_batched_multihop(model.forward_logits, datasets['eval_multihop'])
    eval_sec = max(time.perf_counter() - t_eval, 1e-9)

    live_choice = 0.5 * (assoc_res['choice_acc'] + multihop_res['choice_acc'])
    return {
        'part': 'hnet',
        'mode': mode,
        'k': 1 if mode == 'hnet_e2e' else 3,
        'seed': seed,
        'dim': int(hnet_cfg['dim']),
        'params': n_params,
        'prose_bpb': float(prose_bpb),
        'assoc_recall_choice': float(assoc_res['choice_acc']),
        'multihop_recall_choice': float(multihop_res['choice_acc']),
        'multihop_bridge_acc': float(multihop_res['hop1_acc']),
        'live_recall_choice': float(live_choice),
        'eval_sec': eval_sec,
        **train_stats,
    }

def _run_seed_worker(
    args: tuple[
        int,
        dict[str, Config],
        dict[str, dict[str, Any]],
        KScalingHNetHyperparams,
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        bool,
    ]
) -> dict[str, list[dict[str, Any]]]:
    seed, k_configs, hnet_configs, hp, arches, regimes, hnet_modes, verbose = args
    datasets = build_datasets(seed, hp)
    k_runs: list[dict[str, Any]] = []
    for arch in arches:
        for regime in regimes:
            k_runs.append(run_k_scaling_cell(arch, regime, k_configs[arch], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 1 arch={arch} ({len(regimes)} regimes)', flush = True)

    hnet_runs: list[dict[str, Any]] = []
    for mode in hnet_modes:
        hnet_runs.append(run_hnet_cell(mode, hnet_configs[mode], seed, datasets, hp))  # type: ignore[arg-type]
    if verbose and hnet_modes:
        print(f'[seed {seed}] finished Part 2 H-Net ({len(hnet_modes)} modes)', flush = True)
    return {'k_runs': k_runs, 'hnet_runs': hnet_runs}

# ---------------------------------------------------------------------------
# Statistical Summaries (Paired Student-t + Holm-Bonferroni)
# ---------------------------------------------------------------------------

def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {'mean': 0.0, 'sd': 0.0}
    mean = sum(vals) / float(n)
    if n < 2:
        return {'mean': mean, 'sd': 0.0}
    var = sum((v - mean) ** 2 for v in vals) / float(n - 1)
    return {'mean': mean, 'sd': math.sqrt(max(var, 0.0))}

def summarize_benchmark(
    k_runs: Sequence[dict[str, Any]],
    hnet_runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    k_metrics = (
        'prose_bpb',
        'live_recall_choice',
        'assoc_recall_choice',
        'multihop_recall_choice',
        'bridge_mse',
        'grad_norm_var',
        'grad_norm_cv',
        'act_mem_proxy_bytes',
        'peak_rss_mb',
        'train_tokens_per_sec',
    )

    k_agg: dict[str, dict[str, Any]] = {}
    for arch in K_ARCH_ORDER:
        arch_rows = [r for r in k_runs if r['arch'] == arch]
        if not arch_rows:
            continue
        k_agg[arch] = {}
        for regime in K_REGIME_ORDER:
            rows = [r for r in arch_rows if r['regime'] == regime]
            if not rows:
                continue
            entry: dict[str, Any] = {
                'k': rows[0]['k'],
                'partition': rows[0]['partition'],
                'dim': rows[0]['dim'],
                'params': rows[0]['params'],
                'n': len(rows),
            }
            for m in k_metrics:
                entry[m] = _mean_sd([float(r[m]) for r in rows])
            k_agg[arch][regime] = entry

    # Part 1 Holm-Bonferroni contrasts per architecture (and pooled across architectures)
    k_contrast_pairs: tuple[tuple[str, str], ...] = (
        ('diff_k2', 'e2e_k1'),
        ('diff_k3', 'e2e_k1'),
        ('diff_k4', 'e2e_k1'),
        ('diff_k6', 'e2e_k1'),
        ('diff_k4', 'diff_k3'),
        ('diff_k6', 'diff_k3'),
        ('diff_k3', 'local_ce_k3'),
        ('diff_k6', 'local_ce_k6'),
    )
    k_holm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arch in K_ARCH_ORDER:
        if arch not in k_agg:
            continue
        k_holm[arch] = {}
        for metric in ('prose_bpb', 'live_recall_choice', 'bridge_mse', 'grad_norm_var', 'train_tokens_per_sec'):
            rows_c: list[dict[str, Any]] = []
            for a_reg, b_reg in k_contrast_pairs:
                a_map = {r['seed']: float(r[metric]) for r in k_runs if r['arch'] == arch and r['regime'] == a_reg}
                b_map = {r['seed']: float(r[metric]) for r in k_runs if r['arch'] == arch and r['regime'] == b_reg}
                common = [s for s in seeds if s in a_map and s in b_map]
                if len(common) < 2:
                    continue
                stat = i48.paired_t_summary([a_map[s] for s in common], [b_map[s] for s in common])
                stat['comparison'] = f'{a_reg} - {b_reg}'
                rows_c.append(stat)
            if rows_c:
                k_holm[arch][metric] = i48.holm_bonferroni(rows_c)

    # Part 2 H-Net aggregate & Holm contrasts
    hnet_agg: dict[str, Any] = {}
    for mode in HNET_MODE_ORDER:
        rows = [r for r in hnet_runs if r['mode'] == mode]
        if not rows:
            continue
        entry = {
            'k': rows[0]['k'],
            'dim': rows[0]['dim'],
            'params': rows[0]['params'],
            'n': len(rows),
        }
        for m in k_metrics:
            entry[m] = _mean_sd([float(r[m]) for r in rows])
        hnet_agg[mode] = entry

    hnet_pairs: tuple[tuple[str, str], ...] = (
        ('hnet_env_adapter_k3', 'hnet_e2e'),
        ('hnet_latent_bridge_k3', 'hnet_e2e'),
        ('hnet_latent_bridge_k3', 'hnet_env_adapter_k3'),
    )
    hnet_holm: dict[str, list[dict[str, Any]]] = {}
    for metric in ('prose_bpb', 'live_recall_choice', 'bridge_mse', 'grad_norm_var', 'train_tokens_per_sec'):
        rows_c = []
        for a_m, b_m in hnet_pairs:
            a_map = {r['seed']: float(r[metric]) for r in hnet_runs if r['mode'] == a_m}
            b_map = {r['seed']: float(r[metric]) for r in hnet_runs if r['mode'] == b_m}
            common = [s for s in seeds if s in a_map and s in b_map]
            if len(common) < 2:
                continue
            stat = i48.paired_t_summary([a_map[s] for s in common], [b_map[s] for s in common])
            stat['comparison'] = f'{a_m} - {b_m}'
            rows_c.append(stat)
        if rows_c:
            hnet_holm[metric] = i48.holm_bonferroni(rows_c)

    return {
        'k_scaling_aggregate': k_agg,
        'k_scaling_holm': k_holm,
        'hnet_aggregate': hnet_agg,
        'hnet_holm': hnet_holm,
    }

def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: KScalingHNetHyperparams | None = None,
    out_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    workers: int = 1,
    arches: Sequence[str] = K_ARCH_ORDER,
    regimes: Sequence[str] = K_REGIME_ORDER,
    hnet_modes: Sequence[str] = HNET_MODE_ORDER,
    verbose: bool = False,
) -> dict[str, Any]:
    if hp is None:
        hp = KScalingHNetHyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS

    checked_seeds = verify_seed_split(seeds, mode)
    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    k_configs = build_k_scaling_stack_configs(hp)
    hnet_configs = build_hnet_configs(hp)

    arches_t = tuple(arches)
    regimes_t = tuple(regimes)
    hnet_modes_t = tuple(hnet_modes)

    t0 = time.perf_counter()
    tasks = [
        (seed, k_configs, hnet_configs, hp, arches_t, regimes_t, hnet_modes_t, verbose)
        for seed in checked_seeds
    ]

    k_runs: list[dict[str, Any]] = []
    hnet_runs: list[dict[str, Any]] = []

    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = min(workers, len(tasks)), mp_context = ctx) as ex:
            for res in ex.map(_run_seed_worker, tasks):
                k_runs.extend(res['k_runs'])
                hnet_runs.extend(res['hnet_runs'])
    else:
        for task in tasks:
            res = _run_seed_worker(task)
            k_runs.extend(res['k_runs'])
            hnet_runs.extend(res['hnet_runs'])

    wall_sec = max(time.perf_counter() - t0, 1e-9)
    summary = summarize_benchmark(k_runs, hnet_runs, checked_seeds)

    payload: dict[str, Any] = {
        'mode': mode,
        'seeds': list(checked_seeds),
        'hyperparams': asdict(hp),
        'k_configs': {
            arch: {
                'dim': int(cfg['dim']),
                'layers': int(cfg['layers']),
                'block_stack': list(cfg['block_stack']),
                'params': estimate_stack_params(cfg, vocab = 257),
            }
            for arch, cfg in k_configs.items()
        },
        'hnet_configs': hnet_configs,
        'wall_sec': wall_sec,
        'workers': workers,
        'k_runs': k_runs,
        'hnet_runs': hnet_runs,
        'summary': summary,
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents = True, exist_ok = True)
        out_path.write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')

    return payload
