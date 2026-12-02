"""Wave 30 Partner (`D#51 x D#52`): Rear `SalienceKVSWABlock` in Decoupled Async Pipelines.

Tests whether placing `SalienceKVSWABlock` (`W = 24`, `M = 16`, `<= 40` keys/step) in the
heavy rear stage of decoupled `tau = 1` async pipelines (`K = 4 [1,1,2,4]` and `K = 2 [3,5]`),
with optional lightweight stop-gradient boundary hidden cosine/MSE feature alignment (zero
cross-stage backward pass), recovers decoupled associative recall (both in-window `@16` and
beyond-window `@48/@80`) while preserving `tau = 1` simulated bubble elimination and compact
rear-stage memory.

Builds strictly on frozen Wave 26/27/28/29 modules without modifying any prior-wave file.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.optimizers as opt
import mlx.utils as util

import tmt.runtime.d51_heavy_rear_k4_eager as d51_w29
import tmt.runtime.d51_high_power_unequal_123 as d51_w28
import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.d51_unequal_blocks_hnet as d51_w27
import tmt.runtime.i48_benchmark as i48
import tmt.runtime.w26_benchmark as w26_bench
import tmt.runtime.w29_kv_swa_benchmark as w29_kv
import tmt.util.validation as validation
from tmt.model.blocks import Config, TMT0Block
from tmt.model.hybrid import CausalSWABlock, build_stack_model
from tmt.model.hybrid import estimate_block_params as estimate_hybrid_block_params
from tmt.model.model import Model
from tmt.model.salience_kv import (
    LOCAL_WINDOW,
    MAX_SLOTS,
    MODE_SALIENCE,
    SalienceKVSWABlock,
    batched_forward as kv_batched_forward,
    estimate_block_params as estimate_kv_params,
)

# ---------------------------------------------------------------------------
# Seed Cohorts & Guards
# ---------------------------------------------------------------------------

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (28401, 28412, 28423, 28434, 28445)
PRIOR_HELDOUT_SEEDS: frozenset[int] = (
    frozenset(i48.HELD_OUT_SEEDS)
    | frozenset(w26_bench.HELDOUT_SEEDS)
    | frozenset(d51_k.HELDOUT_SEEDS)
    | frozenset(d51_w27.HELDOUT_SEEDS)
    | frozenset(d51_w28.HELDOUT_SEEDS)
    | frozenset(d51_w29.HELDOUT_SEEDS)
    | frozenset(w29_kv.HELDOUT_SEEDS)
)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w30_d51_d52_salience_kv_pipeline.lock')

SPANS: tuple[int, ...] = (16, 48, 80)
SWA_WINDOW: int = LOCAL_WINDOW
CHANCE: float = 0.25

# ---------------------------------------------------------------------------
# Backbones & Regimes
# ---------------------------------------------------------------------------

BACKBONE_SWA = 'tmt0x7+swa'
BACKBONE_SALIENCE = 'tmt0x6+swa_rear_salience_kv'

BACKBONE_STACKS: dict[str, tuple[str, ...]] = {
    BACKBONE_SWA: ('tmt0',) * 7 + ('swa',),
    BACKBONE_SALIENCE: ('tmt0',) * 6 + ('swa', 'salience_kv'),
}
BACKBONE_ORDER: tuple[str, ...] = (BACKBONE_SWA, BACKBONE_SALIENCE)

# regime -> (partition, objective, tau)
REGIME_SPECS: dict[str, tuple[tuple[int, ...], str, int]] = {
    'e2e_k1': ((8,), 'e2e', 0),
    'local_ce_k2_35_tau1': ((3, 5), 'local_ce', 1),
    'local_ce_k4_1124_tau1': ((1, 1, 2, 4), 'local_ce', 1),
    'diffusion_k2_35_tau1': ((3, 5), 'diffusion', 1),
    'diffusion_k4_1124_tau1': ((1, 1, 2, 4), 'diffusion', 1),
    'align_k2_35_tau1': ((3, 5), 'local_ce_boundary_align', 1),
    'align_k4_1124_tau1': ((1, 1, 2, 4), 'local_ce_boundary_align', 1),
}
REGIME_ORDER: tuple[str, ...] = tuple(REGIME_SPECS.keys())
DECOUPLED_REGIMES: tuple[str, ...] = tuple(r for r in REGIME_ORDER if r != 'e2e_k1')

# Focused 12-cell matrix (<= 25 min held-out budget on n=5 with nice -n 10, workers=3):
# all e2e_k1, local_ce, and boundary-align regimes on both backbones, plus diffusion on salience_kv.
FOCUSED_CELL_PAIRS: tuple[tuple[str, str], ...] = (
    (BACKBONE_SWA, 'e2e_k1'),
    (BACKBONE_SWA, 'local_ce_k2_35_tau1'),
    (BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
    (BACKBONE_SWA, 'align_k2_35_tau1'),
    (BACKBONE_SWA, 'align_k4_1124_tau1'),
    (BACKBONE_SALIENCE, 'e2e_k1'),
    (BACKBONE_SALIENCE, 'local_ce_k2_35_tau1'),
    (BACKBONE_SALIENCE, 'local_ce_k4_1124_tau1'),
    (BACKBONE_SALIENCE, 'diffusion_k2_35_tau1'),
    (BACKBONE_SALIENCE, 'diffusion_k4_1124_tau1'),
    (BACKBONE_SALIENCE, 'align_k2_35_tau1'),
    (BACKBONE_SALIENCE, 'align_k4_1124_tau1'),
)

ALIGN_MODES: tuple[str, ...] = ('cosine', 'norm_mse', 'mse')
ALIGN_TARGETS: tuple[str, ...] = ('next_stage', 'enc', 'both')

HOLM_METRICS: tuple[str, ...] = (
    'recall_span16',
    'recall_span48',
    'recall_span80',
    'recall_beyond',
    'prose_bpb',
    'train_tokens_per_sec',
)


@dataclass(frozen = True)
class W30Hyperparams:
    base_dim: int = 32
    spread: int = 96
    swa_window: int = SWA_WINDOW
    swa_heads: int = 2
    swa_head_dim: int = 8
    kv_slots: int = MAX_SLOTS
    kv_mode: int = MODE_SALIENCE
    max_param_spread: float = 0.02
    lr: float = 8e-3
    updates: int = 200
    batch_mult: int = 2
    train_span_min: int = 8
    train_span_max: int = 84
    curriculum_frac: float = 0.4
    train_queries: int = 4
    assoc_pairs: int = 4
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 2
    grad_clip: float = 2.0
    eval_spans: tuple[int, ...] = SPANS
    eval_per_span: int = 96
    eval_prose_docs: int = 8
    eval_prose_sentences: int = 3
    # DiffusionBlocks bridge hyperparameters (matching frozen Wave 26/29)
    diff_bridge_weight: float = 0.5
    diff_local_ce_weight: float = 0.5
    diff_noise_min: float = 0.05
    diff_noise_max: float = 0.95
    # Stop-gradient boundary feature alignment (dev-tuned strictly on DEV_SEEDS = (11, 22, 33))
    align_mode: str = 'norm_mse'
    align_target: str = 'next_stage'
    align_weight: float = 0.10


def cell_key(backbone: str, regime: str) -> str:
    return f'{backbone}::{regime}'


# ---------------------------------------------------------------------------
# Seed Split & Single-Attempt O_EXCL Lock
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
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W30 held-out seeds overlap a prior wave')

    if mode == 'dev':
        overlap = sorted(set(checked) & (held_set | PRIOR_HELDOUT_SEEDS))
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
    """Create an exclusive `O_CREAT | O_EXCL` lock file for single-attempt held-out runs."""

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt held-out lock already exists at {lock_path}'
        ) from exc
    with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
        json.dump(
            {'pid': os.getpid(), 'seeds': list(HELDOUT_SEEDS), 'created_unix': time.time()},
            handle,
        )
        handle.write('\n')
    return lock_path


# ---------------------------------------------------------------------------
# Parameter Matching (<= 2% spread)
# ---------------------------------------------------------------------------


def estimate_block_params(kind: str, config: Config) -> int:
    if kind == 'salience_kv':
        return estimate_kv_params(config)
    return estimate_hybrid_block_params(kind, config)


def estimate_params(config: Config, vocab: int = 257) -> int:
    dim = int(config['dim'])
    return 2 * vocab * dim + vocab + sum(estimate_block_params(k, config) for k in config['block_stack'])


def make_backbone_config(backbone: str, dim: int, hp: W30Hyperparams, lr: tuple[int, int, float]) -> Config:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    stack = BACKBONE_STACKS[backbone]
    cfg: Config = {
        'dim': dim,
        'layers': len(stack),
        'spread': hp.spread,
        'block': stack[0],
        'block_stack': stack,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr,
        'swa_window': hp.swa_window,
        'swa_heads': hp.swa_heads,
        'swa_head_dim': hp.swa_head_dim,
    }
    if 'salience_kv' in stack:
        cfg['kv_mode'] = hp.kv_mode
        cfg['kv_slots'] = hp.kv_slots
    return cfg


def build_backbone_configs(
    hp: W30Hyperparams | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
) -> dict[str, Config]:
    """Build parameter-matched 8-layer configs within `hp.max_param_spread` (`<= 2%`)."""

    hp = hp if hp is not None else W30Hyperparams()
    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)

    ref_cfg = make_backbone_config(BACKBONE_SWA, hp.base_dim, hp, lr)
    target = estimate_params(ref_cfg)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for backbone in backbones:
        best: Config | None = None
        best_err = float('inf')
        for dim in range(max(8, hp.base_dim - 24), hp.base_dim + 25):
            cand = make_backbone_config(backbone, dim, hp, lr)
            err = abs(estimate_params(cand) - target)
            if err < best_err:
                best, best_err = cand, err
        assert best is not None
        configs[backbone] = best
        counts[backbone] = estimate_params(best)

    if len(counts) >= 2:
        min_p, max_p = min(counts.values()), max(counts.values())
        spread = (max_p - min_p) / float(min_p)
        validation.require(
            spread <= hp.max_param_spread,
            f'parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
        )
    return configs


# ---------------------------------------------------------------------------
# Analytic Stage Memory & Pipeline Schedule Accounting
# ---------------------------------------------------------------------------


def stage_mem_bytes(
    partition: tuple[int, ...],
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    has_bridge: bool = False,
    has_local_ce: bool = False,
    has_align_next: bool = False,
    stale_tau: int = 0,
) -> list[int]:
    """Analytic full-inventory per-stage `(B, T, D)` fp32 activation ceiling (bytes).

    Counts:
    * `1` encoder skip tensor (`enc` / `enc_sg`)
    * `P_s` block activation tensors for the `P_s` layers owned by stage `s`
    * for non-final decoupled stages (`K >= 2`, `s < K - 1`):
      - `+3` tensors for DiffusionBridge (`z_tau`, detached `h_{s+1}`, bridge hidden) if `has_bridge`
      - `+1` tensor for LocalCE normed hidden if `has_local_ce`
      - `+1` tensor for detached downstream `h_{s+1}` target if `has_align_next`
    * for receiving stages (`K >= 2`, `s > 0`, `stale_tau > 0`):
      - `+stale_tau` tensors for the boundary ring buffer caching `tau` prior steps' outputs

    Vocab-wide logits `(B, T, V)` are excluded consistently across all regimes.
    Not a runtime allocation (`peak_rss_mb` is reported separately).
    """

    validation.require(len(partition) >= 1 and all(p > 0 for p in partition), f'bad partition {partition}')
    validation.require(bsz > 0 and seq_len > 0 and dim > 0, f'bad extents {(bsz, seq_len, dim)}')
    validation.require(stale_tau >= 0, f'stale_tau must be non-negative, got {stale_tau}')

    unit = bsz * seq_len * dim * 4
    k = len(partition)
    out: list[int] = []
    for s, p_s in enumerate(partition):
        n_tensors = 1 + p_s
        if k >= 2 and s < k - 1:
            if has_bridge:
                n_tensors += 3
            if has_local_ce:
                n_tensors += 1
            if has_align_next:
                n_tensors += 1
        if k >= 2 and s > 0 and stale_tau > 0:
            n_tensors += stale_tau
        out.append(int(n_tensors * unit))
    return out


def kv_bank_mem_bytes(config: Config) -> int:
    """Analytic fp32 state size (bytes) of all `SalienceKVSWABlock` KV banks (per sequence)."""

    stack = config['block_stack']
    n_kv = sum(1 for k in stack if k == 'salience_kv')
    if n_kv == 0:
        return 0
    slots = int(config.get('kv_slots', MAX_SLOTS))
    inner = int(config.get('swa_heads', 4)) * int(config.get('swa_head_dim', 8))
    # bank_k (slots, inner) + bank_v (slots, inner) + bank_s/pos/filled (3 * slots)
    return int(n_kv * (2 * slots * inner + 3 * slots) * 4)


# ---------------------------------------------------------------------------
# Batched Causal Forward (TMT0 + CausalSWA + SalienceKVSWABlock)
# ---------------------------------------------------------------------------


def forward_block_batched(
    block: Any,
    x: mx.array,
    enc: mx.array,
    causal_mask: mx.array,
    dist: mx.array,
    nonneg_dist: mx.array,
) -> mx.array:
    """Batched causal forward for `TMT0Block`, `CausalSWABlock`, or `SalienceKVSWABlock`."""

    if isinstance(block, SalienceKVSWABlock):
        return kv_batched_forward(block, x)
    if isinstance(block, (TMT0Block, CausalSWABlock)):
        return d51_k._forward_block_batched(block, x, enc, causal_mask, dist, nonneg_dist)
    raise validation.ValidationError(f'unsupported block type in w30 forward: {type(block).__name__}')


def forward_staged_batched(
    model: Model,
    token_ids: mx.array,
    partition: tuple[int, ...],
    *,
    detach_boundaries: bool = True,
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] | None = None,
    stop_after_stage: int | None = None,
) -> dict[str, Any]:
    """Batched causal forward across `K` stages with optional `stop_gradient` boundaries."""

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc.dtype)

    x = enc
    stage_outputs: list[mx.array] = []
    for s, (start, end) in enumerate(bounds):
        enc_in = mx.stop_gradient(enc) if (detach_boundaries and s > 0) else enc
        if detach_boundaries and s > 0:
            x = mx.stop_gradient(x)
        for idx in range(start, end):
            blk = model.blocks[idx]
            if capture_kv is not None and isinstance(blk, SalienceKVSWABlock):
                capture_kv.append((blk, x))
            x = forward_block_batched(blk, x, enc_in, causal_mask, dist, nonneg_dist)
        stage_outputs.append(x)
        if stop_after_stage is not None and s >= stop_after_stage:
            return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': None}

    logits = model.decoder.decode(x)
    return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': logits}


# ---------------------------------------------------------------------------
# Stop-Gradient Boundary Feature Alignment Loss (Zero Cross-Stage Backward)
# ---------------------------------------------------------------------------


def boundary_alignment_loss(
    x_pred: mx.array,
    target_sg: mx.array,
    weights: mx.array,
    *,
    mode: str = 'cosine',
) -> mx.array:
    """Lightweight stop-gradient boundary hidden feature alignment loss.

    `target_sg` is wrapped in `mx.stop_gradient` defensively so gradients NEVER cross
    into the target stage or encoder.
    """

    validation.require(mode in ALIGN_MODES, f'unknown align_mode {mode!r}')
    tgt = mx.stop_gradient(target_sg)
    mask = (weights > 0.0).astype(x_pred.dtype)
    denom = mx.maximum(mx.sum(mask), 1e-8)

    if mode == 'cosine':
        x_norm = mx.sqrt(mx.sum(x_pred * x_pred, axis = -1, keepdims = True) + 1e-8)
        t_norm = mx.sqrt(mx.sum(tgt * tgt, axis = -1, keepdims = True) + 1e-8)
        cos = mx.sum((x_pred / x_norm) * (tgt / t_norm), axis = -1)
        per_tok = 1.0 - cos
    elif mode == 'norm_mse':
        xm = x_pred - mx.mean(x_pred, axis = -1, keepdims = True)
        xs = mx.sqrt(mx.mean(xm * xm, axis = -1, keepdims = True) + 1e-5)
        tm = tgt - mx.mean(tgt, axis = -1, keepdims = True)
        ts = mx.sqrt(mx.mean(tm * tm, axis = -1, keepdims = True) + 1e-5)
        per_tok = mx.mean(((xm / xs) - (tm / ts)) ** 2, axis = -1)
    else:  # 'mse'
        per_tok = mx.mean((x_pred - tgt) ** 2, axis = -1)

    return mx.sum(per_tok * mask) / denom


# ---------------------------------------------------------------------------
# LR Schedule & Training Runners (E2E + Decoupled Async tau = 1)
# ---------------------------------------------------------------------------


def _make_lr_schedule(hp: W30Hyperparams):
    lower = max(1, int(hp.updates * 0.70))
    total = max(lower + 1, hp.updates)
    decay = max(1, total - lower)

    def lr_fn(step: mx.array) -> mx.array:
        s = step.astype(mx.float32)
        ratio = mx.clip((s - float(lower)) / float(decay), 0.0, 1.0)
        return mx.array(hp.lr, dtype = mx.float32) * (1.0 - 0.9 * ratio)

    return lr_fn


def _snapshot_params(model: Model) -> dict[str, Any]:
    return util.tree_map(lambda arr: mx.stop_gradient(arr), model.trainable_parameters())


def _run_e2e_k1(
    model: Model,
    batches: Sequence[Sequence[Any]],
    hp: W30Hyperparams,
) -> dict[str, Any]:
    dim = int(model.config['dim'])
    num_layers = len(model.blocks)
    partition = (num_layers,)
    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    max_bsz, max_seq_len = d51_w27._batch_extents(batches)

    t0 = time.perf_counter()
    for batch in batches:
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)

        def loss_fn(params: Any) -> mx.array:
            model.update(params)
            out = forward_staged_batched(model, in_ids, partition, detach_boundaries = False)
            return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

        params = model.trainable_parameters()
        loss, grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        gnorm_sq = d51_k._grad_sq_norm_mx(grads)
        clipped = i48._clip_grads(grads, hp.grad_clip)
        model.optimizer.apply(model, clipped)
        mx.eval(loss, gnorm_sq, model.trainable_parameters())
        grad_norms.append(math.sqrt(max(float(gnorm_sq.item()), 0.0)))
        total_tokens += toks
        last_loss = float(loss.item())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = d51_k._variance_and_cv(grad_norms)
    full_mem = stage_mem_bytes(partition, max_bsz, max_seq_len, dim)
    sim = d51_w29.simulated_pipeline_metrics(partition, steps = len(batches), tau = 0, uses_bridge = False)
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': 0.0,
        'align_loss': 0.0,
        'stale_boundary_drift_mse': 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': full_mem,
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'kv_bank_mem_bytes': kv_bank_mem_bytes(model.config),
        'peak_rss_mb': d51_k._peak_rss_mb(),
        **sim,
    }


def _run_decoupled(
    model: Model,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: W30Hyperparams,
    partition: tuple[int, ...],
    seed: int,
    *,
    objective: Literal['local_ce', 'diffusion', 'local_ce_boundary_align'],
    stale_tau: int = 1,
) -> dict[str, Any]:
    """Decoupled `K`-stage trainer with exact `stop_gradient` cross-stage isolation."""

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(
        objective in ('local_ce', 'diffusion', 'local_ce_boundary_align'),
        f'unknown objective {objective!r}',
    )
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = _make_lr_schedule(hp)

    use_bridge = objective == 'diffusion' and hp.diff_bridge_weight > 0.0
    use_align = objective == 'local_ce_boundary_align' and hp.align_weight > 0.0
    align_uses_next = use_align and hp.align_target in ('next_stage', 'both')
    align_uses_enc = use_align and hp.align_target in ('enc', 'both')

    bridge_w = hp.diff_bridge_weight if use_bridge else 0.0
    local_ce_w = hp.diff_local_ce_weight if objective == 'diffusion' else 1.0
    use_local_ce = local_ce_w > 0.0

    mx.random.seed(seed + 10007 + num_stages * 131)

    bridges: list[d51_k.DiffusionBridgeHead | None] = []
    local_ces: list[d51_k.LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]
    for s in range(num_stages):
        if s < num_stages - 1:
            bridges.append(d51_k.DiffusionBridgeHead(dim) if use_bridge else None)
            local_ces.append(d51_k.LocalCEHead(dim, vocab = vocab) if use_local_ce else None)
        else:
            bridges.append(None)
            local_ces.append(None)

    stale_model = build_stack_model(config, model_seed = seed) if stale_tau > 0 else None
    param_history: list[dict[str, Any]] = []

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[float] = []
    align_loss_hist: list[float] = []
    stale_drift_hist: list[float] = []
    max_bsz, max_seq_len = d51_w27._batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    stale_stop_stage = (num_stages - 1) if (use_bridge or align_uses_next) else (num_stages - 2)

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])

        if stale_tau > 0:
            assert stale_model is not None
            param_history.append(_snapshot_params(model))
            if len(param_history) > stale_tau + 1:
                param_history.pop(0)
            stale_model.update(param_history[0])
            fwd_stale = forward_staged_batched(
                stale_model, in_ids, partition, detach_boundaries = True, stop_after_stage = stale_stop_stage
            )
            enc_sg = mx.stop_gradient(fwd_stale['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd_stale['stage_outputs']]
            if step_idx >= tail_start:
                fwd_fresh = forward_staged_batched(
                    model, in_ids, partition, detach_boundaries = True, stop_after_stage = num_stages - 2
                )
                h_fresh_sg = [mx.stop_gradient(h) for h in fwd_fresh['stage_outputs']]
                drifts = [mx.mean((h_fresh_sg[b] - h_sg[b]) ** 2) for b in range(num_stages - 1)]
                mean_d = sum(drifts) / float(max(len(drifts), 1))
                mx.eval(enc_sg, *h_sg, mean_d)
                stale_drift_hist.append(float(mean_d.item()))
            else:
                mx.eval(enc_sg, *h_sg)
        else:
            fwd = forward_staged_batched(
                model, in_ids, partition, detach_boundaries = True, stop_after_stage = stale_stop_stage
            )
            enc_sg = mx.stop_gradient(fwd['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
            mx.eval(enc_sg, *h_sg)
            if step_idx >= tail_start:
                stale_drift_hist.append(0.0)

        causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc_sg.dtype)
        stage_params = d51_k._split_k_stage_params(model, partition)
        new_stages: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[mx.array] = []
        step_aligns: list[mx.array] = []
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(num_stages):
            start, _ = bounds[s]
            bridge_s = bridges[s]
            local_ce_s = local_ces[s]
            tau_s = (
                mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,))
                if bridge_s is not None else None
            )
            eps_s = mx.random.normal((bsz, seq_len, dim)) if bridge_s is not None else None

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
                _bridge: d51_k.DiffusionBridgeHead | None = bridge_s,
                _local_ce: d51_k.LocalCEHead | None = local_ce_s,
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
                    x = forward_block_batched(blk, x, enc_local, causal_mask, dist, nonneg_dist)

                if _s == num_stages - 1:
                    model.decoder.update(st['decoder'])
                    return d51_k._weighted_ce(model.decoder.decode(x), tgt_ids, weights)

                total = mx.array(0.0, dtype = x.dtype)
                if _bridge is not None:
                    assert _tau is not None and _eps is not None
                    _bridge.update(b_in['aux']['bridge'])
                    b_loss, _ = d51_k._diffusion_bridge_loss_and_mse(
                        _bridge, x, h_sg[_s + 1], weights, _tau, _eps
                    )
                    total = total + bridge_w * b_loss
                if _local_ce is not None:
                    _local_ce.update(b_in['aux']['local_ce'])
                    total = total + local_ce_w * d51_k._weighted_ce(_local_ce(x), tgt_ids, weights)
                if use_align:
                    a_terms: list[mx.array] = []
                    if align_uses_next:
                        a_terms.append(
                            boundary_alignment_loss(x, h_sg[_s + 1], weights, mode = hp.align_mode)
                        )
                    if align_uses_enc:
                        a_terms.append(
                            boundary_alignment_loss(x, enc_sg, weights, mode = hp.align_mode)
                        )
                    a_loss = sum(a_terms) / float(len(a_terms))
                    total = total + hp.align_weight * a_loss
                return total

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + d51_k._grad_sq_norm_mx(grads_s['stage'])

            if s < num_stages - 1 and step_idx >= tail_start:
                if bridge_s is not None:
                    assert tau_s is not None and eps_s is not None
                    _, raw_mse = d51_k._diffusion_bridge_loss_and_mse(
                        bridge_s, h_sg[s], h_sg[s + 1], weights, tau_s, eps_s
                    )
                    step_raw_mses.append(raw_mse)
                if use_align:
                    a_eval_terms: list[mx.array] = []
                    if align_uses_next:
                        a_eval_terms.append(
                            boundary_alignment_loss(h_sg[s], h_sg[s + 1], weights, mode = hp.align_mode)
                        )
                    if align_uses_enc:
                        a_eval_terms.append(
                            boundary_alignment_loss(h_sg[s], enc_sg, weights, mode = hp.align_mode)
                        )
                    step_aligns.append(sum(a_eval_terms) / float(len(a_eval_terms)))

            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            updated_bundle = stage_opts[s].apply_gradients(clipped_s, bundle)
            new_stages.append(updated_bundle['stage'])
            if bridge_s is not None:
                bridge_s.update(updated_bundle['aux']['bridge'])
            if local_ce_s is not None:
                local_ce_s.update(updated_bundle['aux']['local_ce'])
            if s == num_stages - 1:
                last_loss_mx = loss_s

        model.update(d51_k._merge_k_stage_params(new_stages))
        mx.eval(
            step_grad_sq_mx,
            last_loss_mx,
            *step_raw_mses,
            *step_aligns,
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[b.trainable_parameters() for b in bridges if b is not None],
            *[c.trainable_parameters() for c in local_ces if c is not None],
        )
        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        if step_raw_mses:
            boundary_mse_hist.append(
                sum(float(m.item()) for m in step_raw_mses) / float(len(step_raw_mses))
            )
        if step_aligns:
            align_loss_hist.append(
                sum(float(a.item()) for a in step_aligns) / float(len(step_aligns))
            )
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = d51_k._variance_and_cv(grad_norms)
    full_mem = stage_mem_bytes(
        partition,
        max_bsz,
        max_seq_len,
        dim,
        has_bridge = use_bridge,
        has_local_ce = use_local_ce,
        has_align_next = align_uses_next,
        stale_tau = stale_tau,
    )
    uses_downstream_dep = use_bridge or align_uses_next
    sim = d51_w29.simulated_pipeline_metrics(
        partition, steps = len(batches), tau = stale_tau, uses_bridge = uses_downstream_dep
    )
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': sum(boundary_mse_hist) / max(len(boundary_mse_hist), 1) if boundary_mse_hist else 0.0,
        'align_loss': sum(align_loss_hist) / max(len(align_loss_hist), 1) if align_loss_hist else 0.0,
        'stale_boundary_drift_mse': sum(stale_drift_hist) / max(len(stale_drift_hist), 1) if stale_drift_hist else 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': full_mem,
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'kv_bank_mem_bytes': kv_bank_mem_bytes(model.config),
        'peak_rss_mb': d51_k._peak_rss_mb(),
        **sim,
    }


# ---------------------------------------------------------------------------
# Batched Evaluation (Recall @16/@48/@80 + Bank Hits + Prose BPB)
# ---------------------------------------------------------------------------


def evaluate_span_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str]],
    span: int,
) -> dict[str, float]:
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] = []
    out = forward_staged_batched(
        model,
        mx.array(rows, dtype = mx.int32),
        (len(model.blocks),),
        detach_boundaries = False,
        capture_kv = capture_kv,
    )
    logits = out['logits']
    mx.eval(logits)

    choice = exact = 0
    for i, (_, prompt, answer) in enumerate(probes):
        c_ok, e_ok = i48._choice_correct(logits[i, len(prompt) - 1], answer)
        choice += int(c_ok)
        exact += int(e_ok)

    res: dict[str, float] = {
        'choice_acc': choice / float(len(probes)),
        'exact_acc': exact / float(len(probes)),
    }
    if capture_kv:
        blk, hidden = capture_kv[-1]
        answer_pos = mx.array([len(prompt) - 1 for _, prompt, _ in probes], dtype = mx.int32)
        hits = w29_kv.bank_hits(blk, hidden, answer_pos, answer_pos - span)
        mx.eval(hits)
        res['bank_hit'] = float(mx.mean(hits.astype(mx.float32)).item())
    return res


def evaluate_model(model: Model, datasets: dict[str, Any], hp: W30Hyperparams) -> dict[str, float]:
    t0 = time.perf_counter()
    n_layers = len(model.blocks)
    recall: dict[str, float] = {}
    exact: dict[str, float] = {}
    bank_hits_out: dict[str, float] = {}

    for span in hp.eval_spans:
        res = evaluate_span_probes(model, datasets['eval_assoc'][span], span)
        recall[f'span{span}'] = res['choice_acc']
        exact[f'span{span}'] = res['exact_acc']
        if 'bank_hit' in res:
            bank_hits_out[f'bank_hit_span{span}'] = res['bank_hit']

    t_bpb = time.perf_counter()
    logits_fn = lambda ids: forward_staged_batched(
        model, ids, (n_layers,), detach_boundaries = False
    )['logits']
    prose_bpb = d51_k._evaluate_batched_prose_bpb(logits_fn, datasets['eval_prose'])
    bpb_sec = max(time.perf_counter() - t_bpb, 1e-9)
    prose_targets = sum(max(0, len(doc) - 1) for doc in datasets['eval_prose'])
    eval_sec = max(time.perf_counter() - t0, 1e-9)

    in_win = [recall[f'span{s}'] for s in hp.eval_spans if s < hp.swa_window]
    beyond = [recall[f'span{s}'] for s in hp.eval_spans if s > hp.swa_window]

    out: dict[str, float] = {f'recall_{k}': v for k, v in recall.items()}
    out.update({f'exact_{k}': v for k, v in exact.items()})
    out.update(bank_hits_out)
    out['recall_in_window'] = sum(in_win) / float(len(in_win)) if in_win else float('nan')
    out['recall_beyond'] = sum(beyond) / float(len(beyond)) if beyond else float('nan')
    out['prose_bpb'] = float(prose_bpb)
    out['eval_tokens_per_sec'] = float(prose_targets) / bpb_sec
    out['eval_sec'] = eval_sec
    return out


# ---------------------------------------------------------------------------
# Single Cell & Multi-Seed Runner
# ---------------------------------------------------------------------------


def run_cell(
    backbone: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: W30Hyperparams,
) -> dict[str, Any]:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    validation.require(regime in REGIME_SPECS, f'unknown regime {regime!r}')
    partition, objective, tau = REGIME_SPECS[regime]

    model = build_stack_model(config, model_seed = seed)
    n_params = d51_k._count_trainable_params(model)
    batches = datasets['batches']

    if objective == 'e2e':
        stats = _run_e2e_k1(model, batches, hp)
    else:
        stats = _run_decoupled(
            model,
            config,
            batches,
            hp,
            partition,
            seed,
            objective = objective,  # type: ignore[arg-type]
            stale_tau = tau,
        )

    ev = evaluate_model(model, datasets, hp)
    return {
        'cell': cell_key(backbone, regime),
        'backbone': backbone,
        'regime': regime,
        'objective': objective,
        'k': len(partition),
        'partition': list(partition),
        'tau': tau,
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        'block_stack': list(config['block_stack']),
        **ev,
        **stats,
    }


def _cell_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, backbone, regime, config, hp, verbose = args
    datasets = w26_bench.build_seed_datasets(seed, hp)  # type: ignore[arg-type]
    row = run_cell(backbone, regime, config, seed, datasets, hp)
    if verbose:
        hit_str = (
            f" hit48={row['bank_hit_span48']*100:4.0f}% hit80={row['bank_hit_span80']*100:4.0f}%"
            if 'bank_hit_span48' in row else ''
        )
        print(
            f"[seed={seed} {backbone:28s} {regime:22s}] "
            f"r16={row['recall_span16']*100:5.1f}% "
            f"r48={row['recall_span48']*100:5.1f}% "
            f"r80={row['recall_span80']*100:5.1f}% "
            f"bpb={row['prose_bpb']:.3f} "
            f"mem={row['stage_mem_peak_bytes']/1024:.1f}KB "
            f"({row['train_sec']:.1f}s){hit_str}",
            flush = True,
        )
    return row


# ---------------------------------------------------------------------------
# Statistics (Exact df = n - 1 Paired-t + Holm-Bonferroni, Standard 95% Paired CI)
# ---------------------------------------------------------------------------


def _paired_contrast_row(
    by_cell: dict[str, dict[int, dict[str, Any]]],
    cell_a: str,
    cell_b: str,
    metric: str,
    seeds: Sequence[int],
    label: str,
) -> dict[str, Any]:
    vals_a = [float(by_cell[cell_a][s][metric]) for s in seeds]
    vals_b = [float(by_cell[cell_b][s][metric]) for s in seeds]
    summary = i48.paired_t_summary(vals_a, vals_b)
    summary['comparison'] = label
    summary['cell_a'] = cell_a
    summary['cell_b'] = cell_b
    summary['metric'] = metric
    return summary


def _holm_family(rows: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni to `p_raw` ONLY; strip non-simultaneous `holm_ci_*` fields."""

    annotated = i48.holm_bonferroni(rows, alpha = alpha)
    for r in annotated:
        r.pop('holm_ci_low', None)
        r.pop('holm_ci_high', None)
        r.pop('holm_alpha', None)
    return annotated


def summarize_results(
    runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    backbones: Sequence[str],
    regimes: Sequence[str],
) -> dict[str, Any]:
    by_cell: dict[str, dict[int, dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r['cell'], {})[int(r['seed'])] = r

    scalar_keys = (
        'recall_span16',
        'recall_span48',
        'recall_span80',
        'recall_beyond',
        'recall_in_window',
        'prose_bpb',
        'train_tokens_per_sec',
        'eval_tokens_per_sec',
        'train_sec',
        'final_loss',
        'bridge_mse',
        'align_loss',
        'stale_boundary_drift_mse',
        'stage_mem_peak_bytes',
        'kv_bank_mem_bytes',
        'peak_rss_mb',
        'sim_sync_bubble_c0',
        'sim_speedup_vs_tau0_c0',
        'sim_bubble_eliminated_c0',
        'sim_sync_bubble_c4',
        'sim_speedup_vs_tau0_c4',
        'sim_bubble_eliminated_c4',
        'bank_hit_span48',
        'bank_hit_span80',
    )

    cell_summaries: dict[str, Any] = {}
    for backbone in backbones:
        for regime in regimes:
            ck = cell_key(backbone, regime)
            if ck not in by_cell:
                continue
            ordered = [by_cell[ck][int(s)] for s in seeds]
            metrics: dict[str, Any] = {}
            for k in scalar_keys:
                if k not in ordered[0]:
                    continue
                vals = [float(row[k]) for row in ordered]
                mean = sum(vals) / float(len(vals))
                sd = (
                    math.sqrt(sum((v - mean) ** 2 for v in vals) / float(len(vals) - 1))
                    if len(vals) > 1 else 0.0
                )
                metrics[k] = {'mean': mean, 'sd': sd, 'values': vals}
            cell_summaries[ck] = {
                'backbone': backbone,
                'regime': regime,
                'objective': ordered[0]['objective'],
                'k': ordered[0]['k'],
                'partition': ordered[0]['partition'],
                'tau': ordered[0]['tau'],
                'dim': ordered[0]['dim'],
                'params': ordered[0]['params'],
                'stage_mem_bytes': ordered[0]['stage_mem_bytes'],
                'metrics': metrics,
            }

    families: dict[str, dict[str, list[dict[str, Any]]]] = {
        'family_a_vs_e2e': {},
        'family_b_salience_vs_swa': {},
        'family_c_objectives': {},
        'family_d_partitions': {},
    }

    if len(seeds) >= 2 and runs:
        present_holm = [m for m in HOLM_METRICS if m in runs[0]]
        for metric in present_holm:
            # Family A: decoupled regimes vs e2e_k1 within each backbone
            fam_a: list[dict[str, Any]] = []
            for b in backbones:
                base_k = cell_key(b, 'e2e_k1')
                if base_k not in by_cell:
                    continue
                for r in regimes:
                    if r == 'e2e_k1':
                        continue
                    ck = cell_key(b, r)
                    if ck in by_cell:
                        fam_a.append(_paired_contrast_row(by_cell, ck, base_k, metric, seeds, f'{b}: {r} - e2e_k1'))
            families['family_a_vs_e2e'][metric] = _holm_family(fam_a)

            # Family B: salience_kv rear upgrade vs swa at each matched regime
            fam_b: list[dict[str, Any]] = []
            if BACKBONE_SALIENCE in backbones and BACKBONE_SWA in backbones:
                for r in regimes:
                    ca = cell_key(BACKBONE_SALIENCE, r)
                    cb = cell_key(BACKBONE_SWA, r)
                    if ca in by_cell and cb in by_cell:
                        fam_b.append(_paired_contrast_row(by_cell, ca, cb, metric, seeds, f'{r}: salience_kv - swa'))
            families['family_b_salience_vs_swa'][metric] = _holm_family(fam_b)

            # Family C: objective comparisons at matched (backbone, partition)
            fam_c: list[dict[str, Any]] = []
            obj_pairs = (
                ('align_k2_35_tau1', 'local_ce_k2_35_tau1'),
                ('align_k4_1124_tau1', 'local_ce_k4_1124_tau1'),
                ('local_ce_k2_35_tau1', 'diffusion_k2_35_tau1'),
                ('local_ce_k4_1124_tau1', 'diffusion_k4_1124_tau1'),
                ('align_k2_35_tau1', 'diffusion_k2_35_tau1'),
                ('align_k4_1124_tau1', 'diffusion_k4_1124_tau1'),
            )
            for b in backbones:
                for ra, rb in obj_pairs:
                    ca, cb = cell_key(b, ra), cell_key(b, rb)
                    if ca in by_cell and cb in by_cell:
                        fam_c.append(_paired_contrast_row(by_cell, ca, cb, metric, seeds, f'{b}: {ra} - {rb}'))
            families['family_c_objectives'][metric] = _holm_family(fam_c)

            # Family D: partition scaling K=4 [1,1,2,4] vs K=2 [3,5]
            fam_d: list[dict[str, Any]] = []
            part_pairs = (
                ('local_ce_k4_1124_tau1', 'local_ce_k2_35_tau1'),
                ('diffusion_k4_1124_tau1', 'diffusion_k2_35_tau1'),
                ('align_k4_1124_tau1', 'align_k2_35_tau1'),
            )
            for b in backbones:
                for ra, rb in part_pairs:
                    ca, cb = cell_key(b, ra), cell_key(b, rb)
                    if ca in by_cell and cb in by_cell:
                        fam_d.append(_paired_contrast_row(by_cell, ca, cb, metric, seeds, f'{b}: {ra} - {rb}'))
            families['family_d_partitions'][metric] = _holm_family(fam_d)

    param_counts = {
        b: cell_summaries[cell_key(b, regimes[0])]['params']
        for b in backbones
        if cell_key(b, regimes[0]) in cell_summaries
    }
    param_spread = (
        (max(param_counts.values()) - min(param_counts.values())) / float(min(param_counts.values()))
        if len(param_counts) >= 2 else 0.0
    )

    return {
        'seeds': list(seeds),
        'backbones': list(backbones),
        'regimes': list(regimes),
        'param_counts': param_counts,
        'param_spread': param_spread,
        'cells': cell_summaries,
        'paired_families': families,
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: W30Hyperparams | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
    regimes: Sequence[str] = REGIME_ORDER,
    cell_pairs: Sequence[tuple[str, str]] | None = None,
    workers: int = 3,
    output_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    verbose: bool = True,
) -> dict[str, Any]:
    hp = hp if hp is not None else W30Hyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked_seeds = verify_seed_split(seeds, mode)

    if cell_pairs is not None:
        pairs_t = tuple((str(b), str(r)) for b, r in cell_pairs)
        backbones_t = tuple(dict.fromkeys(b for b, _ in pairs_t))
        regimes_t = tuple(dict.fromkeys(r for _, r in pairs_t))
    else:
        backbones_t = tuple(backbones)
        regimes_t = tuple(regimes)
        pairs_t = tuple((b, r) for b in backbones_t for r in regimes_t)

    if output_path is not None:
        out_check = Path(output_path)
        if out_check.exists():
            raise FileExistsError(f'output file already exists and will not be overwritten: {out_check}')

    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    configs = build_backbone_configs(hp, backbones_t)
    t0 = time.perf_counter()

    tasks = [
        (s, b, r, configs[b], hp, verbose)
        for s in checked_seeds
        for b, r in pairs_t
    ]
    n_workers = max(1, min(int(workers), len(tasks)))
    runs: list[dict[str, Any]] = []
    if n_workers == 1:
        for task in tasks:
            runs.append(_cell_worker(task))
    else:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = n_workers, mp_context = ctx) as pool:
            for row in pool.map(_cell_worker, tasks):
                runs.append(row)

    # Verify identical token/update budget across all cells within each seed
    budgets_by_seed: dict[int, tuple[int, int]] = {}
    for row in runs:
        s = int(row['seed'])
        b = (int(row['train_tokens']), int(row['train_updates']))
        if s not in budgets_by_seed:
            budgets_by_seed[s] = b
        else:
            validation.require(
                b == budgets_by_seed[s],
                f"training budget mismatch on seed {s}: {row['backbone']}/{row['regime']}",
            )

    wall_sec = time.perf_counter() - t0
    summary = summarize_results(runs, checked_seeds, backbones_t, regimes_t)

    payload: dict[str, Any] = {
        'wave': 'w30_d51_d52_salience_kv_pipeline_recall',
        'mode': mode,
        'seeds': list(checked_seeds),
        'workers': n_workers,
        'wall_sec': wall_sec,
        'hyperparams': asdict(hp),
        'configs': {k: {ck: (list(cv) if isinstance(cv, tuple) else cv) for ck, cv in v.items()} for k, v in configs.items()},
        'runs': runs,
        'summary': summary,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents = True, exist_ok = True)
        fd = os.open(str(out), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
            handle.write(json.dumps(payload, indent = 2) + '\n')
    return payload
