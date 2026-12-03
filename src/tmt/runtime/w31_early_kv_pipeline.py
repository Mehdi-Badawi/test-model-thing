"""Wave 31 Partner (`D#51 x D#52`): Early-Stage `SalienceKVSWABlock` & Periodic Retrieval Feedback
in Decoupled `K = 4 [1,1,2,4]` Async Pipelines.

Wave 30 (`5ddc8c92`) proved that rear `SalienceKVSWABlock` boosts end-to-end (`e2e_k1`)
beyond-window recall (`+14.27 pp`, `38.96%` vs `24.69%`, `p_holm = 0.00676`) but collapses to
`25.00-29.06%` under stop-gradient `tau = 1` pipeline decoupling despite `69.8%` `@48` bank hit.

Wave 31 tests two principled recovery mechanisms on 8-layer `K = 4 [1,1,2,4]` (`tau = 1`) pipelines
with parameter-matched backbones (`<= 2.0%` spread vs `tmt0x7+swa`):
1. `early_stage_kv`: Stage 0 holds `SalienceKVSWABlock` directly on top of `encoder.embed` before
   the first stop-gradient boundary (`salience_kv + 6 x tmt0 + swa`), preserving exact `0.0`
   cross-stage gradients on `100%` of steps, optionally paired with stop-gradient Stage-0 boundary
   forwarding (`h0_fwd_k4_1124_tau1`).
2. `periodic_feedback_kv`: `1`-in-`8` (`12.5%`) periodic synchronous end-to-end steps alongside
   `7/8` (`87.5%`) purely decoupled `local_ce` `tau = 1` steps (exact `0.0` cross-stage gradients
   on `87.5%` of steps), disclosing exact `sync_fraction <= 0.125`, decoupled vs sync-step analytic
   memory ceilings, and pure-decoupled vs mixed-schedule analytic DAG metrics separately.

Explicit Trainer vs DAG Schedule Scope:
- The single-process CPU trainer emulates `tau = 1` boundary staleness via lagged-weight
  recomputation (`trainer_lag_impl = 'lagged_weight_recomputation'`), re-evaluating upstream
  stages on the current batch with `tau = 1`-lagged weights `theta_{t-1}`.
- Simulated pipeline bubble and speedup metrics (`sim_*`, `sim_schedule_kind =
  'analytic_discrete_event_dag'`) model a multi-device discrete-event DAG schedule with `tau = 1`
  cached boundary activation ring buffers (no recomputation). They are analytic schedule models,
  never multi-GPU wall-clock measurements.

Builds strictly on frozen Wave 26/27/28/29 showcase (`35c8e37e`) modules without modifying any
prior-wave file.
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
HELDOUT_SEEDS: tuple[int, ...] = (33201, 33212, 33223, 33234, 33245)
W30_HELDOUT_SEEDS: tuple[int, ...] = (28401, 28412, 28423, 28434, 28445)
PRIOR_HELDOUT_SEEDS: frozenset[int] = (
    frozenset(i48.HELD_OUT_SEEDS)
    | frozenset(w26_bench.HELDOUT_SEEDS)
    | frozenset(d51_k.HELDOUT_SEEDS)
    | frozenset(d51_w27.HELDOUT_SEEDS)
    | frozenset(d51_w28.HELDOUT_SEEDS)
    | frozenset(d51_w29.HELDOUT_SEEDS)
    | frozenset(w29_kv.HELDOUT_SEEDS)
    | frozenset(W30_HELDOUT_SEEDS)
)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w31_d51_d52_early_kv_pipeline.lock')

SPANS: tuple[int, ...] = (16, 48, 80)
SWA_WINDOW: int = LOCAL_WINDOW
CHANCE: float = 0.25

# ---------------------------------------------------------------------------
# Backbones & Regimes
# ---------------------------------------------------------------------------

BACKBONE_SWA = 'tmt0x7+swa'
BACKBONE_REAR_KV = 'rear_salience_kv'
BACKBONE_EARLY_KV = 'early_stage_kv'

BACKBONE_STACKS: dict[str, tuple[str, ...]] = {
    BACKBONE_SWA: ('tmt0',) * 7 + ('swa',),
    BACKBONE_REAR_KV: ('tmt0',) * 6 + ('swa', 'salience_kv'),
    BACKBONE_EARLY_KV: ('salience_kv',) + ('tmt0',) * 6 + ('swa',),
}
BACKBONE_ORDER: tuple[str, ...] = (BACKBONE_SWA, BACKBONE_REAR_KV, BACKBONE_EARLY_KV)

# regime -> (partition, objective, tau)
REGIME_SPECS: dict[str, tuple[tuple[int, ...], str, int]] = {
    'e2e_k1': ((8,), 'e2e', 0),
    'local_ce_k4_1124_tau1': ((1, 1, 2, 4), 'local_ce', 1),
    'h0_fwd_k4_1124_tau1': ((1, 1, 2, 4), 'local_ce_h0_fwd', 1),
    'periodic_fb_k4_1124_tau1': ((1, 1, 2, 4), 'periodic_e2e_local_ce', 1),
}
REGIME_ORDER: tuple[str, ...] = tuple(REGIME_SPECS.keys())

# Focused 10-cell experimental matrix (50 held-out cell-seeds across n = 5):
FOCUSED_CELL_PAIRS: tuple[tuple[str, str], ...] = (
    (BACKBONE_SWA, 'e2e_k1'),
    (BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
    (BACKBONE_SWA, 'periodic_fb_k4_1124_tau1'),
    (BACKBONE_REAR_KV, 'e2e_k1'),
    (BACKBONE_REAR_KV, 'local_ce_k4_1124_tau1'),
    (BACKBONE_REAR_KV, 'periodic_fb_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'e2e_k1'),
    (BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),
    (BACKBONE_EARLY_KV, 'periodic_fb_k4_1124_tau1'),
)

H0_FWD_MODES: tuple[str, ...] = ('none', 'skip_anchor', 'rear_residual', 'both')

HOLM_METRICS: tuple[str, ...] = (
    'recall_span16',
    'recall_span48',
    'recall_span80',
    'recall_beyond',
    'prose_bpb',
)

# Exact pre-registered Holm family sizes (per metric), enforced by unit tests & prereg.
EXPECTED_FAMILY_SIZES: dict[str, int] = {
    'family_a_decoupling_recovery': 5,
    'family_b_gap_to_e2e': 6,
    'family_c_kv_vs_swa': 6,
}


@dataclass(frozen = True)
class W31Hyperparams:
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
    # Stage-0 boundary forwarding (dev-calibrated strictly on DEV_SEEDS = (11, 22, 33))
    h0_fwd_mode: str = 'rear_residual'
    h0_fwd_alpha: float = 0.5
    # Periodic sparse E2E feedback cadence: 1-in-8 steps (12.5% sync, 87.5% purely decoupled)
    periodic_sync_every: int = 8


def cell_key(backbone: str, regime: str) -> str:
    return f'{backbone}::{regime}'


# ---------------------------------------------------------------------------
# Seed Split, Single-Attempt O_EXCL Lock, and Atomic O_EXCL JSON Write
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
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W31 held-out seeds overlap a prior wave')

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


def write_json_excl(out_path: Path, payload: dict[str, Any]) -> Path:
    """Atomically create a new JSON file with `O_CREAT | O_EXCL`, refusing to overwrite."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(str(out_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'refusing to overwrite existing output file at {out_path}'
        ) from exc
    with os.fdopen(fd, 'w', encoding = 'utf-8') as handle:
        json.dump(payload, handle, indent = 2)
        handle.write('\n')
    return out_path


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


def make_backbone_config(backbone: str, dim: int, hp: W31Hyperparams, lr: tuple[int, int, float]) -> Config:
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
    hp: W31Hyperparams | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
) -> dict[str, Config]:
    """Build parameter-matched 8-layer configs within `hp.max_param_spread` (`<= 2%`)."""

    hp = hp if hp is not None else W31Hyperparams()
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
# Analytic Stage Memory & Discrete-Event DAG Schedule Accounting
# ---------------------------------------------------------------------------


def stage_mem_bytes(
    partition: tuple[int, ...],
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    has_local_ce: bool = False,
    h0_fwd_mode: str = 'none',
    stale_tau: int = 0,
) -> list[int]:
    """Analytic full-inventory per-stage `(B, T, D)` fp32 activation ceiling (bytes).

    Counts:
    * `1` skip tensor (`enc_sg`, or `h0_sg` when `h0_fwd_mode in ('skip_anchor', 'both')`)
    * `P_s` block activation tensors for the `P_s` layers owned by stage `s`
    * for non-final decoupled stages (`K >= 2`, `s < K - 1`):
      - `+1` tensor for LocalCE normed hidden if `has_local_ce`
    * for the final decoupled stage (`K >= 2`, `s == K - 1`):
      - `+1` tensor for detached `h0_sg` residual skip if `h0_fwd_mode == 'rear_residual'`
        (when `h0_fwd_mode == 'both'`, `h0_sg` already serves as the stage's skip tensor)
    * for receiving stages (`K >= 2`, `s > 0`, `stale_tau > 0`):
      - `+stale_tau` tensors for the boundary ring buffer caching `tau` prior steps' outputs

    Vocab-wide logits `(B, T, V)` are excluded consistently across all regimes.
    Not a runtime allocation (`peak_rss_mb` is reported separately).
    """

    validation.require(len(partition) >= 1 and all(p > 0 for p in partition), f'bad partition {partition}')
    validation.require(bsz > 0 and seq_len > 0 and dim > 0, f'bad extents {(bsz, seq_len, dim)}')
    validation.require(stale_tau >= 0, f'stale_tau must be non-negative, got {stale_tau}')
    validation.require(h0_fwd_mode in H0_FWD_MODES, f'unknown h0_fwd_mode {h0_fwd_mode!r}')

    unit = bsz * seq_len * dim * 4
    k = len(partition)
    out: list[int] = []
    for s, p_s in enumerate(partition):
        n_tensors = 1 + p_s
        if k >= 2 and s < k - 1 and has_local_ce:
            n_tensors += 1
        if k >= 2 and s == k - 1 and h0_fwd_mode == 'rear_residual':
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


def mixed_periodic_pipeline_metrics(
    partition: tuple[int, ...],
    *,
    total_steps: int,
    sync_steps: int,
    tau: int = 1,
) -> dict[str, float]:
    """Analytic discrete-event DAG schedule metrics for mixed decoupled + periodic-sync training.

    Computes BOTH:
    1. Pure decoupled `tau = 1` DAG metrics (`sim_decoupled_*`), representing the `1 - f`
       decoupled steps in isolation.
    2. Mixed-schedule effective DAG metrics (`sim_*`), explicitly accounting for the
       `f = sync_steps / total_steps` synchronous E2E flush steps (`tau = 0` full cross-stage
       forward + backward makespan) alongside `(1 - f)` decoupled `tau = 1` steps.

    Analytic discrete-event schedule model, never a multi-GPU measurement.
    """

    validation.require(total_steps > 0 and 0 <= sync_steps <= total_steps, 'invalid step counts')
    f = float(sync_steps) / float(total_steps)
    sim_dec = d51_w29.simulated_pipeline_metrics(partition, steps = total_steps, tau = tau, uses_bridge = False)
    sim_tau0 = d51_w29.simulated_pipeline_metrics(partition, steps = total_steps, tau = 0, uses_bridge = False)

    k = len(partition)
    total_layers = sum(partition)
    total_work = float(3 * total_layers)

    out: dict[str, float] = {
        'sim_decoupled_sync_bubble_c0': float(sim_dec['sim_sync_bubble_c0']),
        'sim_decoupled_sync_bubble_c4': float(sim_dec['sim_sync_bubble_c4']),
        'sim_decoupled_speedup_vs_tau0_c0': float(sim_dec['sim_speedup_vs_tau0_c0']),
        'sim_decoupled_speedup_vs_tau0_c4': float(sim_dec['sim_speedup_vs_tau0_c4']),
    }
    if sync_steps == 0:
        out['sim_sync_bubble_c0'] = float(sim_dec['sim_sync_bubble_c0'])
        out['sim_sync_bubble_c4'] = float(sim_dec['sim_sync_bubble_c4'])
        out['sim_speedup_vs_tau0_c0'] = float(sim_dec['sim_speedup_vs_tau0_c0'])
        out['sim_speedup_vs_tau0_c4'] = float(sim_dec['sim_speedup_vs_tau0_c4'])
        return out

    # On each synchronous E2E step, all K stages must serialize forward + backward + 2*(K-1)*comm_lat:
    # per-step E2E flush makespan = 3 * sum(P_s) + 2 * (K - 1) * c.
    # On each decoupled tau=1 step, steady-state per-step makespan is `M_dec(c) = total_time_dec / steps`.
    # Reference all-tau=0 baseline per-step makespan is `M_tau0(c) = total_time_tau0 / steps`.
    for c_lat, tag in ((0, 'c0'), (4, 'c4')):
        m_tau0 = float(sim_tau0[f'sim_makespan_{tag}']) / float(total_steps)
        m_dec = float(sim_dec[f'sim_makespan_{tag}']) / float(total_steps)
        m_e2e_flush = total_work + float(2 * max(k - 1, 0) * c_lat)
        m_eff = (1.0 - f) * m_dec + f * m_e2e_flush
        # Effective sync bubble: weighted fraction of stage-time spent waiting on sync flushes
        # (decoupled steps have sim_dec bubble; sync flush steps wait `(k * m_e2e_flush - total_work) / (k * m_e2e_flush)`).
        b_dec = float(sim_dec[f'sim_sync_bubble_{tag}'])
        b_e2e_flush = max(0.0, (float(k) * m_e2e_flush - total_work) / max(float(k) * m_e2e_flush, 1e-9))
        eff_bubble = (1.0 - f) * b_dec + f * b_e2e_flush
        out[f'sim_sync_bubble_{tag}'] = eff_bubble
        out[f'sim_speedup_vs_tau0_{tag}'] = m_tau0 / max(m_eff, 1e-9)

    return out


# ---------------------------------------------------------------------------
# Batched Causal Forward (TMT0 + CausalSWA + SalienceKVSWABlock + h0_fwd)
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
    raise validation.ValidationError(f'unsupported block type in w31 forward: {type(block).__name__}')


def forward_staged_batched(
    model: Model,
    token_ids: mx.array,
    partition: tuple[int, ...],
    *,
    detach_boundaries: bool = True,
    h0_fwd_mode: str = 'none',
    h0_fwd_alpha: float = 1.0,
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] | None = None,
    stop_after_stage: int | None = None,
) -> dict[str, Any]:
    """Batched causal forward across `K` stages with optional `stop_gradient` boundaries
    and optional Stage-0 boundary forwarding (`h0_fwd_mode`).
    """

    validation.require(h0_fwd_mode in H0_FWD_MODES, f'unknown h0_fwd_mode {h0_fwd_mode!r}')
    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc.dtype)

    x = enc
    stage_outputs: list[mx.array] = []
    h0: mx.array | None = None

    for s, (start, end) in enumerate(bounds):
        if s == 0:
            enc_in = enc
        else:
            if h0_fwd_mode in ('skip_anchor', 'both'):
                assert h0 is not None
                enc_in = mx.stop_gradient(h0) if detach_boundaries else h0
            else:
                enc_in = mx.stop_gradient(enc) if detach_boundaries else enc
            if detach_boundaries:
                x = mx.stop_gradient(x)

        for idx in range(start, end):
            blk = model.blocks[idx]
            if capture_kv is not None and isinstance(blk, SalienceKVSWABlock):
                capture_kv.append((blk, x))
            x = forward_block_batched(blk, x, enc_in, causal_mask, dist, nonneg_dist)

        if s == 0:
            h0 = x
        stage_outputs.append(x)
        if stop_after_stage is not None and s >= stop_after_stage:
            return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': None}

    if h0_fwd_mode in ('rear_residual', 'both') and h0 is not None and h0_fwd_alpha != 0.0:
        h0_res = mx.stop_gradient(h0) if detach_boundaries else h0
        x = x + mx.array(h0_fwd_alpha, dtype = x.dtype) * h0_res

    logits = model.decoder.decode(x)
    return {'enc': enc, 'stage_outputs': stage_outputs, 'logits': logits}


# ---------------------------------------------------------------------------
# LR Schedule & Training Runners (E2E, Decoupled tau=1, Periodic Feedback)
# ---------------------------------------------------------------------------


def _make_lr_schedule(hp: W31Hyperparams):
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
    hp: W31Hyperparams,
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
        'sync_steps': len(batches),
        'decoupled_steps': 0,
        'sync_fraction': 1.0,
        'trainer_lag_impl': 'none',
        'sim_schedule_kind': 'analytic_discrete_event_dag',
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'stale_boundary_drift_mse': 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': full_mem,
        'decoupled_step_mem_peak_bytes': int(max(full_mem)),
        'sync_step_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'kv_bank_mem_bytes': kv_bank_mem_bytes(model.config),
        'peak_rss_mb': d51_k._peak_rss_mb(),
        'sim_decoupled_sync_bubble_c0': float(sim['sim_sync_bubble_c0']),
        'sim_decoupled_sync_bubble_c4': float(sim['sim_sync_bubble_c4']),
        'sim_decoupled_speedup_vs_tau0_c0': float(sim['sim_speedup_vs_tau0_c0']),
        'sim_decoupled_speedup_vs_tau0_c4': float(sim['sim_speedup_vs_tau0_c4']),
        'sim_sync_bubble_c0': float(sim['sim_sync_bubble_c0']),
        'sim_sync_bubble_c4': float(sim['sim_sync_bubble_c4']),
        'sim_speedup_vs_tau0_c0': float(sim['sim_speedup_vs_tau0_c0']),
        'sim_speedup_vs_tau0_c4': float(sim['sim_speedup_vs_tau0_c4']),
    }


def _run_decoupled_or_periodic(
    model: Model,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: W31Hyperparams,
    partition: tuple[int, ...],
    seed: int,
    *,
    objective: Literal['local_ce', 'local_ce_h0_fwd', 'periodic_e2e_local_ce'],
    stale_tau: int = 1,
) -> dict[str, Any]:
    """Decoupled `K`-stage trainer (`tau = 1`) with optional Stage-0 boundary forwarding
    (`local_ce_h0_fwd`, exact `0.0` cross-stage gradients) or periodic `1`-in-`N` synchronous
    E2E feedback (`periodic_e2e_local_ce`, exact `0.0` cross-stage gradients on `(N-1)/N` steps).

    Trainer lag implementation: `lagged_weight_recomputation` (snapshots `theta_{t-tau}` and
    recomputes upstream stage activations on the current batch). Distinct from the discrete-event
    DAG schedule model (`sim_*`), which models cached boundary ring buffers across devices.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(
        objective in ('local_ce', 'local_ce_h0_fwd', 'periodic_e2e_local_ce'),
        f'unknown objective {objective!r}',
    )
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')

    use_h0_fwd = objective == 'local_ce_h0_fwd'
    h0_mode = hp.h0_fwd_mode if use_h0_fwd else 'none'
    h0_alpha = hp.h0_fwd_alpha if use_h0_fwd else 0.0
    use_periodic = objective == 'periodic_e2e_local_ce'
    if use_periodic:
        validation.require(hp.periodic_sync_every >= 2, 'periodic_sync_every must be >= 2')

    bounds = d51_k._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = _make_lr_schedule(hp)

    mx.random.seed(seed + 10007 + num_stages * 131)

    local_ces: list[d51_k.LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]
    aux_opts: list[opt.AdamW | None] = []
    for s in range(num_stages):
        if s < num_stages - 1:
            local_ces.append(d51_k.LocalCEHead(dim, vocab = vocab))
            aux_opts.append(opt.AdamW(learning_rate = lr_fn))
        else:
            local_ces.append(None)
            aux_opts.append(None)

    stale_model = build_stack_model(config, model_seed = seed) if stale_tau > 0 else None
    param_history: list[dict[str, Any]] = []

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    sync_steps = 0
    decoupled_steps = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    stale_drift_hist: list[float] = []
    max_bsz, max_seq_len = d51_w27._batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        seq_len = int(in_ids.shape[1])

        if stale_tau > 0:
            param_history.append(_snapshot_params(model))
            if len(param_history) > stale_tau + 1:
                param_history.pop(0)

        is_sync_step = use_periodic and ((step_idx + 1) % hp.periodic_sync_every == 0)

        if is_sync_step:
            sync_steps += 1
            stage_params = d51_k._split_k_stage_params(model, partition)

            def _e2e_staged_loss_fn(sp_list: list[dict[str, Any]]) -> mx.array:
                model.update(d51_k._merge_k_stage_params(sp_list))
                out = forward_staged_batched(
                    model,
                    in_ids,
                    (len(model.blocks),),
                    detach_boundaries = False,
                )
                return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

            loss_e2e, grads_e2e = mx.value_and_grad(_e2e_staged_loss_fn)(stage_params)
            step_grad_sq_mx = d51_k._grad_sq_norm_mx(grads_e2e)
            clipped_e2e = i48._clip_grads(grads_e2e, hp.grad_clip)
            new_stages = [
                stage_opts[s].apply_gradients(clipped_e2e[s], stage_params[s])
                for s in range(num_stages)
            ]
            model.update(d51_k._merge_k_stage_params(new_stages))
            mx.eval(
                step_grad_sq_mx,
                loss_e2e,
                model.trainable_parameters(),
                *[o.state for o in stage_opts],
            )
            grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
            last_loss = float(loss_e2e.item())
            total_tokens += toks
            continue

        # Purely decoupled local_ce (or local_ce_h0_fwd) step: exact 0.0 cross-stage gradients.
        decoupled_steps += 1
        if stale_tau > 0:
            assert stale_model is not None
            stale_model.update(param_history[0])
            fwd_stale = forward_staged_batched(
                stale_model,
                in_ids,
                partition,
                detach_boundaries = True,
                h0_fwd_mode = h0_mode,
                h0_fwd_alpha = h0_alpha,
                stop_after_stage = num_stages - 2,
            )
            enc_sg = mx.stop_gradient(fwd_stale['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd_stale['stage_outputs']]
            if step_idx >= tail_start:
                fwd_fresh = forward_staged_batched(
                    model,
                    in_ids,
                    partition,
                    detach_boundaries = True,
                    h0_fwd_mode = h0_mode,
                    h0_fwd_alpha = h0_alpha,
                    stop_after_stage = num_stages - 2,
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
                model,
                in_ids,
                partition,
                detach_boundaries = True,
                h0_fwd_mode = h0_mode,
                h0_fwd_alpha = h0_alpha,
                stop_after_stage = num_stages - 2,
            )
            enc_sg = mx.stop_gradient(fwd['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
            mx.eval(enc_sg, *h_sg)
            if step_idx >= tail_start:
                stale_drift_hist.append(0.0)

        causal_mask, dist, nonneg_dist = d51_k._causal_grid(seq_len, enc_sg.dtype)
        stage_params = d51_k._split_k_stage_params(model, partition)
        new_stages = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(num_stages):
            start, _ = bounds[s]
            local_ce_s = local_ces[s]
            aux_opt_s = aux_opts[s]
            aux_p = local_ce_s.trainable_parameters() if local_ce_s is not None else {}
            bundle = {'stage': stage_params[s], 'aux': aux_p}

            def _stage_loss_fn(
                b_in: dict[str, Any],
                _s: int = s,
                _start: int = start,
                _local_ce: d51_k.LocalCEHead | None = local_ce_s,
            ) -> mx.array:
                st = b_in['stage']
                if _s == 0:
                    model.encoder.update(st['encoder'])
                    enc_local = model.encoder.embed(in_ids)
                    x = enc_local
                else:
                    enc_local = h_sg[0] if h0_mode in ('skip_anchor', 'both') else enc_sg
                    x = h_sg[_s - 1]
                for offset, blk_p in enumerate(st['blocks']):
                    blk = model.blocks[_start + offset]
                    blk.update(blk_p)
                    x = forward_block_batched(blk, x, enc_local, causal_mask, dist, nonneg_dist)

                if _s == num_stages - 1:
                    if h0_mode in ('rear_residual', 'both') and h0_alpha != 0.0:
                        x = x + mx.array(h0_alpha, dtype = x.dtype) * h_sg[0]
                    model.decoder.update(st['decoder'])
                    return d51_k._weighted_ce(model.decoder.decode(x), tgt_ids, weights)

                assert _local_ce is not None
                _local_ce.update(b_in['aux'])
                return d51_k._weighted_ce(_local_ce(x), tgt_ids, weights)

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + d51_k._grad_sq_norm_mx(grads_s['stage'])
            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            updated_stage = stage_opts[s].apply_gradients(clipped_s['stage'], stage_params[s])
            new_stages.append(updated_stage)
            if local_ce_s is not None:
                assert aux_opt_s is not None
                updated_aux = aux_opt_s.apply_gradients(clipped_s['aux'], aux_p)
                local_ce_s.update(updated_aux)
            if s == num_stages - 1:
                last_loss_mx = loss_s

        model.update(d51_k._merge_k_stage_params(new_stages))
        mx.eval(
            step_grad_sq_mx,
            last_loss_mx,
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[o.state for o in aux_opts if o is not None],
            *[c.trainable_parameters() for c in local_ces if c is not None],
        )
        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = d51_k._variance_and_cv(grad_norms)
    dec_mem = stage_mem_bytes(
        partition,
        max_bsz,
        max_seq_len,
        dim,
        has_local_ce = True,
        h0_fwd_mode = h0_mode,
        stale_tau = stale_tau,
    )
    dec_peak = int(max(dec_mem))
    e2e_mem = stage_mem_bytes((len(model.blocks),), max_bsz, max_seq_len, dim)
    sync_peak = int(max(e2e_mem)) if sync_steps > 0 else dec_peak
    overall_peak = max(dec_peak, sync_peak)

    sim = mixed_periodic_pipeline_metrics(
        partition,
        total_steps = len(batches),
        sync_steps = sync_steps,
        tau = stale_tau,
    )
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'sync_steps': sync_steps,
        'decoupled_steps': decoupled_steps,
        'sync_fraction': float(sync_steps) / float(max(len(batches), 1)),
        'trainer_lag_impl': 'lagged_weight_recomputation' if stale_tau > 0 else 'none',
        'sim_schedule_kind': 'analytic_discrete_event_dag',
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'stale_boundary_drift_mse': sum(stale_drift_hist) / max(len(stale_drift_hist), 1) if stale_drift_hist else 0.0,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': dec_mem,
        'decoupled_step_mem_peak_bytes': dec_peak,
        'sync_step_mem_peak_bytes': sync_peak,
        'stage_mem_peak_bytes': overall_peak,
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
    *,
    partition: tuple[int, ...],
    h0_fwd_mode: str = 'none',
    h0_fwd_alpha: float = 1.0,
) -> dict[str, float]:
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    capture_kv: list[tuple[SalienceKVSWABlock, mx.array]] = []
    out = forward_staged_batched(
        model,
        mx.array(rows, dtype = mx.int32),
        partition,
        detach_boundaries = False,
        h0_fwd_mode = h0_fwd_mode,
        h0_fwd_alpha = h0_fwd_alpha,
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


def evaluate_prose_bpb(
    model: Model,
    docs: Sequence[bytes],
    *,
    partition: tuple[int, ...],
    h0_fwd_mode: str = 'none',
    h0_fwd_alpha: float = 1.0,
) -> tuple[float, int, float]:
    t0 = time.perf_counter()
    max_in = max(len(d) - 1 for d in docs)
    in_rows = []
    tgt_rows = []
    w_rows = []
    total_targets = 0
    for d in docs:
        n_tgt = len(d) - 1
        in_rows.append(list(d[:-1]) + [0] * (max_in - n_tgt))
        tgt_rows.append(list(d[1:]) + [0] * (max_in - n_tgt))
        w_rows.append([1.0] * n_tgt + [0.0] * (max_in - n_tgt))
        total_targets += n_tgt

    out = forward_staged_batched(
        model,
        mx.array(in_rows, dtype = mx.int32),
        partition,
        detach_boundaries = False,
        h0_fwd_mode = h0_fwd_mode,
        h0_fwd_alpha = h0_fwd_alpha,
    )
    ce = d51_k._weighted_ce(
        out['logits'],
        mx.array(tgt_rows, dtype = mx.int32),
        mx.array(w_rows, dtype = mx.float32),
    )
    mx.eval(ce)
    bpb = float(ce.item()) / math.log(2.0)
    sec = max(time.perf_counter() - t0, 1e-9)
    return bpb, total_targets, sec


def evaluate_model(
    model: Model,
    datasets: dict[str, Any],
    hp: W31Hyperparams,
    *,
    partition: tuple[int, ...] | None = None,
    h0_fwd_mode: str = 'none',
    h0_fwd_alpha: float = 1.0,
) -> dict[str, float]:
    t0 = time.perf_counter()
    eval_part = partition if partition is not None else (len(model.blocks),)
    recall: dict[str, float] = {}
    exact: dict[str, float] = {}
    bank_hits_out: dict[str, float] = {}

    for span in hp.eval_spans:
        res = evaluate_span_probes(
            model,
            datasets['eval_assoc'][span],
            span,
            partition = eval_part,
            h0_fwd_mode = h0_fwd_mode,
            h0_fwd_alpha = h0_fwd_alpha,
        )
        recall[f'span{span}'] = res['choice_acc']
        exact[f'span{span}'] = res['exact_acc']
        if 'bank_hit' in res:
            bank_hits_out[f'bank_hit_span{span}'] = res['bank_hit']

    prose_bpb, prose_targets, bpb_sec = evaluate_prose_bpb(
        model,
        datasets['eval_prose'],
        partition = eval_part,
        h0_fwd_mode = h0_fwd_mode,
        h0_fwd_alpha = h0_fwd_alpha,
    )
    eval_sec = max(time.perf_counter() - t0, 1e-9)

    in_win = [recall[f'span{s}'] for s in hp.eval_spans if s <= hp.swa_window]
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
    hp: W31Hyperparams,
) -> dict[str, Any]:
    validation.require(backbone in BACKBONE_STACKS, f'unknown backbone {backbone!r}')
    validation.require(regime in REGIME_SPECS, f'unknown regime {regime!r}')
    partition, objective, tau = REGIME_SPECS[regime]

    model = build_stack_model(config, model_seed = seed)
    n_params = d51_k._count_trainable_params(model)
    batches = datasets['batches']

    if objective == 'e2e':
        stats = _run_e2e_k1(model, batches, hp)
        eval_h0_mode = 'none'
        eval_h0_alpha = 0.0
        eval_partition = (len(model.blocks),)
    else:
        stats = _run_decoupled_or_periodic(
            model,
            config,
            batches,
            hp,
            partition,
            seed,
            objective = objective,  # type: ignore[arg-type]
            stale_tau = tau,
        )
        eval_h0_mode = hp.h0_fwd_mode if objective == 'local_ce_h0_fwd' else 'none'
        eval_h0_alpha = hp.h0_fwd_alpha if objective == 'local_ce_h0_fwd' else 0.0
        eval_partition = partition if objective == 'local_ce_h0_fwd' else (len(model.blocks),)

    ev = evaluate_model(
        model,
        datasets,
        hp,
        partition = eval_partition,
        h0_fwd_mode = eval_h0_mode,
        h0_fwd_alpha = eval_h0_alpha,
    )
    return {
        'cell': cell_key(backbone, regime),
        'backbone': backbone,
        'regime': regime,
        'objective': objective,
        'h0_fwd_mode': eval_h0_mode,
        'h0_fwd_alpha': eval_h0_alpha,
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
            f"[seed={seed} {backbone:18s} {regime:24s}] "
            f"r16={row['recall_span16']*100:5.1f}% "
            f"r48={row['recall_span48']*100:5.1f}% "
            f"r80={row['recall_span80']*100:5.1f}% "
            f"bey={row['recall_beyond']*100:5.1f}% "
            f"bpb={row['prose_bpb']:.3f} "
            f"sync={row['sync_fraction']*100:4.1f}% "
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


def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
    n = len(vals)
    mean = sum(vals) / float(n)
    if n < 2:
        sd = 0.0
    else:
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / float(n - 1))
    return {'mean': mean, 'sd': sd, 'min': min(vals), 'max': max(vals)}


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
        'stale_boundary_drift_mse',
        'sync_fraction',
        'sync_steps',
        'decoupled_steps',
        'decoupled_step_mem_peak_bytes',
        'sync_step_mem_peak_bytes',
        'stage_mem_peak_bytes',
        'kv_bank_mem_bytes',
        'peak_rss_mb',
        'sim_decoupled_sync_bubble_c0',
        'sim_decoupled_sync_bubble_c4',
        'sim_decoupled_speedup_vs_tau0_c0',
        'sim_decoupled_speedup_vs_tau0_c4',
        'sim_sync_bubble_c0',
        'sim_sync_bubble_c4',
        'sim_speedup_vs_tau0_c0',
        'sim_speedup_vs_tau0_c4',
    )
    optional_keys = ('bank_hit_span16', 'bank_hit_span48', 'bank_hit_span80')

    cells_summary: dict[str, Any] = {}
    param_counts: dict[str, int] = {}
    for ck, seed_map in by_cell.items():
        sample = seed_map[int(seeds[0])]
        param_counts[sample['backbone']] = int(sample['params'])
        metrics: dict[str, dict[str, float]] = {}
        for k in scalar_keys:
            if k in sample:
                metrics[k] = _mean_sd([float(seed_map[int(s)][k]) for s in seeds])
        for k in optional_keys:
            if k in sample:
                metrics[k] = _mean_sd([float(seed_map[int(s)][k]) for s in seeds])
        cells_summary[ck] = {
            'backbone': sample['backbone'],
            'regime': sample['regime'],
            'objective': sample['objective'],
            'h0_fwd_mode': sample['h0_fwd_mode'],
            'h0_fwd_alpha': sample['h0_fwd_alpha'],
            'k': sample['k'],
            'partition': sample['partition'],
            'tau': sample['tau'],
            'dim': sample['dim'],
            'params': sample['params'],
            'trainer_lag_impl': sample['trainer_lag_impl'],
            'sim_schedule_kind': sample['sim_schedule_kind'],
            'metrics': metrics,
        }

    min_p = min(param_counts.values())
    max_p = max(param_counts.values())
    param_spread = (max_p - min_p) / float(min_p) if min_p > 0 else 0.0

    # Pre-registered Holm-Bonferroni contrast families (exact m per metric).
    fam_a_specs = (
        (
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_REAR_KV, 'local_ce_k4_1124_tau1'),
            'early_local_ce - rear_local_ce',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),
            cell_key(BACKBONE_REAR_KV, 'local_ce_k4_1124_tau1'),
            'early_h0_fwd - rear_local_ce',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            'early_h0_fwd - early_local_ce',
        ),
        (
            cell_key(BACKBONE_REAR_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_REAR_KV, 'local_ce_k4_1124_tau1'),
            'rear_periodic_fb - rear_local_ce',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            'early_periodic_fb - early_local_ce',
        ),
    )

    fam_b_specs = (
        (
            cell_key(BACKBONE_REAR_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_REAR_KV, 'e2e_k1'),
            'rear: local_ce_k4 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_REAR_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_REAR_KV, 'e2e_k1'),
            'rear: periodic_fb_k4 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: local_ce_k4 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: h0_fwd_k4 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            'early: periodic_fb_k4 - e2e_k1',
        ),
        (
            cell_key(BACKBONE_SWA, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'e2e_k1'),
            'swa: periodic_fb_k4 - e2e_k1',
        ),
    )

    fam_c_specs = (
        (
            cell_key(BACKBONE_REAR_KV, 'e2e_k1'),
            cell_key(BACKBONE_SWA, 'e2e_k1'),
            'e2e_k1: rear_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'e2e_k1'),
            cell_key(BACKBONE_SWA, 'e2e_k1'),
            'e2e_k1: early_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'local_ce_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'local_ce_k4: early_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            'h0_fwd_k4 vs local_ce_k4: early_kv - swa',
        ),
        (
            cell_key(BACKBONE_REAR_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'periodic_fb_k4_1124_tau1'),
            'periodic_fb_k4: rear_kv - swa',
        ),
        (
            cell_key(BACKBONE_EARLY_KV, 'periodic_fb_k4_1124_tau1'),
            cell_key(BACKBONE_SWA, 'periodic_fb_k4_1124_tau1'),
            'periodic_fb_k4: early_kv - swa',
        ),
    )

    family_specs = {
        'family_a_decoupling_recovery': fam_a_specs,
        'family_b_gap_to_e2e': fam_b_specs,
        'family_c_kv_vs_swa': fam_c_specs,
    }

    paired_families: dict[str, dict[str, list[dict[str, Any]]]] = {}
    family_sizes: dict[str, int] = {}
    for fam_name, specs in family_specs.items():
        fam_by_metric: dict[str, list[dict[str, Any]]] = {}
        for metric in HOLM_METRICS:
            rows = [
                _paired_contrast_row(by_cell, ca, cb, metric, seeds, label)
                for ca, cb, label in specs
                if ca in by_cell and cb in by_cell
            ]
            if rows:
                fam_by_metric[metric] = _holm_family(rows, alpha = 0.05)
        paired_families[fam_name] = fam_by_metric
        if fam_by_metric:
            family_sizes[fam_name] = len(next(iter(fam_by_metric.values())))

    return {
        'seeds': list(seeds),
        'backbones': list(backbones),
        'regimes': list(regimes),
        'param_counts': param_counts,
        'param_spread': param_spread,
        'cells': cells_summary,
        'family_sizes': family_sizes,
        'paired_families': paired_families,
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: W31Hyperparams | None = None,
    cell_pairs: Sequence[tuple[str, str]] = FOCUSED_CELL_PAIRS,
    workers: int = 1,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    hp = hp if hp is not None else W31Hyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked_seeds = verify_seed_split(seeds, mode)

    if mode == 'held_out' and out_path is not None and Path(out_path).exists():
        raise validation.ValidationError(
            f'refusing to run held_out: output file already exists at {out_path}'
        )

    backbones = tuple(dict.fromkeys(b for b, _ in cell_pairs))
    regimes = tuple(dict.fromkeys(r for _, r in cell_pairs))
    configs = build_backbone_configs(hp, backbones = backbones)

    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    jobs: list[tuple[Any, ...]] = [
        (s, b, r, configs[b], hp, verbose)
        for s in checked_seeds
        for b, r in cell_pairs
    ]

    t0 = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = workers, mp_context = ctx) as pool:
            runs = list(pool.map(_cell_worker, jobs))
    else:
        runs = [_cell_worker(j) for j in jobs]
    wall_sec = max(time.perf_counter() - t0, 1e-9)

    summary = summarize_results(runs, checked_seeds, backbones, regimes)
    payload: dict[str, Any] = {
        'benchmark': 'w31_d51_d52_early_kv_pipeline',
        'mode': mode,
        'workers': workers,
        'wall_sec': wall_sec,
        'hyperparams': asdict(hp),
        'configs': {b: dict(cfg) for b, cfg in configs.items()},
        'runs': runs,
        'summary': summary,
    }
    if out_path is not None:
        if mode == 'held_out':
            write_json_excl(Path(out_path), payload)
        else:
            p = Path(out_path)
            p.parent.mkdir(parents = True, exist_ok = True)
            p.write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')
    return payload


__all__ = [
    'BACKBONE_EARLY_KV',
    'BACKBONE_ORDER',
    'BACKBONE_REAR_KV',
    'BACKBONE_STACKS',
    'BACKBONE_SWA',
    'CHANCE',
    'DEFAULT_HELDOUT_LOCK',
    'DEV_SEEDS',
    'EXPECTED_FAMILY_SIZES',
    'FOCUSED_CELL_PAIRS',
    'H0_FWD_MODES',
    'HELDOUT_SEEDS',
    'HOLM_METRICS',
    'PRIOR_HELDOUT_SEEDS',
    'REGIME_ORDER',
    'REGIME_SPECS',
    'SPANS',
    'SWA_WINDOW',
    'W30_HELDOUT_SEEDS',
    'W31Hyperparams',
    'acquire_heldout_lock',
    'build_backbone_configs',
    'cell_key',
    'estimate_block_params',
    'estimate_params',
    'evaluate_model',
    'evaluate_prose_bpb',
    'evaluate_span_probes',
    'forward_block_batched',
    'forward_staged_batched',
    'kv_bank_mem_bytes',
    'make_backbone_config',
    'mixed_periodic_pipeline_metrics',
    'run_benchmark',
    'run_cell',
    'stage_mem_bytes',
    'summarize_results',
    'verify_seed_split',
    'write_json_excl',
]
