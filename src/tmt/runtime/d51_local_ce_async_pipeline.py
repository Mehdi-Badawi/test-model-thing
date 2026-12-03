"""Wave 29 Partner `D#51`: `local_ce` & `local_ce_boundary_distill` `K = 4` async (`tau = 1`) pipeline scaling.

Builds on the frozen Wave 26/27/28/29 modules without modifying any prior-wave files:

* Architectures (8-layer, iso-parameter <= 3% cross-arch spread, 0.0% intra-arch parity):
  - `tmt0` (`('tmt0',) * 8`)
  - `gdn` (`('gdn',) * 8`)
  - `tmt0x7+swa` (`('tmt0',) * 7 + ('swa',)`, sliding window `W = 24`, causal verified `0.0`)
* Regimes (10 per architecture; all decoupled regimes run under `tau = 1` async overlap):
  - `e2e_k1` (`[8]`, synchronous end-to-end reference)
  - `diff_k4_{2222,1223,1124}_tau1` (DiffusionBlocks `bridge=0.5, local_ce=0.5`, `tau = 1`)
  - `ce_k4_{2222,1223,1124}_tau1` (greedy `local_ce`, `tau = 1`)
  - `distill_k4_{2222,1223,1124}_tau1` (`local_ce_boundary_distill`: greedy `local_ce` +
    lightweight stop-gradient KL/logit distillation from `tau = 1` stale rear-block teacher
    distribution into earlier block local heads; zero cross-node backward pass)

Memory accounting: `stage_mem_bytes` / `stage_mem_peak_bytes` use the frozen Wave 29
analytic full-inventory `(B, T, D)` activation-tensor count (`stage_mem_kind =
'analytic_full_inventory'`), never `ru_maxrss`. Vocab-wide logits `(B, T, V)` are excluded
consistently across all regimes in `stage_mem_bytes`, and the teacher-distribution transfer
payload (`teacher_logit_payload_bytes` for full fp32 `(B, T, V)` and `teacher_topk8_payload_bytes`
for sparse top-8 `(idx, prob)`) is reported separately for full transparency.
`peak_rss_mb` is process-level `ru_maxrss` and is reported separately.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.optimizers as opt

import tmt.runtime.d51_heavy_rear_k4_eager as w29
import tmt.runtime.d51_high_power_unequal_123 as w28
import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model, estimate_stack_params

DEV_SEEDS: tuple[int, ...] = w26.DEV_SEEDS
HELDOUT_SEEDS: tuple[int, ...] = (27801, 27812, 27823, 27834, 27845)
PRIOR_HELDOUT_SEEDS: frozenset[int] = (
    frozenset(w26.HELDOUT_SEEDS)
    | frozenset(w27.HELDOUT_SEEDS)
    | frozenset(w28.HELDOUT_SEEDS)
    | frozenset(w29.HELDOUT_SEEDS)
)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w29_d51_local_ce_async_pipeline.lock')

# ---------------------------------------------------------------------------
# Architectures, Partitions, Objectives, and Regimes
# ---------------------------------------------------------------------------

ARCH_ORDER: tuple[str, ...] = ('tmt0', 'gdn', 'tmt0x7+swa')
ARCH_STACKS: dict[str, tuple[str, ...]] = {
    'tmt0': ('tmt0',) * 8,
    'gdn': ('gdn',) * 8,
    'tmt0x7+swa': ('tmt0',) * 7 + ('swa',),
}

PARTITION_ORDER: tuple[str, ...] = ('2222', '1223', '1124')
PARTITIONS: dict[str, tuple[int, ...]] = {
    '2222': (2, 2, 2, 2),
    '1223': (1, 2, 2, 3),
    '1124': (1, 1, 2, 4),
}

OBJECTIVE_ORDER: tuple[str, ...] = ('diffusion', 'local_ce', 'local_ce_boundary_distill')
OBJECTIVE_PREFIX: dict[str, str] = {
    'diffusion': 'diff',
    'local_ce': 'ce',
    'local_ce_boundary_distill': 'distill',
}
PREFIX_TO_OBJECTIVE: dict[str, str] = {v: k for k, v in OBJECTIVE_PREFIX.items()}


def make_regime_name(objective: str, part_key: str, tau: int = 1) -> str:
    validation.require(objective in OBJECTIVE_PREFIX, f'unknown objective {objective!r}')
    validation.require(part_key in PARTITIONS, f'unknown partition key {part_key!r}')
    validation.require(tau >= 0, f'tau must be >= 0, got {tau}')
    return f'{OBJECTIVE_PREFIX[objective]}_k4_{part_key}_tau{tau}'


def parse_regime_name(regime: str) -> tuple[str, tuple[int, ...], int]:
    """Return `(objective, partition, tau)` for any regime in `REGIME_ORDER`."""

    if regime == 'e2e_k1':
        return 'e2e', (8,), 0
    for prefix, obj in PREFIX_TO_OBJECTIVE.items():
        head = f'{prefix}_k4_'
        if regime.startswith(head):
            rest = regime[len(head):]
            for p_key, part in PARTITIONS.items():
                mid = f'{p_key}_tau'
                if rest.startswith(mid):
                    tau = int(rest[len(mid):])
                    validation.require(tau >= 0, f'invalid tau in regime {regime!r}')
                    return obj, part, tau
    raise validation.ValidationError(f'unknown regime {regime!r}')


REGIME_ORDER: tuple[str, ...] = (
    'e2e_k1',
    *(
        make_regime_name(obj, p_key, tau = 1)
        for obj in OBJECTIVE_ORDER
        for p_key in PARTITION_ORDER
    ),
)

# Pre-registered Holm-Bonferroni contrast families (each m = 9 per architecture x metric):
# Family A: Objective comparisons at matched (arch, partition, tau=1)
OBJECTIVE_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = tuple(
    pair
    for p_key in PARTITION_ORDER
    for pair in (
        (make_regime_name('local_ce', p_key, 1), make_regime_name('diffusion', p_key, 1)),
        (make_regime_name('local_ce_boundary_distill', p_key, 1), make_regime_name('local_ce', p_key, 1)),
        (make_regime_name('local_ce_boundary_distill', p_key, 1), make_regime_name('diffusion', p_key, 1)),
    )
)

# Family B: Heavy-rear partition scaling within each objective (tau=1)
PARTITION_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = tuple(
    pair
    for obj in OBJECTIVE_ORDER
    for pair in (
        (make_regime_name(obj, '1223', 1), make_regime_name(obj, '2222', 1)),
        (make_regime_name(obj, '1124', 1), make_regime_name(obj, '2222', 1)),
        (make_regime_name(obj, '1124', 1), make_regime_name(obj, '1223', 1)),
    )
)

# Family C: Gap to E2E ceiling & recall degradation check for all 9 decoupled regimes
E2E_GAP_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (make_regime_name(obj, p_key, 1), 'e2e_k1')
    for obj in OBJECTIVE_ORDER
    for p_key in PARTITION_ORDER
)

HOLM_METRICS: tuple[str, ...] = (
    'prose_bpb',
    'assoc_recall_choice',
    'multihop_recall_choice',
    'live_recall_choice',
    'stale_boundary_drift_mse',
    'train_tokens_per_sec',
)


@dataclass(frozen = True)
class LocalCEAsyncHyperparams(w26.KScalingHNetHyperparams):
    """Frozen Wave 29 partner hyperparameters (`swa_window = 24`, dev-tuned distillation)."""

    swa_window: int = 24
    stale_tau: int = 1
    # Tuned strictly on DEV_SEEDS = (11, 22, 33) before freeze:
    distill_weight: float = 0.02
    distill_temp: float = 1.0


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
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'held-out seeds overlap a prior wave')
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
    """`O_CREAT | O_EXCL` single-attempt held-out lock."""

    return w26.acquire_heldout_lock(lock_path)


# ---------------------------------------------------------------------------
# Iso-parameter 8-layer stack configs (tmt0, gdn, tmt0x7+swa W=24)
# ---------------------------------------------------------------------------


def build_stack_configs(
    hp: LocalCEAsyncHyperparams | None = None,
    arches: Sequence[str] = ARCH_ORDER,
) -> dict[str, Config]:
    """Build parameter-matched 8-layer configs for `tmt0`, `gdn`, and `tmt0x7+swa` (`W = 24`)."""

    hp = hp if hp is not None else LocalCEAsyncHyperparams()
    lr_tuple = (1, max(2, hp.updates), hp.lr)
    ref_cfg: Config = {
        'dim': hp.base_dim,
        'layers': 8,
        'spread': hp.spread,
        'block': 'tmt0',
        'block_stack': ARCH_STACKS['tmt0'],
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr_tuple,
    }
    target_params = estimate_stack_params(ref_cfg, vocab = 257)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for arch in arches:
        validation.require(arch in ARCH_STACKS, f'unknown arch {arch!r}')
        stack = ARCH_STACKS[arch]
        if arch == 'tmt0':
            configs[arch] = dict(ref_cfg)
            counts[arch] = target_params
            continue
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

    if len(counts) >= 2:
        min_p, max_p = min(counts.values()), max(counts.values())
        spread_ratio = (max_p - min_p) / float(min_p)
        validation.require(
            spread_ratio <= hp.max_param_spread,
            f'8-layer parameter spread {spread_ratio:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
        )
    return configs


# ---------------------------------------------------------------------------
# Simulated discrete-event pipeline schedule (supports bridge & rear teacher distill)
# ---------------------------------------------------------------------------


def simulate_async_pipeline_schedule(
    partition: tuple[int, ...],
    *,
    steps: int = 120,
    tau: int = 1,
    objective: Literal['diffusion', 'local_ce', 'local_ce_boundary_distill'] = 'local_ce',
    comm_lat: float = 0.0,
) -> dict[str, float]:
    """Deterministic discrete-event DAG simulation of a `K`-stage decoupled pipeline.

    * `start_fwd(s, t) >= finish_bwd(s, t - 1)`
    * for `s > 0` and `t >= tau`: `start_fwd(s, t) >= finish_fwd(s - 1, t - tau) + comm_lat`
    * `start_bwd(s, t) >= finish_fwd(s, t)`
    * if `objective == 'diffusion'` and `s < K - 1` and `t >= tau`:
      `start_bwd(s, t) >= finish_fwd(s + 1, t - tau) + comm_lat`
    * if `objective == 'local_ce_boundary_distill'` and `s < K - 1` and `t >= tau`:
      `start_bwd(s, t) >= finish_fwd(K - 1, t - tau) + comm_lat`
      (consumes `tau`-step stale detached rear-block teacher distribution; zero cross-node backward)
    """

    validation.require(len(partition) >= 1 and all(p > 0 for p in partition), f'bad partition {partition}')
    validation.require(steps >= 1 and tau >= 0 and comm_lat >= 0.0, 'bad pipeline sim inputs')
    validation.require(objective in OBJECTIVE_ORDER, f'unknown objective {objective!r}')
    k = len(partition)
    fwd_end = [[0.0] * steps for _ in range(k)]
    bwd_end = [[0.0] * steps for _ in range(k)]

    for t in range(steps):
        for s in range(k):
            t_start = bwd_end[s][t - 1] if t > 0 else 0.0
            if s > 0 and t >= tau:
                t_start = max(t_start, fwd_end[s - 1][t - tau] + comm_lat)
            fwd_end[s][t] = t_start + float(partition[s])
        for s in range(k):
            b_start = fwd_end[s][t]
            if s < k - 1 and t >= tau:
                if objective == 'diffusion':
                    b_start = max(b_start, fwd_end[s + 1][t - tau] + comm_lat)
                elif objective == 'local_ce_boundary_distill':
                    b_start = max(b_start, fwd_end[k - 1][t - tau] + comm_lat)
            bwd_end[s][t] = b_start + 2.0 * float(partition[s])

    makespan = max(bwd_end[s][steps - 1] for s in range(k))
    ideal_makespan = float(steps * 3 * max(partition))
    useful_work = float(steps * 3 * sum(partition))
    utilization = useful_work / max(float(k) * makespan, 1e-12)
    total_bubble = max(0.0, 1.0 - utilization)
    sync_bubble = max(0.0, 1.0 - ideal_makespan / max(makespan, 1e-12))
    return {
        'makespan': makespan,
        'ideal_makespan': ideal_makespan,
        'useful_work': useful_work,
        'utilization': utilization,
        'total_bubble_fraction': total_bubble,
        'sync_bubble_fraction': sync_bubble,
    }


def simulated_async_pipeline_metrics(
    partition: tuple[int, ...],
    *,
    steps: int = 120,
    tau: int = 1,
    objective: Literal['diffusion', 'local_ce', 'local_ce_boundary_distill'] = 'local_ce',
) -> dict[str, float]:
    """Compute-only (`comm_lat=0`) and cross-node (`comm_lat=4`) simulated bubble metrics."""

    base0 = simulate_async_pipeline_schedule(partition, steps = steps, tau = 0, objective = objective, comm_lat = 0.0)
    cur0 = simulate_async_pipeline_schedule(partition, steps = steps, tau = tau, objective = objective, comm_lat = 0.0)
    base4 = simulate_async_pipeline_schedule(partition, steps = steps, tau = 0, objective = objective, comm_lat = 4.0)
    cur4 = simulate_async_pipeline_schedule(partition, steps = steps, tau = tau, objective = objective, comm_lat = 4.0)
    # Also compute speedup against synchronous naive E2E sequential pipeline (makespan = steps * 3 * sum(partition) + 2*(K-1)*comm_lat*steps)
    e2e_seq_c0 = float(steps * 3 * sum(partition))
    e2e_seq_c4 = float(steps * (3 * sum(partition) + 2 * (len(partition) - 1) * 4.0))
    return {
        'sim_makespan_c0': cur0['makespan'],
        'sim_sync_bubble_c0': cur0['sync_bubble_fraction'],
        'sim_total_bubble_c0': cur0['total_bubble_fraction'],
        'sim_speedup_vs_tau0_c0': base0['makespan'] / max(cur0['makespan'], 1e-12),
        'sim_speedup_vs_e2e_c0': e2e_seq_c0 / max(cur0['makespan'], 1e-12),
        'sim_bubble_eliminated_c0': (
            (base0['sync_bubble_fraction'] - cur0['sync_bubble_fraction']) / base0['sync_bubble_fraction']
            if base0['sync_bubble_fraction'] > 1e-12 else 1.0 if cur0['sync_bubble_fraction'] <= 1e-12 else 0.0
        ),
        'sim_makespan_c4': cur4['makespan'],
        'sim_sync_bubble_c4': cur4['sync_bubble_fraction'],
        'sim_total_bubble_c4': cur4['total_bubble_fraction'],
        'sim_speedup_vs_tau0_c4': base4['makespan'] / max(cur4['makespan'], 1e-12),
        'sim_speedup_vs_e2e_c4': e2e_seq_c4 / max(cur4['makespan'], 1e-12),
        'sim_bubble_eliminated_c4': (
            (base4['sync_bubble_fraction'] - cur4['sync_bubble_fraction']) / base4['sync_bubble_fraction']
            if base4['sync_bubble_fraction'] > 1e-12 else 1.0 if cur4['sync_bubble_fraction'] <= 1e-12 else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Weighted KL logit distillation loss (stop-gradient rear-block teacher)
# ---------------------------------------------------------------------------


def _weighted_kl_distill(
    student_logits: mx.array,
    teacher_logits_sg: mx.array,
    weights: mx.array,
    temperature: float,
) -> mx.array:
    """Temperature-scaled KL(softmax(teacher/T) || softmax(student/T)) * T^2."""

    inv_t = 1.0 / float(temperature)
    t_scaled = mx.stop_gradient(teacher_logits_sg * inv_t)
    s_scaled = student_logits * inv_t

    t_lse = mx.logsumexp(t_scaled, axis = -1, keepdims = True)
    s_lse = mx.logsumexp(s_scaled, axis = -1, keepdims = True)
    log_p_t = t_scaled - t_lse
    log_p_s = s_scaled - s_lse
    p_t = mx.exp(log_p_t)

    kl_tok = mx.sum(p_t * (log_p_t - log_p_s), axis = -1) * (float(temperature) ** 2)
    denom = mx.maximum(mx.sum(weights), mx.array(1e-9, dtype = kl_tok.dtype))
    return mx.sum(kl_tok * weights) / denom


# ---------------------------------------------------------------------------
# Decoupled trainer (`diffusion`, `local_ce`, `local_ce_boundary_distill`)
# ---------------------------------------------------------------------------


def _run_decoupled_async(
    model: Any,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: LocalCEAsyncHyperparams,
    partition: tuple[int, ...],
    seed: int,
    *,
    objective: Literal['diffusion', 'local_ce', 'local_ce_boundary_distill'],
    stale_tau: int = 1,
) -> dict[str, Any]:
    """Decoupled `K`-stage async trainer with zero cross-stage backward pass.

    * `objective == 'diffusion'`: DiffusionBridge (`0.5`) + LocalCE (`0.5`).
    * `objective == 'local_ce'`: greedy LocalCE (`1.0`).
    * `objective == 'local_ce_boundary_distill'`: `(1 - w) * LocalCE + w * KL_T(teacher_sg || student)`
      where `teacher_sg = stop_gradient(fwd_stale['logits'])` is the `tau`-step stale rear-block
      decoder logit distribution. Zero cross-node backward pass; zero DiffusionBridge tensors.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(objective in OBJECTIVE_ORDER, f'unknown objective {objective!r}')
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')
    validation.require(0.0 <= hp.distill_weight <= 1.0, f'distill_weight must be in [0, 1], got {hp.distill_weight}')
    validation.require(hp.distill_temp > 0.0, f'distill_temp must be > 0, got {hp.distill_temp}')

    bounds = w26._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = w26._make_lr_schedule(hp)

    use_bridge = objective == 'diffusion' and hp.diff_bridge_weight > 0.0
    use_distill = objective == 'local_ce_boundary_distill' and hp.distill_weight > 0.0
    bridge_w = hp.diff_bridge_weight if objective == 'diffusion' else 0.0
    if objective == 'diffusion':
        local_ce_w = hp.diff_local_ce_weight
    elif objective == 'local_ce_boundary_distill':
        local_ce_w = 1.0 - hp.distill_weight
    else:
        local_ce_w = 1.0
    distill_w = hp.distill_weight if use_distill else 0.0
    distill_temp = float(hp.distill_temp)
    use_local_ce = (local_ce_w > 0.0) or use_distill

    mx.random.seed(seed + 10007 + num_stages * 131)

    bridges: list[w26.DiffusionBridgeHead | None] = []
    local_ces: list[w26.LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]
    for s in range(num_stages):
        if s < num_stages - 1:
            bridges.append(w26.DiffusionBridgeHead(dim) if use_bridge else None)
            local_ces.append(w26.LocalCEHead(dim, vocab = vocab) if use_local_ce else None)
        else:
            bridges.append(None)
            local_ces.append(None)

    stale_model = build_stack_model(config, model_seed = seed) if stale_tau > 0 else None
    param_history: list[dict[str, Any]] = []

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[] for _ in range(num_stages - 1)]
    stale_drift_hist: list[list[float]] = [[] for _ in range(num_stages - 1)]
    distill_kl_hist: list[list[float]] = [[] for _ in range(num_stages - 1)]
    max_bsz, max_seq_len = w27._batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])

        if stale_tau > 0:
            assert stale_model is not None
            param_history.append(w29._snapshot_params(model))
            if len(param_history) > stale_tau + 1:
                param_history.pop(0)
            stale_model.update(param_history[0])
            fwd_stale = w26.forward_k_staged_batched(stale_model, in_ids, partition, detach_boundaries = True)
            enc_sg = mx.stop_gradient(fwd_stale['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd_stale['stage_outputs']]
            teacher_logits_sg = mx.stop_gradient(fwd_stale['logits'])
            if step_idx >= tail_start:
                fwd_fresh = w26.forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
                h_fresh_sg = [mx.stop_gradient(h) for h in fwd_fresh['stage_outputs']]
                mx.eval(enc_sg, teacher_logits_sg, *h_sg, *h_fresh_sg)
                for b_idx in range(num_stages - 1):
                    diff_sq = mx.mean((h_fresh_sg[b_idx] - h_sg[b_idx]) ** 2)
                    mx.eval(diff_sq)
                    stale_drift_hist[b_idx].append(float(diff_sq.item()))
            else:
                mx.eval(enc_sg, teacher_logits_sg, *h_sg)
        else:
            fwd = w26.forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
            enc_sg = mx.stop_gradient(fwd['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
            teacher_logits_sg = mx.stop_gradient(fwd['logits'])
            mx.eval(enc_sg, teacher_logits_sg, *h_sg)
            if step_idx >= tail_start:
                for b_idx in range(num_stages - 1):
                    stale_drift_hist[b_idx].append(0.0)

        causal_mask, dist, nonneg_dist = w26._causal_grid(seq_len, enc_sg.dtype)
        stage_params = w26._split_k_stage_params(model, partition)
        new_stages: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
        step_distill_kls: list[tuple[int, mx.array]] = []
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
                _bridge: w26.DiffusionBridgeHead | None = bridge_s,
                _local_ce: w26.LocalCEHead | None = local_ce_s,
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
                    x = w26._forward_block_batched(blk, x, enc_local, causal_mask, dist, nonneg_dist)

                if _s == num_stages - 1:
                    model.decoder.update(st['decoder'])
                    return w26._weighted_ce(model.decoder.decode(x), tgt_ids, weights)

                total = mx.array(0.0, dtype = x.dtype)
                if _bridge is not None:
                    assert _tau is not None and _eps is not None
                    _bridge.update(b_in['aux']['bridge'])
                    b_loss, _ = w26._diffusion_bridge_loss_and_mse(_bridge, x, h_sg[_s + 1], weights, _tau, _eps)
                    total = total + bridge_w * b_loss
                if _local_ce is not None:
                    _local_ce.update(b_in['aux']['local_ce'])
                    student_logits = _local_ce(x)
                    if local_ce_w > 0.0:
                        total = total + local_ce_w * w26._weighted_ce(student_logits, tgt_ids, weights)
                    if use_distill:
                        total = total + distill_w * _weighted_kl_distill(
                            student_logits, teacher_logits_sg, weights, distill_temp,
                        )
                return total

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + w26._grad_sq_norm_mx(grads_s['stage'])

            if s < num_stages - 1 and step_idx >= tail_start:
                if bridge_s is not None:
                    assert tau_s is not None and eps_s is not None
                    _, raw_mse = w26._diffusion_bridge_loss_and_mse(bridge_s, h_sg[s], h_sg[s + 1], weights, tau_s, eps_s)
                    step_raw_mses.append((s, raw_mse))
                if use_distill and local_ce_s is not None:
                    kl_val = _weighted_kl_distill(local_ce_s(h_sg[s]), teacher_logits_sg, weights, distill_temp)
                    step_distill_kls.append((s, kl_val))

            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            updated_bundle = stage_opts[s].apply_gradients(clipped_s, bundle)
            new_stages.append(updated_bundle['stage'])
            if bridge_s is not None:
                bridge_s.update(updated_bundle['aux']['bridge'])
            if local_ce_s is not None:
                local_ce_s.update(updated_bundle['aux']['local_ce'])
            if s == num_stages - 1:
                last_loss_mx = loss_s

        model.update(w26._merge_k_stage_params(new_stages))
        mx.eval(
            step_grad_sq_mx,
            last_loss_mx,
            *[m for _, m in step_raw_mses],
            *[k for _, k in step_distill_kls],
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
            *[b.trainable_parameters() for b in bridges if b is not None],
            *[c.trainable_parameters() for c in local_ces if c is not None],
        )
        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        for s_idx, m_val in step_raw_mses:
            boundary_mse_hist[s_idx].append(float(m_val.item()))
        for s_idx, k_val in step_distill_kls:
            distill_kl_hist[s_idx].append(float(k_val.item()))
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = w26._variance_and_cv(grad_norms)
    per_boundary = [sum(h) / max(len(h), 1) for h in boundary_mse_hist] if use_bridge else [0.0] * (num_stages - 1)
    mean_bridge = sum(per_boundary) / max(len(per_boundary), 1)
    per_drift = [sum(h) / max(len(h), 1) for h in stale_drift_hist]
    mean_drift = sum(per_drift) / max(len(per_drift), 1)
    per_kl = [sum(h) / max(len(h), 1) for h in distill_kl_hist] if use_distill else [0.0] * (num_stages - 1)
    mean_kl = sum(per_kl) / max(len(per_kl), 1)

    layer_mem = w27.stage_mem_bytes(partition, max_bsz, max_seq_len, dim)
    full_mem = w29.k4_stage_mem_bytes(
        partition, max_bsz, max_seq_len, dim,
        has_bridge = use_bridge, has_local_ce = use_local_ce, stale_tau = stale_tau,
    )
    teacher_logit_payload = int(max_bsz * max_seq_len * vocab * 4) if use_distill else 0
    teacher_topk8_payload = int(max_bsz * max_seq_len * 8 * 8) if use_distill else 0
    sim = simulated_async_pipeline_metrics(partition, steps = len(batches), tau = stale_tau, objective = objective)
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': mean_bridge,
        'bridge_mse_per_boundary': per_boundary,
        'stale_boundary_drift_mse': mean_drift,
        'stale_boundary_drift_per_boundary': per_drift,
        'distill_kl_loss': mean_kl,
        'distill_kl_per_boundary': per_kl,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'layer_mem_bytes': layer_mem,
        'layer_mem_peak_bytes': int(max(layer_mem)),
        'stage_mem_bytes': full_mem,
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'act_mem_proxy_bytes': int(max(full_mem)),
        'teacher_logit_payload_bytes': teacher_logit_payload,
        'teacher_topk8_payload_bytes': teacher_topk8_payload,
        'peak_rss_mb': w26._peak_rss_mb(),
        **sim,
    }


def run_cell(
    arch: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: LocalCEAsyncHyperparams,
) -> dict[str, Any]:
    objective, partition, tau = parse_regime_name(regime)
    model = build_stack_model(config, model_seed = seed)
    n_params = w26._count_trainable_params(model)
    batches = datasets['phase1_batches']

    if objective == 'e2e':
        stats = w26._run_e2e_k1(model, batches, hp)
        max_bsz, max_len = w27._batch_extents(batches)
        dim = int(config['dim'])
        layer_mem = w27.stage_mem_bytes(partition, max_bsz, max_len, dim)
        full_mem = w29.k4_stage_mem_bytes(partition, max_bsz, max_len, dim, has_bridge = False, has_local_ce = False)
        stats['layer_mem_bytes'] = layer_mem
        stats['layer_mem_peak_bytes'] = int(max(layer_mem))
        stats['stage_mem_bytes'] = full_mem
        stats['stage_mem_peak_bytes'] = int(max(full_mem))
        stats['stage_mem_kind'] = 'analytic_full_inventory'
        stats['act_mem_proxy_bytes'] = int(max(full_mem))
        stats['stale_boundary_drift_mse'] = 0.0
        stats['distill_kl_loss'] = 0.0
        stats['teacher_logit_payload_bytes'] = 0
        stats['teacher_topk8_payload_bytes'] = 0
        stats['sim_sync_bubble_c0'] = 0.0
        stats['sim_sync_bubble_c4'] = 0.0
        stats['sim_speedup_vs_tau0_c0'] = 1.0
        stats['sim_speedup_vs_tau0_c4'] = 1.0
        stats['sim_speedup_vs_e2e_c0'] = 1.0
        stats['sim_speedup_vs_e2e_c4'] = 1.0
        stats['sim_bubble_eliminated_c0'] = 0.0
        stats['sim_bubble_eliminated_c4'] = 0.0
    else:
        stats = _run_decoupled_async(
            model, config, batches, hp, partition, seed,
            objective = objective,  # type: ignore[arg-type]
            stale_tau = tau,
        )

    ev = w29._eval_stack_model(model, datasets)
    return {
        'arch': arch,
        'regime': regime,
        'objective': objective,
        'k': len(partition),
        'partition': list(partition),
        'tau': tau,
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        **ev,
        **stats,
    }


# ---------------------------------------------------------------------------
# Orchestration & Statistics
# ---------------------------------------------------------------------------


def _run_seed_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    seed, configs, hp, arches, regimes, verbose = args
    datasets = w26.build_datasets(seed, hp)
    runs: list[dict[str, Any]] = []
    for arch in arches:
        for regime in regimes:
            runs.append(run_cell(arch, regime, configs[arch], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished arch={arch} ({len(regimes)} regimes)', flush = True)
    return runs


def summarize_benchmark(
    runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    arches: Sequence[str],
    regimes: Sequence[str] = REGIME_ORDER,
) -> dict[str, Any]:
    base_metrics = (
        'prose_bpb', 'assoc_recall_choice', 'multihop_recall_choice', 'live_recall_choice',
        'multihop_bridge_acc', 'bridge_mse', 'stale_boundary_drift_mse', 'distill_kl_loss',
        'grad_norm_var', 'grad_norm_cv', 'stage_mem_peak_bytes', 'layer_mem_peak_bytes',
        'teacher_logit_payload_bytes', 'teacher_topk8_payload_bytes',
        'peak_rss_mb', 'train_tokens_per_sec',
    )
    agg: dict[str, dict[str, Any]] = {}
    holm_objective: dict[str, dict[str, list[dict[str, Any]]]] = {}
    holm_partition: dict[str, dict[str, list[dict[str, Any]]]] = {}
    holm_e2e_gap: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for arch in arches:
        arch_rows = [r for r in runs if r['arch'] == arch]
        if not arch_rows:
            continue
        agg[arch] = {}
        for regime in regimes:
            rows = [r for r in arch_rows if r['regime'] == regime]
            if not rows:
                continue
            entry: dict[str, Any] = {
                'objective': rows[0]['objective'],
                'k': rows[0]['k'],
                'partition': rows[0]['partition'],
                'tau': rows[0]['tau'],
                'dim': rows[0]['dim'],
                'params': rows[0]['params'],
                'n': len(rows),
                'stage_mem_bytes': rows[0]['stage_mem_bytes'],
                'layer_mem_bytes': rows[0]['layer_mem_bytes'],
                'stage_mem_kind': 'analytic_full_inventory',
                'sim_sync_bubble_c0': rows[0]['sim_sync_bubble_c0'],
                'sim_sync_bubble_c4': rows[0]['sim_sync_bubble_c4'],
                'sim_speedup_vs_tau0_c0': rows[0]['sim_speedup_vs_tau0_c0'],
                'sim_speedup_vs_tau0_c4': rows[0]['sim_speedup_vs_tau0_c4'],
                'sim_speedup_vs_e2e_c0': rows[0]['sim_speedup_vs_e2e_c0'],
                'sim_speedup_vs_e2e_c4': rows[0]['sim_speedup_vs_e2e_c4'],
                'sim_bubble_eliminated_c0': rows[0]['sim_bubble_eliminated_c0'],
                'sim_bubble_eliminated_c4': rows[0]['sim_bubble_eliminated_c4'],
            }
            for m in base_metrics:
                entry[m] = w26._mean_sd([float(r[m]) for r in rows])
            agg[arch][regime] = entry

        holm_objective[arch] = {}
        holm_partition[arch] = {}
        holm_e2e_gap[arch] = {}
        pred = lambda r, a = arch: r['arch'] == a
        for metric in HOLM_METRICS:
            f_obj = w27._holm_family(runs, 'regime', OBJECTIVE_CONTRAST_PAIRS, metric, seeds, pred)
            if f_obj:
                holm_objective[arch][metric] = f_obj
            f_part = w27._holm_family(runs, 'regime', PARTITION_CONTRAST_PAIRS, metric, seeds, pred)
            if f_part:
                holm_partition[arch][metric] = f_part
            f_e2e = w27._holm_family(runs, 'regime', E2E_GAP_CONTRAST_PAIRS, metric, seeds, pred)
            if f_e2e:
                holm_e2e_gap[arch][metric] = f_e2e

    return {
        'aggregate': agg,
        'holm_objective': holm_objective,
        'holm_partition': holm_partition,
        'holm_e2e_gap': holm_e2e_gap,
        'm_objective': len(OBJECTIVE_CONTRAST_PAIRS),
        'm_partition': len(PARTITION_CONTRAST_PAIRS),
        'm_e2e_gap': len(E2E_GAP_CONTRAST_PAIRS),
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: LocalCEAsyncHyperparams | None = None,
    out_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    workers: int = 1,
    arches: Sequence[str] = ARCH_ORDER,
    regimes: Sequence[str] = REGIME_ORDER,
    verbose: bool = False,
) -> dict[str, Any]:
    if out_path is not None:
        out_path = Path(out_path)
        if out_path.exists():
            raise FileExistsError(f'Output path already exists: {out_path}')

    hp = hp if hp is not None else LocalCEAsyncHyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked = verify_seed_split(seeds, mode)
    validation.require(workers >= 1, f'workers must be >= 1, got {workers}')
    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    arches_t = tuple(arches)
    regimes_t = tuple(regimes)
    for a in arches_t:
        validation.require(a in ARCH_STACKS, f'unknown arch {a!r}')
    for r in regimes_t:
        parse_regime_name(r)
    configs = build_stack_configs(hp, arches_t)

    t0 = time.perf_counter()
    tasks = [(seed, configs, hp, arches_t, regimes_t, verbose) for seed in checked]
    runs: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = min(workers, len(tasks)), mp_context = ctx) as ex:
            for res in ex.map(_run_seed_worker, tasks):
                runs.extend(res)
    else:
        for task in tasks:
            runs.extend(_run_seed_worker(task))

    wall_sec = max(time.perf_counter() - t0, 1e-9)
    summary = summarize_benchmark(runs, checked, arches_t, regimes_t)
    payload: dict[str, Any] = {
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'configs': {
            arch: {
                'dim': int(cfg['dim']),
                'layers': int(cfg['layers']),
                'block_stack': list(cfg['block_stack']),
                'swa_window': int(cfg['swa_window']) if 'swa_window' in cfg else None,
                'params': estimate_stack_params(cfg, vocab = 257),
            }
            for arch, cfg in configs.items()
        },
        'partitions': {k: list(v) for k, v in PARTITIONS.items()},
        'wall_sec': wall_sec,
        'workers': workers,
        'runs': runs,
        'summary': summary,
    }
    if out_path is not None:
        output_json = json.dumps(payload, indent = 2) + '\n'
        out_path.parent.mkdir(parents = True, exist_ok = True)
        fd = os.open(out_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, 'w', encoding = 'utf-8') as output:
            output.write(output_json)
    return payload
