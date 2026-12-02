"""Wave 29 `D#51`: `K = 4` 8-layer unequal depth scaling and eager/stale overlapped pipeline updates.

Builds on the frozen Wave 26/27/28 modules without modifying any prior-wave files:

* Part 1 (`K = 4` 8-layer unequal depth scaling, `0.0%` param diff):
  Compares `e2e_k1 [8]`, symmetric `diff_k4_2222 [2,2,2,2]`, mild heavy-rear
  `diff_k4_1223 [1,2,2,3]`, steep heavy-rear `diff_k4_1124 [1,1,2,4]`, and reversed
  heavy-front `diff_k4_4211 [4,2,1,1]` on iso-parameter 8-layer `tmt0` and `gdn`.
* Part 2 (Eager / stale overlapped pipeline updates `tau in {0, 1, 2}`):
  Under `K = 4` partitions `[1,2,2,3]` vs `[2,2,2,2]` on 8-layer `tmt0`, compares
  DiffusionBlocks (`bridge = 0.5, local_ce = 0.5`) against greedy local CE
  (`bridge = 0.0, local_ce = 1.0`) when downstream stages consume `tau`-step stale
  boundary activations (`h_{s-1}` and bridge target `h_{s+1}` produced by `theta^{(t-tau)}`),
  paired with a deterministic discrete-event pipeline bubble simulator.

Memory accounting: `stage_mem_bytes` / `stage_mem_peak_bytes` are deterministic analytic
full-inventory activation-tensor counts (bytes), never `ru_maxrss`. `layer_mem_bytes`
reports the Wave 27/28 layer-only inventory (`P_s * B * T * D * 4`) for comparability.
`peak_rss_mb` is process-level `ru_maxrss` and is reported separately.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.optimizers as opt
import mlx.utils as util

import tmt.runtime.d51_high_power_unequal_123 as w28
import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model, estimate_stack_params

DEV_SEEDS: tuple[int, ...] = w26.DEV_SEEDS
HELDOUT_SEEDS: tuple[int, ...] = (27501, 27512, 27523, 27534, 27545)
PRIOR_HELDOUT_SEEDS: frozenset[int] = (
    frozenset(w26.HELDOUT_SEEDS)
    | frozenset(w27.HELDOUT_SEEDS)
    | frozenset(w28.HELDOUT_SEEDS)
)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w29_d51_heavy_rear_k4_eager.lock')

# ---------------------------------------------------------------------------
# Part 1: K = 4, 8-layer unequal depth scaling
# ---------------------------------------------------------------------------

K4_ARCH_ORDER: tuple[str, ...] = ('tmt0', 'gdn')
K4_ARCH_STACKS: dict[str, tuple[str, ...]] = {
    'tmt0': ('tmt0',) * 8,
    'gdn': ('gdn',) * 8,
}

K4_REGIME_ORDER: tuple[str, ...] = (
    'e2e_k1',
    'diff_k4_2222',
    'diff_k4_1223',
    'diff_k4_1124',
    'diff_k4_4211',
)

K4_PARTITIONS: dict[str, tuple[int, ...]] = {
    'e2e_k1': (8,),
    'diff_k4_2222': (2, 2, 2, 2),
    'diff_k4_1223': (1, 2, 2, 3),
    'diff_k4_1124': (1, 1, 2, 4),
    'diff_k4_4211': (4, 2, 1, 1),
}

# Hypothetical 4-device relative VRAM profiles for analytic fit index only.
K4_HETERO_VRAM_PROFILES: dict[str, tuple[float, ...]] = {
    'uniform': (1.0, 1.0, 1.0, 1.0),
    'rear_2x': (1.0, 1.0, 1.0, 2.0),
    'mild_rear_big': (1.0, 2.0, 2.0, 3.0),
    'steep_rear_big': (1.0, 1.0, 2.0, 4.0),
}

PART1_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ('diff_k4_1223', 'diff_k4_2222'),
    ('diff_k4_1124', 'diff_k4_2222'),
    ('diff_k4_1124', 'diff_k4_1223'),
    ('diff_k4_4211', 'diff_k4_2222'),
    ('diff_k4_1223', 'diff_k4_4211'),
    ('diff_k4_1124', 'diff_k4_4211'),
    ('diff_k4_2222', 'e2e_k1'),
    ('diff_k4_1223', 'e2e_k1'),
    ('diff_k4_1124', 'e2e_k1'),
)

# ---------------------------------------------------------------------------
# Part 2: Eager / stale overlapped pipeline updates (tau in {0, 1, 2})
# ---------------------------------------------------------------------------

EAGER_ARCH: str = 'tmt0'
EAGER_PARTITIONS: dict[str, tuple[int, ...]] = {
    'k4_2222': (2, 2, 2, 2),
    'k4_1223': (1, 2, 2, 3),
}
EAGER_OBJECTIVES: tuple[str, ...] = ('diffusion', 'local_ce')
EAGER_TAUS: tuple[int, ...] = (0, 1, 2)


def make_eager_mode_name(part_key: str, objective: str, tau: int) -> str:
    return f'{part_key}_{objective}_tau{tau}'


def parse_eager_mode_name(mode: str) -> tuple[str, str, int]:
    for part_key in EAGER_PARTITIONS:
        prefix = f'{part_key}_'
        if mode.startswith(prefix):
            rest = mode[len(prefix):]
            for obj in EAGER_OBJECTIVES:
                obj_prefix = f'{obj}_tau'
                if rest.startswith(obj_prefix):
                    tau = int(rest[len(obj_prefix):])
                    validation.require(tau in EAGER_TAUS, f'unsupported stale tau {tau} in {mode!r}')
                    return part_key, obj, tau
    raise validation.ValidationError(f'unknown eager mode {mode!r}')


EAGER_MODE_ORDER: tuple[str, ...] = tuple(
    make_eager_mode_name(part_key, obj, tau)
    for part_key in ('k4_2222', 'k4_1223')
    for obj in EAGER_OBJECTIVES
    for tau in EAGER_TAUS
)

# Pre-registered Part 2 Holm contrast families:
# 1. Staleness degradation within each (partition, objective): tau1-tau0, tau2-tau0, tau2-tau1 (m = 12)
# 2. Diffusion vs local_ce at each (partition, tau) (m = 6)
# 3. Heavy-rear [1,2,2,3] vs symmetric [2,2,2,2] at each (objective, tau) (m = 6)
EAGER_STALENESS_CONTRASTS: tuple[tuple[str, str], ...] = tuple(
    (make_eager_mode_name(p, o, t_hi), make_eager_mode_name(p, o, t_lo))
    for p in ('k4_2222', 'k4_1223')
    for o in EAGER_OBJECTIVES
    for (t_hi, t_lo) in ((1, 0), (2, 0), (2, 1))
)

EAGER_OBJECTIVE_CONTRASTS: tuple[tuple[str, str], ...] = tuple(
    (make_eager_mode_name(p, 'diffusion', tau), make_eager_mode_name(p, 'local_ce', tau))
    for p in ('k4_2222', 'k4_1223')
    for tau in EAGER_TAUS
)

EAGER_PARTITION_CONTRASTS: tuple[tuple[str, str], ...] = tuple(
    (make_eager_mode_name('k4_1223', o, tau), make_eager_mode_name('k4_2222', o, tau))
    for o in EAGER_OBJECTIVES
    for tau in EAGER_TAUS
)

HOLM_METRICS: tuple[str, ...] = (
    'prose_bpb',
    'assoc_recall_choice',
    'live_recall_choice',
    'bridge_mse',
    'grad_norm_var',
    'train_tokens_per_sec',
)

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
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W29 held-out seeds overlap a prior wave')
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
# Analytic full-inventory stage activation memory (NOT process RSS)
# ---------------------------------------------------------------------------


def k4_stage_mem_bytes(
    partition: tuple[int, ...],
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    has_bridge: bool = True,
    has_local_ce: bool = True,
    stale_tau: int = 0,
) -> list[int]:
    """Analytic full-inventory per-stage activation ceiling (bytes, fp32).

    Counts `(B, T, D)` fp32 hidden tensors held by each stage during forward/backward:
    * `1` encoder skip tensor (`enc` / `enc_sg`)
    * `P_s` block activation tensors for the `P_s` layers owned by stage `s`
    * for non-final decoupled stages (`K >= 2`, `s < K - 1`):
      - `+3` tensors for DiffusionBridge (`z_tau`, detached `h_{s+1}`, bridge hidden) if `has_bridge`
      - `+1` tensor for LocalCE normed hidden if `has_local_ce`
    * for receiving stages (`s > 0`) under eager/stale pipeline (`stale_tau > 0`):
      - `+stale_tau` tensors for the boundary ring buffer caching `tau` prior steps' boundary outputs

    Vocab-wide logits `(B, T, V)` are excluded consistently across all regimes.
    Not a runtime allocation (`ru_maxrss` is reported separately as `peak_rss_mb`).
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
        if k >= 2 and s > 0 and stale_tau > 0:
            n_tensors += stale_tau
        out.append(int(n_tensors * unit))
    return out


# ---------------------------------------------------------------------------
# Simulated discrete-event pipeline bubble model (deterministic, analytic)
# ---------------------------------------------------------------------------


def simulate_pipeline_schedule(
    partition: tuple[int, ...],
    *,
    steps: int = 120,
    tau: int = 0,
    uses_bridge: bool = True,
    comm_lat: float = 0.0,
) -> dict[str, float]:
    """Deterministic discrete-event DAG simulation of a `K`-stage decoupled pipeline.

    Each stage `s` has forward compute time `P_s` and local backward compute time `2 * P_s`
    (standard 1:2 fwd:bwd ratio, total `3 * P_s` work per step).  Because backward is
    decoupled, stage `s` does not wait for stage `s+1`'s backward pass.

    Dependencies for stage `s` at step `t`:
    * `start_fwd(s, t) >= finish_bwd(s, t - 1)` (own sequential weight update)
    * for `s > 0` and `t >= tau`: `start_fwd(s, t) >= finish_fwd(s - 1, t - tau) + comm_lat`
      (consumes `tau`-step stale upstream boundary activation)
    * `start_bwd(s, t) >= finish_fwd(s, t)`
    * if `uses_bridge` and `s < K - 1` and `t >= tau`:
      `start_bwd(s, t) >= finish_fwd(s + 1, t - tau) + comm_lat`
      (DiffusionBlocks bridge consumes `tau`-step stale downstream target)

    This is an analytic schedule model, never a multi-GPU measurement.
    """

    validation.require(len(partition) >= 1 and all(p > 0 for p in partition), f'bad partition {partition}')
    validation.require(steps >= 1 and tau >= 0 and comm_lat >= 0.0, 'bad pipeline sim inputs')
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
            if uses_bridge and s < k - 1 and t >= tau:
                b_start = max(b_start, fwd_end[s + 1][t - tau] + comm_lat)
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


def simulated_pipeline_metrics(
    partition: tuple[int, ...],
    *,
    steps: int = 120,
    tau: int = 0,
    uses_bridge: bool = True,
) -> dict[str, float]:
    """Return compute-only (`comm_lat=0`) and cross-node (`comm_lat=4`) simulated bubble metrics."""

    base0 = simulate_pipeline_schedule(partition, steps = steps, tau = 0, uses_bridge = uses_bridge, comm_lat = 0.0)
    cur0 = simulate_pipeline_schedule(partition, steps = steps, tau = tau, uses_bridge = uses_bridge, comm_lat = 0.0)
    base4 = simulate_pipeline_schedule(partition, steps = steps, tau = 0, uses_bridge = uses_bridge, comm_lat = 4.0)
    cur4 = simulate_pipeline_schedule(partition, steps = steps, tau = tau, uses_bridge = uses_bridge, comm_lat = 4.0)
    return {
        'sim_makespan_c0': cur0['makespan'],
        'sim_sync_bubble_c0': cur0['sync_bubble_fraction'],
        'sim_total_bubble_c0': cur0['total_bubble_fraction'],
        'sim_speedup_vs_tau0_c0': base0['makespan'] / max(cur0['makespan'], 1e-12),
        'sim_bubble_eliminated_c0': (
            (base0['sync_bubble_fraction'] - cur0['sync_bubble_fraction']) / base0['sync_bubble_fraction']
            if base0['sync_bubble_fraction'] > 1e-12 else 0.0
        ),
        'sim_makespan_c4': cur4['makespan'],
        'sim_sync_bubble_c4': cur4['sync_bubble_fraction'],
        'sim_total_bubble_c4': cur4['total_bubble_fraction'],
        'sim_speedup_vs_tau0_c4': base4['makespan'] / max(cur4['makespan'], 1e-12),
        'sim_bubble_eliminated_c4': (
            (base4['sync_bubble_fraction'] - cur4['sync_bubble_fraction']) / base4['sync_bubble_fraction']
            if base4['sync_bubble_fraction'] > 1e-12 else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Iso-parameter 8-layer stack configs
# ---------------------------------------------------------------------------


def build_k4_stack_configs(
    hp: w26.KScalingHNetHyperparams | None = None,
    arches: Sequence[str] = K4_ARCH_ORDER,
) -> dict[str, Config]:
    """Build parameter-matched 8-layer configs for `tmt0` and `gdn` (`<= max_param_spread`)."""

    hp = hp if hp is not None else w26.KScalingHNetHyperparams()
    lr_tuple = (1, max(2, hp.updates), hp.lr)
    ref_cfg: Config = {
        'dim': hp.base_dim,
        'layers': 8,
        'spread': hp.spread,
        'block': 'tmt0',
        'block_stack': K4_ARCH_STACKS['tmt0'],
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr_tuple,
    }
    target_params = estimate_stack_params(ref_cfg, vocab = 257)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for arch in arches:
        validation.require(arch in K4_ARCH_STACKS, f'unknown arch {arch!r}')
        stack = K4_ARCH_STACKS[arch]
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
# Decoupled trainer with optional stale boundary activations (tau >= 0)
# ---------------------------------------------------------------------------


def _snapshot_params(model: Any) -> dict[str, Any]:
    return util.tree_map(lambda arr: mx.stop_gradient(arr), model.trainable_parameters())


def _run_k4_decoupled_eager(
    model: Any,
    config: Config,
    batches: Sequence[Sequence[Any]],
    hp: w26.KScalingHNetHyperparams,
    partition: tuple[int, ...],
    seed: int,
    *,
    objective: Literal['diffusion', 'local_ce'] = 'diffusion',
    stale_tau: int = 0,
) -> dict[str, Any]:
    """Decoupled `K`-stage trainer supporting `diffusion` or `local_ce` and `stale_tau >= 0`.

    * `stale_tau == 0` with `objective == 'diffusion'` matches the frozen Wave 27
      `_run_unequal_decoupled` update rule bit-for-bit.
    * `stale_tau > 0` computes cross-stage boundary inputs `h_{s-1}` (and `enc_sg`, plus
      downstream bridge targets `h_{s+1}` when `objective == 'diffusion'`) from the weight
      snapshot `theta^{(max(0, t - stale_tau))}` on the *same* aligned micro-batch `batch_t`.
      All cross-stage tensors are `stop_gradient`, so cross-stage gradients are exact `0.0`.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    validation.require(objective in EAGER_OBJECTIVES, f'unknown objective {objective!r}')
    validation.require(stale_tau >= 0, f'stale_tau must be >= 0, got {stale_tau}')

    bounds = w26._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = w26._make_lr_schedule(hp)

    use_bridge = objective == 'diffusion' and hp.diff_bridge_weight > 0.0
    bridge_w = hp.diff_bridge_weight if objective == 'diffusion' else 0.0
    local_ce_w = hp.diff_local_ce_weight if objective == 'diffusion' else 1.0
    use_local_ce = local_ce_w > 0.0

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
    max_bsz, max_seq_len = w27._batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])

        if stale_tau > 0:
            assert stale_model is not None
            param_history.append(_snapshot_params(model))
            if len(param_history) > stale_tau + 1:
                param_history.pop(0)
            stale_model.update(param_history[0])
            fwd_stale = w26.forward_k_staged_batched(stale_model, in_ids, partition, detach_boundaries = True)
            enc_sg = mx.stop_gradient(fwd_stale['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd_stale['stage_outputs']]
            if step_idx >= tail_start:
                fwd_fresh = w26.forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
                h_fresh_sg = [mx.stop_gradient(h) for h in fwd_fresh['stage_outputs']]
                mx.eval(enc_sg, *h_sg, *h_fresh_sg)
                for b_idx in range(num_stages - 1):
                    diff_sq = mx.mean((h_fresh_sg[b_idx] - h_sg[b_idx]) ** 2)
                    mx.eval(diff_sq)
                    stale_drift_hist[b_idx].append(float(diff_sq.item()))
            else:
                mx.eval(enc_sg, *h_sg)
        else:
            fwd = w26.forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
            enc_sg = mx.stop_gradient(fwd['enc'])
            h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
            mx.eval(enc_sg, *h_sg)
            if step_idx >= tail_start:
                for b_idx in range(num_stages - 1):
                    stale_drift_hist[b_idx].append(0.0)

        causal_mask, dist, nonneg_dist = w26._causal_grid(seq_len, enc_sg.dtype)
        stage_params = w26._split_k_stage_params(model, partition)
        new_stages: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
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
                    total = total + local_ce_w * w26._weighted_ce(_local_ce(x), tgt_ids, weights)
                return total

            loss_s, grads_s = mx.value_and_grad(_stage_loss_fn)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + w26._grad_sq_norm_mx(grads_s['stage'])

            if s < num_stages - 1 and bridge_s is not None and step_idx >= tail_start:
                assert tau_s is not None and eps_s is not None
                _, raw_mse = w26._diffusion_bridge_loss_and_mse(bridge_s, h_sg[s], h_sg[s + 1], weights, tau_s, eps_s)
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

        model.update(w26._merge_k_stage_params(new_stages))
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
    grad_var, grad_cv = w26._variance_and_cv(grad_norms)
    per_boundary = [sum(h) / max(len(h), 1) for h in boundary_mse_hist] if use_bridge else [0.0] * (num_stages - 1)
    mean_bridge = sum(per_boundary) / max(len(per_boundary), 1)
    per_drift = [sum(h) / max(len(h), 1) for h in stale_drift_hist]
    mean_drift = sum(per_drift) / max(len(per_drift), 1)

    layer_mem = w27.stage_mem_bytes(partition, max_bsz, max_seq_len, dim)
    full_mem = k4_stage_mem_bytes(
        partition, max_bsz, max_seq_len, dim,
        has_bridge = use_bridge, has_local_ce = use_local_ce, stale_tau = stale_tau,
    )
    sim = simulated_pipeline_metrics(partition, steps = len(batches), tau = stale_tau, uses_bridge = use_bridge)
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
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'layer_mem_bytes': layer_mem,
        'layer_mem_peak_bytes': int(max(layer_mem)),
        'stage_mem_bytes': full_mem,
        'stage_mem_peak_bytes': int(max(full_mem)),
        'stage_mem_kind': 'analytic_full_inventory',
        'act_mem_proxy_bytes': int(max(full_mem)),
        'peak_rss_mb': w26._peak_rss_mb(),
        **sim,
    }


def _eval_stack_model(model: Any, datasets: dict[str, Any]) -> dict[str, float]:
    t_eval = time.perf_counter()
    n_layers = len(model.blocks)
    logits_fn = lambda ids: w26.forward_k_staged_batched(model, ids, (n_layers,), detach_boundaries = False)['logits']
    prose_bpb = w26._evaluate_batched_prose_bpb(logits_fn, datasets['eval_prose'])
    assoc_res = w26._evaluate_batched_assoc(logits_fn, datasets['eval_assoc'])
    multihop_res = w26._evaluate_batched_multihop(logits_fn, datasets['eval_multihop'])
    eval_sec = max(time.perf_counter() - t_eval, 1e-9)
    return {
        'prose_bpb': float(prose_bpb),
        'assoc_recall_choice': float(assoc_res['choice_acc']),
        'multihop_recall_choice': float(multihop_res['choice_acc']),
        'multihop_bridge_acc': float(multihop_res['hop1_acc']),
        'live_recall_choice': float(0.5 * (assoc_res['choice_acc'] + multihop_res['choice_acc'])),
        'eval_sec': eval_sec,
    }


def run_k4_cell(
    arch: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: w26.KScalingHNetHyperparams,
) -> dict[str, Any]:
    validation.require(regime in K4_PARTITIONS, f'unknown K4 regime {regime!r}')
    partition = K4_PARTITIONS[regime]
    model = build_stack_model(config, model_seed = seed)
    n_params = w26._count_trainable_params(model)
    batches = datasets['phase1_batches']

    if regime == 'e2e_k1':
        stats = w26._run_e2e_k1(model, batches, hp)
        max_bsz, max_len = w27._batch_extents(batches)
        dim = int(config['dim'])
        layer_mem = w27.stage_mem_bytes(partition, max_bsz, max_len, dim)
        full_mem = k4_stage_mem_bytes(partition, max_bsz, max_len, dim, has_bridge = False, has_local_ce = False)
        stats['layer_mem_bytes'] = layer_mem
        stats['layer_mem_peak_bytes'] = int(max(layer_mem))
        stats['stage_mem_bytes'] = full_mem
        stats['stage_mem_peak_bytes'] = int(max(full_mem))
        stats['stage_mem_kind'] = 'analytic_full_inventory'
        stats['act_mem_proxy_bytes'] = int(max(full_mem))
    else:
        stats = _run_k4_decoupled_eager(
            model, config, batches, hp, partition, seed, objective = 'diffusion', stale_tau = 0,
        )

    ev = _eval_stack_model(model, datasets)
    return {
        'part': 'k4_unequal',
        'arch': arch,
        'regime': regime,
        'k': len(partition),
        'partition': list(partition),
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        **ev,
        **stats,
    }


def run_eager_cell(
    mode: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: w26.KScalingHNetHyperparams,
) -> dict[str, Any]:
    part_key, objective, tau = parse_eager_mode_name(mode)
    partition = EAGER_PARTITIONS[part_key]
    model = build_stack_model(config, model_seed = seed)
    n_params = w26._count_trainable_params(model)
    batches = datasets['phase1_batches']
    stats = _run_k4_decoupled_eager(
        model, config, batches, hp, partition, seed, objective = objective, stale_tau = tau,  # type: ignore[arg-type]
    )
    ev = _eval_stack_model(model, datasets)
    return {
        'part': 'eager_stale',
        'arch': EAGER_ARCH,
        'mode': mode,
        'partition_key': part_key,
        'partition': list(partition),
        'objective': objective,
        'tau': tau,
        'k': len(partition),
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        **ev,
        **stats,
    }


# ---------------------------------------------------------------------------
# Orchestration & Statistics
# ---------------------------------------------------------------------------


def _run_seed_worker(args: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    seed, k4_configs, hp, arches, regimes, eager_modes, verbose = args
    datasets = w26.build_datasets(seed, hp)
    k4_runs: list[dict[str, Any]] = []
    for arch in arches:
        for regime in regimes:
            k4_runs.append(run_k4_cell(arch, regime, k4_configs[arch], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 1 arch={arch} ({len(regimes)} regimes)', flush = True)
    eager_runs: list[dict[str, Any]] = []
    if eager_modes:
        tmt0_cfg = k4_configs[EAGER_ARCH]
        for mode in eager_modes:
            eager_runs.append(run_eager_cell(mode, tmt0_cfg, seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 2 eager ({len(eager_modes)} modes)', flush = True)
    return {'k4_runs': k4_runs, 'eager_runs': eager_runs}


def _paired_did_family(
    eager_runs: Sequence[dict[str, Any]],
    metric: str,
    seeds: Sequence[int],
) -> list[dict[str, Any]]:
    """Difference-in-differences: (diff_tau - diff_0) - (local_ce_tau - local_ce_0).

    Negative value on `prose_bpb` means DiffusionBlocks degrades LESS under staleness `tau`
    than greedy local CE.
    """

    by_mode: dict[str, dict[int, float]] = {}
    for r in eager_runs:
        by_mode.setdefault(r['mode'], {})[r['seed']] = float(r[metric])

    out: list[dict[str, Any]] = []
    for part_key in ('k4_2222', 'k4_1223'):
        for tau in (1, 2):
            m_d0 = make_eager_mode_name(part_key, 'diffusion', 0)
            m_dt = make_eager_mode_name(part_key, 'diffusion', tau)
            m_c0 = make_eager_mode_name(part_key, 'local_ce', 0)
            m_ct = make_eager_mode_name(part_key, 'local_ce', tau)
            if not all(m in by_mode for m in (m_d0, m_dt, m_c0, m_ct)):
                continue
            common = [
                s for s in seeds
                if all(s in by_mode[m] for m in (m_d0, m_dt, m_c0, m_ct))
            ]
            if len(common) < 2:
                continue
            diff_deg = [by_mode[m_dt][s] - by_mode[m_d0][s] for s in common]
            ce_deg = [by_mode[m_ct][s] - by_mode[m_c0][s] for s in common]
            stat = i48.paired_t_summary(diff_deg, ce_deg)
            stat['comparison'] = f'{part_key}: (diff_tau{tau}-diff_tau0) - (ce_tau{tau}-ce_tau0)'
            out.append(stat)
    return i48.holm_bonferroni(out) if out else out


def summarize_w29_benchmark(
    k4_runs: Sequence[dict[str, Any]],
    eager_runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    arches: Sequence[str],
) -> dict[str, Any]:
    base_metrics = (
        'prose_bpb', 'assoc_recall_choice', 'multihop_recall_choice', 'live_recall_choice',
        'multihop_bridge_acc', 'bridge_mse', 'grad_norm_var', 'grad_norm_cv',
        'stage_mem_peak_bytes', 'layer_mem_peak_bytes', 'peak_rss_mb', 'train_tokens_per_sec',
    )
    k4_agg: dict[str, dict[str, Any]] = {}
    k4_holm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arch in arches:
        arch_rows = [r for r in k4_runs if r['arch'] == arch]
        if not arch_rows:
            continue
        k4_agg[arch] = {}
        for regime in K4_REGIME_ORDER:
            rows = [r for r in arch_rows if r['regime'] == regime]
            if not rows:
                continue
            part = tuple(rows[0]['partition'])
            entry: dict[str, Any] = {
                'k': rows[0]['k'],
                'partition': list(part),
                'dim': rows[0]['dim'],
                'params': rows[0]['params'],
                'n': len(rows),
                'stage_mem_bytes': rows[0]['stage_mem_bytes'],
                'layer_mem_bytes': rows[0]['layer_mem_bytes'],
                'stage_mem_kind': 'analytic_full_inventory',
                'hetero_fit_index': {
                    name: w27.hetero_fit_index(part, v)
                    for name, v in K4_HETERO_VRAM_PROFILES.items()
                    if len(v) == len(part)
                },
            }
            for m in base_metrics:
                entry[m] = w26._mean_sd([float(r[m]) for r in rows])
            k4_agg[arch][regime] = entry
        k4_holm[arch] = {}
        for metric in HOLM_METRICS:
            fam = w27._holm_family(k4_runs, 'regime', PART1_CONTRAST_PAIRS, metric, seeds, lambda r, a = arch: r['arch'] == a)
            if fam:
                k4_holm[arch][metric] = fam

    eager_agg: dict[str, Any] = {}
    for mode in EAGER_MODE_ORDER:
        rows = [r for r in eager_runs if r['mode'] == mode]
        if not rows:
            continue
        entry = {
            'partition_key': rows[0]['partition_key'],
            'partition': rows[0]['partition'],
            'objective': rows[0]['objective'],
            'tau': rows[0]['tau'],
            'dim': rows[0]['dim'],
            'params': rows[0]['params'],
            'n': len(rows),
            'stage_mem_bytes': rows[0]['stage_mem_bytes'],
            'layer_mem_bytes': rows[0]['layer_mem_bytes'],
            'stage_mem_kind': 'analytic_full_inventory',
            'sim_sync_bubble_c0': rows[0]['sim_sync_bubble_c0'],
            'sim_speedup_vs_tau0_c0': rows[0]['sim_speedup_vs_tau0_c0'],
            'sim_bubble_eliminated_c0': rows[0]['sim_bubble_eliminated_c0'],
            'sim_sync_bubble_c4': rows[0]['sim_sync_bubble_c4'],
            'sim_speedup_vs_tau0_c4': rows[0]['sim_speedup_vs_tau0_c4'],
            'sim_bubble_eliminated_c4': rows[0]['sim_bubble_eliminated_c4'],
        }
        for m in base_metrics + ('stale_boundary_drift_mse',):
            entry[m] = w26._mean_sd([float(r[m]) for r in rows])
        eager_agg[mode] = entry

    eager_holm_staleness: dict[str, list[dict[str, Any]]] = {}
    eager_holm_objective: dict[str, list[dict[str, Any]]] = {}
    eager_holm_partition: dict[str, list[dict[str, Any]]] = {}
    eager_did_holm: dict[str, list[dict[str, Any]]] = {}
    for metric in ('prose_bpb', 'assoc_recall_choice', 'live_recall_choice', 'train_tokens_per_sec'):
        s_fam = w27._holm_family(eager_runs, 'mode', EAGER_STALENESS_CONTRASTS, metric, seeds)
        if s_fam:
            eager_holm_staleness[metric] = s_fam
        o_fam = w27._holm_family(eager_runs, 'mode', EAGER_OBJECTIVE_CONTRASTS, metric, seeds)
        if o_fam:
            eager_holm_objective[metric] = o_fam
        p_fam = w27._holm_family(eager_runs, 'mode', EAGER_PARTITION_CONTRASTS, metric, seeds)
        if p_fam:
            eager_holm_partition[metric] = p_fam
        d_fam = _paired_did_family(eager_runs, metric, seeds)
        if d_fam:
            eager_did_holm[metric] = d_fam

    return {
        'k4_aggregate': k4_agg,
        'k4_holm': k4_holm,
        'eager_aggregate': eager_agg,
        'eager_holm_staleness': eager_holm_staleness,
        'eager_holm_objective': eager_holm_objective,
        'eager_holm_partition': eager_holm_partition,
        'eager_did_holm': eager_did_holm,
        'part1_m_contrasts': len(PART1_CONTRAST_PAIRS),
        'part2_m_staleness': len(EAGER_STALENESS_CONTRASTS),
        'part2_m_objective': len(EAGER_OBJECTIVE_CONTRASTS),
        'part2_m_partition': len(EAGER_PARTITION_CONTRASTS),
        'part2_m_did': 4,
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: w26.KScalingHNetHyperparams | None = None,
    out_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    workers: int = 1,
    arches: Sequence[str] = K4_ARCH_ORDER,
    regimes: Sequence[str] = K4_REGIME_ORDER,
    eager_modes: Sequence[str] = EAGER_MODE_ORDER,
    verbose: bool = False,
) -> dict[str, Any]:
    hp = hp if hp is not None else w26.KScalingHNetHyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked = verify_seed_split(seeds, mode)
    validation.require(workers >= 1, f'workers must be >= 1, got {workers}')
    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    arches_t = tuple(arches)
    regimes_t = tuple(regimes)
    eager_t = tuple(eager_modes)
    needed_arches = tuple(dict.fromkeys(list(arches_t) + ([EAGER_ARCH] if eager_t else [])))
    k4_configs = build_k4_stack_configs(hp, needed_arches)

    for a in arches_t:
        validation.require(a in K4_ARCH_STACKS, f'unknown arch {a!r}')
    for r in regimes_t:
        validation.require(r in K4_PARTITIONS, f'unknown regime {r!r}')
    for m in eager_t:
        parse_eager_mode_name(m)

    t0 = time.perf_counter()
    tasks = [(seed, k4_configs, hp, arches_t, regimes_t, eager_t, verbose) for seed in checked]
    k4_runs: list[dict[str, Any]] = []
    eager_runs: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = min(workers, len(tasks)), mp_context = ctx) as ex:
            for res in ex.map(_run_seed_worker, tasks):
                k4_runs.extend(res['k4_runs'])
                eager_runs.extend(res['eager_runs'])
    else:
        for task in tasks:
            res = _run_seed_worker(task)
            k4_runs.extend(res['k4_runs'])
            eager_runs.extend(res['eager_runs'])

    wall_sec = max(time.perf_counter() - t0, 1e-9)
    summary = summarize_w29_benchmark(k4_runs, eager_runs, checked, arches_t)
    payload: dict[str, Any] = {
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'k4_configs': {
            arch: {
                'dim': int(cfg['dim']),
                'layers': int(cfg['layers']),
                'block_stack': list(cfg['block_stack']),
                'params': estimate_stack_params(cfg, vocab = 257),
            }
            for arch, cfg in k4_configs.items()
        },
        'k4_partitions': {k: list(v) for k, v in K4_PARTITIONS.items()},
        'eager_partitions': {k: list(v) for k, v in EAGER_PARTITIONS.items()},
        'hetero_vram_profiles_hypothetical': {k: list(v) for k, v in K4_HETERO_VRAM_PROFILES.items()},
        'wall_sec': wall_sec,
        'workers': workers,
        'k4_runs': k4_runs,
        'eager_runs': eager_runs,
        'summary': summary,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents = True, exist_ok = True)
        out_path.write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')
    return payload
