"""Wave 27 `D#51`: unequal-layer DiffusionBlocks partitions + dual-resolution H-Net bridge.

Builds on the frozen Wave 26 module (`tmt.runtime.d51_k_scaling_hnet`), which is imported
unchanged.  Everything W27-specific lives here:

* Part 1: `K = 3` unequal block sizing (`[2,2,2]`, `[1,2,3]`, `[1,3,2]`, `[3,2,1]`) vs `e2e_k1`.
* Part 2: `hnet_dual_res_bridge_k3` (latent DiffusionBlocks + detached byte-boundary alignment).

Memory accounting: every `*_mem*` field here is an ANALYTIC activation-tensor inventory
(bytes = tensor-count * B * T * D * 4), never a runtime measurement.  `peak_rss_mb` is the
process-level `ru_maxrss` and is reported separately.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model, estimate_stack_params
from tmt.model.blocks import Config

DEV_SEEDS: tuple[int, ...] = w26.DEV_SEEDS
HELDOUT_SEEDS: tuple[int, ...] = (26701, 26712, 26723, 26734, 26745)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w27_d51_unequal_hnet.lock')

U_ARCH_ORDER: tuple[str, ...] = ('tmt0', 'tmt0x5+swa')

U_REGIME_ORDER: tuple[str, ...] = (
    'e2e_k1',
    'diff_k3_222',
    'diff_k3_123',
    'diff_k3_132',
    'diff_k3_321',
)

U_PARTITIONS: dict[str, tuple[int, ...]] = {
    'e2e_k1': (6,),
    'diff_k3_222': (2, 2, 2),
    'diff_k3_123': (1, 2, 3),
    'diff_k3_132': (1, 3, 2),
    'diff_k3_321': (3, 2, 1),
}

# Hypothetical per-stage VRAM ratios (front, middle, rear) used ONLY for the analytic
# heterogeneous-GPU fit index below; they are not measurements of any real device.
HETERO_VRAM_PROFILES: dict[str, tuple[float, ...]] = {
    'uniform': (1.0, 1.0, 1.0),
    'rear_big': (1.0, 1.0, 2.0),
    'middle_big': (1.0, 2.0, 1.0),
    'front_big': (2.0, 1.0, 1.0),
}

U_HNET_MODE_ORDER: tuple[str, ...] = (
    'hnet_e2e',
    'hnet_env_adapter_k3',
    'hnet_latent_bridge_k3',
    'hnet_dual_res_bridge_k3',
)

W26_HNET_MODES: tuple[str, ...] = w26.HNET_MODE_ORDER


@dataclass(frozen = True)
class UnequalHNetHyperparams(w26.KScalingHNetHyperparams):
    # Dual-resolution bridge (calibrated on DEV_SEEDS only)
    dual_align_weight: float = 0.5
    dual_local_ce_weight: float = 0.5
    # 'merged': align `proj(byte_h_sg + up_s(c_s))` to the detached final merged byte state
    # 'byte'  : align `proj(up_s(c_s))` (latent-only, NO skip) to the detached byte hidden `byte_h_sg`
    # 'readout': CE of the byte-resolution view pushed through a FROZEN stop-gradient shadow copy of
    #            the true decode path (up -> byte_dec -> decoder); weight = dual_align_weight
    dual_align_target: str = 'merged'


# ---------------------------------------------------------------------------
# Guards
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
    prior_held = set(w26.HELDOUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')
    validation.require(prior_held.isdisjoint(held_set), 'W27 held-out seeds must be fresh vs W26 held-out seeds')

    if mode == 'dev':
        overlap = sorted(set(checked) & (held_set | prior_held))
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
    """`O_CREAT | O_EXCL` single-attempt held-out lock (delegates to the frozen W26 helper)."""

    return w26.acquire_heldout_lock(lock_path)


# ---------------------------------------------------------------------------
# Analytic memory accounting
# ---------------------------------------------------------------------------

def stage_mem_bytes(partition: tuple[int, ...], bsz: int, seq_len: int, dim: int) -> list[int]:
    """Analytic per-stage layer-activation ceiling: `P_s * B * T * D * 4` (fp32), one entry per stage."""

    validation.require(len(partition) >= 1 and all(p > 0 for p in partition), f'bad partition {partition}')
    unit = bsz * seq_len * dim * 4
    return [int(p * unit) for p in partition]


def hetero_fit_index(partition: tuple[int, ...], vram_ratio: Sequence[float]) -> float:
    """Analytic balance index `max_s(P_s / v_s) * sum(v) / sum(P)` (1.0 = perfectly VRAM-proportional).

    `vram_ratio` is a HYPOTHETICAL relative-capacity profile; lower is a better fit.
    """

    validation.require(len(partition) == len(vram_ratio), 'partition / vram profile length mismatch')
    validation.require(all(v > 0 for v in vram_ratio), 'vram ratios must be positive')
    worst = max(p / v for p, v in zip(partition, vram_ratio))
    return float(worst * sum(vram_ratio) / float(sum(partition)))


def hnet_stage_mem_bytes(
    mode: str,
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    local_ce: bool = True,
) -> list[int]:
    """Analytic FULL-inventory per-stage hidden-tensor ceiling for each H-Net mode.

    Counts (in units of `B*D*4` bytes x length): byte blocks and core blocks, bridge tensor,
    and the byte-resolution aux tensors each stage materializes.  Vocab-wide logits are
    excluded for every mode.  `T_c = ceil(T/2)`.  This is stricter than the W26
    `act_mem_proxy_bytes`, which omitted the byte-resolution local-CE / alignment tensors.
    """

    t = seq_len
    tc = (seq_len + 1) // 2
    ce = 1 if local_ce else 0
    if mode == 'hnet_e2e':
        lens = [2 * t + 6 * tc]
    elif mode == 'hnet_env_adapter_k3':
        lens = [t + 2 * tc + t, 2 * tc + t, 2 * tc + 2 * t]
    elif mode == 'hnet_latent_bridge_k3':
        lens = [t + 2 * tc + tc + ce * t, 2 * tc + tc + ce * t, 2 * tc + 2 * t]
    elif mode == 'hnet_dual_res_bridge_k3':
        # + byte-res up_h (shared by local CE and alignment), alignment projection output, detached target
        lens = [
            t + 2 * tc + tc + t + 2 * t,
            2 * tc + tc + t + 2 * t,
            2 * tc + 2 * t,
        ]
    else:
        raise validation.ValidationError(f'unknown hnet mode {mode!r}')
    return [int(n * bsz * dim * 4) for n in lens]


def _batch_extents(batches: Sequence[Sequence[Any]]) -> tuple[int, int]:
    max_bsz = max(len(b) for b in batches)
    max_len = max(len(x[0]) for b in batches for x in b)
    return max_bsz, max_len


# ---------------------------------------------------------------------------
# Part 1: unequal-partition decoupled training
# ---------------------------------------------------------------------------

def build_unequal_stack_configs(hp: w26.KScalingHNetHyperparams | None = None) -> dict[str, Config]:
    """Iso-parameter 6-layer configs for the two Part 1 architectures (same builder as W26)."""

    hp = hp if hp is not None else UnequalHNetHyperparams()
    cfgs = w26.build_k_scaling_stack_configs(hp)
    return {a: cfgs[a] for a in U_ARCH_ORDER}


def _run_unequal_decoupled(
    model: Any,
    batches: Sequence[Sequence[Any]],
    hp: w26.KScalingHNetHyperparams,
    partition: tuple[int, ...],
    seed: int,
) -> dict[str, Any]:
    """Decoupled DiffusionBlocks training for an arbitrary (possibly unequal) partition.

    Mirrors the frozen W26 `_run_decoupled_k_stages` update rule exactly (per-stage AdamW,
    stop_gradient boundaries, bridge + local CE) but takes the partition explicitly.
    """

    num_stages = len(partition)
    validation.require(num_stages >= 2, 'decoupled runner needs K >= 2')
    bounds = w26._partition_bounds(partition, len(model.blocks))
    dim = int(model.config['dim'])
    vocab = int(model.aux['vocab'])
    lr_fn = w26._make_lr_schedule(hp)

    bridges: list[w26.DiffusionBridgeHead | None] = []
    local_ces: list[w26.LocalCEHead | None] = []
    stage_opts: list[opt.AdamW] = [opt.AdamW(learning_rate = lr_fn) for _ in range(num_stages)]
    for s in range(num_stages):
        if s < num_stages - 1:
            bridges.append(w26.DiffusionBridgeHead(dim))
            local_ces.append(w26.LocalCEHead(dim, vocab = vocab) if hp.diff_local_ce_weight > 0.0 else None)
        else:
            bridges.append(None)
            local_ces.append(None)

    mx.random.seed(seed + 10007 + num_stages * 131)

    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[] for _ in range(num_stages - 1)]
    max_bsz, max_seq_len = _batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])

        fwd = w26.forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
        enc_sg = mx.stop_gradient(fwd['enc'])
        h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
        mx.eval(enc_sg, *h_sg)

        causal_mask, dist, nonneg_dist = w26._causal_grid(seq_len, enc_sg.dtype)
        stage_params = w26._split_k_stage_params(model, partition)
        new_stages: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(num_stages):
            start, end = bounds[s]
            bridge_s = bridges[s]
            local_ce_s = local_ces[s]
            tau_s = mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,)) if s < num_stages - 1 else None
            eps_s = mx.random.normal((bsz, seq_len, dim)) if s < num_stages - 1 else None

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

                assert _bridge is not None and _tau is not None and _eps is not None
                _bridge.update(b_in['aux']['bridge'])
                b_loss, _ = w26._diffusion_bridge_loss_and_mse(_bridge, x, h_sg[_s + 1], weights, _tau, _eps)
                total = hp.diff_bridge_weight * b_loss
                if _local_ce is not None:
                    _local_ce.update(b_in['aux']['local_ce'])
                    total = total + hp.diff_local_ce_weight * w26._weighted_ce(_local_ce(x), tgt_ids, weights)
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
    per_boundary = [sum(h) / max(len(h), 1) for h in boundary_mse_hist]
    mean_bridge = sum(per_boundary) / max(len(per_boundary), 1)
    stage_mem = stage_mem_bytes(partition, max_bsz, max_seq_len, dim)
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': mean_bridge,
        'bridge_mse_per_boundary': per_boundary,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        'stage_mem_bytes': stage_mem,
        'act_mem_proxy_bytes': int(max(stage_mem)),
        'peak_rss_mb': w26._peak_rss_mb(),
    }


def run_unequal_cell(
    arch: str,
    regime: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: w26.KScalingHNetHyperparams,
) -> dict[str, Any]:
    validation.require(regime in U_PARTITIONS, f'unknown regime {regime!r}')
    partition = U_PARTITIONS[regime]
    model = build_stack_model(config, model_seed = seed)
    n_params = w26._count_trainable_params(model)
    batches = datasets['phase1_batches']

    if regime == 'e2e_k1':
        stats = w26._run_e2e_k1(model, batches, hp)
        max_bsz, max_len = _batch_extents(batches)
        mem = stage_mem_bytes(partition, max_bsz, max_len, int(config['dim']))
        stats['stage_mem_bytes'] = mem
        stats['act_mem_proxy_bytes'] = int(max(mem))
    else:
        stats = _run_unequal_decoupled(model, batches, hp, partition, seed)

    t_eval = time.perf_counter()
    n_layers = len(model.blocks)
    logits_fn = lambda ids: w26.forward_k_staged_batched(model, ids, (n_layers,), detach_boundaries = False)['logits']
    prose_bpb = w26._evaluate_batched_prose_bpb(logits_fn, datasets['eval_prose'])
    assoc_res = w26._evaluate_batched_assoc(logits_fn, datasets['eval_assoc'])
    multihop_res = w26._evaluate_batched_multihop(logits_fn, datasets['eval_multihop'])
    eval_sec = max(time.perf_counter() - t_eval, 1e-9)

    live_choice = 0.5 * (assoc_res['choice_acc'] + multihop_res['choice_acc'])
    return {
        'part': 'unequal_blocks',
        'arch': arch,
        'regime': regime,
        'k': len(partition),
        'partition': list(partition),
        'seed': seed,
        'dim': int(config['dim']),
        'params': n_params,
        'prose_bpb': float(prose_bpb),
        'assoc_recall_choice': float(assoc_res['choice_acc']),
        'multihop_recall_choice': float(multihop_res['choice_acc']),
        'multihop_bridge_acc': float(multihop_res['hop1_acc']),
        'live_recall_choice': float(live_choice),
        'eval_sec': eval_sec,
        **stats,
    }


# ---------------------------------------------------------------------------
# Part 2: dual-resolution latent bridge
# ---------------------------------------------------------------------------

class AlignHead(nn.Module):
    """Lightweight byte-boundary alignment projection (training-only, discarded at inference)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim, bias = False)

    def __call__(self, h: mx.array) -> mx.array:
        return self.proj(self.norm(h))


def _standardize_tokens(x: mx.array) -> mx.array:
    mean = mx.mean(x, axis = -1, keepdims = True)
    var = mx.mean((x - mean) ** 2, axis = -1, keepdims = True)
    return (x - mean) / mx.sqrt(var + 1e-5)


def alignment_loss(pred: mx.array, target_sg: mx.array, weights: mx.array) -> mx.array:
    """Weighted per-token MSE between `standardize(pred)` and `standardize(stop_gradient(target))`."""

    validation.require(pred.shape == target_sg.shape, f'alignment shape mismatch {pred.shape} vs {target_sg.shape}')
    tgt = _standardize_tokens(mx.stop_gradient(target_sg))
    sq = mx.mean((_standardize_tokens(pred) - tgt) ** 2, axis = -1)
    return mx.sum(sq * weights) / mx.maximum(mx.sum(weights), 1e-8)


def make_dual_res_aux(dim: int, vocab: int) -> dict[str, list[Any]]:
    return {
        'bridges': [w26.DiffusionBridgeHead(dim) for _ in range(2)],
        'local_ces': [w26.LocalCEHead(dim, vocab = vocab) for _ in range(2)],
        'ce_ups': [w26.CausalStridedUpsample(dim) for _ in range(2)],
        'aligns': [AlignHead(dim) for _ in range(2)],
    }


def dual_res_byte_view(model: w26.HNetModel, c: mx.array, ce_up: Any, byte_h_sg: mx.array, seq_len: int) -> mx.array:
    """Byte-resolution view of a latent stage output: detached byte skip + causal upsample."""

    return byte_h_sg + ce_up(c, seq_len)


def apply_dual_stage_params(model: w26.HNetModel, s: int, st: dict[str, Any]) -> None:
    if s == 0:
        model.embed.update(st['embed'])
        model.byte_enc.update(st['byte_enc'])
        model.down.update(st['down'])
    for offset, blk_p in enumerate(st['blocks']):
        model.core_blocks[s * 2 + offset].update(blk_p)
    if s == 2:
        model.up.update(st['up'])
        model.byte_dec.update(st['byte_dec'])
        model.decoder.update(st['decoder'])


def dual_res_stage_loss(
    model: w26.HNetModel,
    s: int,
    aux: dict[str, list[Any]],
    ctx: dict[str, Any],
    hp: UnequalHNetHyperparams,
) -> mx.array:
    """Stage-`s` local objective of `hnet_dual_res_bridge_k3` using the modules' CURRENT params.

    Stage 0 owns embed/byte_enc/down + core blocks 0-1; stage 1 owns core blocks 2-3; stage 2
    owns core blocks 4-5 + up/byte_dec/decoder and trains with the true byte CE.  Stages 0/1
    optimize: latent diffusion bridge (T/2 space) + byte-resolution local CE + detached
    byte-boundary alignment of `proj(byte_h_sg + up_s(c_s))` to the standardized, detached final
    merged byte representation.  All cross-stage tensors in `ctx` are `stop_gradient`.
    """

    in_ids, tgt_ids, weights = ctx['in_ids'], ctx['tgt_ids'], ctx['weights']
    seq_len = int(in_ids.shape[1])
    cm_t, d_t, nd_t = ctx['grid_t']
    cm_c, d_c, nd_c = ctx['grid_c']
    byte_h_sg = ctx['byte_h_sg']

    if s == 0:
        enc_l = model.embed(in_ids)
        bh_l = w26._forward_block_batched(model.byte_enc, enc_l, enc_l, cm_t, d_t, nd_t)
        c = model.down(bh_l)
        c_enc_l = c
    else:
        c = ctx['h_sg'][s - 1]
        c_enc_l = ctx['c0_sg']

    for offset in range(2):
        blk = model.core_blocks[s * 2 + offset]
        c = w26._forward_block_batched(blk, c, c_enc_l, cm_c, d_c, nd_c)

    if s == 2:
        merged = byte_h_sg + model.up(c, seq_len)
        out_h = w26._forward_block_batched(model.byte_dec, merged, merged, cm_t, d_t, nd_t)
        return w26._weighted_ce(model.decoder(out_h), tgt_ids, weights)

    b_loss, _ = w26._diffusion_bridge_loss_and_mse(
        aux['bridges'][s], c, ctx['h_sg'][s + 1], ctx['chunk_weights'], ctx['tau'], ctx['eps']
    )
    total = hp.diff_bridge_weight * b_loss
    up_h = dual_res_byte_view(model, c, aux['ce_ups'][s], byte_h_sg, seq_len)
    if hp.dual_local_ce_weight > 0.0:
        total = total + hp.dual_local_ce_weight * w26._weighted_ce(aux['local_ces'][s](up_h), tgt_ids, weights)
    if hp.dual_align_weight > 0.0:
        validation.require(
            hp.dual_align_target in ('merged', 'byte', 'readout'),
            f'unknown dual_align_target {hp.dual_align_target!r}',
        )
        if hp.dual_align_target == 'readout':
            shadow = aux['shadow'][0]  # frozen stop-gradient copy of up/byte_dec/decoder (never in the grad tree)
            mrg = byte_h_sg + shadow.up(c, seq_len)
            out_s = w26._forward_block_batched(shadow.byte_dec, mrg, mrg, cm_t, d_t, nd_t)
            align = w26._weighted_ce(shadow.decoder(out_s), tgt_ids, weights)
        elif hp.dual_align_target == 'byte':
            latent_only = aux['ce_ups'][s](c, seq_len)
            align = alignment_loss(aux['aligns'][s](latent_only), byte_h_sg, weights)
        else:
            align = alignment_loss(aux['aligns'][s](up_h), ctx['merged_sg'], weights)
        total = total + hp.dual_align_weight * align
    return total


def _run_hnet_dual_res_k3(
    model: w26.HNetModel,
    batches: Sequence[Sequence[Any]],
    hp: UnequalHNetHyperparams,
    seed: int,
) -> dict[str, Any]:
    dim = model.dim
    lr_fn = w26._make_lr_schedule(hp)
    stage_opts = [opt.AdamW(learning_rate = lr_fn) for _ in range(3)]
    aux = make_dual_res_aux(dim, model.vocab)
    if hp.dual_align_target == 'readout':
        aux['shadow'] = [w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = model.vocab)]
    aux_keys = ('bridge', 'local_ce', 'ce_up', 'align')
    aux_lists = (aux['bridges'], aux['local_ces'], aux['ce_ups'], aux['aligns'])

    mx.random.seed(seed + 40019)

    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[], []]
    max_bsz, max_seq_len = _batch_extents(batches)

    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        tc = (seq_len + 1) // 2

        if 'shadow' in aux:
            aux['shadow'][0].update(model.parameters())  # constants for this step's stage losses
        fwd = model.forward_stages(in_ids, detach_boundaries = True)
        h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
        byte_h_sg = mx.stop_gradient(fwd['byte_h'])
        c0_sg = mx.stop_gradient(fwd['c0'])
        merged_sg = byte_h_sg + mx.stop_gradient(model.up(h_sg[2], seq_len))
        mx.eval(byte_h_sg, c0_sg, merged_sg, *h_sg)

        if seq_len % 2 == 1:
            w_pad = mx.concatenate([weights, mx.zeros((bsz, 1), dtype = weights.dtype)], axis = 1)
        else:
            w_pad = weights
        chunk_weights = mx.maximum(w_pad[:, 0::2], w_pad[:, 1::2])

        base_ctx: dict[str, Any] = {
            'in_ids': in_ids,
            'tgt_ids': tgt_ids,
            'weights': weights,
            'chunk_weights': chunk_weights,
            'grid_t': w26._causal_grid(seq_len, byte_h_sg.dtype),
            'grid_c': w26._causal_grid(tc, byte_h_sg.dtype),
            'byte_h_sg': byte_h_sg,
            'c0_sg': c0_sg,
            'h_sg': h_sg,
            'merged_sg': merged_sg,
        }

        params = model.trainable_parameters()
        stage_dicts = [
            {'embed': params['embed'], 'byte_enc': params['byte_enc'], 'down': params['down'],
             'blocks': params['core_blocks'][0:2]},
            {'blocks': params['core_blocks'][2:4]},
            {'blocks': params['core_blocks'][4:6], 'up': params['up'], 'byte_dec': params['byte_dec'],
             'decoder': params['decoder']},
        ]

        new_stage_dicts: list[dict[str, Any]] = []
        step_grad_sq_mx = mx.array(0.0, dtype = mx.float32)
        step_raw_mses: list[tuple[int, mx.array]] = []
        last_loss_mx = mx.array(0.0, dtype = mx.float32)

        for s in range(3):
            tau_s = mx.random.uniform(hp.diff_noise_min, hp.diff_noise_max, shape = (bsz,)) if s < 2 else None
            eps_s = mx.random.normal((bsz, tc, dim)) if s < 2 else None
            ctx = dict(base_ctx)
            ctx['tau'] = tau_s
            ctx['eps'] = eps_s

            aux_p: dict[str, Any] = {}
            if s < 2:
                for key, lst in zip(aux_keys, aux_lists):
                    aux_p[key] = lst[s].trainable_parameters()
            bundle = {'stage': stage_dicts[s], 'aux': aux_p}

            def _loss(b_in: dict[str, Any], _s: int = s, _ctx: dict[str, Any] = ctx) -> mx.array:
                apply_dual_stage_params(model, _s, b_in['stage'])
                if _s < 2:
                    for key, lst in zip(aux_keys, aux_lists):
                        lst[_s].update(b_in['aux'][key])
                return dual_res_stage_loss(model, _s, aux, _ctx, hp)

            loss_s, grads_s = mx.value_and_grad(_loss)(bundle)
            step_grad_sq_mx = step_grad_sq_mx + w26._grad_sq_norm_mx(grads_s['stage'])

            if s < 2 and step_idx >= tail_start:
                assert tau_s is not None and eps_s is not None
                _, raw_mse = w26._diffusion_bridge_loss_and_mse(
                    aux['bridges'][s], h_sg[s], h_sg[s + 1], chunk_weights, tau_s, eps_s
                )
                step_raw_mses.append((s, raw_mse))

            clipped_s = i48._clip_grads(grads_s, hp.grad_clip)
            upd = stage_opts[s].apply_gradients(clipped_s, bundle)
            new_stage_dicts.append(upd['stage'])
            if s < 2:
                for key, lst in zip(aux_keys, aux_lists):
                    lst[s].update(upd['aux'][key])
            else:
                last_loss_mx = loss_s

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
        eval_items: list[Any] = [
            step_grad_sq_mx,
            last_loss_mx,
            *[m for _, m in step_raw_mses],
            model.trainable_parameters(),
            *[o.state for o in stage_opts],
        ]
        for lst in aux_lists:
            eval_items.extend(m.trainable_parameters() for m in lst)
        mx.eval(*eval_items)

        grad_norms.append(math.sqrt(max(float(step_grad_sq_mx.item()), 0.0)))
        last_loss = float(last_loss_mx.item())
        for s_idx, m_val in step_raw_mses:
            boundary_mse_hist[s_idx].append(float(m_val.item()))
        total_tokens += toks

    elapsed = max(time.perf_counter() - t0, 1e-9)
    grad_var, grad_cv = w26._variance_and_cv(grad_norms)
    per_boundary = [sum(h) / max(len(h), 1) for h in boundary_mse_hist]
    tc_max = (max_seq_len + 1) // 2
    return {
        'train_tokens': total_tokens,
        'train_updates': len(batches),
        'train_sec': elapsed,
        'train_tokens_per_sec': float(total_tokens) / elapsed,
        'final_loss': last_loss,
        'bridge_mse': sum(per_boundary) / 2.0,
        'bridge_mse_per_boundary': per_boundary,
        'grad_norm_var': grad_var,
        'grad_norm_cv': grad_cv,
        # W26-convention proxy (same formula as hnet_latent_bridge_k3) kept for comparability
        'act_mem_proxy_bytes': int((max_seq_len + 3 * tc_max) * max_bsz * dim * 4),
        'peak_rss_mb': w26._peak_rss_mb(),
    }


def hnet_aux_param_counts(dim: int, vocab: int = 257) -> dict[str, int]:
    """Training-only auxiliary parameters per mode (all discarded at inference)."""

    def n(mods: Sequence[nn.Module]) -> int:
        return sum(w26._count_trainable_params(m) for m in mods)

    bridges = [w26.DiffusionBridgeHead(dim) for _ in range(2)]
    ces = [w26.LocalCEHead(dim, vocab = vocab) for _ in range(2)]
    ups = [w26.CausalStridedUpsample(dim) for _ in range(2)]
    aligns = [AlignHead(dim) for _ in range(2)]
    return {
        'hnet_e2e': 0,
        'hnet_env_adapter_k3': n(bridges) + n(ces),
        'hnet_latent_bridge_k3': n(bridges) + n(ces) + n(ups),
        'hnet_dual_res_bridge_k3': n(bridges) + n(ces) + n(ups) + n(aligns),
    }


def build_unequal_hnet_configs(hp: w26.KScalingHNetHyperparams | None = None) -> dict[str, dict[str, Any]]:
    """W26 configs for the 3 original modes; the dual-res mode shares the latent-bridge model exactly."""

    hp = hp if hp is not None else UnequalHNetHyperparams()
    cfgs = dict(w26.build_hnet_configs(hp))
    lat = cfgs['hnet_latent_bridge_k3']
    cfgs['hnet_dual_res_bridge_k3'] = {'mode': 'hnet_dual_res_bridge_k3', 'dim': lat['dim'], 'params': lat['params']}
    counts = [int(c['params']) for c in cfgs.values()]
    spread = (max(counts) - min(counts)) / float(min(counts))
    validation.require(
        spread <= hp.max_param_spread,
        f'H-Net parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}',
    )
    return {m: cfgs[m] for m in U_HNET_MODE_ORDER}


def run_unequal_hnet_cell(
    mode: str,
    hnet_cfg: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: UnequalHNetHyperparams,
) -> dict[str, Any]:
    validation.require(mode in U_HNET_MODE_ORDER, f'unknown hnet mode {mode!r}')
    batches = datasets['phase1_batches']
    max_bsz, max_len = _batch_extents(batches)
    dim = int(hnet_cfg['dim'])

    if mode in W26_HNET_MODES:
        res = w26.run_hnet_cell(mode, hnet_cfg, seed, datasets, hp)  # type: ignore[arg-type]
    else:
        mx.random.seed(seed)
        model = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
        n_params = w26._count_trainable_params(model)
        stats = _run_hnet_dual_res_k3(model, batches, hp, seed)
        t_eval = time.perf_counter()
        prose_bpb = w26._evaluate_batched_prose_bpb(model.forward_logits, datasets['eval_prose'])
        assoc_res = w26._evaluate_batched_assoc(model.forward_logits, datasets['eval_assoc'])
        multihop_res = w26._evaluate_batched_multihop(model.forward_logits, datasets['eval_multihop'])
        eval_sec = max(time.perf_counter() - t_eval, 1e-9)
        res = {
            'part': 'hnet',
            'mode': mode,
            'k': 3,
            'seed': seed,
            'dim': dim,
            'params': n_params,
            'prose_bpb': float(prose_bpb),
            'assoc_recall_choice': float(assoc_res['choice_acc']),
            'multihop_recall_choice': float(multihop_res['choice_acc']),
            'multihop_bridge_acc': float(multihop_res['hop1_acc']),
            'live_recall_choice': float(0.5 * (assoc_res['choice_acc'] + multihop_res['choice_acc'])),
            'eval_sec': eval_sec,
            **stats,
        }

    mem = hnet_stage_mem_bytes(mode, max_bsz, max_len, dim, local_ce = hp.diff_local_ce_weight > 0.0)
    res['stage_mem_bytes'] = mem
    res['stage_mem_peak_bytes'] = int(max(mem))
    res['aux_params'] = hnet_aux_param_counts(dim)[mode]
    return res


# ---------------------------------------------------------------------------
# Orchestration & statistics
# ---------------------------------------------------------------------------

def _run_seed_worker(args: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    seed, k_configs, hnet_configs, hp, arches, regimes, hnet_modes, verbose = args
    datasets = w26.build_datasets(seed, hp)
    k_runs: list[dict[str, Any]] = []
    for arch in arches:
        for regime in regimes:
            k_runs.append(run_unequal_cell(arch, regime, k_configs[arch], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 1 arch={arch} ({len(regimes)} regimes)', flush = True)
    hnet_runs: list[dict[str, Any]] = []
    for mode in hnet_modes:
        hnet_runs.append(run_unequal_hnet_cell(mode, hnet_configs[mode], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 2 {mode}', flush = True)
    return {'k_runs': k_runs, 'hnet_runs': hnet_runs}


K_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ('diff_k3_123', 'diff_k3_222'),
    ('diff_k3_132', 'diff_k3_222'),
    ('diff_k3_321', 'diff_k3_222'),
    ('diff_k3_123', 'diff_k3_132'),
    ('diff_k3_222', 'e2e_k1'),
    ('diff_k3_123', 'e2e_k1'),
    ('diff_k3_132', 'e2e_k1'),
    ('diff_k3_321', 'e2e_k1'),
)

HNET_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ('hnet_dual_res_bridge_k3', 'hnet_latent_bridge_k3'),
    ('hnet_dual_res_bridge_k3', 'hnet_env_adapter_k3'),
    ('hnet_dual_res_bridge_k3', 'hnet_e2e'),
    ('hnet_env_adapter_k3', 'hnet_e2e'),
    ('hnet_latent_bridge_k3', 'hnet_e2e'),
    ('hnet_latent_bridge_k3', 'hnet_env_adapter_k3'),
)

HOLM_METRICS: tuple[str, ...] = (
    'prose_bpb',
    'live_recall_choice',
    'bridge_mse',
    'grad_norm_var',
    'train_tokens_per_sec',
)


def _holm_family(
    rows_src: Sequence[dict[str, Any]],
    key: str,
    pairs: Sequence[tuple[str, str]],
    metric: str,
    seeds: Sequence[int],
    extra_filter: Any = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a_name, b_name in pairs:
        a_map = {r['seed']: float(r[metric]) for r in rows_src if r[key] == a_name and (extra_filter is None or extra_filter(r))}
        b_map = {r['seed']: float(r[metric]) for r in rows_src if r[key] == b_name and (extra_filter is None or extra_filter(r))}
        common = [s for s in seeds if s in a_map and s in b_map]
        if len(common) < 2:
            continue
        stat = i48.paired_t_summary([a_map[s] for s in common], [b_map[s] for s in common])
        stat['comparison'] = f'{a_name} - {b_name}'
        out.append(stat)
    return i48.holm_bonferroni(out) if out else out


def summarize_unequal_benchmark(
    k_runs: Sequence[dict[str, Any]],
    hnet_runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    base_metrics = (
        'prose_bpb', 'live_recall_choice', 'assoc_recall_choice', 'multihop_recall_choice',
        'multihop_bridge_acc', 'bridge_mse', 'grad_norm_var', 'grad_norm_cv',
        'act_mem_proxy_bytes', 'peak_rss_mb', 'train_tokens_per_sec',
    )
    k_agg: dict[str, dict[str, Any]] = {}
    for arch in U_ARCH_ORDER:
        arch_rows = [r for r in k_runs if r['arch'] == arch]
        if not arch_rows:
            continue
        k_agg[arch] = {}
        for regime in U_REGIME_ORDER:
            rows = [r for r in arch_rows if r['regime'] == regime]
            if not rows:
                continue
            entry: dict[str, Any] = {
                'k': rows[0]['k'], 'partition': rows[0]['partition'], 'dim': rows[0]['dim'],
                'params': rows[0]['params'], 'n': len(rows),
                'stage_mem_bytes': rows[0]['stage_mem_bytes'],
                'hetero_fit_index': {
                    name: hetero_fit_index(tuple(rows[0]['partition']), v)
                    for name, v in HETERO_VRAM_PROFILES.items()
                    if len(v) == len(rows[0]['partition'])
                },
            }
            for m in base_metrics:
                entry[m] = w26._mean_sd([float(r[m]) for r in rows])
            k_agg[arch][regime] = entry

    k_holm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arch in U_ARCH_ORDER:
        if arch not in k_agg:
            continue
        k_holm[arch] = {}
        for metric in HOLM_METRICS:
            fam = _holm_family(k_runs, 'regime', K_CONTRAST_PAIRS, metric, seeds, lambda r, a = arch: r['arch'] == a)
            if fam:
                k_holm[arch][metric] = fam

    hnet_agg: dict[str, Any] = {}
    for mode in U_HNET_MODE_ORDER:
        rows = [r for r in hnet_runs if r['mode'] == mode]
        if not rows:
            continue
        entry = {
            'k': rows[0]['k'], 'dim': rows[0]['dim'], 'params': rows[0]['params'],
            'aux_params': rows[0]['aux_params'], 'n': len(rows),
            'stage_mem_bytes': rows[0]['stage_mem_bytes'],
        }
        for m in base_metrics + ('stage_mem_peak_bytes',):
            entry[m] = w26._mean_sd([float(r[m]) for r in rows])
        hnet_agg[mode] = entry

    hnet_holm: dict[str, list[dict[str, Any]]] = {}
    for metric in HOLM_METRICS:
        fam = _holm_family(hnet_runs, 'mode', HNET_CONTRAST_PAIRS, metric, seeds)
        if fam:
            hnet_holm[metric] = fam

    gap: dict[str, Any] = {}
    by = {m: {r['seed']: float(r['prose_bpb']) for r in hnet_runs if r['mode'] == m} for m in U_HNET_MODE_ORDER}
    if all(by[m] for m in ('hnet_dual_res_bridge_k3', 'hnet_latent_bridge_k3', 'hnet_env_adapter_k3')):
        common = [s for s in seeds if all(s in by[m] for m in ('hnet_dual_res_bridge_k3', 'hnet_latent_bridge_k3', 'hnet_env_adapter_k3'))]
        lat = sum(by['hnet_latent_bridge_k3'][s] for s in common) / len(common)
        env = sum(by['hnet_env_adapter_k3'][s] for s in common) / len(common)
        dual = sum(by['hnet_dual_res_bridge_k3'][s] for s in common) / len(common)
        denom = lat - env
        gap = {
            'latent_minus_env_bpb': lat - env,
            'latent_minus_dual_bpb': lat - dual,
            'gap_closure_fraction': (lat - dual) / denom if abs(denom) > 1e-9 else None,
        }

    return {
        'k_scaling_aggregate': k_agg,
        'k_scaling_holm': k_holm,
        'hnet_aggregate': hnet_agg,
        'hnet_holm': hnet_holm,
        'hnet_gap_closure': gap,
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: UnequalHNetHyperparams | None = None,
    out_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    workers: int = 1,
    arches: Sequence[str] = U_ARCH_ORDER,
    regimes: Sequence[str] = U_REGIME_ORDER,
    hnet_modes: Sequence[str] = U_HNET_MODE_ORDER,
    verbose: bool = False,
) -> dict[str, Any]:
    hp = hp if hp is not None else UnequalHNetHyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked = verify_seed_split(seeds, mode)
    if mode == 'held_out':
        acquire_heldout_lock(lock_path)

    k_configs = build_unequal_stack_configs(hp)
    hnet_configs = build_unequal_hnet_configs(hp)
    arches_t, regimes_t, modes_t = tuple(arches), tuple(regimes), tuple(hnet_modes)
    for a in arches_t:
        validation.require(a in k_configs, f'unknown arch {a!r}')
    for r in regimes_t:
        validation.require(r in U_PARTITIONS, f'unknown regime {r!r}')
    for m in modes_t:
        validation.require(m in hnet_configs, f'unknown hnet mode {m!r}')

    t0 = time.perf_counter()
    tasks = [(seed, k_configs, hnet_configs, hp, arches_t, regimes_t, modes_t, verbose) for seed in checked]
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
    summary = summarize_unequal_benchmark(k_runs, hnet_runs, checked)
    payload: dict[str, Any] = {
        'mode': mode,
        'seeds': list(checked),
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
        'hnet_aux_params': {m: hnet_aux_param_counts(int(c['dim']))[m] for m, c in hnet_configs.items()},
        'partitions': {k: list(v) for k, v in U_PARTITIONS.items()},
        'hetero_vram_profiles_hypothetical': {k: list(v) for k, v in HETERO_VRAM_PROFILES.items()},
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
