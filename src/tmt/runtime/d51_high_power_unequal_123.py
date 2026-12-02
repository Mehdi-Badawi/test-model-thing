"""Wave 28 `D#51`: high-power unequal `[1,2,3]` resolution and compressed byte-boundary H-Net.

Builds on the frozen Wave 27 module (`tmt.runtime.d51_unequal_blocks_hnet`) and the frozen
Wave 26 module. Neither file is modified.

* Part 1: `n = 10` paired comparison of `e2e_k1 [6]`, `diff_k3_222 [2,2,2]`,
  `diff_k3_123 [1,2,3]`, and `diff_k3_132 [1,3,2]` (heavy-front `[3,2,1]` is not re-run).
  `gdn` is included only when `HP_ARCH_ORDER` contains it, which is set after the dev
  timing gate (`n = 10` wall comfortably inside ~30–40 min).
* Part 2: `hnet_bottleneck_env_k3`. The inference trunk is the latent H-Net at the same
  `dim` as `hnet_e2e`. Between stages a detached byte-resolution boundary is compressed
  with a parameter-free channel bottleneck (`dim -> dim/2`) and a rank-2 upsample owned
  by the *receiving* stage maps it back to `dim` and adds it to the latent trunk.
  Cross-stage tensors are `stop_gradient`, so cross-stage gradients are exactly `0`.

Memory: `stage_mem_bytes` / `stage_mem_peak_bytes` are an analytic full-inventory tensor
count (bytes), never `ru_maxrss`. `peak_rss_mb` is process RSS and is stored separately.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.hybrid import estimate_stack_params

DEV_SEEDS: tuple[int, ...] = w26.DEV_SEEDS
HELDOUT_SEEDS: tuple[int, ...] = (27201, 27212, 27223, 27234, 27245, 27256, 27267, 27278, 27289, 27300)
DEFAULT_HELDOUT_LOCK: Path = Path('runs/held_out_w28_d51_hp_unequal_123.lock')

# Dev timing gate kept `gdn`. A full dev seed (3 arches x 4 regimes + 4 H-Net modes,
# 120 updates, workers = 3) took 641s. Held-out `n = 10` at workers = 5 is two such
# waves, about 21 min, inside the 30–40 minute budget.
HP_ARCH_ORDER: tuple[str, ...] = ('tmt0', 'tmt0x5+swa', 'gdn')
HP_REGIME_ORDER: tuple[str, ...] = (
    'e2e_k1',
    'diff_k3_222',
    'diff_k3_123',
    'diff_k3_132',
)
HP_PARTITIONS: dict[str, tuple[int, ...]] = {name: w27.U_PARTITIONS[name] for name in HP_REGIME_ORDER}
HP_HNET_MODE_ORDER: tuple[str, ...] = (
    'hnet_e2e',
    'hnet_env_adapter_k3',
    'hnet_latent_bridge_k3',
    'hnet_bottleneck_env_k3',
)
W26_HNET_MODES: tuple[str, ...] = w26.HNET_MODE_ORDER
BOTTLENECK_RANK: int = 2
PRIOR_HELDOUT_SEEDS: frozenset[int] = frozenset(w26.HELDOUT_SEEDS) | frozenset(w27.HELDOUT_SEEDS)

# Part 1 family is the six contrasts among the four regimes (no heavy-front arm), so m = 6
# per architecture per metric. Part 2 family is the six pairwise contrasts among the four
# H-Net modes, so m = 6 per metric.
K_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ('diff_k3_123', 'diff_k3_222'),
    ('diff_k3_132', 'diff_k3_222'),
    ('diff_k3_123', 'diff_k3_132'),
    ('diff_k3_222', 'e2e_k1'),
    ('diff_k3_123', 'e2e_k1'),
    ('diff_k3_132', 'e2e_k1'),
)
HNET_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ('hnet_bottleneck_env_k3', 'hnet_latent_bridge_k3'),
    ('hnet_bottleneck_env_k3', 'hnet_env_adapter_k3'),
    ('hnet_bottleneck_env_k3', 'hnet_e2e'),
    ('hnet_env_adapter_k3', 'hnet_e2e'),
    ('hnet_latent_bridge_k3', 'hnet_e2e'),
    ('hnet_latent_bridge_k3', 'hnet_env_adapter_k3'),
)
HOLM_METRICS: tuple[str, ...] = w27.HOLM_METRICS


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
    validation.require(PRIOR_HELDOUT_SEEDS.isdisjoint(held_set), 'W28 held-out seeds overlap a prior wave')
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


def project_heldout_wall_sec(per_seed_sec: float, n_seeds: int = 10, workers: int = 5) -> float:
    """Wall-clock projection assuming seeds run independently and workers stay saturated."""

    validation.require(per_seed_sec > 0.0 and n_seeds > 0 and workers > 0, 'bad timing projection inputs')
    return math.ceil(n_seeds / workers) * float(per_seed_sec)


# ---------------------------------------------------------------------------
# Analytic memory (full inventory). Not RSS.
# ---------------------------------------------------------------------------

def bottleneck_up_param_count(dim: int, rank: int = BOTTLENECK_RANK) -> int:
    half = dim // 2
    validation.require(dim % 2 == 0 and half > 0 and rank > 0, f'bad bottleneck shape dim={dim} rank={rank}')
    return half * rank + rank * dim


def hnet_bottleneck_stage_mem_bytes(
    bsz: int,
    seq_len: int,
    dim: int,
    *,
    local_ce: bool = True,
) -> list[int]:
    """Full-inventory per-stage bytes for `hnet_bottleneck_env_k3`.

    Starts from the Wave 27 latent-bridge inventory. Two groups are added, and a stage
    that both emits and receives a boundary counts the max of the two groups rather
    than their sum, because the emit happens in the detached snapshot and the receive
    happens in that stage's backward, sequentially:

    * emit: byte-resolution boundary view (`T` at width `D`) plus the detached
      compressed boundary (`T` at width `D/2`);
    * receive: that compressed boundary, the rank-2 upsample back to `D` (`T`), and
      the pooled add onto the latent trunk (`T_c` at width `D`).

    Stage 0 only emits. Stage 2 only receives. Stage 1 does both, so its extra is
    `max(emit, receive)`. `T_c = ceil(T/2)`. Vocab-wide logits are excluded. The
    `D/2` term is `B * T * (D/2) * 4` and is not `ru_maxrss`.
    """

    validation.require(bsz > 0 and seq_len > 0 and dim % 2 == 0 and dim > 0, 'bad memory extents')
    t = seq_len
    tc = (seq_len + 1) // 2
    full = bsz * dim * 4
    half = bsz * (dim // 2) * 4
    ce = full * t if local_ce else 0
    # Latent inventory expressed in bytes (same lengths as w27.hnet_stage_mem_bytes).
    latent = [
        full * t + full * (2 * tc) + full * tc + ce,
        full * (2 * tc) + full * tc + ce,
        full * (2 * tc) + full * (2 * t),
    ]
    emit = full * t + half * t
    receive = half * t + full * t + full * tc
    extra = [emit, max(emit, receive), receive]
    return [int(a + b) for a, b in zip(latent, extra)]


# ---------------------------------------------------------------------------
# Compressed byte-resolution boundary
# ---------------------------------------------------------------------------

def compress_channels(x: mx.array) -> mx.array:
    """Parameter-free causal channel bottleneck `(B, T, D) -> (B, T, D/2)`.

    Output channel `i` is the mean of input channels `i` and `i + D/2` at the same
    time index, so position `t` depends only on position `t`.
    """

    dim = int(x.shape[-1])
    validation.require(dim % 2 == 0 and dim > 0, f'bottleneck dim must be positive and even, got {dim}')
    half = dim // 2
    return 0.5 * (x[..., :half] + x[..., half:])


def param_free_byte_upsample(u: mx.array, target_len: int) -> mx.array:
    """Causal parameter-free dechunk `(B, T_c, D) -> (B, T, D)`.

    Even token `2c` reads chunk `c - 1` (zeros at `c = 0`). Odd token `2c + 1` reads
    chunk `c`. Same future-token rule as `CausalStridedUpsample`, with no parameters.
    """

    bsz, tc, dim = int(u.shape[0]), int(u.shape[1]), int(u.shape[2])
    zero_first = mx.zeros((bsz, 1, dim), dtype = u.dtype)
    prev = mx.concatenate([zero_first, u[:, :-1, :]], axis = 1)
    stacked = mx.stack([prev, u], axis = 2).reshape((bsz, tc * 2, dim))
    return stacked[:, :target_len, :]


def chunk_mean(x: mx.array) -> mx.array:
    """Causal pair mean `(B, T, D) -> (B, ceil(T/2), D)`. Chunk `c` sees tokens `2c` and `2c+1` only."""

    bsz, seq_len, dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if seq_len % 2 == 1:
        x_pad = mx.concatenate([x, mx.zeros((bsz, 1, dim), dtype = x.dtype)], axis = 1)
    else:
        x_pad = x
    return 0.5 * (x_pad[:, 0::2, :] + x_pad[:, 1::2, :])


def compressed_byte_boundary(byte_h: mx.array, latent: mx.array, seq_len: int) -> mx.array:
    """Detached-ready boundary: byte skip + causal upsample, then `dim -> dim/2`."""

    view = byte_h + param_free_byte_upsample(latent, seq_len)
    return compress_channels(view)


class BottleneckUp(nn.Module):
    """Rank-2 pointwise upsample `(B, T, D/2) -> (B, T, D)`. Last linear is zero-initialized.

    Zero-init makes the injection start at exact `0`, so a fresh bundle matches the latent
    trunk forward. The rank stays at 2 so the added parameters fit the `<= 3%` spread.
    """

    def __init__(self, dim: int, rank: int = BOTTLENECK_RANK) -> None:
        super().__init__()
        half = dim // 2
        validation.require(dim % 2 == 0 and half > 0 and rank > 0, f'bad BottleneckUp dim={dim} rank={rank}')
        self.dim = dim
        self.rank = rank
        self.in_proj = nn.Linear(half, rank, bias = False)
        self.out_proj = nn.Linear(rank, dim, bias = False)
        self.act = nn.SiLU()
        self.out_proj.weight = mx.zeros_like(self.out_proj.weight)

    def __call__(self, z: mx.array) -> mx.array:
        return self.out_proj(self.act(self.in_proj(z)))


class BottleneckEnvBundle(nn.Module):
    """Latent H-Net trunk plus two receiving-stage boundary upsamples."""

    def __init__(self, dim: int, hp: w26.KScalingHNetHyperparams, vocab: int = 257) -> None:
        super().__init__()
        validation.require(dim % 2 == 0, f'hnet_bottleneck_env_k3 requires even dim, got {dim}')
        self.dim = dim
        self.vocab = vocab
        self.trunk = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = vocab)
        self.ups = [BottleneckUp(dim) for _ in range(2)]

    def forward_stages(self, token_ids: mx.array, *, detach_boundaries: bool = False) -> dict[str, Any]:
        model = self.trunk
        seq_len = int(token_ids.shape[1])
        enc = model.embed(token_ids)
        cm_t, d_t, nd_t = w26._causal_grid(seq_len, enc.dtype)
        byte_h = w26._forward_block_batched(model.byte_enc, enc, enc, cm_t, d_t, nd_t)
        c0 = model.down(byte_h)
        tc = int(c0.shape[1])
        cm_c, d_c, nd_c = w26._causal_grid(tc, c0.dtype)

        c = c0
        boundaries: list[mx.array] = []
        stage_outputs: list[mx.array] = []
        for s in range(3):
            if s > 0 and detach_boundaries:
                c = mx.stop_gradient(c)
                c_enc = mx.stop_gradient(c0)
            else:
                c_enc = c0
            if s > 0:
                z_in = boundaries[s - 1]
                c = c + chunk_mean(self.ups[s - 1](z_in))
            for blk in model.core_blocks[s * 2:(s + 1) * 2]:
                c = w26._forward_block_batched(blk, c, c_enc, cm_c, d_c, nd_c)
            stage_outputs.append(c)
            if s < 2:
                src_byte = mx.stop_gradient(byte_h) if detach_boundaries else byte_h
                src_c = mx.stop_gradient(c) if detach_boundaries else c
                z = compressed_byte_boundary(src_byte, src_c, seq_len)
                if detach_boundaries:
                    z = mx.stop_gradient(z)
                boundaries.append(z)

        byte_skip = mx.stop_gradient(byte_h) if detach_boundaries else byte_h
        merged = byte_skip + model.up(stage_outputs[-1], seq_len)
        out_h = w26._forward_block_batched(model.byte_dec, merged, merged, cm_t, d_t, nd_t)
        logits = model.decoder(out_h)
        return {
            'byte_h': byte_h,
            'c0': c0,
            'stage_outputs': stage_outputs,
            'boundaries': boundaries,
            'logits': logits,
        }

    def forward_logits(self, token_ids: mx.array) -> mx.array:
        return self.forward_stages(token_ids, detach_boundaries = False)['logits']


def make_bottleneck_aux(dim: int, vocab: int) -> dict[str, list[Any]]:
    return {
        'bridges': [w26.DiffusionBridgeHead(dim) for _ in range(2)],
        'local_ces': [w26.LocalCEHead(dim, vocab = vocab) for _ in range(2)],
        'ce_ups': [w26.CausalStridedUpsample(dim) for _ in range(2)],
    }


def apply_bottleneck_stage(
    bundle: BottleneckEnvBundle,
    s: int,
    st: dict[str, Any],
    aux: dict[str, list[Any]] | None = None,
    aux_p: dict[str, Any] | None = None,
) -> None:
    model = bundle.trunk
    if s == 0:
        model.embed.update(st['embed'])
        model.byte_enc.update(st['byte_enc'])
        model.down.update(st['down'])
    for offset, blk_p in enumerate(st['blocks']):
        model.core_blocks[s * 2 + offset].update(blk_p)
    if s > 0:
        bundle.ups[s - 1].update(st['boundary_up'])
    if s == 2:
        model.up.update(st['up'])
        model.byte_dec.update(st['byte_dec'])
        model.decoder.update(st['decoder'])
    if aux is not None and aux_p:
        aux['bridges'][s].update(aux_p['bridge'])
        if 'local_ce' in aux_p:
            aux['local_ces'][s].update(aux_p['local_ce'])
            aux['ce_ups'][s].update(aux_p['ce_up'])


def bottleneck_stage_loss(
    bundle: BottleneckEnvBundle,
    s: int,
    aux: dict[str, list[Any]],
    ctx: dict[str, Any],
    hp: w26.KScalingHNetHyperparams,
) -> mx.array:
    """Stage-`s` objective. Inputs from other stages in `ctx` must already be `stop_gradient`.

    Stage 0 owns embed / byte encoder / downsample and core blocks 0–1.
    Stage 1 owns the first boundary upsample and core blocks 2–3.
    Stage 2 owns the second boundary upsample, core blocks 4–5, and the byte decoder.
    The compressed boundary consumed by stages 1 and 2 is stop-gradient, so no gradient
    enters the sending stage.
    """

    model = bundle.trunk
    in_ids, tgt_ids, weights = ctx['in_ids'], ctx['tgt_ids'], ctx['weights']
    seq_len = int(in_ids.shape[1])
    cm_t, d_t, nd_t = ctx['grid_t']
    cm_c, d_c, nd_c = ctx['grid_c']
    byte_h_sg = ctx['byte_h_sg']

    if s == 0:
        enc_l = model.embed(in_ids)
        bh_l = w26._forward_block_batched(model.byte_enc, enc_l, enc_l, cm_t, d_t, nd_t)
        c = model.down(bh_l)
        c_enc = c
    else:
        z = mx.stop_gradient(ctx['z_sg'][s - 1])
        expanded = bundle.ups[s - 1](z)
        c = ctx['h_sg'][s - 1] + chunk_mean(expanded)
        c_enc = ctx['c0_sg']

    for offset in range(2):
        blk = model.core_blocks[s * 2 + offset]
        c = w26._forward_block_batched(blk, c, c_enc, cm_c, d_c, nd_c)

    if s == 2:
        merged = byte_h_sg + model.up(c, seq_len)
        out_h = w26._forward_block_batched(model.byte_dec, merged, merged, cm_t, d_t, nd_t)
        return w26._weighted_ce(model.decoder(out_h), tgt_ids, weights)

    b_loss, _ = w26._diffusion_bridge_loss_and_mse(
        aux['bridges'][s], c, ctx['h_sg'][s + 1], ctx['chunk_weights'], ctx['tau'], ctx['eps'],
    )
    total = hp.diff_bridge_weight * b_loss
    if hp.diff_local_ce_weight > 0.0:
        up_h = byte_h_sg + aux['ce_ups'][s](c, seq_len)
        total = total + hp.diff_local_ce_weight * w26._weighted_ce(aux['local_ces'][s](up_h), tgt_ids, weights)
    return total


def _run_hnet_bottleneck_k3(
    bundle: BottleneckEnvBundle,
    batches: Sequence[Sequence[Any]],
    hp: w26.KScalingHNetHyperparams,
    seed: int,
) -> dict[str, Any]:
    dim = bundle.dim
    lr_fn = w26._make_lr_schedule(hp)
    stage_opts = [opt.AdamW(learning_rate = lr_fn) for _ in range(3)]
    aux = make_bottleneck_aux(dim, bundle.vocab)
    aux_keys = ('bridge', 'local_ce', 'ce_up')
    aux_lists = (aux['bridges'], aux['local_ces'], aux['ce_ups'])
    use_ce = hp.diff_local_ce_weight > 0.0

    mx.random.seed(seed + 51023)
    total_tokens = 0
    last_loss = 0.0
    grad_norms: list[float] = []
    boundary_mse_hist: list[list[float]] = [[], []]
    max_bsz, max_seq_len = w27._batch_extents(batches)
    tail_start = max(0, int(0.75 * len(batches)))
    t0 = time.perf_counter()

    for step_idx, batch in enumerate(batches):
        in_ids, tgt_ids, weights, toks = i48._pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        tc = (seq_len + 1) // 2
        fwd = bundle.forward_stages(in_ids, detach_boundaries = True)
        h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
        byte_h_sg = mx.stop_gradient(fwd['byte_h'])
        c0_sg = mx.stop_gradient(fwd['c0'])
        z_sg = [mx.stop_gradient(z) for z in fwd['boundaries']]
        mx.eval(byte_h_sg, c0_sg, *h_sg, *z_sg)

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
            'z_sg': z_sg,
        }

        params = bundle.trainable_parameters()
        trunk = params['trunk']
        ups = params['ups']
        stage_dicts: list[dict[str, Any]] = [
            {
                'embed': trunk['embed'],
                'byte_enc': trunk['byte_enc'],
                'down': trunk['down'],
                'blocks': trunk['core_blocks'][0:2],
            },
            {
                'blocks': trunk['core_blocks'][2:4],
                'boundary_up': ups[0],
            },
            {
                'blocks': trunk['core_blocks'][4:6],
                'boundary_up': ups[1],
                'up': trunk['up'],
                'byte_dec': trunk['byte_dec'],
                'decoder': trunk['decoder'],
            },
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
                aux_p['bridge'] = aux['bridges'][s].trainable_parameters()
                if use_ce:
                    aux_p['local_ce'] = aux['local_ces'][s].trainable_parameters()
                    aux_p['ce_up'] = aux['ce_ups'][s].trainable_parameters()
            bundle_in = {'stage': stage_dicts[s], 'aux': aux_p}

            def _loss(b_in: dict[str, Any], _s: int = s, _ctx: dict[str, Any] = ctx) -> mx.array:
                apply_bottleneck_stage(bundle, _s, b_in['stage'], aux if _s < 2 else None, b_in['aux'] if _s < 2 else None)
                return bottleneck_stage_loss(bundle, _s, aux, _ctx, hp)

            loss_s, grads_s = mx.value_and_grad(_loss)(bundle_in)
            step_grad_sq_mx = step_grad_sq_mx + w26._grad_sq_norm_mx(grads_s['stage'])
            if s < 2 and step_idx >= tail_start:
                assert tau_s is not None and eps_s is not None
                _, raw_mse = w26._diffusion_bridge_loss_and_mse(
                    aux['bridges'][s], h_sg[s], h_sg[s + 1], chunk_weights, tau_s, eps_s,
                )
                step_raw_mses.append((s, raw_mse))
            clipped = i48._clip_grads(grads_s, hp.grad_clip)
            upd = stage_opts[s].apply_gradients(clipped, bundle_in)
            new_stage_dicts.append(upd['stage'])
            if s < 2:
                aux['bridges'][s].update(upd['aux']['bridge'])
                if use_ce:
                    aux['local_ces'][s].update(upd['aux']['local_ce'])
                    aux['ce_ups'][s].update(upd['aux']['ce_up'])
            else:
                last_loss_mx = loss_s

        bundle.update({
            'trunk': {
                'embed': new_stage_dicts[0]['embed'],
                'byte_enc': new_stage_dicts[0]['byte_enc'],
                'down': new_stage_dicts[0]['down'],
                'up': new_stage_dicts[2]['up'],
                'core_blocks': list(new_stage_dicts[0]['blocks'])
                + list(new_stage_dicts[1]['blocks'])
                + list(new_stage_dicts[2]['blocks']),
                'byte_dec': new_stage_dicts[2]['byte_dec'],
                'decoder': new_stage_dicts[2]['decoder'],
            },
            'ups': [new_stage_dicts[1]['boundary_up'], new_stage_dicts[2]['boundary_up']],
        })
        eval_items: list[Any] = [
            step_grad_sq_mx,
            last_loss_mx,
            *[m for _, m in step_raw_mses],
            bundle.trainable_parameters(),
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
        # W26-convention latent proxy, kept so it is not confused with the full inventory.
        'act_mem_proxy_bytes': int((max_seq_len + 3 * tc_max) * max_bsz * dim * 4),
        'peak_rss_mb': w26._peak_rss_mb(),
    }


def hnet_aux_param_counts(dim: int, vocab: int = 257) -> dict[str, int]:
    """Training-only auxiliary parameters. Boundary upsamples are inference parameters, not aux."""

    base = w27.hnet_aux_param_counts(dim, vocab)
    return {
        'hnet_e2e': base['hnet_e2e'],
        'hnet_env_adapter_k3': base['hnet_env_adapter_k3'],
        'hnet_latent_bridge_k3': base['hnet_latent_bridge_k3'],
        'hnet_bottleneck_env_k3': base['hnet_latent_bridge_k3'],
    }


def build_hp_stack_configs(
    hp: w26.KScalingHNetHyperparams | None = None,
    arches: Sequence[str] = HP_ARCH_ORDER,
) -> dict[str, Any]:
    hp = hp if hp is not None else w26.KScalingHNetHyperparams()
    cfgs = w26.build_k_scaling_stack_configs(hp)
    out = {}
    for arch in arches:
        validation.require(arch in cfgs, f'unknown arch {arch!r}')
        out[arch] = cfgs[arch]
    return out


def build_hp_hnet_configs(hp: w26.KScalingHNetHyperparams | None = None) -> dict[str, dict[str, Any]]:
    hp = hp if hp is not None else w26.KScalingHNetHyperparams()
    cfgs = dict(w26.build_hnet_configs(hp))
    lat = cfgs['hnet_latent_bridge_k3']
    dim = int(lat['dim'])
    boundary_params = 2 * bottleneck_up_param_count(dim)
    cfgs['hnet_bottleneck_env_k3'] = {
        'mode': 'hnet_bottleneck_env_k3',
        'dim': dim,
        'params': int(lat['params']) + boundary_params,
        'boundary_params': boundary_params,
        'trunk_params': int(lat['params']),
    }
    counts = [int(cfgs[m]['params']) for m in HP_HNET_MODE_ORDER]
    spread = (max(counts) - min(counts)) / float(min(counts))
    validation.require(
        spread <= hp.max_param_spread,
        f'H-Net parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}',
    )
    return {m: cfgs[m] for m in HP_HNET_MODE_ORDER}


def run_hp_hnet_cell(
    mode: str,
    hnet_cfg: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: w26.KScalingHNetHyperparams,
) -> dict[str, Any]:
    validation.require(mode in HP_HNET_MODE_ORDER, f'unknown hnet mode {mode!r}')
    batches = datasets['phase1_batches']
    max_bsz, max_len = w27._batch_extents(batches)
    dim = int(hnet_cfg['dim'])
    if mode in W26_HNET_MODES:
        res = w26.run_hnet_cell(mode, hnet_cfg, seed, datasets, hp)  # type: ignore[arg-type]
        mem = w27.hnet_stage_mem_bytes(mode, max_bsz, max_len, dim, local_ce = hp.diff_local_ce_weight > 0.0)
        boundary_params = 0
    else:
        mx.random.seed(seed)
        bundle = BottleneckEnvBundle(dim, hp, vocab = 257)
        n_params = w26._count_trainable_params(bundle)
        stats = _run_hnet_bottleneck_k3(bundle, batches, hp, seed)
        t_eval = time.perf_counter()
        prose_bpb = w26._evaluate_batched_prose_bpb(bundle.forward_logits, datasets['eval_prose'])
        assoc_res = w26._evaluate_batched_assoc(bundle.forward_logits, datasets['eval_assoc'])
        multihop_res = w26._evaluate_batched_multihop(bundle.forward_logits, datasets['eval_multihop'])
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
        mem = hnet_bottleneck_stage_mem_bytes(max_bsz, max_len, dim, local_ce = hp.diff_local_ce_weight > 0.0)
        boundary_params = 2 * bottleneck_up_param_count(dim)
    res['stage_mem_bytes'] = mem
    res['stage_mem_peak_bytes'] = int(max(mem))
    res['stage_mem_kind'] = 'analytic_full_inventory'
    res['aux_params'] = hnet_aux_param_counts(dim)[mode]
    res['boundary_params'] = boundary_params
    return res


def _run_seed_worker(args: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    seed, k_configs, hnet_configs, hp, arches, regimes, hnet_modes, verbose = args
    datasets = w26.build_datasets(seed, hp)
    k_runs: list[dict[str, Any]] = []
    for arch in arches:
        for regime in regimes:
            k_runs.append(w27.run_unequal_cell(arch, regime, k_configs[arch], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 1 arch={arch} ({len(regimes)} regimes)', flush = True)
    hnet_runs: list[dict[str, Any]] = []
    for mode in hnet_modes:
        hnet_runs.append(run_hp_hnet_cell(mode, hnet_configs[mode], seed, datasets, hp))
        if verbose:
            print(f'[seed {seed}] finished Part 2 {mode}', flush = True)
    return {'k_runs': k_runs, 'hnet_runs': hnet_runs}


def _holm_family(
    rows_src: Sequence[dict[str, Any]],
    key: str,
    pairs: Sequence[tuple[str, str]],
    metric: str,
    seeds: Sequence[int],
    extra_filter: Any = None,
) -> list[dict[str, Any]]:
    return w27._holm_family(rows_src, key, pairs, metric, seeds, extra_filter)


def summarize_hp_benchmark(
    k_runs: Sequence[dict[str, Any]],
    hnet_runs: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    arches: Sequence[str],
) -> dict[str, Any]:
    base_metrics = (
        'prose_bpb', 'live_recall_choice', 'assoc_recall_choice', 'multihop_recall_choice',
        'multihop_bridge_acc', 'bridge_mse', 'grad_norm_var', 'grad_norm_cv',
        'act_mem_proxy_bytes', 'peak_rss_mb', 'train_tokens_per_sec',
    )
    k_agg: dict[str, dict[str, Any]] = {}
    k_holm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arch in arches:
        arch_rows = [r for r in k_runs if r['arch'] == arch]
        if not arch_rows:
            continue
        k_agg[arch] = {}
        for regime in HP_REGIME_ORDER:
            rows = [r for r in arch_rows if r['regime'] == regime]
            if not rows:
                continue
            entry: dict[str, Any] = {
                'k': rows[0]['k'],
                'partition': rows[0]['partition'],
                'dim': rows[0]['dim'],
                'params': rows[0]['params'],
                'n': len(rows),
                'stage_mem_bytes': rows[0]['stage_mem_bytes'],
                'stage_mem_kind': 'analytic_layer_inventory',
                'hetero_fit_index': {
                    name: w27.hetero_fit_index(tuple(rows[0]['partition']), v)
                    for name, v in w27.HETERO_VRAM_PROFILES.items()
                    if len(v) == len(rows[0]['partition'])
                },
            }
            for m in base_metrics:
                entry[m] = w26._mean_sd([float(r[m]) for r in rows])
            k_agg[arch][regime] = entry
        k_holm[arch] = {}
        for metric in HOLM_METRICS:
            fam = _holm_family(k_runs, 'regime', K_CONTRAST_PAIRS, metric, seeds, lambda r, a = arch: r['arch'] == a)
            if fam:
                k_holm[arch][metric] = fam

    hnet_agg: dict[str, Any] = {}
    for mode in HP_HNET_MODE_ORDER:
        rows = [r for r in hnet_runs if r['mode'] == mode]
        if not rows:
            continue
        entry = {
            'k': rows[0]['k'],
            'dim': rows[0]['dim'],
            'params': rows[0]['params'],
            'aux_params': rows[0]['aux_params'],
            'boundary_params': rows[0].get('boundary_params', 0),
            'n': len(rows),
            'stage_mem_bytes': rows[0]['stage_mem_bytes'],
            'stage_mem_kind': 'analytic_full_inventory',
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
    by = {m: {r['seed']: float(r['prose_bpb']) for r in hnet_runs if r['mode'] == m} for m in HP_HNET_MODE_ORDER}
    needed = ('hnet_bottleneck_env_k3', 'hnet_latent_bridge_k3', 'hnet_env_adapter_k3')
    if all(by[m] for m in needed):
        common = [s for s in seeds if all(s in by[m] for m in needed)]
        if common:
            lat = sum(by['hnet_latent_bridge_k3'][s] for s in common) / len(common)
            env = sum(by['hnet_env_adapter_k3'][s] for s in common) / len(common)
            bn = sum(by['hnet_bottleneck_env_k3'][s] for s in common) / len(common)
            denom = lat - env
            gap = {
                'latent_minus_env_bpb': lat - env,
                'latent_minus_bottleneck_bpb': lat - bn,
                'gap_closure_fraction': (lat - bn) / denom if abs(denom) > 1e-9 else None,
                'n_seeds': len(common),
            }
    return {
        'k_scaling_aggregate': k_agg,
        'k_scaling_holm': k_holm,
        'hnet_aggregate': hnet_agg,
        'hnet_holm': hnet_holm,
        'hnet_gap_closure': gap,
        'part1_m_contrasts': len(K_CONTRAST_PAIRS),
        'part2_m_contrasts': len(HNET_CONTRAST_PAIRS),
    }


def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int] | None = None,
    hp: w26.KScalingHNetHyperparams | None = None,
    out_path: Path | None = None,
    lock_path: Path = DEFAULT_HELDOUT_LOCK,
    workers: int = 1,
    arches: Sequence[str] = HP_ARCH_ORDER,
    regimes: Sequence[str] = HP_REGIME_ORDER,
    hnet_modes: Sequence[str] = HP_HNET_MODE_ORDER,
    verbose: bool = False,
) -> dict[str, Any]:
    hp = hp if hp is not None else w26.KScalingHNetHyperparams()
    if seeds is None:
        seeds = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    checked = verify_seed_split(seeds, mode)
    arches_t, regimes_t, modes_t = tuple(arches), tuple(regimes), tuple(hnet_modes)
    if mode == 'held_out':
        validation.require(arches_t == HP_ARCH_ORDER, f'held-out arches are frozen: {HP_ARCH_ORDER}')
        validation.require(regimes_t == HP_REGIME_ORDER, f'held-out regimes are frozen: {HP_REGIME_ORDER}')
        validation.require(modes_t == HP_HNET_MODE_ORDER, f'held-out H-Net modes are frozen: {HP_HNET_MODE_ORDER}')
        acquire_heldout_lock(lock_path)

    k_configs = build_hp_stack_configs(hp, arches_t)
    hnet_configs = build_hp_hnet_configs(hp)
    for r in regimes_t:
        validation.require(r in HP_PARTITIONS, f'unknown regime {r!r}')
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
    summary = summarize_hp_benchmark(k_runs, hnet_runs, checked, arches_t)
    payload: dict[str, Any] = {
        'request': 'R-W28-GROK-D51-HIGH-POWER-UNEQUAL-123',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': _hp_dict(hp),
        'arches': list(arches_t),
        'regimes': list(regimes_t),
        'hnet_modes': list(modes_t),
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
        'partitions': {k: list(v) for k, v in HP_PARTITIONS.items()},
        'hetero_vram_profiles_hypothetical': {k: list(v) for k, v in w27.HETERO_VRAM_PROFILES.items()},
        'memory_note': (
            'stage_mem_bytes and stage_mem_peak_bytes are an analytic full-inventory tensor count. '
            'peak_rss_mb is process ru_maxrss and is a different quantity.'
        ),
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


def _hp_dict(hp: w26.KScalingHNetHyperparams) -> dict[str, Any]:
    from dataclasses import asdict
    raw = asdict(hp)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in raw.items()}
