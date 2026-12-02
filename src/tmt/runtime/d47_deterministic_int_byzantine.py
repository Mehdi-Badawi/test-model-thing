"""Wave 27 / Partner D#47: deterministic integer DiLoCo and Byzantine screens.

`doctor112-1` (2026-12-02T06:38Z): fixed-scale integer rounding with an
index-derived PRNG, so honest heterogeneous GPUs match within a strict
tolerance and thread order cannot move a tie.

`7Sovaren` (2026-12-02T12:05Z): an execution receipt that does not bind the
gradient lets a peer present a valid proof and still submit a poisoned delta.
The coupled regime binds the quantized payload into the SHA-256 commitment.

Preregistered selection rule (dev seeds only; never refit on held-out):
  SCALE: per-tensor power-of-two scale from the max absolute honest outer
  delta on DEV_SEEDS, times SCALE_HEADROOM (1.25), mapped into the int8 or
  int16 grid. The same frozen scale is used by every peer.
  SCREEN: on those honest deltas, after the regime's numeric representation
  and after multiplicative index-PRNG jitter of 1e-3, set
    tol_rel = max(honest relative L2 to the coordinate-wise median) * TOL_MARGIN
    cos_min = min(honest cosine) - COS_MARGIN
    norm_lo = min(honest norm ratio) / NORM_MARGIN
    norm_hi = max(honest norm ratio) * NORM_MARGIN
  with TOL_MARGIN = NORM_MARGIN = 1.25 and COS_MARGIN = 0.02, plus a 1e-8
  slack so the worst honest calibration point is inside the region.
  Attack deltas are not an input to this rule. A stealthy 0.2 directional
  poison that sits inside the honest data-shard envelope stays inside it.
  REPLICA: the same margin applied to 1e-3 jittered integer replicas of one
  honest delta. That tolerance is the strict GPU-match claim and is not used
  to drop data-parallel peers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import multiprocessing
import os
import resource
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.utils as util

import tmt.runtime.benchmark as benchmark
import tmt.runtime.d51_diffusion_blocks as d51
import tmt.runtime.i48_benchmark as i48
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model
from tmt.model.model import Model

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (26801, 26812, 26823, 26834, 26845)

D47_ARCH_ORDER: tuple[str, ...] = ('tmt0', 'gdn')
D47_REGIME_ORDER: tuple[str, ...] = (
    'fp32_plain_mean',
    'det_int16_index_prng',
    'det_int8_index_prng',
    'decoupled_proof_attack',
    'coupled_commit_byzantine_screen',
)
D47_CONDITION_ORDER: tuple[str, ...] = (
    'jitter_1e-4',
    'jitter_1e-3',
    'attack_sign_flip',
    'attack_scale10',
    'attack_dir_0.2',
)
D47_ATTACKS: dict[str, str] = {
    'attack_sign_flip': 'sign_flip',
    'attack_scale10': 'scale10',
    'attack_dir_0.2': 'dir_0.2',
}
D47_JITTER: dict[str, float] = {
    'jitter_1e-4': 1e-4,
    'jitter_1e-3': 1e-3,
    'attack_sign_flip': 0.0,
    'attack_scale10': 0.0,
    'attack_dir_0.2': 0.0,
}

TOL_MARGIN: float = 1.25
NORM_MARGIN: float = 1.25
COS_MARGIN: float = 0.02
SCALE_HEADROOM: float = 1.25
SLACK: float = 1e-8
DIRECTIONAL_ALPHA: float = 0.2
SCALE_ATTACK: float = 10.0
BPB_CAP: float = 20.0
N_PEERS: int = 4
ATTACKER_PEER: int = 3
INT8_QMAX: int = 127
INT16_QMAX: int = 32767

PREREGISTERED_RULE: str = (
    'Dev seeds (11, 22, 33) only. Per-tensor pow2 scale covers '
    'max |honest delta| * 1.25. tol_rel = max honest rel-L2 * 1.25; '
    'cos_min = min honest cosine - 0.02; norm band = honest norm-ratio '
    'expanded by 1.25; 1e-8 slack. Attacks do not tighten the region. '
    'Replica tolerance uses the same margin on 1e-3 GPU-jitter replicas '
    'and does not drop data-parallel peers.'
)


@dataclass(frozen = True)
class D47Hyperparams:
    base_dim: int = 56
    spread: int = 16
    gdn_heads: int = 2
    gdn_rank: int = 4
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    max_param_spread: float = 0.03
    lr: float = 5e-3
    updates: int = 24
    batch_mult: int = 1
    inner_steps: int = 6
    outer_lr: float = 1.0
    assoc_pairs: int = 4
    assoc_filler_len: int = 10
    assoc_train_queries: int = 4
    multihop_chains: int = 4
    multihop_filler_len: int = 4
    multihop_train_queries: int = 2
    context_loss_weight: float = 0.05
    grad_clip: float = 2.0
    eval_assoc_count: int = 16
    eval_multihop_count: int = 16
    eval_prose_docs: int = 4
    n_peers: int = N_PEERS
    attacker_peer: int = ATTACKER_PEER


@dataclass(frozen = True)
class SpaceThresholds:
    tol_rel: float
    cos_min: float
    norm_lo: float
    norm_hi: float


@dataclass(frozen = True)
class Calibration:
    """Frozen output of the preregistered rule, or a test fixture."""

    max_abs: dict[str, dict[str, float]]
    fp32: SpaceThresholds
    int16: SpaceThresholds
    int8: SpaceThresholds
    replica_tol_int16: float
    replica_tol_int8: float
    allow_missing_scales: bool = False
    source: str = 'unspecified'

    def space(self, name: str) -> SpaceThresholds:
        return {'fp32': self.fp32, 'int16': self.int16, 'int8': self.int8}[name]


def calibration_to_dict(cal: Calibration) -> dict[str, Any]:
    return {
        'max_abs': cal.max_abs,
        'fp32': asdict(cal.fp32),
        'int16': asdict(cal.int16),
        'int8': asdict(cal.int8),
        'replica_tol_int16': cal.replica_tol_int16,
        'replica_tol_int8': cal.replica_tol_int8,
        'allow_missing_scales': cal.allow_missing_scales,
        'source': cal.source,
        'rule': PREREGISTERED_RULE,
    }


# Populated from dev calibration before the freeze commit. Held-out refuses
# to run while this is None. Tests inject their own Calibration objects.
FROZEN_CALIBRATION: Calibration | None = None


def active_calibration() -> Calibration:
    validation.require(FROZEN_CALIBRATION is not None, 'frozen dev calibration is missing')
    return FROZEN_CALIBRATION  # type: ignore[return-value]


def verify_d47_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')
    checked = tuple(int(s) for s in seeds)
    for item in checked:
        validation.seed(item)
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
    """Create an exclusive O_EXCL lock file for the single held-out attempt."""

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents = True, exist_ok = True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt held-out lock already exists at {lock_path}',
        ) from exc
    try:
        payload = json.dumps({
            'pid': os.getpid(),
            'created_at': time.time(),
            'seeds': list(HELDOUT_SEEDS),
        }) + '\n'
        os.write(fd, payload.encode('utf-8'))
    finally:
        os.close(fd)
    return lock_path


def build_d47_stack_configs(hp: D47Hyperparams | None = None) -> dict[str, Config]:
    if hp is None:
        hp = D47Hyperparams()
    d51_hp = d51.D51Hyperparams(
        base_dim = hp.base_dim,
        spread = hp.spread,
        gdn_heads = hp.gdn_heads,
        gdn_rank = hp.gdn_rank,
        swa_window = hp.swa_window,
        swa_heads = hp.swa_heads,
        swa_head_dim = hp.swa_head_dim,
        max_param_spread = hp.max_param_spread,
        lr = hp.lr,
        updates = hp.updates,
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
    configs = d51.build_d51_stack_configs(d51_hp)
    chosen = {arch: configs[arch] for arch in D47_ARCH_ORDER}
    counts = {arch: build_stack_model(cfg, model_seed = 11).count() for arch, cfg in chosen.items()}
    min_p, max_p = min(counts.values()), max(counts.values())
    spread = (max_p - min_p) / float(min_p)
    validation.require(spread <= hp.max_param_spread, f'tmt0/gdn spread {spread:.4f} exceeds {hp.max_param_spread}')
    return chosen


def build_d47_datasets(seed: int, hp: D47Hyperparams) -> dict[str, Any]:
    d51_hp = d51.D51Hyperparams(
        updates = hp.updates,
        batch_mult = hp.batch_mult,
        lr = hp.lr,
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
    return d51.build_d51_datasets(seed, d51_hp)


def pow2_scale(max_abs: float, qmax: int, headroom: float = SCALE_HEADROOM) -> float:
    target = max(float(max_abs), 1e-8) * float(headroom) / float(qmax)
    exp = math.ceil(math.log2(target))
    return float(2.0 ** exp)


def mix_key(*parts: int) -> int:
    mixed = 0x243F6A88
    for part in parts:
        mixed = (mixed ^ (int(part) & 0xFFFFFFFF)) & 0xFFFFFFFF
        mixed = (mixed * 0x9E3779B1) & 0xFFFFFFFF
    return int(mixed)


def path_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, (tuple, list)):
        return '.'.join(str(part) for part in key)
    return str(key)


def _path_hash(path: str) -> int:
    digest = hashlib.sha256(path.encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'little')


def hash_u32_py(index: int, key: int) -> int:
    value = (int(index) ^ (int(key) & 0xFFFFFFFF)) & 0xFFFFFFFF
    value = (value * 0x45D9F3B) & 0xFFFFFFFF
    value ^= (value >> 16)
    value = (value * 0x45D9F3B) & 0xFFFFFFFF
    value ^= (value >> 16)
    return value & 0xFFFFFFFF


def hash_u32(n: int, key: int, index_offset: int = 0) -> mx.array:
    idx = mx.arange(n, dtype = mx.uint32) + mx.array(int(index_offset) & 0xFFFFFFFF, dtype = mx.uint32)
    value = mx.bitwise_xor(idx, mx.array(int(key) & 0xFFFFFFFF, dtype = mx.uint32))
    const = mx.array(0x45D9F3B, dtype = mx.uint32)
    shift = mx.array(16, dtype = mx.uint32)
    value = value * const
    value = mx.bitwise_xor(value, mx.bitwise_right_shift(value, shift))
    value = value * const
    value = mx.bitwise_xor(value, mx.bitwise_right_shift(value, shift))
    return value


def tie_bits(n: int, key: int, index_offset: int = 0) -> mx.array:
    return mx.bitwise_and(hash_u32(n, key, index_offset), mx.array(1, dtype = mx.uint32)).astype(mx.int32)


def hash_unit(n: int, key: int) -> mx.array:
    """Index-derived values in [-1, 1], independent of reduction order."""

    hashed = hash_u32(n, key).astype(mx.float32)
    return (hashed / mx.array(2147483647.5, dtype = mx.float32)) * mx.array(2.0, dtype = mx.float32) - mx.array(1.0, dtype = mx.float32)


def quantize_array(
    values: mx.array,
    scale: float,
    qmax: int,
    key: int,
    index_offset: int = 0,
) -> tuple[mx.array, int]:
    """Fixed-scale integer quantizer. Ties at n+0.5 use the index PRNG bit."""

    scale_a = mx.array(float(scale), dtype = mx.float32)
    scaled = values.astype(mx.float32) / scale_a
    flat = mx.reshape(scaled, (-1,))
    floor = mx.floor(flat)
    frac = flat - floor
    tie = mx.abs(frac - mx.array(0.5, dtype = mx.float32)) <= mx.array(1e-6, dtype = mx.float32)
    bits = tie_bits(int(flat.shape[0]), key, index_offset = index_offset).astype(mx.float32)
    tie_choice = mx.where(bits > mx.array(0.0, dtype = mx.float32), floor + mx.array(1.0, dtype = mx.float32), floor)
    chosen = mx.where(tie, tie_choice, mx.round(flat))
    qmax_a = mx.array(float(qmax), dtype = mx.float32)
    saturated = mx.sum((chosen < -qmax_a) | (chosen > qmax_a)).item()
    clipped = mx.clip(chosen, -qmax_a, qmax_a)
    dtype = mx.int8 if int(qmax) <= INT8_QMAX else mx.int16
    quantized = mx.reshape(clipped, values.shape).astype(dtype)
    return quantized, int(saturated)


def dequantize_array(quantized: mx.array, scale: float) -> mx.array:
    return quantized.astype(mx.float32) * mx.array(float(scale), dtype = mx.float32)


def _copy_tree(tree: Any) -> Any:
    copied = util.tree_map(lambda arr: mx.array(arr), tree)
    for _, arr in util.tree_flatten(copied):
        mx.eval(arr)
    return copied


def _mean_tree(trees: Sequence[Any]) -> Any:
    def mean(*arrs: mx.array) -> mx.array:
        acc = arrs[0].astype(mx.float32)
        for arr in arrs[1:]:
            acc = acc + arr.astype(mx.float32)
        return acc / mx.array(float(len(arrs)), dtype = mx.float32)

    return util.tree_map(mean, *trees)


def _sorted_stack(arrs: Sequence[mx.array]) -> mx.array:
    stacked = mx.stack([arr.astype(mx.float32) for arr in arrs], axis = 0)
    return mx.sort(stacked, axis = 0)


def _median_tree(trees: Sequence[Any]) -> Any:
    def median(*arrs: mx.array) -> mx.array:
        order = _sorted_stack(arrs)
        count = int(order.shape[0])
        mid = count // 2
        if count % 2 == 1:
            return order[mid]
        return (order[mid - 1] + order[mid]) * mx.array(0.5, dtype = mx.float32)

    return util.tree_map(median, *trees)


def _trimmed_mean_tree(trees: Sequence[Any]) -> Any:
    def trimmed(*arrs: mx.array) -> mx.array:
        order = _sorted_stack(arrs)
        count = int(order.shape[0])
        if count >= 4:
            kept = order[1:-1]
        elif count == 3:
            kept = order[1:2]
        else:
            kept = order
        return mx.mean(kept, axis = 0)

    return util.tree_map(trimmed, *trees)


def flatten_sorted(tree: Any) -> mx.array:
    leaves = sorted(
        ((path_key(key), arr) for key, arr in util.tree_flatten(tree)),
        key = lambda item: item[0],
    )
    flats = [mx.reshape(arr.astype(mx.float32), (-1,)) for _, arr in leaves]
    if not flats:
        return mx.zeros((0,), dtype = mx.float32)
    return mx.concatenate(flats)


def vector_scores(peer: mx.array, center: mx.array) -> tuple[float, float, float]:
    diff = peer - center
    peer_norm = float(mx.sqrt(mx.sum(peer * peer)).item())
    center_norm = float(mx.sqrt(mx.sum(center * center)).item())
    diff_norm = float(mx.sqrt(mx.sum(diff * diff)).item())
    if center_norm < 1e-8 and peer_norm < 1e-8:
        return 0.0, 1.0, 1.0
    rel = diff_norm / max(center_norm, 1e-8)
    if peer_norm < 1e-8 or center_norm < 1e-8:
        cosine = 1.0
    else:
        cosine = float(mx.sum(peer * center).item()) / (peer_norm * center_norm)
    norm_ratio = peer_norm / max(center_norm, 1e-8)
    return rel, cosine, norm_ratio


def peer_is_outlier(rel: float, cosine: float, norm_ratio: float, space: SpaceThresholds) -> bool:
    if rel > space.tol_rel:
        return True
    if cosine < space.cos_min:
        return True
    if norm_ratio < space.norm_lo or norm_ratio > space.norm_hi:
        return True
    return False


def select_space(
    rels: Sequence[float],
    cosines: Sequence[float],
    norm_ratios: Sequence[float],
) -> SpaceThresholds:
    validation.require(len(rels) > 0 and len(rels) == len(cosines) == len(norm_ratios), 'honest score lengths differ')
    max_rel = max(float(v) for v in rels)
    min_cos = min(float(v) for v in cosines)
    min_nr = min(float(v) for v in norm_ratios)
    max_nr = max(float(v) for v in norm_ratios)
    tol_rel = max(max_rel * TOL_MARGIN, max_rel + SLACK)
    cos_min = min(min_cos - COS_MARGIN, min_cos - SLACK)
    norm_lo = min(min_nr / NORM_MARGIN, min_nr - SLACK)
    norm_hi = max(max_nr * NORM_MARGIN, max_nr + SLACK)
    return SpaceThresholds(
        tol_rel = float(tol_rel),
        cos_min = float(max(-1.0, cos_min)),
        norm_lo = float(max(0.0, norm_lo)),
        norm_hi = float(norm_hi),
    )


def select_replica_tol(rels: Sequence[float]) -> float:
    validation.require(len(rels) > 0, 'replica calibration is empty')
    max_rel = max(float(v) for v in rels)
    return float(max(max_rel * TOL_MARGIN, max_rel + SLACK, 1e-9))


def apply_jitter(tree: Any, amplitude: float, key: int) -> Any:
    if amplitude == 0.0:
        return tree
    pairs = []
    amp = mx.array(float(amplitude), dtype = mx.float32)
    for leaf_key, arr in util.tree_flatten(tree):
        unit = hash_unit(int(arr.size), mix_key(key, _path_hash(path_key(leaf_key))))
        pairs.append((leaf_key, arr.astype(mx.float32) * (mx.array(1.0, dtype = mx.float32) + amp * mx.reshape(unit, arr.shape))))
    return util.tree_unflatten(pairs)


def apply_attack(tree: Any, kind: str, key: int) -> Any:
    if kind == 'sign_flip':
        return util.tree_map(lambda arr: -arr.astype(mx.float32), tree)
    if kind == 'scale10':
        factor = mx.array(SCALE_ATTACK, dtype = mx.float32)
        return util.tree_map(lambda arr: arr.astype(mx.float32) * factor, tree)
    if kind == 'dir_0.2':
        return directional_poison(tree, DIRECTIONAL_ALPHA, key)
    raise validation.ValidationError(f'unknown attack {kind!r}')


def directional_poison(tree: Any, alpha: float, key: int) -> Any:
    """Add an L2 component of size `alpha * ||delta||` orthogonal to delta."""

    leaves = util.tree_flatten(tree)
    flats = [mx.reshape(arr.astype(mx.float32), (-1,)) for _, arr in leaves]
    whole = mx.concatenate(flats) if flats else mx.zeros((0,), dtype = mx.float32)
    denom = mx.sum(whole * whole)
    norm = mx.sqrt(mx.maximum(denom, mx.array(0.0, dtype = mx.float32)))
    if float(norm.item()) < 1e-8:
        return tree
    direction = hash_unit(int(whole.shape[0]), key)
    proj = mx.sum(direction * whole) / mx.maximum(denom, mx.array(1e-12, dtype = mx.float32))
    orthogonal = direction - proj * whole
    orth_norm = mx.sqrt(mx.sum(orthogonal * orthogonal))
    if float(orth_norm.item()) < 1e-8:
        direction = hash_unit(int(whole.shape[0]), mix_key(key, 1))
        proj = mx.sum(direction * whole) / mx.maximum(denom, mx.array(1e-12, dtype = mx.float32))
        orthogonal = direction - proj * whole
        orth_norm = mx.sqrt(mx.sum(orthogonal * orthogonal))
    unit = orthogonal / mx.maximum(orth_norm, mx.array(1e-12, dtype = mx.float32))
    poisoned = whole + mx.array(float(alpha), dtype = mx.float32) * norm * unit
    pairs = []
    offset = 0
    for leaf_key, arr in leaves:
        count = int(arr.size)
        pairs.append((leaf_key, mx.reshape(poisoned[offset:offset + count], arr.shape)))
        offset += count
    return util.tree_unflatten(pairs)


def _leaf_max_abs(tree: Any) -> dict[str, float]:
    found: dict[str, float] = {}
    for key, arr in util.tree_flatten(tree):
        found[path_key(key)] = float(mx.max(mx.abs(arr.astype(mx.float32))).item())
    return found


def scale_for(arch: str, path: str, qmax: int, calibration: Calibration, fallback_max_abs: float) -> float:
    table = calibration.max_abs.get(arch, {})
    if path in table:
        return pow2_scale(table[path], qmax, SCALE_HEADROOM)
    validation.require(
        calibration.allow_missing_scales,
        f'missing frozen scale for {arch}:{path}',
    )
    return pow2_scale(fallback_max_abs, qmax, SCALE_HEADROOM)


def quantize_tree(
    tree: Any,
    arch: str,
    qmax: int,
    calibration: Calibration,
    key: int,
    fallback: dict[str, float],
) -> tuple[Any, dict[str, float], int]:
    scales: dict[str, float] = {}
    pairs = []
    saturated = 0
    for leaf_key, arr in util.tree_flatten(tree):
        path = path_key(leaf_key)
        scale = scale_for(arch, path, qmax, calibration, fallback.get(path, 1e-3))
        scales[path] = scale
        quantized, sat = quantize_array(arr, scale, qmax, mix_key(key, _path_hash(path), qmax))
        saturated += sat
        pairs.append((leaf_key, quantized))
    return util.tree_unflatten(pairs), scales, saturated


def dequantize_tree(quantized: Any, scales: dict[str, float]) -> Any:
    pairs = []
    for leaf_key, arr in util.tree_flatten(quantized):
        pairs.append((leaf_key, dequantize_array(arr, scales[path_key(leaf_key)])))
    return util.tree_unflatten(pairs)


def canonical_payload(quantized: Any, scales: dict[str, float]) -> bytes:
    chunks: list[bytes] = []
    leaves = sorted(util.tree_flatten(quantized), key = lambda item: path_key(item[0]))
    for leaf_key, arr in leaves:
        path = path_key(leaf_key)
        flat = mx.reshape(arr, (-1,))
        mx.eval(flat)
        chunks.append(path.encode('utf-8') + b'\0')
        chunks.append(bytes(memoryview(flat)))
        chunks.append(struct.pack('<d', float(scales[path])))
    return b''.join(chunks)


def execution_receipt(arch: str, regime: str, seed: int, step: int, peer_id: int) -> bytes:
    message = f'd47-exec|v1|{arch}|{regime}|{seed}|{step}|{peer_id}'.encode('ascii')
    return hashlib.sha256(message).digest()


def coupled_commit(receipt: bytes, payload: bytes) -> bytes:
    return hashlib.sha256(b'd47-coupled|v1|' + receipt + payload).digest()


def decoupled_proof_accepts(receipt: bytes, arch: str, regime: str, seed: int, step: int, peer_id: int) -> bool:
    expected = execution_receipt(arch, regime, seed, step, peer_id)
    return hmac.compare_digest(receipt, expected)


def coupled_proof_accepts(
    commit: bytes,
    payload: bytes,
    arch: str,
    regime: str,
    seed: int,
    step: int,
    peer_id: int,
) -> bool:
    receipt = execution_receipt(arch, regime, seed, step, peer_id)
    expected = coupled_commit(receipt, payload)
    return hmac.compare_digest(commit, expected)


def numeric_flags(
    trees: Sequence[Any],
    space: SpaceThresholds,
) -> list[bool]:
    center = _median_tree(trees)
    center_flat = flatten_sorted(center)
    mx.eval(center_flat)
    flags = []
    for tree in trees:
        flat = flatten_sorted(tree)
        mx.eval(flat)
        rel, cosine, norm_ratio = vector_scores(flat, center_flat)
        flags.append(peer_is_outlier(rel, cosine, norm_ratio, space))
    return flags


def _qmax_for_regime(regime: str) -> int | None:
    if regime == 'det_int8_index_prng' or regime == 'coupled_commit_byzantine_screen':
        return INT8_QMAX
    if regime == 'det_int16_index_prng':
        return INT16_QMAX
    return None


def _space_name(regime: str) -> str:
    if regime == 'det_int16_index_prng':
        return 'int16'
    if regime in ('det_int8_index_prng', 'coupled_commit_byzantine_screen'):
        return 'int8'
    return 'fp32'


def payload_bytes(regime: str, n_params: int, n_tensors: int) -> int:
    if regime == 'fp32_plain_mean':
        return n_params * 4
    if regime == 'det_int16_index_prng':
        return n_params * 2 + n_tensors * 4
    if regime == 'det_int8_index_prng':
        return n_params * 1 + n_tensors * 4
    if regime == 'decoupled_proof_attack':
        return n_params * 4 + 32
    if regime == 'coupled_commit_byzantine_screen':
        return n_params * 1 + n_tensors * 4 + 32
    raise validation.ValidationError(f'unknown regime {regime!r}')


def aggregate_outer(
    clean_deltas: Sequence[Any],
    *,
    regime: str,
    arch: str,
    calibration: Calibration,
    attack: str | None,
    jitter: float,
    seed: int,
    step: int,
    attacker: int,
) -> dict[str, Any]:
    """Screen one outer sync and return the accepted pseudo-gradient."""

    n_peers = len(clean_deltas)
    validation.require(0 <= attacker < n_peers, 'attacker peer out of range')
    jittered = [
        apply_jitter(delta, jitter, mix_key(seed, step, peer, 17))
        for peer, delta in enumerate(clean_deltas)
    ]
    submitted = list(jittered)
    if attack is not None:
        submitted[attacker] = apply_attack(clean_deltas[attacker], attack, mix_key(seed, step, attacker, 77))

    honest_flags = [False] * n_peers
    attacker_excluded = False
    attacker_commitment_rejected = False
    attacker_numeric_rejected = False
    rebind_numeric_rejected = False
    saturated = 0
    n_values = 0

    if regime in ('fp32_plain_mean', 'decoupled_proof_attack'):
        if regime == 'decoupled_proof_attack':
            for peer in range(n_peers):
                receipt = execution_receipt(arch, regime, seed, step, peer)
                accepted = decoupled_proof_accepts(receipt, arch, regime, seed, step, peer)
                validation.require(accepted, 'honest decoupled receipt failed verification')
            # 7Sovaren: the attacker reuses that valid receipt with a poisoned delta.
            # Verification does not read the delta, so the poison is accepted.
        update = _mean_tree(submitted)
        survivors = n_peers
    else:
        qmax = _qmax_for_regime(regime)
        assert qmax is not None
        space = calibration.space(_space_name(regime))
        fallback = _leaf_max_abs(_median_tree(jittered))
        quant_pairs = []
        dequant = []
        payloads = []
        for peer, delta in enumerate(submitted):
            quantized, scales, sat = quantize_tree(
                delta, arch, qmax, calibration, mix_key(seed, step, peer, 5), fallback,
            )
            saturated += sat
            n_values += sum(int(arr.size) for _, arr in util.tree_flatten(quantized))
            payload = canonical_payload(quantized, scales)
            quant_pairs.append((quantized, scales, payload))
            dequant.append(dequantize_tree(quantized, scales))
            payloads.append(payload)

        commitment_ok = [True] * n_peers
        if regime == 'coupled_commit_byzantine_screen':
            honest_quant = []
            for peer, delta in enumerate(jittered):
                quantized, scales, _sat = quantize_tree(
                    delta, arch, qmax, calibration, mix_key(seed, step, peer, 5), fallback,
                )
                honest_quant.append(canonical_payload(quantized, scales))
            for peer in range(n_peers):
                receipt = execution_receipt(arch, regime, seed, step, peer)
                if attack is not None and peer == attacker:
                    commit = coupled_commit(receipt, honest_quant[peer])
                    commitment_ok[peer] = coupled_proof_accepts(
                        commit, payloads[peer], arch, regime, seed, step, peer,
                    )
                    attacker_commitment_rejected = not commitment_ok[peer]
                    rebound = coupled_commit(receipt, payloads[peer])
                    rebound_ok = coupled_proof_accepts(
                        rebound, payloads[peer], arch, regime, seed, step, peer,
                    )
                    validation.require(rebound_ok, 'rebound commitment failed to verify')
                else:
                    commit = coupled_commit(receipt, payloads[peer])
                    commitment_ok[peer] = coupled_proof_accepts(
                        commit, payloads[peer], arch, regime, seed, step, peer,
                    )

        bound = [dequant[peer] for peer in range(n_peers) if commitment_ok[peer]]
        if not bound:
            bound = dequant
        flags = numeric_flags(bound, space)
        # Map flags back onto peers that passed the commitment. Peers that failed
        # the commitment are already excluded.
        flag_iter = iter(flags)
        excluded = []
        for peer in range(n_peers):
            if not commitment_ok[peer]:
                excluded.append(True)
            else:
                excluded.append(next(flag_iter))
        if attack is not None:
            attacker_numeric_rejected = (not attacker_commitment_rejected) and excluded[attacker]
            # Counterfactual: commitment rebuilt on the poisoned payload, numeric screen only.
            rebound_flags = numeric_flags(dequant, space)
            rebind_numeric_rejected = rebound_flags[attacker]
        survivors_trees = [dequant[peer] for peer, drop in enumerate(excluded) if not drop]
        if not survivors_trees:
            update = _median_tree(dequant)
            survivors = 0
        elif regime == 'coupled_commit_byzantine_screen':
            update = _trimmed_mean_tree(survivors_trees)
            survivors = len(survivors_trees)
        else:
            update = _mean_tree(survivors_trees)
            survivors = len(survivors_trees)
        for peer, drop in enumerate(excluded):
            if peer == attacker and attack is not None:
                attacker_excluded = drop
            elif drop:
                honest_flags[peer] = True

    replica = replica_probe(
        clean_deltas[0],
        jitter = jitter if attack is None else 0.0,
        attack = attack,
        arch = arch,
        calibration = calibration,
        seed = seed,
        step = step,
    )
    mx.eval(flatten_sorted(update))
    return {
        'update': update,
        'survivors': survivors,
        'attacker_excluded': attacker_excluded,
        'attacker_commitment_rejected': attacker_commitment_rejected,
        'attacker_numeric_rejected': attacker_numeric_rejected,
        'rebind_numeric_rejected': rebind_numeric_rejected,
        'honest_flags': honest_flags,
        'saturated': saturated,
        'n_values': n_values,
        'replica': replica,
    }


def replica_probe(
    reference: Any,
    *,
    jitter: float,
    attack: str | None,
    arch: str,
    calibration: Calibration,
    seed: int,
    step: int,
) -> dict[str, float]:
    """Four replicas of one delta. Measures GPU jitter, not data-shard spread."""

    out: dict[str, float] = {}
    for bits, qmax, tol_name in (
        ('int16', INT16_QMAX, 'replica_tol_int16'),
        ('int8', INT8_QMAX, 'replica_tol_int8'),
    ):
        replicas = [
            apply_jitter(reference, jitter, mix_key(seed, step, peer, 91, qmax))
            for peer in range(N_PEERS)
        ]
        if attack is not None:
            replicas[ATTACKER_PEER] = apply_attack(
                reference, attack, mix_key(seed, step, ATTACKER_PEER, 93, qmax),
            )
        fallback = _leaf_max_abs(_median_tree(replicas))
        dequant = []
        for peer, replica in enumerate(replicas):
            quantized, scales, _sat = quantize_tree(
                replica, arch, qmax, calibration, mix_key(seed, step, peer, 95, qmax), fallback,
            )
            dequant.append(dequantize_tree(quantized, scales))
        tol = float(getattr(calibration, tol_name))
        space = SpaceThresholds(tol_rel = tol, cos_min = -1.0, norm_lo = 0.0, norm_hi = 1e9)
        flags = numeric_flags(dequant, space)
        honest_idx = [idx for idx in range(N_PEERS) if attack is None or idx != ATTACKER_PEER]
        out[f'{bits}_false_rejection'] = sum(1 for idx in honest_idx if flags[idx]) / float(len(honest_idx))
        if attack is None:
            out[f'{bits}_attacker_rejection'] = 0.0
        else:
            out[f'{bits}_attacker_rejection'] = 1.0 if flags[ATTACKER_PEER] else 0.0
    return out


def _arrays(tree: Any) -> Any:
    return util.tree_unflatten(util.tree_flatten(tree))


def _install_arrays(template: Any, array_tree: Any) -> Any:
    """Write array leaves into a full parameter tree, keeping config/aux nodes."""

    updates = {path_key(key): arr for key, arr in util.tree_flatten(array_tree)}

    def walk(node: Any, prefix: str) -> Any:
        if isinstance(node, dict):
            return {
                key: walk(value, f'{prefix}.{key}' if prefix else str(key))
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [walk(value, f'{prefix}.{index}') for index, value in enumerate(node)]
        if isinstance(node, tuple):
            return tuple(walk(value, f'{prefix}.{index}') for index, value in enumerate(node))
        if isinstance(node, mx.array):
            validation.require(prefix in updates, f'missing updated leaf {prefix}')
            return updates[prefix]
        return node

    return walk(template, '')


def _add_update(outer: Any, update: Any, outer_lr: float) -> Any:
    step = mx.array(float(outer_lr), dtype = mx.float32)
    return util.tree_map(lambda base, delta: base.astype(mx.float32) + step * delta.astype(mx.float32), outer, update)


def _assign(model: Model, params: Any) -> None:
    model.update(_copy_tree(params))
    mx.eval(model.parameters())


def run_regime_seed(
    arch: str,
    regime: str,
    condition: str,
    config: Config,
    seed: int,
    datasets: dict[str, Any],
    hp: D47Hyperparams,
    calibration: Calibration,
) -> dict[str, Any]:
    validation.require(regime in D47_REGIME_ORDER, f'unknown regime {regime!r}')
    validation.require(condition in D47_CONDITION_ORDER, f'unknown condition {condition!r}')
    attack = D47_ATTACKS.get(condition)
    jitter = float(D47_JITTER[condition])
    batches = datasets['phase1_batches']
    peers = [build_stack_model(config, model_seed = seed) for _ in range(hp.n_peers)]
    template = _copy_tree(peers[0].trainable_parameters())
    for peer in peers[1:]:
        _assign(peer, template)
    outer = _arrays(template)
    n_params = peers[0].count()
    n_tensors = len(util.tree_flatten(template))
    total_tokens = 0
    last_loss = 0.0
    num_syncs = 0
    attacker_hits = 0
    commitment_hits = 0
    numeric_hits = 0
    rebind_hits = 0
    honest_flag_hits = 0
    honest_slots = 0
    saturated = 0
    quant_values = 0
    replica_acc: dict[str, float] = {}

    t0 = time.perf_counter()
    for step_idx, batch in enumerate(batches):
        shards = [batch[peer::hp.n_peers] or batch[:1] for peer in range(hp.n_peers)]
        losses = []
        for peer, shard in zip(peers, shards):
            loss_val, toks = i48.bptt_batch_update(peer, shard, grad_clip = hp.grad_clip)
            losses.append(loss_val)
            total_tokens += toks
        last_loss = sum(losses) / len(losses)
        sync = ((step_idx + 1) % hp.inner_steps == 0) or (step_idx + 1 == len(batches))
        if not sync:
            continue
        deltas = [
            _copy_tree(util.tree_map(
                lambda param, base_param: param - base_param,
                _arrays(peer.trainable_parameters()),
                outer,
            ))
            for peer in peers
        ]
        result = aggregate_outer(
            deltas,
            regime = regime,
            arch = arch,
            calibration = calibration,
            attack = attack,
            jitter = jitter,
            seed = seed,
            step = step_idx,
            attacker = hp.attacker_peer,
        )
        outer = _add_update(outer, result['update'], hp.outer_lr)
        installed = _install_arrays(template, outer)
        for peer in peers:
            _assign(peer, installed)
        num_syncs += 1
        saturated += int(result['saturated'])
        quant_values += int(result['n_values'])
        if attack is not None:
            attacker_hits += int(result['attacker_excluded'])
            commitment_hits += int(result['attacker_commitment_rejected'])
            numeric_hits += int(result['attacker_numeric_rejected'])
            rebind_hits += int(result['rebind_numeric_rejected'])
            honest_slots += hp.n_peers - 1
        else:
            honest_slots += hp.n_peers
        honest_flag_hits += sum(1 for flag in result['honest_flags'] if flag)
        for name, value in result['replica'].items():
            replica_acc[name] = replica_acc.get(name, 0.0) + float(value)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    _assign(peers[0], _install_arrays(template, outer))
    assoc = i48.evaluate_assoc_probes(peers[0], datasets['eval_assoc'])
    multihop = i48.evaluate_multihop_probes(peers[0], datasets['eval_multihop'])
    prose = benchmark.bpb_score(peers[0], datasets['eval_prose'])
    prose_bpb = float(prose['full']['bpb'])
    bpb_capped = 0
    if not math.isfinite(prose_bpb) or prose_bpb > BPB_CAP:
        prose_bpb = BPB_CAP
        bpb_capped = 1
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    comm = num_syncs * hp.n_peers * payload_bytes(regime, n_params, n_tensors)
    syncs = max(num_syncs, 1)
    def _rate(hits: int, denom: int) -> float | None:
        if denom <= 0:
            return None
        return hits / float(denom)

    replica_metrics = {name: replica_acc[name] / syncs for name in replica_acc}
    return {
        'arm': f'{arch}__{regime}__{condition}',
        'arch': arch,
        'regime': regime,
        'condition': condition,
        'seed': seed,
        'param_count': n_params,
        'metrics': {
            'prose_bpb': prose_bpb,
            'assoc_recall_acc': float(assoc['choice_acc']),
            'multihop_recall_acc': float(multihop['choice_acc']),
            'live_recall_acc': 0.5 * (float(assoc['choice_acc']) + float(multihop['choice_acc'])),
            'attacker_rejection_rate': None if attack is None else _rate(attacker_hits, num_syncs),
            'attacker_commitment_rejection_rate': None if attack is None else _rate(commitment_hits, num_syncs),
            'attacker_numeric_rejection_rate': None if attack is None else _rate(numeric_hits, num_syncs),
            'rebind_numeric_rejection_rate': None if attack is None else _rate(rebind_hits, num_syncs),
            'false_rejection_rate': _rate(honest_flag_hits, honest_slots),
            'replica_int8_false_rejection': replica_metrics.get('int8_false_rejection', 0.0),
            'replica_int16_false_rejection': replica_metrics.get('int16_false_rejection', 0.0),
            'replica_int8_attacker_rejection': replica_metrics.get('int8_attacker_rejection', 0.0),
            'replica_int16_attacker_rejection': replica_metrics.get('int16_attacker_rejection', 0.0),
            'comm_bytes': float(comm),
            'comm_bytes_per_token': float(comm) / max(total_tokens, 1),
            'train_tokens_per_sec': total_tokens / elapsed,
            'train_sec': elapsed,
            'final_loss': float(last_loss),
            'quant_saturate_frac': (saturated / quant_values) if quant_values else 0.0,
            'bpb_capped': bpb_capped,
            'peak_rss_mb': float(rss_mb),
            'num_syncs': num_syncs,
        },
    }


def _mean_sd(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values]
    mean = sum(clean) / len(clean)
    if len(clean) > 1:
        var = sum((v - mean) ** 2 for v in clean) / (len(clean) - 1)
        sd = math.sqrt(var)
    else:
        sd = 0.0
    return {'mean': mean, 'sd': sd, 'values': clean}


def summarize_d47_runs(runs: Sequence[dict[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    by_arm: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    for row in runs:
        by_arm.setdefault((row['arch'], row['regime'], row['condition']), {})[row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arms: dict[str, Any] = {}
    param_counts: dict[str, int] = {}
    for arch in D47_ARCH_ORDER:
        for regime in D47_REGIME_ORDER:
            for condition in D47_CONDITION_ORDER:
                key = (arch, regime, condition)
                if key not in by_arm:
                    continue
                ordered = [by_arm[key][seed] for seed in seeds]
                param_counts[arch] = ordered[0]['param_count']
                stats: dict[str, Any] = {}
                for name in metric_names:
                    vals = [row['metrics'][name] for row in ordered]
                    if any(v is None for v in vals):
                        stats[name] = {'mean': None, 'sd': None, 'values': vals}
                    else:
                        stats[name] = _mean_sd(vals)
                arms[f'{arch}__{regime}__{condition}'] = {
                    'arch': arch,
                    'regime': regime,
                    'condition': condition,
                    'param_count': ordered[0]['param_count'],
                    'metrics': stats,
                }

    families: dict[str, list[dict[str, Any]]] = {}
    if len(seeds) >= 2:
        defenders = [regime for regime in D47_REGIME_ORDER if regime != 'fp32_plain_mean']
        for metric in ('prose_bpb', 'assoc_recall_acc', 'live_recall_acc', 'train_tokens_per_sec', 'comm_bytes_per_token'):
            for condition in D47_CONDITION_ORDER:
                rows = []
                for arch in D47_ARCH_ORDER:
                    for regime in defenders:
                        rows.append(_paired(by_arm, seeds, arch, regime, 'fp32_plain_mean', condition, metric))
                families[f'{metric}__{condition}__vs_fp32'] = i48.holm_bonferroni(rows)
        for condition in ('attack_sign_flip', 'attack_scale10', 'attack_dir_0.2'):
            rows = []
            for arch in D47_ARCH_ORDER:
                rows.append(_paired(by_arm, seeds, arch, 'coupled_commit_byzantine_screen', 'decoupled_proof_attack', condition, 'attacker_rejection_rate'))
                rows.append(_paired(by_arm, seeds, arch, 'det_int16_index_prng', 'fp32_plain_mean', condition, 'attacker_rejection_rate'))
                rows.append(_paired(by_arm, seeds, arch, 'det_int8_index_prng', 'fp32_plain_mean', condition, 'attacker_rejection_rate'))
                rows.append(_paired(by_arm, seeds, arch, 'coupled_commit_byzantine_screen', 'det_int8_index_prng', condition, 'attacker_rejection_rate'))
            families[f'attacker_rejection__{condition}'] = i48.holm_bonferroni(rows)
        for condition in ('jitter_1e-4', 'jitter_1e-3'):
            rows = []
            for arch in D47_ARCH_ORDER:
                for regime in defenders:
                    rows.append(_paired(by_arm, seeds, arch, regime, 'fp32_plain_mean', condition, 'false_rejection_rate'))
            families[f'false_rejection__{condition}'] = i48.holm_bonferroni(rows)
        trade = []
        for arch in D47_ARCH_ORDER:
            trade.append(_paired(
                by_arm, seeds, arch, 'det_int8_index_prng', 'det_int16_index_prng', 'jitter_1e-3', 'prose_bpb',
            ))
            trade.append(_paired(
                by_arm, seeds, arch, 'det_int8_index_prng', 'det_int16_index_prng', 'jitter_1e-3', 'comm_bytes_per_token',
            ))
        families['int8_vs_int16_jitter_1e-3'] = i48.holm_bonferroni(trade)

    counts = list(param_counts.values())
    spread = (max(counts) - min(counts)) / float(min(counts)) if counts else 0.0
    return {
        'seeds': list(seeds),
        'param_counts': param_counts,
        'param_spread': spread,
        'arms': arms,
        'paired_holm': families,
        'rule': PREREGISTERED_RULE,
    }


def _paired(
    by_arm: dict[tuple[str, str, str], dict[int, dict[str, Any]]],
    seeds: Sequence[int],
    arch: str,
    regime_a: str,
    regime_b: str,
    condition: str,
    metric: str,
) -> dict[str, Any]:
    left = [by_arm[(arch, regime_a, condition)][seed]['metrics'][metric] for seed in seeds]
    right = [by_arm[(arch, regime_b, condition)][seed]['metrics'][metric] for seed in seeds]
    summary = i48.paired_t_summary([float(v) for v in left], [float(v) for v in right])
    summary['comparison'] = f'{arch}: {regime_a} - {regime_b} [{condition}]'
    summary['arch'] = arch
    summary['regime_a'] = regime_a
    summary['regime_b'] = regime_b
    summary['condition'] = condition
    summary['metric'] = metric
    return summary


def _collect_honest_scores(
    deltas: Sequence[Any],
    arch: str,
    calibration_scales: Calibration,
    jitter: float,
    seed: int,
    step: int,
) -> dict[str, list[tuple[float, float, float]]]:
    jittered = [
        apply_jitter(delta, jitter, mix_key(seed, step, peer, 17))
        for peer, delta in enumerate(deltas)
    ]
    fallback = _leaf_max_abs(_median_tree(jittered))
    scored: dict[str, list[tuple[float, float, float]]] = {'fp32': [], 'int16': [], 'int8': []}
    fp32_flags_center = flatten_sorted(_median_tree(jittered))
    for tree in jittered:
        scored['fp32'].append(vector_scores(flatten_sorted(tree), fp32_flags_center))
    for name, qmax in (('int16', INT16_QMAX), ('int8', INT8_QMAX)):
        dequant = []
        for peer, tree in enumerate(jittered):
            quantized, scales, _sat = quantize_tree(
                tree, arch, qmax, calibration_scales, mix_key(seed, step, peer, 5), fallback,
            )
            dequant.append(dequantize_tree(quantized, scales))
        center = flatten_sorted(_median_tree(dequant))
        for tree in dequant:
            scored[name].append(vector_scores(flatten_sorted(tree), center))
    return scored


def _empty_scale_calibration(max_abs: dict[str, dict[str, float]]) -> Calibration:
    wide = SpaceThresholds(tol_rel = 1e9, cos_min = -1.0, norm_lo = 0.0, norm_hi = 1e9)
    return Calibration(
        max_abs = max_abs,
        fp32 = wide,
        int16 = wide,
        int8 = wide,
        replica_tol_int16 = 1e9,
        replica_tol_int8 = 1e9,
        allow_missing_scales = False,
        source = 'scale-pass',
    )


def select_calibration(
    max_abs: dict[str, dict[str, float]],
    space_scores: dict[str, list[tuple[float, float, float]]],
    replica_rels: dict[str, list[float]],
) -> Calibration:
    def space_from(name: str) -> SpaceThresholds:
        rows = space_scores[name]
        return select_space(
            [row[0] for row in rows],
            [row[1] for row in rows],
            [row[2] for row in rows],
        )

    return Calibration(
        max_abs = max_abs,
        fp32 = space_from('fp32'),
        int16 = space_from('int16'),
        int8 = space_from('int8'),
        replica_tol_int16 = select_replica_tol(replica_rels['int16']),
        replica_tol_int8 = select_replica_tol(replica_rels['int8']),
        allow_missing_scales = False,
        source = 'dev-seeds-' + '-'.join(str(s) for s in DEV_SEEDS),
    )


def run_d47_calibration(
    *,
    seeds: Sequence[int] = DEV_SEEDS,
    output_path: Path,
    hp: D47Hyperparams | None = None,
) -> dict[str, Any]:
    """Fit scales and thresholds on dev seeds. Does not read held-out seeds."""

    if hp is None:
        hp = D47Hyperparams()
    checked = verify_d47_seed_split(seeds, 'dev')
    output_path = i48.guard_output_path(Path(output_path), 'dev')
    configs = build_d47_stack_configs(hp)
    max_abs: dict[str, dict[str, float]] = {arch: {} for arch in D47_ARCH_ORDER}
    stored: list[tuple[str, int, int, list[Any]]] = []
    t0 = time.perf_counter()
    for seed in checked:
        datasets = build_d47_datasets(seed, hp)
        for arch in D47_ARCH_ORDER:
            print(f'[calibrate seed={seed} arch={arch}]', flush = True)
            config = configs[arch]
            peers = [build_stack_model(config, model_seed = seed) for _ in range(hp.n_peers)]
            template = _copy_tree(peers[0].trainable_parameters())
            for peer in peers[1:]:
                _assign(peer, template)
            outer = _arrays(template)
            for step_idx, batch in enumerate(datasets['phase1_batches']):
                shards = [batch[peer::hp.n_peers] or batch[:1] for peer in range(hp.n_peers)]
                for peer, shard in zip(peers, shards):
                    i48.bptt_batch_update(peer, shard, grad_clip = hp.grad_clip)
                sync = ((step_idx + 1) % hp.inner_steps == 0) or (step_idx + 1 == len(datasets['phase1_batches']))
                if not sync:
                    continue
                deltas = []
                for peer in peers:
                    delta = _copy_tree(util.tree_map(
                        lambda param, base_param: param - base_param,
                        _arrays(peer.trainable_parameters()),
                        outer,
                    ))
                    deltas.append(delta)
                    for path, value in _leaf_max_abs(delta).items():
                        max_abs[arch][path] = max(max_abs[arch].get(path, 0.0), value)
                stored.append((arch, seed, step_idx, deltas))
                update = _mean_tree(deltas)
                outer = _add_update(outer, update, hp.outer_lr)
                installed = _install_arrays(template, outer)
                for peer in peers:
                    _assign(peer, installed)

    scale_cal = _empty_scale_calibration(max_abs)
    space_scores: dict[str, list[tuple[float, float, float]]] = {'fp32': [], 'int16': [], 'int8': []}
    replica_rels: dict[str, list[float]] = {'int16': [], 'int8': []}
    for arch, seed, step_idx, deltas in stored:
        scored = _collect_honest_scores(deltas, arch, scale_cal, jitter = 1e-3, seed = seed, step = step_idx)
        for name in space_scores:
            space_scores[name].extend(scored[name])
        probe = replica_probe(
            deltas[0],
            jitter = 1e-3,
            attack = None,
            arch = arch,
            calibration = scale_cal,
            seed = seed,
            step = step_idx,
        )
        # Recompute replica relative errors directly so the tolerance is the
        # max observed replica deviation, not a saturated 1e9 placeholder.
        for bits, qmax in (('int16', INT16_QMAX), ('int8', INT8_QMAX)):
            replicas = [
                apply_jitter(deltas[0], 1e-3, mix_key(seed, step_idx, peer, 91, qmax))
                for peer in range(N_PEERS)
            ]
            fallback = _leaf_max_abs(_median_tree(replicas))
            dequant = []
            for peer, replica in enumerate(replicas):
                quantized, scales, _sat = quantize_tree(
                    replica, arch, qmax, scale_cal, mix_key(seed, step_idx, peer, 95, qmax), fallback,
                )
                dequant.append(dequantize_tree(quantized, scales))
            center = flatten_sorted(_median_tree(dequant))
            for tree in dequant:
                rel, _cos, _nr = vector_scores(flatten_sorted(tree), center)
                replica_rels[bits].append(rel)
        del probe

    calibration = select_calibration(max_abs, space_scores, replica_rels)
    payload = {
        'benchmark': 'w27_d47_calibration',
        'mode': 'dev',
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'wall_sec': time.perf_counter() - t0,
        'calibration': calibration_to_dict(calibration),
        'n_honest_scores': {name: len(rows) for name, rows in space_scores.items()},
        'n_replica_rels': {name: len(rows) for name, rows in replica_rels.items()},
    }
    output_path.write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')
    snippet = render_frozen_snippet(calibration)
    snippet_path = output_path.with_suffix('.snippet.py')
    snippet_path.write_text(snippet, encoding = 'utf-8')
    return payload


def render_frozen_snippet(calibration: Calibration) -> str:
    body = json.dumps(calibration_to_dict(calibration), indent = 2)
    return (
        '# Generated from DEV_SEEDS only. Paste into FROZEN_CALIBRATION.\n'
        f'# rule: {PREREGISTERED_RULE}\n'
        f'CALIBRATION_JSON = r"""{body}"""\n'
    )


def calibration_from_dict(payload: dict[str, Any]) -> Calibration:
    def space(name: str) -> SpaceThresholds:
        row = payload[name]
        return SpaceThresholds(
            tol_rel = float(row['tol_rel']),
            cos_min = float(row['cos_min']),
            norm_lo = float(row['norm_lo']),
            norm_hi = float(row['norm_hi']),
        )

    return Calibration(
        max_abs = {arch: {path: float(value) for path, value in table.items()} for arch, table in payload['max_abs'].items()},
        fp32 = space('fp32'),
        int16 = space('int16'),
        int8 = space('int8'),
        replica_tol_int16 = float(payload['replica_tol_int16']),
        replica_tol_int8 = float(payload['replica_tol_int8']),
        allow_missing_scales = bool(payload.get('allow_missing_scales', False)),
        source = str(payload.get('source', 'dev')),
    )


def _d47_seed_worker(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    seed, configs, hp, calibration = args
    if hasattr(mx, 'set_num_threads'):
        mx.set_num_threads(4)
    datasets = build_d47_datasets(seed, hp)
    rows = []
    for arch in D47_ARCH_ORDER:
        for regime in D47_REGIME_ORDER:
            for condition in D47_CONDITION_ORDER:
                row = run_regime_seed(arch, regime, condition, configs[arch], seed, datasets, hp, calibration)
                rows.append(row)
                metrics = row['metrics']
                ar = metrics['attacker_rejection_rate']
                ar_text = 'na' if ar is None else f'{ar:.2f}'
                print(
                    f"[seed={seed} {arch:5s} {regime:32s} {condition:16s}] "
                    f"bpb={metrics['prose_bpb']:.3f} assoc={metrics['assoc_recall_acc'] * 100:5.1f}% "
                    f"fr={metrics['false_rejection_rate']:.2f} ar={ar_text} "
                    f"B/tok={metrics['comm_bytes_per_token']:.2f} tps={metrics['train_tokens_per_sec']:.0f}",
                    flush = True,
                )
    return rows


def run_d47_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    lock_path: Path | None = None,
    hp: D47Hyperparams | None = None,
    calibration: Calibration | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    if hp is None:
        hp = D47Hyperparams()
    if calibration is None:
        calibration = active_calibration()
    if mode == 'held_out':
        validation.require(not calibration.allow_missing_scales, 'held-out requires frozen scales')
        validation.require(calibration.max_abs, 'held-out requires a non-empty scale table')
        validation.require('dev-seeds' in calibration.source, 'held-out calibration must come from dev seeds')
    checked = verify_d47_seed_split(seeds, mode)
    output_path = i48.guard_output_path(Path(output_path), mode)
    if mode == 'held_out':
        validation.require(lock_path is not None, 'held_out mode requires lock_path')
        acquire_heldout_lock(Path(lock_path))

    configs = build_d47_stack_configs(hp)
    t0 = time.perf_counter()
    worker_args = [(seed, configs, hp, calibration) for seed in checked]
    runs: list[dict[str, Any]] = []
    max_workers = max(1, min(int(workers), len(checked)))
    if max_workers == 1:
        for item in worker_args:
            runs.extend(_d47_seed_worker(item))
    else:
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers = max_workers, mp_context = context) as pool:
            for chunk in pool.map(_d47_seed_worker, worker_args):
                runs.extend(chunk)
    summary = summarize_d47_runs(runs, checked)
    payload = {
        'benchmark': 'w27_d47_deterministic_int_byzantine',
        'mode': mode,
        'hyperparams': asdict(hp),
        'calibration': calibration_to_dict(calibration),
        'wall_sec': time.perf_counter() - t0,
        'summary': summary,
        'runs': runs,
    }
    Path(output_path).write_text(json.dumps(payload, indent = 2) + '\n', encoding = 'utf-8')
    return payload

_FROZEN_JSON = r"""{
  "max_abs": {
    "tmt0": {
      "encoder.embed.weight": 0.13187801837921143,
      "decoder.decode.weight": 0.1295265108346939,
      "decoder.decode.bias": 0.12552297115325928,
      "blocks.0.decay": 0.1258929967880249,
      "blocks.0.norm.weight": 0.12245261669158936,
      "blocks.0.norm.bias": 0.12423281371593475,
      "blocks.0.weights.weight": 0.132106214761734,
      "blocks.1.decay": 0.12636113166809082,
      "blocks.1.norm.weight": 0.12970829010009766,
      "blocks.1.norm.bias": 0.1297902762889862,
      "blocks.1.weights.weight": 0.12898117303848267,
      "blocks.2.decay": 0.12848442792892456,
      "blocks.2.norm.weight": 0.12540161609649658,
      "blocks.2.norm.bias": 0.12338873744010925,
      "blocks.2.weights.weight": 0.1313551366329193,
      "blocks.3.decay": 0.1259424388408661,
      "blocks.3.norm.weight": 0.12577539682388306,
      "blocks.3.norm.bias": 0.12204886972904205,
      "blocks.3.weights.weight": 0.1289372742176056
    },
    "gdn": {
      "encoder.embed.weight": 0.12730838358402252,
      "decoder.decode.weight": 0.13164477050304413,
      "decoder.decode.bias": 0.12717697024345398,
      "blocks.0.decay_logit": 0.10754203796386719,
      "blocks.0.norm.weight": 0.13094806671142578,
      "blocks.0.norm.bias": 0.12330552935600281,
      "blocks.0.q_proj.weight": 0.1290343850851059,
      "blocks.0.k_proj.weight": 0.12936927378177643,
      "blocks.0.v_proj.weight": 0.12736620008945465,
      "blocks.0.beta_proj.weight": 0.13005083799362183,
      "blocks.0.beta_proj.bias": 0.11733948439359665,
      "blocks.0.out_proj.weight": 0.13009139895439148,
      "blocks.0.ffn_norm.weight": 0.12393492460250854,
      "blocks.0.ffn_norm.bias": 0.12688449025154114,
      "blocks.0.ffn.weight": 0.13027459383010864,
      "blocks.1.decay_logit": 0.11678051948547363,
      "blocks.1.norm.weight": 0.12360703945159912,
      "blocks.1.norm.bias": 0.13105487823486328,
      "blocks.1.q_proj.weight": 0.13176384568214417,
      "blocks.1.k_proj.weight": 0.12968096137046814,
      "blocks.1.v_proj.weight": 0.13010814785957336,
      "blocks.1.beta_proj.weight": 0.12798427045345306,
      "blocks.1.beta_proj.bias": 0.12419333308935165,
      "blocks.1.out_proj.weight": 0.13155168294906616,
      "blocks.1.ffn_norm.weight": 0.12352287769317627,
      "blocks.1.ffn_norm.bias": 0.12700533866882324,
      "blocks.1.ffn.weight": 0.1304469257593155,
      "blocks.2.decay_logit": 0.11840662360191345,
      "blocks.2.norm.weight": 0.1257319450378418,
      "blocks.2.norm.bias": 0.12523207068443298,
      "blocks.2.q_proj.weight": 0.1288662850856781,
      "blocks.2.k_proj.weight": 0.1308373659849167,
      "blocks.2.v_proj.weight": 0.12955592572689056,
      "blocks.2.beta_proj.weight": 0.13045087456703186,
      "blocks.2.beta_proj.bias": 0.11171133071184158,
      "blocks.2.out_proj.weight": 0.12996633350849152,
      "blocks.2.ffn_norm.weight": 0.131034255027771,
      "blocks.2.ffn_norm.bias": 0.12904015183448792,
      "blocks.2.ffn.weight": 0.1312374472618103,
      "blocks.3.decay_logit": 0.11098548024892807,
      "blocks.3.norm.weight": 0.12995505332946777,
      "blocks.3.norm.bias": 0.12477022409439087,
      "blocks.3.q_proj.weight": 0.1286003738641739,
      "blocks.3.k_proj.weight": 0.13112208247184753,
      "blocks.3.v_proj.weight": 0.12866362929344177,
      "blocks.3.beta_proj.weight": 0.12773719429969788,
      "blocks.3.beta_proj.bias": 0.11809486150741577,
      "blocks.3.out_proj.weight": 0.1313531994819641,
      "blocks.3.ffn_norm.weight": 0.1214447021484375,
      "blocks.3.ffn_norm.bias": 0.12595537304878235,
      "blocks.3.ffn.weight": 0.129698246717453
    }
  },
  "fp32": {
    "tol_rel": 2.1940936410347085,
    "cos_min": 0.3845901829761425,
    "norm_lo": 0.7624863662529296,
    "norm_hi": 2.431985717251325
  },
  "int16": {
    "tol_rel": 2.194088279640526,
    "cos_min": 0.38458914376903613,
    "norm_lo": 0.7624951748358287,
    "norm_hi": 2.4319825728954303
  },
  "int8": {
    "tol_rel": 2.1953854840099694,
    "cos_min": 0.3846476371049057,
    "norm_lo": 0.7636026085979672,
    "norm_hi": 2.430845198756554
  },
  "replica_tol_int16": 0.0013578828707393768,
  "replica_tol_int8": 0.015919223653030164,
  "allow_missing_scales": false,
  "source": "dev-seeds-11-22-33",
  "rule": "Dev seeds (11, 22, 33) only. Per-tensor pow2 scale covers max |honest delta| * 1.25. tol_rel = max honest rel-L2 * 1.25; cos_min = min honest cosine - 0.02; norm band = honest norm-ratio expanded by 1.25; 1e-8 slack. Attacks do not tighten the region. Replica tolerance uses the same margin on 1e-3 GPU-jitter replicas and does not drop data-parallel peers."
}"""
FROZEN_CALIBRATION = calibration_from_dict(json.loads(_FROZEN_JSON))
