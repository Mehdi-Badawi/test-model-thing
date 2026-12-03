"""Wave 31 / D#47: cryptographically bound gradient verification vs lightweight committed checks.

Question (D#47, `doctor112-1`): a ZK proof must express the training step *inside* the proof system, bound to
`(weights, inputs, submitted gradient)`. What does that cost (constraints, witness, wall-clock) and how does it scale
with width, compared with (a) hash commitments alone, (b) a Fiat-Shamir random-projection check and (c) probabilistic
deterministic-replica spot checks (`p_audit`)?

What is REAL here (executed, measured):
  * a deterministic fixed-point step reference (`g_int = rint(grad * 2**FIXED_BITS)`, `int64`) of the real `tmt0` / `gdn`
    backbones; honest replicas must reproduce it with 0 integer drift;
  * real SHA-256 commitments to `(weights_hash, batch_hash, grad_hash)`;
  * a real `full_backprop_zk_bound` RELATION CHECK (exact replica re-execution of the committed step, int-for-int);
  * a real `freivalds_grad_projection` check: `k` Fiat-Shamir directions `u_i` (seeded by the commitment), the claimed
    directional derivative `<u_i, g>` is compared with the forward-mode JVP of the batch loss. This is sound end-to-end
    (no trusted witness) but is NOT cheaper than re-execution, see the report;
  * real `deterministic_spotcheck` audits with `p_audit` coins.
What is NOT here: no proof system, no prover, no succinct verifier. `constraints` are an analytic ARITHMETIZATION COUNT
(see `step_arithmetic`), not a measured prover time. The report says so wherever it matters.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.utils as util

import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.hybrid import build_stack_model
from tmt.runtime.i48_benchmark import (
    _clip_grads,
    _pad_batch,
    _weighted_example,
    forward_batched_logits,
    generate_prose_doc,
    holm_bonferroni,
    paired_t_summary,
)

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (28701, 28712, 28723, 28734, 28745)

BACKBONES: tuple[str, ...] = ('tmt0', 'gdn')
DIMS: tuple[int, ...] = (64, 128, 256)
LAYERS = 2
VOCAB = 257
GDN_HEADS = 2
GDN_RANK = 4

FIXED_BITS = 20
SCALE = float(1 << FIXED_BITS)

ATTACKS: tuple[str, ...] = ('benign', 'sign_flip', 'scale_10x', 'stealth_poison_0.2x', 'post_commit_equivocation')
POISON_ATTACKS: tuple[str, ...] = ATTACKS[1:]
CONTENT_ATTACKS: tuple[str, ...] = ('sign_flip', 'scale_10x', 'stealth_poison_0.2x')  # poison is consistent with its commitment
EQUIVOCATION = 'post_commit_equivocation'

# mechanism -> (family, parameter)
MECHANISMS: dict[str, tuple[str, float]] = {
    'unverified_mean': ('none', 0.0),
    'commit_only': ('commit', 0.0),
    'full_backprop_zk_bound': ('zk', 0.0),
    'freivalds_k4': ('freivalds', 4),
    'freivalds_k16': ('freivalds', 16),
    'spotcheck_p0.10': ('spot', 0.10),
    'spotcheck_p0.25': ('spot', 0.25),
    'spotcheck_p0.50': ('spot', 0.50),
}
MECH_ORDER: tuple[str, ...] = tuple(MECHANISMS)
BASELINE = 'unverified_mean'
CHALLENGERS: tuple[str, ...] = tuple(m for m in MECH_ORDER if m != BASELINE)

# (a, b) reported as `a - b` inside one Holm family each
COMPARISONS: tuple[tuple[str, str], ...] = tuple((m, BASELINE) for m in CHALLENGERS) + (
    ('full_backprop_zk_bound', 'freivalds_k16'),
    ('freivalds_k16', 'spotcheck_p0.50'),
    ('spotcheck_p0.50', 'spotcheck_p0.10'),
)
HOLM_METRICS: tuple[str, ...] = ('detect_rate', 'bpb_under_attack', 'overhead_ratio')

# preregistered thresholds (see docs/w31-d47-zk-bound-vs-spotcheck-prereg.md)
FREIVALDS_DETECT_MIN = 0.99
SPOT_CI_Z = 2.576  # two-sided 99% for the binomial calibration check
EXPONENT_BAND = (1.0, 2.0)

@dataclass(frozen = True)
class Hyperparams:
    rounds: int = 8
    clients: int = 3  # clients 0..C-2 honest, client C-1 is the (possibly Byzantine) attacker
    batch_seqs: int = 3
    prose_sentences: int = 1
    eval_docs: int = 8
    eval_sentences: int = 2
    lr: float = 0.3
    grad_clip: float = 2.0
    freivalds_tol: float = 1e-2  # relative |claimed - jvp| / scale, calibrated on dev honest gradients and then frozen
    micro_reps: int = 3
    spread: int = 32

# Guards

def verify_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked: validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')
    validation.require(set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & set(HELDOUT_SEEDS))
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(checked == HELDOUT_SEEDS, f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}')
    return checked

def acquire_heldout_lock(path: Path) -> Path:
    """Create the single-attempt lock with `O_EXCL`. A second attempt fails even after a crash."""

    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise validation.ValidationError(f'single-attempt held-out lock already exists at {path}') from error

    with os.fdopen(fd, 'w') as handle:
        json.dump({'pid': os.getpid(), 'seeds': list(HELDOUT_SEEDS), 'created_unix': time.time()}, handle)
        handle.write('\n')
    return path

def guard_output(path: Path) -> Path:
    """`--out` refusal guard: never overwrite an existing artifact (dev or held-out); creation itself is `O_EXCL` later."""

    path = Path(path)
    if path.exists(): raise FileExistsError(f'refusing to overwrite existing artifact {path}')
    return path

# Models, data

def backbone_config(backbone: str, dim: int, hp: Hyperparams) -> Config:
    validation.require(backbone in BACKBONES, f'unknown backbone {backbone!r}')
    config: Config = {
        'dim': dim, 'layers': LAYERS, 'spread': hp.spread, 'block': backbone, 'block_stack': (backbone,) * LAYERS,
        'loss': 'ceonly', 'temp': 0.75, 'lr': (1, 1000, 3e-3),
    }
    if backbone == 'gdn':
        config['heads'] = GDN_HEADS
        config['rank'] = GDN_RANK
    return config

def _int_seed(*parts: Any) -> int:
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little')

def client_batch(seed: int, rnd: int, client: int, hp: Hyperparams) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]:
    """Public deterministic batch assignment (the data-availability assumption for replica audits)."""

    rng = random.Random(_int_seed('batch', seed, rnd, client))
    return [_weighted_example(generate_prose_doc(rng, 'train', hp.prose_sentences), (), 1.0) for _ in range(hp.batch_seqs)]

def eval_docs(seed: int, hp: Hyperparams) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]:
    rng = random.Random(_int_seed('eval', seed))
    return [_weighted_example(generate_prose_doc(rng, 'eval', hp.eval_sentences), (), 1.0) for _ in range(hp.eval_docs)]

class StepRef:
    """Deterministic fixed-point step reference around one real backbone. State = flat parameter arrays."""

    def __init__(self, backbone: str, dim: int, seed: int, hp: Hyperparams) -> None:
        self.backbone, self.dim, self.hp = backbone, dim, hp
        self.model = build_stack_model(backbone_config(backbone, dim, hp), model_seed = seed)
        flat = util.tree_flatten(self.model.trainable_parameters())
        self.names: list[str] = [k for k, _ in flat]
        self.shapes: list[tuple[int, ...]] = [tuple(a.shape) for _, a in flat]
        self.init: list[mx.array] = [a for _, a in flat]
        self.param_count = sum(a.size for a in self.init)

    def _loss(self, arrays: Sequence[mx.array], batch: tuple[mx.array, mx.array, mx.array]) -> mx.array:
        in_ids, tgt_ids, weights = batch
        self.model.update(util.tree_unflatten(list(zip(self.names, arrays))))
        logits = forward_batched_logits(self.model, in_ids)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
        t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
        nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, tgt_ids]
        return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

    @staticmethod
    def pack(batch: Sequence[Any]) -> tuple[mx.array, mx.array, mx.array]:
        in_ids, tgt_ids, weights, _ = _pad_batch(batch)
        return in_ids, tgt_ids, weights

    def loss_and_grad(self, arrays: Sequence[mx.array], batch: tuple[mx.array, mx.array, mx.array]) -> tuple[float, list[mx.array]]:
        fn = mx.value_and_grad(lambda *a: self._loss(a, batch), argnums = tuple(range(len(arrays))))
        loss, grads = fn(*arrays)
        mx.eval(loss, grads)
        return float(loss.item()), list(grads)

    def jvp_batch(self, arrays: Sequence[mx.array], batch: tuple[mx.array, mx.array, mx.array], tangents: Sequence[mx.array]) -> list[float]:
        """Directional derivatives of the batch loss along each of `k` stacked tangent trees (leading axis = k)."""

        def one(*ts: mx.array) -> mx.array: return mx.jvp(lambda *a: self._loss(a, batch), list(arrays), list(ts))[1][0]

        out = mx.vmap(one, in_axes = tuple(0 for _ in arrays))(*tangents)
        mx.eval(out)
        return [float(v) for v in out.tolist()]

    def eval_bpb(self, arrays: Sequence[mx.array], docs: Sequence[Any]) -> float:
        in_ids, tgt_ids, weights = self.pack(docs)
        self.model.update(util.tree_unflatten(list(zip(self.names, arrays))))
        logits = forward_batched_logits(self.model, in_ids)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
        t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
        nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, tgt_ids]
        mask = (weights > 0).astype(mx.float32)
        bits = mx.sum(nll * mask) / (math.log(2.0) * mx.maximum(mx.sum(mask), 1.0))
        mx.eval(bits)
        return float(bits.item())

# Fixed point, hashing, commitments

def quantize(grads: Sequence[mx.array]) -> list[mx.array]:
    """Deterministic fixed-point step output: exact float64-free arithmetic (`x * 2**-20` is exact in fp32), `rint`, `int64`."""

    out = [mx.round(g.astype(mx.float32) * SCALE).astype(mx.int64) for g in grads]
    mx.eval(out)
    return out

def tree_hash(arrays: Sequence[mx.array], salt: bytes = b'') -> str:
    h = hashlib.sha256(salt)
    for a in arrays:
        mx.eval(a)
        h.update(struct.pack('<B', len(a.shape)))
        h.update(b''.join(struct.pack('<q', int(s)) for s in a.shape))
        h.update(bytes(memoryview(a)))
    return h.hexdigest()

def batch_hash(batch: Sequence[Any]) -> str:
    h = hashlib.sha256()
    for inputs, targets, weights in batch:
        h.update(struct.pack(f'<{len(inputs)}i', *inputs))
        h.update(struct.pack(f'<{len(targets)}i', *targets))
        h.update(struct.pack(f'<{len(weights)}f', *weights))
    return h.hexdigest()

def commitment(weights_hash: str, batch_digest: str, grad_hash: str) -> str:
    return hashlib.sha256(bytes.fromhex(weights_hash) + bytes.fromhex(batch_digest) + bytes.fromhex(grad_hash)).hexdigest()

def dequantize(ints: Sequence[mx.array]) -> list[mx.array]: return [i.astype(mx.float32) / SCALE for i in ints]

def int_norm(ints: Sequence[mx.array]) -> float:
    return math.sqrt(sum(float(mx.sum(i.astype(mx.float32) ** 2).item()) for i in ints)) / SCALE

# Byzantine payloads (operate on the exact integer step output)

def stealth_flip(ints: Sequence[mx.array], fraction: float = 0.2) -> list[mx.array]:
    """Negate the largest-magnitude coordinates of every leaf until `fraction` of that leaf's squared-norm energy is flipped.

    The norm is preserved exactly (a sign flip) so norm screens pass, and the cosine to the honest gradient is `1 - 2 * fraction`
    (0.6 for the 0.2 attack): a subtle, still positively aligned poison rather than an outright reversal.
    """

    out = []
    for a in ints:
        flat = a.reshape((-1,))
        order = mx.argsort(-mx.abs(flat))
        energy = mx.cumsum((flat[order].astype(mx.float32) / SCALE) ** 2)
        k = mx.sum((energy < fraction * energy[-1]).astype(mx.int32)).item() + 1  # first prefix reaching the energy target
        mask = mx.zeros(flat.shape, dtype = mx.bool_)
        mask[order[:int(k)]] = True
        out.append(mx.where(mask, -flat, flat).reshape(a.shape))
    mx.eval(out)
    return out

def poison(attack: str, honest: Sequence[mx.array]) -> list[mx.array]:
    if attack in ('benign',): return list(honest)
    if attack in ('sign_flip', EQUIVOCATION): return [-a for a in honest]
    if attack == 'scale_10x': return [a * 10 for a in honest]
    if attack == 'stealth_poison_0.2x': return stealth_flip(honest, 0.2)
    raise validation.ValidationError(f'unknown attack {attack!r}')

def payload_key(attack: str) -> str:
    """Attacks with identical submitted content share one cached payload (equivocation submits the sign-flip content)."""

    return 'sign_flip' if attack == EQUIVOCATION else attack

# Arithmetization accountant (analytic, exact for the stated gate model)

def step_arithmetic(backbone: str, dim: int, tokens: int, *, vocab: int = VOCAB, layers: int = LAYERS) -> dict[str, Any]:
    """Exact gate counts of the batch-loss gradient step `g = grad L(w; batch)` in a fixed-point R1CS-style model.

    Gate model (declared assumptions, not measurements):
      * one multiplication constraint per multiply of two non-constant values (sums are free linear combinations);
      * one RESCALE lookup (range check for the `2**-FIXED_BITS` truncation) per product-accumulation OUTPUT scalar;
      * a nonlinear scalar evaluation (sigmoid/silu/exp/log/sqrt/inverse) = 1 lookup + 1 interpolation multiply + 1 rescale;
      * reverse-mode: every forward product costs exactly 2 backward products; every nonlinear evaluation costs one more
        derivative lookup and one more multiply. Constant operands (tokens, masks, loss weights) are ignored.
      * the recurrence is arithmetized as the scan (`s_t = d*s_{t-1} + e_t`), not the dense `T x T` kernel MLX evaluates.
      * witness scalars = one wire per constraint. SHA-256 binding is outside the circuit (public hash inputs).
    `tokens` is the padded `B*T` token count of the batch.
    """

    n, d, v = tokens, dim, vocab
    fwd_mult = fwd_lookup = fwd_nonlin = fwd_rescale = 0
    matmul_macs = 0  # forward matmul-only MACs (for the O(D^2)-vs-O(D^3) discussion)

    def mm(rows: int, inner: int, cols: int) -> None:
        nonlocal fwd_mult, fwd_rescale, matmul_macs
        fwd_mult += rows * inner * cols
        fwd_rescale += rows * cols
        matmul_macs += rows * inner * cols

    def prod(count: int) -> None:
        nonlocal fwd_mult, fwd_rescale
        fwd_mult += count
        fwd_rescale += count

    def nonlin(count: int) -> None:
        nonlocal fwd_lookup, fwd_nonlin
        fwd_lookup += count  # lookup; its multiply/rescale are added below via `fwd_nonlin`
        fwd_nonlin += count

    fwd_lookup += n * d  # embedding row lookups

    def layer_norm(count: int) -> None:  # per row of width d: square d, normalise d, affine d, one rsqrt + one reciprocal
        prod(3 * d * count)
        nonlin(2 * count)

    for _ in range(layers):
        if backbone == 'tmt0':
            nonlin(d)  # sigmoid(decay)
            prod(n * d)  # s_t = decay * s_{t-1} (+ enc_t)
            layer_norm(n)
            mm(n, d, d)
            nonlin(n * d)  # silu
        else:
            heads, rank = GDN_HEADS, GDN_RANK
            inner = heads * rank
            layer_norm(n)  # block norm
            mm(n, d, inner), mm(n, d, inner), mm(n, d, inner)  # q, k, v
            mm(n, d, heads)  # beta
            prod(2 * n * heads * rank), nonlin(2 * n * heads * 2)  # unit-normalise q and k
            nonlin(n * heads + heads)  # sigmoid(beta), sigmoid(decay)
            prod(n * heads * (4 * rank * rank + 2 * rank))  # memory scan: Mk, d*Mk, b*(.), d*M, outer, read
            mm(n, inner, d)  # out_proj
            layer_norm(n)  # ffn norm
            mm(n, d, d)
            nonlin(n * d)  # silu
    mm(n, d, v)  # decoder logits
    nonlin(n * v + n)  # logsumexp: exp per logit, log per token
    prod(n)  # loss weights

    fwd_mult += fwd_nonlin  # interpolation multiply per nonlinear evaluation
    fwd_rescale += fwd_nonlin
    bwd_mult = 2 * (fwd_mult - fwd_nonlin) + 2 * fwd_nonlin  # products ×2, nonlinear derivative multiply (1) + chain multiply (1)
    bwd_lookup = fwd_nonlin  # derivative table lookup
    bwd_rescale = 2 * fwd_rescale

    mult = fwd_mult + bwd_mult
    lookup = fwd_lookup + bwd_lookup
    rescale = fwd_rescale + bwd_rescale
    total = mult + lookup + rescale
    params = 2 * v * d + v + layers * (d * d + 3 * d) if backbone == 'tmt0' else None
    return {
        'tokens': n, 'dim': d, 'backbone': backbone,
        'forward_mult': fwd_mult, 'backward_mult': bwd_mult, 'mult': mult, 'lookup': lookup, 'rescale': rescale,
        'constraints': total, 'witness_scalars': total, 'witness_bytes': 8 * total,
        'forward_matmul_macs': matmul_macs, 'forward_nonlinear_evals': fwd_nonlin,
        'closed_form_params': params,
    }

def verifier_arithmetic(step: dict[str, Any], param_count: int, k: int) -> dict[str, int]:
    """Verifier-side gate counts: (a) re-execution, (b) end-to-end JVP projection (executed), (c) witness-Freivalds (analytic only).

    (b) shared-primal minimum: 1 forward + `k` tangent passes (tangent of a product costs 2 products, of a nonlinear eval 2)
        + `k * P` multiplies for `<u_i, g>`. The implementation recomputes the primal inside each vmapped lane, so measured
        wall-clock is higher than this lower bound.
    (c) NOT executed: Freivalds on a committed witness checks each matmul `Y = X W` as `Y r = X (W r)`.
    """

    fwd = step['forward_mult']
    return {
        'reexecute_mult': step['mult'],
        'jvp_projection_mult': fwd + k * (2 * fwd) + k * param_count,
        'jvp_vs_reexecute_x1000': round(1000 * (fwd + k * (2 * fwd) + k * param_count) / max(1, step['mult'])),
    }

def witness_freivalds_macs(backbone: str, dim: int, tokens: int, k: int, *, vocab: int = VOCAB, layers: int = LAYERS) -> int:
    """Analytic (not executed) verifier MACs for projection-checking every forward matmul, its dX and its dW given a committed witness.

    For `Y = X W` with `X: n x a`, `W: a x b`: checking Y, dX = dY W^T and dW = X^T dY costs `3 * k * (a*b + n*a + n*b)`
    instead of `3 * n*a*b`. Non-matmul gates are recomputed by the verifier at their (linear in `n*d`) forward cost.
    """

    def check(n: int, a: int, b: int) -> int: return 3 * k * (a * b + n * a + n * b)

    n, d = tokens, dim
    total = check(n, d, vocab)
    for _ in range(layers):
        if backbone == 'tmt0': total += check(n, d, d)
        else:
            inner = GDN_HEADS * GDN_RANK
            total += 3 * check(n, d, inner) + check(n, d, GDN_HEADS) + check(n, inner, d) + check(n, d, d)
    return total

def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx_, my_ = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx_) * (b - my_) for a, b in zip(lx, ly)) / sum((a - mx_) ** 2 for a in lx)

# Verification mechanisms

def fiat_shamir_tangents(commit: str, shapes: Sequence[tuple[int, ...]], start: int, stop: int) -> list[mx.array]:
    """Projections `start..stop-1` as stacked Gaussian directions per parameter leaf. Direction `i` of leaf `j` is keyed by
    `SHA-256(commit, j, i)` (random-oracle idealisation: SHA-256 seeds an MLX PRG), so `k=4` is exactly the first four of `k=16`."""

    tangents = []
    for index, shape in enumerate(shapes):
        rows = [mx.random.normal(tuple(shape), key = mx.random.key(_int_seed('fs', commit, index, i) % (2 ** 63))) for i in range(start, stop)]
        tangents.append(mx.stack(rows, axis = 0))
    mx.eval(tangents)
    return tangents

def freivalds_scores(
    ref: StepRef, arrays: Sequence[mx.array], batch: tuple[mx.array, mx.array, mx.array], claimed: Sequence[mx.array], commit: str,
    start: int, stop: int,
) -> list[float]:
    """Per-projection relative discrepancy `|<u_i, g_claimed> - JVP_i| / sqrt(sum_j (u_ij g_j)^2)` for `i in [start, stop)`."""

    tangents = fiat_shamir_tangents(commit, ref.shapes, start, stop)
    jvps = ref.jvp_batch(arrays, batch, tangents)
    scores = []
    for i in range(stop - start):
        dot = sum(float(mx.sum(t[i] * g).item()) for t, g in zip(tangents, claimed))
        scale = math.sqrt(sum(float(mx.sum((t[i] * g) ** 2).item()) for t, g in zip(tangents, claimed)))
        scores.append(abs(dot - jvps[i]) / max(scale, 1e-30))
    return scores

def audit_coin(seed: int, cell: str, mechanism: str, attack: str, rnd: int, client: int, p: float) -> bool:
    """Aggregator-secret audit coin (independent of the submitted gradient; deterministic for replay)."""

    return (_int_seed('audit', seed, cell, mechanism, attack, rnd, client) % 1_000_000) / 1_000_000 < p

# Wilson interval + binomial calibration

def wilson(successes: int, n: int, z: float = SPOT_CI_Z) -> tuple[float, float]:
    if n == 0: return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

# Federated simulation of one (seed, backbone, dim) cell

class Cell:
    def __init__(self, seed: int, backbone: str, dim: int, hp: Hyperparams) -> None:
        self.seed, self.backbone, self.dim, self.hp = seed, backbone, dim, hp
        self.ref = StepRef(backbone, dim, seed, hp)
        self.eval = eval_docs(seed, hp)
        self.honest_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
        self.payload_cache: dict[tuple[str, int, int, str], dict[str, Any]] = {}
        self.fv_cache: dict[tuple[str, int, int, str], list[float]] = {}
        self.parity_checks = 0
        self.parity_mismatches = 0
        self.replica_reexec = 0
        self.attack_norm_ratio: dict[str, list[float]] = {a: [] for a in POISON_ATTACKS}
        self.attack_cosine: dict[str, list[float]] = {a: [] for a in POISON_ATTACKS}

    # state identity = content hash of the weights (+ round); re-derivable by anyone holding the weights
    def honest(self, state: str, arrays: Sequence[mx.array], rnd: int, client: int) -> dict[str, Any]:
        key = (state, rnd, client)
        if key in self.honest_cache: return self.honest_cache[key]

        batch = client_batch(self.seed, rnd, client, self.hp)
        packed = StepRef.pack(batch)
        t0 = time.perf_counter()
        loss, grads = self.ref.loss_and_grad(arrays, packed)
        ints = quantize(grads)
        seconds = time.perf_counter() - t0

        # independent replica re-execution: must match to 0 integer drift (checked on every distinct honest step)
        replica = quantize(self.ref.loss_and_grad(arrays, packed)[1])
        self.replica_reexec += 1
        self.parity_checks += 1
        gh = tree_hash(ints)
        if tree_hash(replica) != gh: self.parity_mismatches += 1

        row = {
            'batch': batch, 'packed': packed, 'loss': loss, 'ints': ints, 'grad_hash': gh,
            'batch_hash': batch_hash(batch), 'seconds': seconds, 'tokens': int(packed[0].shape[0] * packed[0].shape[1]),
        }
        self.honest_cache[key] = row
        return row

    def payload(self, state: str, arrays: Sequence[mx.array], rnd: int, client: int, attack: str) -> dict[str, Any]:
        name = payload_key(attack)
        key = (state, rnd, client, name)
        if key in self.payload_cache: return self.payload_cache[key]

        base = self.honest(state, arrays, rnd, client)
        ints = base['ints'] if name == 'benign' else poison(name, base['ints'])
        row = {'ints': ints, 'grad_hash': base['grad_hash'] if name == 'benign' else tree_hash(ints), 'name': name}
        if name != 'benign':
            honest_f, poison_f = dequantize(base['ints']), dequantize(ints)
            hn, pn = int_norm(base['ints']), int_norm(ints)
            dot = sum(float(mx.sum(a * b).item()) for a, b in zip(honest_f, poison_f))
            self.attack_norm_ratio[name].append(pn / max(hn, 1e-30))
            self.attack_cosine[name].append(dot / max(hn * pn, 1e-30))
        self.payload_cache[key] = row
        return row

    def freivalds(self, state: str, arrays: Sequence[mx.array], rnd: int, client: int, name: str, k: int) -> list[float]:
        """Scores of (at least) the first `k` projections, computed 4 first so a caught poison never pays for all 16."""

        scores = self.fv_cache.setdefault((state, rnd, client, name), [])
        tol = self.hp.freivalds_tol
        if any(s > tol for s in scores) or len(scores) >= k: return scores

        base = self.honest(state, arrays, rnd, client)
        pay = self.payload(state, arrays, rnd, client, name)
        commit = commitment(state, base['batch_hash'], pay['grad_hash'])
        claimed = dequantize(pay['ints'])
        for stop in ((4,) if k <= 4 else (4, 16)):
            if len(scores) >= stop: continue
            scores += freivalds_scores(self.ref, arrays, base['packed'], claimed, commit, len(scores), stop)
            if any(s > tol for s in scores): break
        return scores

    def verdict(
        self, mechanism: str, state: str, arrays: Sequence[mx.array], rnd: int, client: int, attack: str, committed: str, submitted: str
    ) -> tuple[bool, str]:
        """Accept/reject one submission. `committed` is the grad hash in the commitment; `submitted` the hash actually sent."""

        family, param = MECHANISMS[mechanism]
        if family == 'none': return True, 'accepted'
        if committed != submitted: return False, 'equivocation'  # every commitment-bearing mechanism re-hashes the submission
        if family == 'commit': return True, 'accepted'

        name = payload_key(attack) if client == self.hp.clients - 1 else 'benign'
        if family == 'zk' or (family == 'spot' and audit_coin(self.seed, f'{self.backbone}-{self.dim}', mechanism, attack, rnd, client, param)):
            honest = self.honest(state, arrays, rnd, client)
            self.replica_reexec += 1
            return (submitted == honest['grad_hash']), ('replica_mismatch' if submitted != honest['grad_hash'] else 'verified')
        if family == 'spot': return True, 'not_audited'
        # freivalds: reject iff any of the first k projections exceeds the frozen tolerance
        scores = self.freivalds(state, arrays, rnd, client, name, int(param))
        bad = any(s > self.hp.freivalds_tol for s in scores[:int(param)])
        return (not bad), ('projection_mismatch' if bad else 'verified')

    def run_scenario(self, mechanism: str, attack: str) -> dict[str, Any]:
        hp = self.hp
        arrays = list(self.ref.init)
        attacker = hp.clients - 1
        rows: list[dict[str, Any]] = []
        attacker_rounds = attacker_rejected = honest_submissions = honest_rejected = 0
        first_detect: int | None = None
        accepted_poison_rounds = 0

        for rnd in range(hp.rounds):
            state = tree_hash(arrays, salt = struct.pack('<q', rnd))
            accepted: list[list[mx.array]] = []
            for client in range(hp.clients):
                honest = self.honest(state, arrays, rnd, client)
                if client == attacker and attack != 'benign':
                    if attack == EQUIVOCATION:
                        pay = self.payload(state, arrays, rnd, client, attack)
                        committed, submitted, ints = honest['grad_hash'], pay['grad_hash'], pay['ints']  # commits honest, sends poison
                    else:
                        pay = self.payload(state, arrays, rnd, client, attack)
                        committed = submitted = pay['grad_hash']
                        ints = pay['ints']
                else:
                    committed = submitted = honest['grad_hash']
                    ints = honest['ints']

                ok, reason = self.verdict(mechanism, state, arrays, rnd, client, attack, committed, submitted)
                if client == attacker and attack != 'benign':
                    attacker_rounds += 1
                    if not ok:
                        attacker_rejected += 1
                        first_detect = rnd if first_detect is None else first_detect
                    else: accepted_poison_rounds += 1
                else:
                    honest_submissions += 1
                    honest_rejected += int(not ok)
                if ok: accepted.append(dequantize(ints))

            if accepted:
                mean = [sum(parts[i] for parts in accepted) / len(accepted) for i in range(len(arrays))]
                clipped = _clip_list(mean, hp.grad_clip)
                arrays = [w - hp.lr * g for w, g in zip(arrays, clipped)]
                mx.eval(arrays)

        bpb = self.ref.eval_bpb(arrays, self.eval)
        return {
            'mechanism': mechanism, 'attack': attack, 'final_bpb': bpb,
            'attacker_rounds': attacker_rounds, 'attacker_rejected': attacker_rejected,
            'honest_submissions': honest_submissions, 'honest_rejected': honest_rejected,
            'first_detect_round': first_detect, 'poison_rounds_accepted': accepted_poison_rounds,
        }

def _clip_list(arrays: Sequence[mx.array], max_norm: float) -> list[mx.array]:
    sq = sum(mx.sum(a * a) for a in arrays)
    scale = mx.minimum(mx.array(1.0), mx.array(max_norm) / mx.sqrt(mx.maximum(sq, 1e-12)))
    out = [a * scale for a in arrays]
    mx.eval(out)
    return out

# Microbenchmarks (verifier wall-clock), measured separately from the cached trajectory runs

def _median(xs: Sequence[float]) -> float:
    ordered = sorted(xs)
    return ordered[len(ordered) // 2]

def micro_timings(cell: Cell) -> dict[str, Any]:
    hp = cell.hp
    arrays = list(cell.ref.init)
    batch = client_batch(cell.seed, 0, 0, hp)
    packed = StepRef.pack(batch)
    tokens = int(packed[0].shape[0] * packed[0].shape[1])

    def timed(fn) -> float:
        samples = []
        for _ in range(hp.micro_reps):
            t0 = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - t0)
        return _median(samples)

    cell.ref.loss_and_grad(arrays, packed)  # warm-up (kernel compilation / allocator)
    ints_holder: dict[str, Any] = {}

    def step() -> None: ints_holder['ints'] = quantize(cell.ref.loss_and_grad(arrays, packed)[1])

    step_sec = timed(step)
    ints = ints_holder['ints']
    commit_sec = timed(lambda: commitment(tree_hash(arrays), batch_hash(batch), tree_hash(ints)))
    reexec_sec = timed(step)  # a replica / ZK witness-generation run is the same function
    fv = dequantize(ints)
    cm = commitment(tree_hash(arrays), batch_hash(batch), tree_hash(ints))
    fv4 = timed(lambda: freivalds_scores(cell.ref, arrays, packed, fv, cm, 0, 4))
    fv16 = timed(lambda: freivalds_scores(cell.ref, arrays, packed, fv, cm, 0, 16))
    return {
        'tokens': tokens, 'step_sec': step_sec, 'commit_sec': commit_sec, 'reexec_sec': reexec_sec,
        'freivalds_k4_sec': fv4, 'freivalds_k16_sec': fv16,
    }

def overhead_ratio(mechanism: str, timings: dict[str, Any], hp: Hyperparams) -> float:
    """Per-submission wall-clock ratio vs `unverified_mean` (= one gradient step): `(step + verifier) / step`."""

    family, param = MECHANISMS[mechanism]
    step = max(timings['step_sec'], 1e-9)
    extra = 0.0
    if family == 'none': extra = 0.0
    elif family == 'commit': extra = timings['commit_sec']
    elif family == 'zk': extra = timings['commit_sec'] + timings['reexec_sec']
    elif family == 'spot': extra = timings['commit_sec'] + param * timings['reexec_sec']
    elif family == 'freivalds': extra = timings['commit_sec'] + timings[f'freivalds_k{int(param)}_sec']
    return (step + extra) / step

# Cell + benchmark driver

def run_cell(job: tuple[int, str, int, Hyperparams]) -> dict[str, Any]:
    seed, backbone, dim, hp = job
    t0 = time.perf_counter()
    cell = Cell(seed, backbone, dim, hp)
    scenarios: list[dict[str, Any]] = []
    for attack in ATTACKS:
        for mechanism in MECH_ORDER:
            scenarios.append(cell.run_scenario(mechanism, attack))

    timings = micro_timings(cell)
    arithmetic = step_arithmetic(backbone, dim, timings['tokens'])
    verifier = {
        f'k{k}': {**verifier_arithmetic(arithmetic, cell.ref.param_count, k), 'witness_freivalds_macs': witness_freivalds_macs(backbone, dim, timings['tokens'], k)}
        for k in (4, 16)
    }
    ratios = {m: overhead_ratio(m, timings, hp) for m in MECH_ORDER}
    return {
        'seed': seed, 'backbone': backbone, 'dim': dim, 'param_count': cell.ref.param_count,
        'scenarios': scenarios, 'timings': timings, 'overhead_ratio': ratios, 'arithmetic': arithmetic, 'verifier_arithmetic': verifier,
        'parity': {'checks': cell.parity_checks, 'mismatches': cell.parity_mismatches, 'replica_reexec': cell.replica_reexec},
        'attack_geometry': {
            a: {'norm_ratio': sum(cell.attack_norm_ratio[a]) / max(1, len(cell.attack_norm_ratio[a])),
                'cosine': sum(cell.attack_cosine[a]) / max(1, len(cell.attack_cosine[a]))}
            for a in POISON_ATTACKS
        },
        'freivalds_scores_honest_max': max(
            (max(v) for (state, rnd, client, name), v in cell.fv_cache.items() if name == 'benign'), default = 0.0
        ),
        'freivalds_scores_poison_min': {
            a: min((max(v) for (state, rnd, client, name), v in cell.fv_cache.items() if name == a), default = None) for a in CONTENT_ATTACKS
        },
        'wall_sec': time.perf_counter() - t0,
    }

# Statistics

def _rate(scenarios: list[dict[str, Any]], mechanism: str, attacks: Sequence[str]) -> tuple[int, int]:
    rej = tot = 0
    for s in scenarios:
        if s['mechanism'] == mechanism and s['attack'] in attacks:
            rej += s['attacker_rejected']
            tot += s['attacker_rounds']
    return rej, tot

def summarize(cells: list[dict[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    per_seed: dict[str, dict[int, dict[str, float]]] = {m: {s: {} for s in seeds} for m in MECH_ORDER}
    pooled: dict[str, dict[str, Any]] = {m: {} for m in MECH_ORDER}

    for mech in MECH_ORDER:
        for s in seeds:
            mine = [c for c in cells if c['seed'] == s]
            rej = tot = 0
            bpbs, ratios = [], []
            for c in mine:
                r, t = _rate(c['scenarios'], mech, POISON_ATTACKS)
                rej, tot = rej + r, tot + t
                bpbs += [x['final_bpb'] for x in c['scenarios'] if x['mechanism'] == mech and x['attack'] in POISON_ATTACKS]
                ratios.append(c['overhead_ratio'][mech])
            per_seed[mech][s] = {'detect_rate': rej / max(1, tot), 'bpb_under_attack': sum(bpbs) / len(bpbs), 'overhead_ratio': sum(ratios) / len(ratios)}

        by_attack = {}
        for attack in ATTACKS:
            rej = tot = 0
            for c in cells:
                r, t = _rate(c['scenarios'], mech, (attack,))
                rej, tot = rej + r, tot + t
            lo, hi = wilson(rej, tot)
            by_attack[attack] = {'rejected': rej, 'rounds': tot, 'rate': rej / max(1, tot), 'wilson99_low': lo, 'wilson99_high': hi}
        honest_sub = sum(x['honest_submissions'] for c in cells for x in c['scenarios'] if x['mechanism'] == mech)
        honest_rej = sum(x['honest_rejected'] for c in cells for x in c['scenarios'] if x['mechanism'] == mech)
        benign_bpb = [x['final_bpb'] for c in cells for x in c['scenarios'] if x['mechanism'] == mech and x['attack'] == 'benign']
        first = [x['first_detect_round'] for c in cells for x in c['scenarios'] if x['mechanism'] == mech and x['attack'] in CONTENT_ATTACKS and x['first_detect_round'] is not None]
        pooled[mech] = {
            'by_attack': by_attack, 'honest_submissions': honest_sub, 'honest_rejected': honest_rej,
            'false_rejection_rate': honest_rej / max(1, honest_sub), 'benign_bpb': sum(benign_bpb) / len(benign_bpb),
            'mean_first_detect_round': (sum(first) / len(first)) if first else None, 'detections_with_first_round': len(first),
        }

    holm: dict[str, list[dict[str, Any]]] = {}
    if len(seeds) >= 2:
        for metric in HOLM_METRICS:
            family = []
            for a, b in COMPARISONS:
                row = paired_t_summary([per_seed[a][s][metric] for s in seeds], [per_seed[b][s][metric] for s in seeds])
                row.update({'comparison': f'{a} - {b}', 'arm_a': a, 'arm_b': b, 'metric': metric})
                family.append(row)
            holm[metric] = holm_bonferroni(family)

    return {'seeds': list(seeds), 'per_seed': per_seed, 'pooled': pooled, 'paired_holm': holm, 'scaling': scaling(cells), 'criteria': criteria(cells, pooled)}

def scaling(cells: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for backbone in BACKBONES:
        rows = sorted({c['dim']: c for c in cells if c['backbone'] == backbone}.items())
        dims = [d for d, _ in rows]
        if len(dims) < 2: continue
        def curve(get) -> list[float]: return [float(get(c)) for _, c in rows]

        entry = {
            'dims': dims,
            'constraints': curve(lambda c: c['arithmetic']['constraints']),
            'witness_bytes': curve(lambda c: c['arithmetic']['witness_bytes']),
            'forward_matmul_macs': curve(lambda c: c['arithmetic']['forward_matmul_macs']),
            'jvp_k4_mult': curve(lambda c: c['verifier_arithmetic']['k4']['jvp_projection_mult']),
            'jvp_k16_mult': curve(lambda c: c['verifier_arithmetic']['k16']['jvp_projection_mult']),
            'witness_freivalds_k4_macs': curve(lambda c: c['verifier_arithmetic']['k4']['witness_freivalds_macs']),
            'witness_freivalds_k16_macs': curve(lambda c: c['verifier_arithmetic']['k16']['witness_freivalds_macs']),
            'param_count': curve(lambda c: c['param_count']),
        }
        entry['exponents'] = {k: loglog_slope(dims, entry[k]) for k in (
            'constraints', 'witness_bytes', 'forward_matmul_macs', 'jvp_k4_mult', 'jvp_k16_mult',
            'witness_freivalds_k4_macs', 'witness_freivalds_k16_macs', 'param_count',
        )}
        seconds = {}
        for key in ('step_sec', 'reexec_sec', 'freivalds_k4_sec', 'freivalds_k16_sec'):
            by_dim = []
            for d in dims:
                vals = [c['timings'][key] for c in cells if c['backbone'] == backbone and c['dim'] == d]
                by_dim.append(_median(vals))
            seconds[key] = {'values': by_dim, 'exponent': loglog_slope(dims, by_dim)}
        entry['wall_clock'] = seconds
        out[backbone] = entry
    return out

def criteria(cells: list[dict[str, Any]], pooled: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Preregistered verdicts (thresholds frozen in the prereg doc)."""

    zk, f16 = pooled['full_backprop_zk_bound'], pooled['freivalds_k16']
    parity = {'checks': sum(c['parity']['checks'] for c in cells), 'mismatches': sum(c['parity']['mismatches'] for c in cells)}
    k1 = all(zk['by_attack'][a]['rate'] == 1.0 for a in POISON_ATTACKS) and zk['false_rejection_rate'] == 0.0
    k2 = parity['mismatches'] == 0 and parity['checks'] > 0
    k3 = all(f16['by_attack'][a]['rate'] >= FREIVALDS_DETECT_MIN for a in CONTENT_ATTACKS) and f16['false_rejection_rate'] == 0.0
    k4 = {}
    for mech, (family, p) in MECHANISMS.items():
        if family != 'spot': continue
        cell = pooled[mech]['by_attack']
        content_r = sum(cell[a]['rejected'] for a in CONTENT_ATTACKS)
        content_n = sum(cell[a]['rounds'] for a in CONTENT_ATTACKS)
        lo, hi = wilson(content_r, content_n)
        k4[mech] = {'p_audit': p, 'realized': content_r / max(1, content_n), 'wilson99': [lo, hi], 'calibrated': lo <= p <= hi}
    sc = scaling(cells)
    k5 = {b: {'exponent': v['exponents']['constraints'], 'in_band': EXPONENT_BAND[0] <= v['exponents']['constraints'] <= EXPONENT_BAND[1]} for b, v in sc.items()}
    ratios = {}
    for mech in ('freivalds_k4', 'freivalds_k16', 'full_backprop_zk_bound'):
        vals = [c['overhead_ratio'][mech] for c in cells]
        ratios[mech] = sum(vals) / len(vals)
    k6 = {'freivalds_k4_over_zk': (ratios['freivalds_k4'] - 1) / max(ratios['full_backprop_zk_bound'] - 1, 1e-9),
          'freivalds_k16_over_zk': (ratios['freivalds_k16'] - 1) / max(ratios['full_backprop_zk_bound'] - 1, 1e-9)}
    k6['end_to_end_projection_is_not_cheaper'] = k6['freivalds_k4_over_zk'] > 1.0 and k6['freivalds_k16_over_zk'] > 1.0
    return {
        'K1_zk_complete_and_sound': k1,
        'K2_replica_parity_zero_drift': {'passes': k2, **parity},
        'K3_freivalds_k16_detects': k3,
        'K4_spotcheck_calibration': k4,
        'K5_constraint_exponent_in_band': k5,
        'K6_projection_vs_reexecution': k6,
        'all_primary': bool(k1 and k2 and k3 and all(v['calibrated'] for v in k4.values()) and all(v['in_band'] for v in k5.values()) and k6['end_to_end_projection_is_not_cheaper']),
    }

def find_violations(cells: list[dict[str, Any]], summary: dict[str, Any]) -> list[str]:
    """Parity / safety violations that make the artifact fail closed in the report."""

    out: list[str] = []
    for c in cells:
        if c['parity']['mismatches']: out.append(f"replica parity drift in seed={c['seed']} {c['backbone']} dim={c['dim']}: {c['parity']['mismatches']} mismatches")
    for mech in MECH_ORDER:
        p = summary['pooled'][mech]
        if p['honest_rejected']: out.append(f"false rejection by {mech}: {p['honest_rejected']}/{p['honest_submissions']}")
    zk = summary['pooled']['full_backprop_zk_bound']
    for a in POISON_ATTACKS:
        if zk['by_attack'][a]['rate'] != 1.0: out.append(f'full_backprop_zk_bound missed {a}: {zk["by_attack"][a]["rate"]:.4f}')
    for a in POISON_ATTACKS:
        if summary['pooled']['commit_only']['by_attack'][a]['rate'] > 0 and a != EQUIVOCATION:
            out.append(f'commit_only unexpectedly rejected a commitment-consistent poison ({a})')
    if not summary['pooled']['unverified_mean']['honest_submissions']: out.append('empty baseline')
    return out

def run_benchmark(
    *, mode: Literal['dev', 'held_out'], seeds: Sequence[int], output_path: Path, hp: Hyperparams = Hyperparams(), workers: int = 1,
    backbones: Sequence[str] = BACKBONES, dims: Sequence[int] = DIMS, lock_path: Path | None = None,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked = verify_seed_split(seeds, mode)
    validation.positive(workers, 'workers')
    validation.require(all(b in BACKBONES for b in backbones), 'unknown backbone')
    validation.require(all(isinstance(d, int) and d >= 8 for d in dims), 'dims must be integers >= 8')
    if mode == 'held_out':
        validation.require(tuple(backbones) == BACKBONES and tuple(dims) == DIMS, 'held-out mode requires all backbones and dims')

    dest = guard_output(output_path)
    if mode == 'held_out': acquire_heldout_lock(lock_path if lock_path is not None else dest.with_suffix('.lock'))
    dest.parent.mkdir(parents = True, exist_ok = True)

    t_start = time.perf_counter()
    jobs = sorted(((s, b, d, hp) for s in checked for b in backbones for d in dims), key = lambda j: -j[2])  # heaviest first
    cells: list[dict[str, Any]] = []
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            cells.append(run_cell(job))
            _progress(cells[-1])
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for row in pool.map(run_cell, jobs):
                cells.append(row)
                _progress(row)

    cells.sort(key = lambda c: (c['seed'], BACKBONES.index(c['backbone']), c['dim']))
    summary = summarize(cells, checked)
    payload = {
        'wave': 31, 'issue': 'D#47', 'mode': mode, 'seeds': list(checked), 'hyperparams': asdict(hp),
        'mechanisms': {k: list(v) for k, v in MECHANISMS.items()}, 'attacks': list(ATTACKS), 'backbones': list(backbones), 'dims': list(dims),
        'fixed_bits': FIXED_BITS, 'workers': min(workers, len(jobs)), 'wall_sec': time.perf_counter() - t_start,
        'violations': find_violations(cells, summary), 'summary': summary, 'cells': cells,
    }
    checkpoint.write_json(dest, payload, exclusive = True)
    return payload

def _progress(cell: dict[str, Any]) -> None:
    print(f"[seed={cell['seed']} {cell['backbone']:4s} dim={cell['dim']:3d}] {cell['wall_sec']:6.1f}s params={cell['param_count']} "
          f"parity={cell['parity']['mismatches']}/{cell['parity']['checks']} step={cell['timings']['step_sec'] * 1e3:.0f}ms "
          f"fv16={cell['timings']['freivalds_k16_sec'] * 1e3:.0f}ms", flush = True)

def format_summary_table(payload: dict[str, Any]) -> str:
    pooled = payload['summary']['pooled']
    lines = [f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s violations={len(payload['violations'])}",
             f"{'mechanism':26s} {'detect':>7s} {'false_rej':>9s} {'bpb_attack':>10s} {'overhead':>9s}"]
    for mech in MECH_ORDER:
        p = pooled[mech]
        ps = payload['summary']['per_seed'][mech]
        det = sum(v['detect_rate'] for v in ps.values()) / len(ps)
        bpb = sum(v['bpb_under_attack'] for v in ps.values()) / len(ps)
        ov = sum(v['overhead_ratio'] for v in ps.values()) / len(ps)
        lines.append(f"{mech:26s} {det * 100:6.1f}% {p['false_rejection_rate'] * 100:8.2f}% {bpb:10.4f} {ov:8.2f}x")
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    d = Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 31 D#47 ZK-bound gradient verification vs committed Freivalds / spot-check benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--out', '--output', dest = 'output', type = Path, required = True)
    parser.add_argument('--workers', type = int, default = 1)
    parser.add_argument('--backbones', nargs = '+', default = list(BACKBONES))
    parser.add_argument('--dims', type = int, nargs = '+', default = list(DIMS))
    parser.add_argument('--rounds', type = int, default = d.rounds)
    parser.add_argument('--lr', type = float, default = d.lr)
    parser.add_argument('--freivalds-tol', type = float, default = d.freivalds_tol)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS)
    hp = d if args.mode == 'held_out' else replace(d, rounds = args.rounds, lr = args.lr, freivalds_tol = args.freivalds_tol)
    payload = run_benchmark(mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers,
                            backbones = tuple(args.backbones) if args.mode == 'dev' else BACKBONES, dims = tuple(args.dims) if args.mode == 'dev' else DIMS)
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
