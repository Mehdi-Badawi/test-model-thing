from __future__ import annotations

import math
import os
from pathlib import Path

import mlx.core as mx

import tmt.util.validation as validation

# Closed residual gate, flat retrieval, unnormalized PPR, LayerNorm residual gate.
MODE_WEIGHT = 0.0
MODE_FLAT = 1.0
MODE_NAIVE = 2.0
MODE_LN = 3.0

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (7501, 7512, 7523, 7534, 7545)

# People 0..11 and cities 12..15. Tokens are node ids shifted by one so prose ASCII never hits them.
PEOPLE = 12
CITIES = 4
N_NODES = PEOPLE + CITIES
CHAINS = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
MOTHER_EDGES = tuple((chain[index], chain[index + 1]) for chain in CHAINS for index in range(2))
HOP2_EDGES = tuple((chain[0], chain[2]) for chain in CHAINS)

# Chosen on dev seeds (11, 22, 33) before any held-out run.
# Rule: higher mean of 1-hop, 2-hop, and revised recall, then lower OOD BPB,
# then the smaller alpha and the smaller 2-hop weight. Grid was
# alpha in {0.45, 0.7, 0.85} and 2-hop weight in {1, 2, 4}, gated mode only.
ALPHA = 0.85
TWO_HOP_WEIGHT = 2.0
ALPHA_GRID = (0.45, 0.7, 0.85)
TWO_HOP_GRID = (1.0, 2.0, 4.0)


def layer_norm_kg(kg: mx.array) -> mx.array:
    """Affine-free LayerNorm. RMS of the result is strictly below 1 for finite input."""

    centered = kg - mx.mean(kg)
    var = mx.mean(centered * centered)
    return centered * mx.rsqrt(var + 1e-5)

def reinjection_delta(kg: mx.array, mode: mx.array, gate: mx.array) -> mx.array:
    """Hidden-state residual.

    `mode` 0 leaves the state alone, 1 and 2 add the raw vector, and 3 adds
    `gate * LayerNorm(kg)`. A closed gate is an exact multiply by zero.
    """

    normed = layer_norm_kg(kg)
    ln_delta = gate * normed
    use_ln = mode > mx.array(2.5, dtype = mode.dtype)
    use_add = (mode > mx.array(0.5, dtype = mode.dtype)) & (mode < mx.array(2.5, dtype = mode.dtype))
    return mx.where(use_ln, ln_delta, mx.where(use_add, kg, mx.zeros_like(kg)))

def apply_reinjection(hidden: mx.array, kg: mx.array, mode: mx.array, gate: mx.array) -> mx.array:
    return hidden + reinjection_delta(kg, mode, gate)

def optional_delta(inputs: dict, like: mx.array) -> mx.array | None:
    if 'kg_mode' not in inputs: return None

    gate = inputs['kg_gate'] if 'kg_gate' in inputs else mx.zeros((), dtype = like.dtype)
    return reinjection_delta(inputs['kg_vec'], inputs['kg_mode'], gate)

def value_bias(delta: mx.array, heads: int, rank: int) -> mx.array:
    """Map a hidden residual onto GDN's value axes, preserving its RMS.

    A zero residual stays an exact zero, so a closed gate does not move memory.
    """

    need = heads * rank
    energy = mx.mean(delta * delta)
    level = mx.sqrt(energy + 1e-12)
    unit = delta * mx.rsqrt(energy + 1e-12)
    picked = unit[mx.arange(need) % delta.shape[0]]
    return (level * picked).reshape((heads, rank))

def validate_ppr(alpha: float, two_hop_weight: float) -> None:
    validation.finite(alpha, 'ppr alpha')
    validation.require(0.0 < alpha <= 1.0, 'ppr alpha must be in (0, 1]')
    validation.finite(two_hop_weight, 'two hop weight')
    validation.require(two_hop_weight >= 0.0, 'two hop weight must be non-negative')

def transition(adjacency: mx.array) -> mx.array:
    degree = mx.sum(adjacency, axis = 1, keepdims = True)
    return adjacency / mx.maximum(degree, mx.array(1.0))

def multi_hop_ppr(adjacency: mx.array, seed: mx.array, alpha: float, two_hop_weight: float) -> mx.array:
    """Two-hop truncation of personalized PageRank.

    `(1 - alpha)` restarts on the seed, `alpha * (1 - alpha)` is the one-hop
    walk, and `two_hop_weight * alpha^2` is an explicit second-hop weight
    rather than the geometric remainder `(1 - alpha) * alpha^2`.
    """

    walked = transition(adjacency)
    one = seed @ walked
    two = one @ walked
    restart = (1.0 - alpha) * seed
    first = alpha * (1.0 - alpha) * one
    second = two_hop_weight * (alpha ** 2) * two
    return restart + first + second

def flat_mass(adjacency: mx.array, seed: mx.array) -> mx.array:
    """One-hop neighbors only. Two-hop targets get no mass."""

    return seed @ transition(adjacency)

def check_seeds(split: str, seeds: tuple[int, ...]) -> None:
    seeds = tuple(seeds)
    validation.require(split in ('dev', 'heldout'), f'unknown seed split {split}')

    if split == 'dev':
        validation.require(seeds == DEV_SEEDS, 'dev split is fixed to seeds (11, 22, 33)')
        validation.require(not set(seeds) & set(HELDOUT_SEEDS), 'dev split cannot use a held-out seed')
        return

    validation.require(seeds == HELDOUT_SEEDS, 'held-out seeds are fixed and cannot be changed')
    validation.require(not set(seeds) & set(DEV_SEEDS), 'held-out split cannot use a dev seed')

def claim_once(path: Path) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)

    try: fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise validation.ValidationError('held-out split was already attempted') from None

    try: os.write(fd, b'attempted\n')
    finally: os.close(fd)

def student_t_two_tail(t: float, df: int) -> float:
    magnitude = abs(float(t))
    if math.isinf(magnitude): return 0.0

    x = float(df) / (float(df) + magnitude * magnitude)
    return _reg_inc_beta(float(df) / 2.0, 0.5, x)

def student_t_crit(df: int, tail: float = 0.05) -> float:
    lo, hi = 0.0, 80.0

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_tail(mid, df) > tail: lo = mid
        else: hi = mid

    return 0.5 * (lo + hi)

def paired_t(left: list[float | None], right: list[float | None]) -> dict[str, float | int | None]:
    """Paired Student-t of `left - right`. Undefined pairs are dropped."""

    diffs = [float(a) - float(b) for a, b in zip(left, right) if a is not None and b is not None]
    n = len(diffs)
    empty = {'n': n, 'mean': None, 'low': None, 'high': None, 't': None, 'p': None, 'defined': False}

    if n < 2: return empty

    mean = sum(diffs) / n
    var = sum((value - mean) ** 2 for value in diffs) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)

    if se == 0.0:
        t_stat = 0.0 if mean == 0.0 else math.inf
        p_value = 1.0 if mean == 0.0 else 0.0
        low = high = mean
    else:
        t_stat = mean / se
        p_value = student_t_two_tail(t_stat, n - 1)
        half = student_t_crit(n - 1) * se
        low, high = mean - half, mean + half

    return {
        'n': n, 'mean': mean, 'low': low, 'high': high, 't': t_stat, 'p': p_value, 'defined': True,
    }

def holm(p_values: list[float | None]) -> list[float | None]:
    """Holm adjustment. None entries stay undefined and are outside the family."""

    indexed = [index for index, value in enumerate(p_values) if value is not None]
    order = sorted(indexed, key = lambda index: (p_values[index], index))
    adjusted: list[float | None] = [None] * len(p_values)
    running = 0.0
    family = len(indexed)

    for rank, index in enumerate(order):
        running = max(running, (family - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)

    return adjusted

def select_hyperparams(rows: list[dict]) -> dict[str, float]:
    """Dev selection: higher mean accuracy, then lower OOD BPB, then smaller alpha and hop weight.

    A non-finite cell is worse than every finite cell. This rule does not read held-out rows.
    """

    groups: dict[tuple[float, float], list[dict]] = {}
    for row in rows: groups.setdefault((float(row['alpha']), float(row['two_hop_weight'])), []).append(row)

    validation.require(groups, 'hyperparameter selection received no rows')
    ranking = []

    for (alpha, weight), group in groups.items():
        finite = all(row['finite'] and row['ood_bpb'] is not None for row in group)

        if not finite:
            mean_acc, mean_ood = -1.0, math.inf
        else:
            mean_acc = sum((row['hop1'] + row['hop2'] + row['revised']) / 3.0 for row in group) / len(group)
            mean_ood = sum(row['ood_bpb'] for row in group) / len(group)

        ranking.append((mean_acc, mean_ood, alpha, weight))

    accuracy, ood, alpha, weight = max(ranking, key = lambda item: (item[0], -item[1], -item[2], -item[3]))
    return {'alpha': alpha, 'two_hop_weight': weight, 'mean_accuracy': accuracy, 'mean_ood_bpb': ood}

def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, tiny = 200, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny: d = tiny

    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny

        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny

        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny: d = tiny

        c = 1.0 + aa / c
        if abs(c) < tiny: c = tiny

        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps: break

    return h

def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta)

    if x < (a + 1.0) / (a + b + 2.0): return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b
