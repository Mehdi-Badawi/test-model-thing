"""Wave 31 D#41 high-power partial-vocabulary tying follow-up.

Dev seeds calibrate one byte-prefix (and, for the gradient arm, one tail alpha).
Held-out is one locked cohort. Confirmatory Holm is the four preregistered tests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.hybrid import estimate_stack_params
from tmt.model.tokenizers import Merges
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.runtime.w27_weight_tying_benchmark import (
    ARCH_NAMES,
    VOCAB_REGIMES,
    W27_DEV_SEEDS,
    W27_HELD_OUT_SEEDS,
    W27Hyperparams,
    _best_matched_dim,
    _make_arm_config,
    acquire_held_out_lock,
    build_w27_bpe_merges,
    build_w27_seed_datasets,
    run_w27_arm_seed,
)
from tmt.runtime.w29_partial_hybrid_tying_benchmark import W29_HELD_OUT_SEEDS
from tmt.runtime.w30_partial_vocab_split_tying_benchmark import W30_HELD_OUT_SEEDS

W31_DEV_SEEDS: tuple[int, ...] = W27_DEV_SEEDS
W31_HELD_OUT_SEEDS: tuple[int, ...] = (28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)

TYING_REGIMES_W31: tuple[str, ...] = (
    'untied',
    'tied_plain',
    'tied_partial_vocab',
    'tied_partial_vocab_grad_decoupled',
)
PARTIAL_TYINGS: tuple[str, ...] = (
    'tied_partial_vocab',
    'tied_partial_vocab_grad_decoupled',
)
ARM_ORDER_W31: tuple[str, ...] = tuple(
    f'{vocab}:{arch}:{tying}'
    for vocab in VOCAB_REGIMES
    for arch in ARCH_NAMES
    for tying in TYING_REGIMES_W31
)

ALPHA_GRID: tuple[float, ...] = (0.15, 0.25, 0.40)
K_BYTE_GRID: tuple[int, ...] = (0, 32, 64)
K_BPE: int = 256
MIN_BPE_SAVINGS: float = 0.32
MIN_TIED_FRACTION: float = 0.75
RECOVERY_MIN: float = 0.50
HOLM_ALPHA: float = 0.05
W31_HOLM_M: int = 4
MAX_WORKERS: int = 2

# Directed pairs for the exploratory table. Confirmatory cells are removed.
_EXPLORATORY_PAIRS: tuple[tuple[str, str], ...] = (
    ('tied_plain', 'untied'),
    ('tied_partial_vocab', 'untied'),
    ('tied_partial_vocab_grad_decoupled', 'untied'),
    ('tied_partial_vocab', 'tied_plain'),
    ('tied_partial_vocab_grad_decoupled', 'tied_plain'),
    ('tied_partial_vocab_grad_decoupled', 'tied_partial_vocab'),
)
_EXPLORATORY_METRICS: tuple[str, ...] = (
    'prose_bpb',
    'live_recall_choice',
    'assoc_choice',
    'multihop_choice',
    'train_tokens_per_sec',
    'tput_b1_tok_s',
    'tput_b8_tok_s',
    'tput_b32_tok_s',
    'train_peak_mlx_mb',
    'peak_mlx_mb_b32',
    'peak_rss_mb',
    'param_opt_mb',
)

# panel, metric, candidate tying, baseline tying, gate kind
CONFIRMATORY: tuple[tuple[str, str, str, str, str], ...] = (
    ('bpe1025:tmt0x3+swa', 'live_recall_choice', 'tied_partial_vocab_grad_decoupled', 'tied_plain', 'recall'),
    ('bpe1025:tmt0x3+swa', 'live_recall_choice', 'tied_partial_vocab', 'tied_plain', 'recall'),
    ('byte:tmt0x3+swa', 'prose_bpb', 'tied_partial_vocab_grad_decoupled', 'tied_plain', 'byte'),
    ('byte:tmt0', 'prose_bpb', 'tied_partial_vocab_grad_decoupled', 'tied_plain', 'byte'),
)

SELECTION_RULE: str = (
    'On DEV_SEEDS only, K_bpe stays 256. '
    'tied_partial_vocab chooses K_byte in {0, 32, 64} (no tail alpha). '
    'A K_byte is eligible when both bpe1025 arches save at least 32% of untied parameters '
    'and mean byte prose BPB is <= tied_plain on both byte panels. '
    'Among eligible K_byte values, minimize the sum of (byte BPB - tied_plain BPB) over the two byte panels, '
    'then take the smaller K_byte. '
    'If none are eligible, apply that same order to every savings-ok K_byte and record a fallback. '
    'tied_partial_vocab_grad_decoupled chooses (alpha, K_byte) from alpha in {0.15, 0.25, 0.40} and the same K_byte grid. '
    'A pair is joint-eligible when savings stay at least 32% on both bpe1025 arches, '
    'bpe1025:tmt0x3+swa live-recall recovery versus untied - tied_plain is at least 0.50, '
    'and both byte BPB means are <= tied_plain. '
    'Among joint-eligible pairs, maximize recovery, then minimize the byte-BPB delta sum, '
    'then minimize |alpha - 0.25|, then take the smaller K_byte. '
    'If none are joint-eligible, keep savings-ok pairs that are byte-safe and maximize recovery, '
    'then minimize the byte-BPB delta sum, then |alpha - 0.25|, then smaller K_byte. '
    'If none are byte-safe, prefer recovery at least 0.50, then the smaller byte-BPB delta sum, '
    'then higher recovery, then |alpha - 0.25|, then smaller K_byte. '
    'K_byte = 0 is full-vocabulary tying on byte (plain for tied_partial_vocab; '
    'grad_decoupled, including its frozen output bias, for the gradient arm) because partial_vocab rejects K < 1. '
    'Held-out trains only the single chosen configuration of each arm.'
)

FORMULAS: dict[str, str] = {
    'paired_diff': 'd_i = metric(candidate, seed_i) - metric(baseline, seed_i)',
    'mean': 'mean = sum(d_i) / n',
    'variance': 'sd = sqrt(sum((d_i - mean)^2) / (n - 1)); se = sd / sqrt(n); df = n - 1',
    't': 't = mean / se; two-sided Student-t p_raw on df',
    'ci': '95% Paired CI = mean ± t_crit(0.05, df) * se; unadjusted, not a Holm interval',
    'holm': 'Within the m=4 confirmatory family, sort p_raw ascending and set p_(k) = min(1, max running, p_raw * (m - k + 1))',
    'recovery': 'recovery = (live_candidate - live_tied_plain) / (live_untied - live_tied_plain) on bpe1025:tmt0x3+swa means',
    'recall_gate': 'mean_diff > 0 and p_holm < 0.05 and recovery >= 0.50',
    'byte_gate': 'mean_diff <= 0 on prose BPB (candidate - tied_plain); the paired test is reported inside the same Holm family',
}


@dataclass(frozen = True)
class W31Hyperparams(W27Hyperparams):
    # Frozen after the dev-seed calibration. K_bpe is not swept.
    grad_alpha: float = 0.15
    bpe_untied_prefix: int = K_BPE
    partial_byte_prefix: int = 32
    grad_byte_prefix: int = 64
    min_bpe_param_savings_pct: float = MIN_BPE_SAVINGS
    min_tied_vocab_fraction: float = MIN_TIED_FRACTION


def normalize_mode(mode: str) -> Literal['dev', 'held_out', 'params']:
    aliases: dict[str, Literal['dev', 'held_out', 'params']] = {
        'dev': 'dev',
        'held-out': 'held_out',
        'held_out': 'held_out',
        'params': 'params',
    }
    validation.require(mode in aliases, f'invalid benchmark mode {mode!r}')
    return aliases[mode]


def resolve_worker_flags(values: Sequence[int] | None) -> int:
    """Accept one workers value, or repeated flags only when every value is equal and <= 2."""
    if values is None or len(values) == 0:
        return 1
    parsed: list[int] = []
    for raw in values:
        validation.instance(raw, int, 'workers')
        validation.require(not isinstance(raw, bool), 'workers cannot be boolean')
        parsed.append(int(raw))
    distinct = set(parsed)
    validation.require(
        len(distinct) == 1,
        f'repeated --workers flags disagree: {parsed}',
    )
    workers = parsed[0]
    validation.require(
        1 <= workers <= MAX_WORKERS,
        f'--workers must be in 1..{MAX_WORKERS}, got {workers}',
    )
    return workers


def verify_w31_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')
    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)
    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(W31_DEV_SEEDS)
    held_set = set(W31_HELD_OUT_SEEDS)
    prior_held = set(W27_HELD_OUT_SEEDS) | set(W29_HELD_OUT_SEEDS) | set(W30_HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')
    validation.require(held_set.isdisjoint(prior_held), 'Wave 31 held-out seeds overlap an earlier held-out cohort')
    validation.require(dev_set.isdisjoint(prior_held), 'dev seeds overlap an earlier held-out cohort')
    validation.require(len(W31_HELD_OUT_SEEDS) == 8, 'held-out cohort must have n = 8')

    if mode == 'dev':
        validation.require(
            checked == W31_DEV_SEEDS,
            f'dev mode only trains the calibration cohort {W31_DEV_SEEDS}, got {checked}',
        )
    else:
        validation.require(
            checked == W31_HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {W31_HELD_OUT_SEEDS}, got {checked}',
        )
    return checked


def _canon_alpha(alpha: float) -> float:
    validation.require(not isinstance(alpha, bool), 'grad_alpha cannot be boolean')
    validation.require(math.isfinite(float(alpha)), f'grad_alpha ({alpha}) must be finite')
    for cand in ALPHA_GRID:
        if abs(float(alpha) - cand) < 1e-12:
            return cand
    raise validation.ValidationError(f'grad_alpha ({alpha}) is outside the dev grid {ALPHA_GRID}')


def _canon_k_byte(k: int, name: str) -> int:
    validation.instance(k, int, name)
    validation.require(not isinstance(k, bool), f'{name} cannot be boolean')
    validation.require(int(k) in K_BYTE_GRID, f'{name} ({k}) is outside the dev grid {K_BYTE_GRID}')
    return int(k)


def _validate_w31_hyperparams(hp: W31Hyperparams) -> None:
    _canon_alpha(hp.grad_alpha)
    validation.instance(hp.bpe_untied_prefix, int, 'bpe_untied_prefix')
    validation.require(not isinstance(hp.bpe_untied_prefix, bool), 'bpe_untied_prefix cannot be boolean')
    validation.require(int(hp.bpe_untied_prefix) == K_BPE, f'bpe_untied_prefix is frozen at {K_BPE}')
    _canon_k_byte(hp.partial_byte_prefix, 'partial_byte_prefix')
    _canon_k_byte(hp.grad_byte_prefix, 'grad_byte_prefix')
    validation.require(
        abs(hp.min_bpe_param_savings_pct - MIN_BPE_SAVINGS) < 1e-12,
        'min_bpe_param_savings_pct is frozen at 0.32',
    )
    validation.require(
        abs(hp.min_tied_vocab_fraction - MIN_TIED_FRACTION) < 1e-12,
        'min_tied_vocab_fraction is frozen at 0.75',
    )


def prefix_for_regime(vocab_regime: str, tying: str, hp: W31Hyperparams) -> int | None:
    if tying in ('untied', 'tied_plain'):
        return None
    if vocab_regime == 'bpe1025':
        return int(hp.bpe_untied_prefix)
    if vocab_regime == 'byte' and tying == 'tied_partial_vocab':
        return int(hp.partial_byte_prefix)
    if vocab_regime == 'byte' and tying == 'tied_partial_vocab_grad_decoupled':
        return int(hp.grad_byte_prefix)
    raise validation.ValidationError(f'unknown regime/tying {vocab_regime!r} {tying!r}')


def _make_w31_arm_config(
    *,
    arch: str,
    dim: int,
    tying: str,
    vocab_regime: str,
    hp: W31Hyperparams,
) -> dict[str, Any]:
    if tying == 'untied':
        return _make_arm_config(arch = arch, dim = dim, tie_weights = False, hp = hp)
    cfg = _make_arm_config(arch = arch, dim = dim, tie_weights = True, hp = hp)
    if tying == 'tied_plain':
        cfg['tied_head_mode'] = 'plain'
        return cfg
    k = prefix_for_regime(vocab_regime, tying, hp)
    validation.require(k is not None, f'{tying} requires a prefix')
    assert k is not None
    if tying == 'tied_partial_vocab':
        if k == 0:
            # partial_vocab rejects K < 1. Full tying is the K = 0 byte arm.
            cfg['tied_head_mode'] = 'plain'
        else:
            cfg['tied_head_mode'] = 'partial_vocab'
            cfg['untied_vocab_prefix'] = k
        return cfg
    if tying == 'tied_partial_vocab_grad_decoupled':
        if k == 0:
            cfg['tied_head_mode'] = 'grad_decoupled'
            cfg['tied_head_alpha'] = float(hp.grad_alpha)
        else:
            cfg['tied_head_mode'] = 'partial_vocab'
            cfg['untied_vocab_prefix'] = k
            cfg['tied_head_alpha'] = float(hp.grad_alpha)
        return cfg
    raise validation.ValidationError(f'unknown Wave 31 tying regime {tying!r}')


def build_w31_arm_specs(
    hp: W31Hyperparams = W31Hyperparams(),
    merges: Merges | None = None,
    *,
    enforce_budget: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, int]]]:
    _validate_w31_hyperparams(hp)
    bpe_merges = list(merges) if merges is not None else list(build_w27_bpe_merges(
        num_merges = hp.bpe_merges,
        max_piece_bytes = hp.bpe_max_piece_bytes,
    ))
    vocab_map: dict[str, tuple[int, list[tuple[int, int]] | None]] = {
        'byte': (257, None),
        'bpe1025': (257 + len(bpe_merges), bpe_merges),
    }
    specs: dict[str, dict[str, Any]] = {}
    for vocab_regime in VOCAB_REGIMES:
        vocab_size, regime_merges = vocab_map[vocab_regime]
        tmt0_untied_cfg = _make_arm_config(
            arch = 'tmt0', dim = hp.tmt0_base_dim, tie_weights = False, hp = hp,
        )
        tmt0_untied_params = estimate_stack_params(tmt0_untied_cfg, vocab = vocab_size)
        swa_untied_cfg, swa_untied_params = _best_matched_dim(
            arch = 'tmt0x3+swa',
            tie_weights = False,
            target_params = tmt0_untied_params,
            vocab = vocab_size,
            low_dim = max(16, hp.tmt0_base_dim - 24),
            high_dim = hp.tmt0_base_dim + 16,
            hp = hp,
        )
        swa_base_dim = int(swa_untied_cfg['dim'])
        arch_bases = {
            'tmt0': (hp.tmt0_base_dim, tmt0_untied_params),
            'tmt0x3+swa': (swa_base_dim, swa_untied_params),
        }
        for arch in ARCH_NAMES:
            base_dim, untied_params = arch_bases[arch]
            plain_cfg = _make_w31_arm_config(
                arch = arch, dim = base_dim, tying = 'tied_plain', vocab_regime = vocab_regime, hp = hp,
            )
            plain_params = estimate_stack_params(plain_cfg, vocab = vocab_size)
            for tying in TYING_REGIMES_W31:
                cfg = _make_w31_arm_config(
                    arch = arch, dim = base_dim, tying = tying, vocab_regime = vocab_regime, hp = hp,
                )
                k = prefix_for_regime(vocab_regime, tying, hp)
                est_params = estimate_stack_params(cfg, vocab = vocab_size)
                param_savings_pct = (untied_params - est_params) / float(untied_params)
                if k is None:
                    tied_fraction = None
                elif k == 0:
                    tied_fraction = 1.0
                else:
                    tied_fraction = (vocab_size - k) / float(vocab_size)
                if enforce_budget and tying in PARTIAL_TYINGS and vocab_regime == 'bpe1025':
                    validation.require(
                        param_savings_pct + 1e-12 >= hp.min_bpe_param_savings_pct,
                        f'{vocab_regime}:{arch}:{tying} savings {param_savings_pct * 100:.2f}% '
                        f'must be >= {hp.min_bpe_param_savings_pct * 100:.2f}%',
                    )
                if enforce_budget and tying in PARTIAL_TYINGS and tied_fraction is not None and (k or 0) > 0:
                    validation.require(
                        tied_fraction + 1e-12 >= hp.min_tied_vocab_fraction,
                        f'{vocab_regime}:{arch}:{tying} tied vocab fraction {tied_fraction * 100:.2f}% '
                        f'must be >= {hp.min_tied_vocab_fraction * 100:.2f}%',
                    )
                arm_id = f'{vocab_regime}:{arch}:{tying}'
                specs[arm_id] = {
                    'arm': arm_id,
                    'vocab_regime': vocab_regime,
                    'vocab_size': vocab_size,
                    'arch': arch,
                    'tying': tying,
                    'tied_head_mode': cfg.get('tied_head_mode'),
                    'untied_vocab_prefix': cfg.get('untied_vocab_prefix'),
                    'tied_head_alpha': cfg.get('tied_head_alpha'),
                    'requested_prefix': k,
                    'tied_vocab_fraction': tied_fraction,
                    'merges': regime_merges,
                    'config': cfg,
                    'estimated_params': est_params,
                    'untied_ref_params': untied_params,
                    'plain_ref_params': plain_params,
                    'param_savings_pct': param_savings_pct,
                    'head_extra_pct_vs_untied': (
                        (est_params - plain_params) / float(untied_params) if tying != 'untied' else 0.0
                    ),
                }
    return specs, bpe_merges


def recall_gap_recovery(live_candidate: float, live_plain: float, live_untied: float) -> float | None:
    gap = live_untied - live_plain
    if gap <= 1e-12:
        return None
    return (live_candidate - live_plain) / gap


def _index_runs(runs: Sequence[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for row in runs:
        by_arm.setdefault(row['arm'], {})[int(row['seed'])] = row
    return by_arm


def _metric_values(
    by_arm: dict[str, dict[int, dict[str, Any]]],
    arm: str,
    metric: str,
    seeds: Sequence[int],
) -> list[float]:
    validation.key_exists(arm, by_arm)
    return [float(by_arm[arm][int(s)]['metrics'][metric]) for s in seeds]


def summarize_w31_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
    arms_order: Sequence[str] = ARM_ORDER_W31,
) -> dict[str, Any]:
    by_arm = _index_runs(runs)
    present = [arm for arm in arms_order if arm in by_arm]
    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in present:
        ordered = [by_arm[arm][int(s)] for s in seeds]
        stats: dict[str, Any] = {
            'vocab_regime': ordered[0]['vocab_regime'],
            'vocab_size': ordered[0]['vocab_size'],
            'arch': ordered[0]['arch'],
            'tying': ordered[0]['tying'],
            'tie_weights': ordered[0]['tie_weights'],
            'tied_head_mode': ordered[0].get('tied_head_mode'),
            'untied_vocab_prefix': ordered[0].get('untied_vocab_prefix'),
            'tied_head_alpha': ordered[0].get('tied_head_alpha'),
            'requested_prefix': ordered[0].get('requested_prefix'),
            'dim': ordered[0]['dim'],
            'param_breakdown': ordered[0]['param_breakdown'],
            'param_count': ordered[0]['param_count'],
            'param_savings_pct': ordered[0].get('param_savings_pct'),
            'train_tokens': ordered[0]['train_tokens'],
            'train_updates': ordered[0]['train_updates'],
            'metrics': {},
        }
        for name in metric_names:
            vals = [float(row['metrics'][name]) for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    confirmatory_raw: list[dict[str, Any]] = []
    confirmatory_keys: set[tuple[str, str, str, str]] = set()
    needed_ok = True
    for panel, metric, left, right, gate in CONFIRMATORY:
        arm_a = f'{panel}:{left}'
        arm_b = f'{panel}:{right}'
        confirmatory_keys.add((panel, metric, left, right))
        if arm_a not in by_arm or arm_b not in by_arm:
            needed_ok = False
            continue
        summary = paired_t_summary(
            _metric_values(by_arm, arm_a, metric, seeds),
            _metric_values(by_arm, arm_b, metric, seeds),
        )
        summary['comparison'] = f'{arm_a} - {arm_b}'
        summary['arm_a'] = arm_a
        summary['arm_b'] = arm_b
        summary['metric'] = metric
        summary['panel'] = panel
        summary['gate'] = gate
        summary['family'] = 'confirmatory'
        if gate == 'recall':
            live_c = arm_summaries[arm_a]['metrics']['live_recall_choice']['mean']
            live_p = arm_summaries[f'{panel}:tied_plain']['metrics']['live_recall_choice']['mean']
            live_u = arm_summaries[f'{panel}:untied']['metrics']['live_recall_choice']['mean']
            summary['recovery'] = recall_gap_recovery(live_c, live_p, live_u)
            summary['live_candidate'] = live_c
            summary['live_plain'] = live_p
            summary['live_untied'] = live_u
        confirmatory_raw.append(summary)

    confirmatory: list[dict[str, Any]] = []
    if needed_ok and len(confirmatory_raw) == W31_HOLM_M:
        confirmatory = holm_bonferroni(confirmatory_raw, alpha = HOLM_ALPHA)
        for row in confirmatory:
            if row['gate'] == 'recall':
                recovery = row.get('recovery')
                row['gate_pass'] = bool(
                    row['mean_diff'] > 0.0
                    and row['p_holm'] < HOLM_ALPHA
                    and recovery is not None
                    and recovery + 1e-12 >= RECOVERY_MIN
                )
            else:
                row['gate_pass'] = bool(row['mean_diff'] <= 0.0)
    elif confirmatory_raw:
        confirmatory = confirmatory_raw

    exploratory: dict[str, list[dict[str, Any]]] = {}
    if len(seeds) >= 2:
        for metric in _EXPLORATORY_METRICS:
            family: list[dict[str, Any]] = []
            for vocab in VOCAB_REGIMES:
                for arch in ARCH_NAMES:
                    panel = f'{vocab}:{arch}'
                    for left, right in _EXPLORATORY_PAIRS:
                        if (panel, metric, left, right) in confirmatory_keys:
                            continue
                        arm_a = f'{panel}:{left}'
                        arm_b = f'{panel}:{right}'
                        if arm_a not in by_arm or arm_b not in by_arm:
                            continue
                        if metric not in by_arm[arm_a][int(seeds[0])]['metrics']:
                            continue
                        summary = paired_t_summary(
                            _metric_values(by_arm, arm_a, metric, seeds),
                            _metric_values(by_arm, arm_b, metric, seeds),
                        )
                        summary['comparison'] = f'{arm_a} - {arm_b}'
                        summary['arm_a'] = arm_a
                        summary['arm_b'] = arm_b
                        summary['metric'] = metric
                        summary['panel'] = panel
                        summary['family'] = 'exploratory'
                        summary['p_holm'] = None
                        summary['holm_significant'] = False
                        family.append(summary)
            if family:
                exploratory[metric] = family

    return {
        'seeds': list(seeds),
        'arms': arm_summaries,
        'confirmatory': confirmatory,
        'exploratory': exploratory,
        'holm_m': W31_HOLM_M if len(confirmatory) == W31_HOLM_M else len(confirmatory),
        'ci_label': '95% Paired CI',
    }


def _run_seed_worker(
    args: tuple[int, dict[str, dict[str, Any]], list[tuple[int, int]], W31Hyperparams, tuple[str, ...]],
) -> list[dict[str, Any]]:
    seed, specs, bpe_merges, hp, arms_order = args
    datasets = build_w27_seed_datasets(seed, hp, bpe_merges)
    rows: list[dict[str, Any]] = []
    tokens_by_regime: dict[str, int] = {}
    for arm in arms_order:
        spec = specs[arm]
        regime = spec['vocab_regime']
        row = run_w27_arm_seed(spec, seed, datasets[regime], hp)
        row['tied_head_mode'] = spec['tied_head_mode']
        row['untied_vocab_prefix'] = spec['untied_vocab_prefix']
        row['tied_head_alpha'] = spec['tied_head_alpha']
        row['requested_prefix'] = spec['requested_prefix']
        row['param_savings_pct'] = spec['param_savings_pct']
        row['head_extra_pct_vs_untied'] = spec['head_extra_pct_vs_untied']
        row['metrics']['param_savings_pct'] = spec['param_savings_pct'] * 100.0
        row['metrics']['head_extra_pct_vs_untied'] = spec['head_extra_pct_vs_untied'] * 100.0
        row['metrics']['head_params'] = float(row['param_breakdown']['head'])
        if regime not in tokens_by_regime:
            tokens_by_regime[regime] = row['train_tokens']
        else:
            validation.require(
                row['train_tokens'] == tokens_by_regime[regime],
                f'token budget mismatch on seed {seed} {regime}: {arm}',
            )
        rows.append(row)
        m = row['metrics']
        print(
            f"[seed={seed} {arm:52s}] dim={row['dim']:2d} p={row['param_count']:6d} "
            f"save={row['param_savings_pct'] * 100:5.1f}% bpb={m['prose_bpb']:.3f} "
            f"live={m['live_recall_choice'] * 100:5.1f}% "
            f"B8={m['tput_b8_tok_s']:6.0f} B32={m['tput_b32_tok_s']:6.0f} ({m['train_sec']:.1f}s)",
            flush = True,
        )
    return rows


def write_json_excl(path: Path, obj: Any) -> None:
    """Create `path` with O_CREAT|O_EXCL and write one JSON document."""
    dest = Path(path)
    dest.parent.mkdir(parents = True, exist_ok = True)
    validation.require(not dest.exists(), f'single-attempt JSON guard: output already exists at {dest}')
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    fd = os.open(str(dest), flags, 0o644)
    try:
        with os.fdopen(fd, 'w', encoding = 'utf-8', newline = '\n') as file:
            json.dump(obj, file, indent = 4)
            file.write('\n')
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)


def write_json_atomic(path: Path, obj: Any) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents = True, exist_ok = True)
    tmp = dest.with_suffix(dest.suffix + '.tmp')
    if tmp.exists():
        tmp.unlink()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    fd = os.open(str(tmp), flags, 0o644)
    try:
        with os.fdopen(fd, 'w', encoding = 'utf-8', newline = '\n') as file:
            json.dump(obj, file, indent = 4)
            file.write('\n')
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    os.replace(tmp, dest)


def _prepare_held_out(
    *,
    hp: W31Hyperparams,
    output_path: Path,
    lock_path: Path | None,
    arms_filter: Sequence[str] | None,
    enforce_budget: bool,
) -> None:
    validation.require(hp == W31Hyperparams(), 'held-out mode requires the frozen W31Hyperparams defaults')
    validation.require(arms_filter is None, 'held-out mode cannot filter arms; the full four-arm matrix is required')
    validation.require(enforce_budget, 'held-out mode requires enforce_budget=True')
    validation.require(
        not Path(output_path).exists(),
        f'single-attempt held-out guard: output artifact already exists at {output_path}',
    )
    validation.require(lock_path is not None, 'held-out mode requires an O_EXCL lock_path')
    acquire_held_out_lock(Path(lock_path))


def run_w31_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W31Hyperparams = W31Hyperparams(),
    workers: int = 1,
    lock_path: Path | None = None,
    arms_filter: Sequence[str] | None = None,
    enforce_budget: bool = True,
    exclusive: bool | None = None,
) -> dict[str, Any]:
    checked = verify_w31_seed_split(seeds, mode)
    _validate_w31_hyperparams(hp)
    workers = resolve_worker_flags([workers])
    dest = Path(output_path)
    if mode == 'held_out':
        _prepare_held_out(
            hp = hp,
            output_path = dest,
            lock_path = lock_path,
            arms_filter = arms_filter,
            enforce_budget = enforce_budget,
        )
    specs, bpe_merges = build_w31_arm_specs(hp, enforce_budget = enforce_budget)
    arms_order = tuple(arms_filter) if arms_filter is not None else ARM_ORDER_W31
    for arm in arms_order:
        validation.key_exists(arm, specs)

    runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    jobs = [(seed, specs, bpe_merges, hp, arms_order) for seed in checked]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for seed_rows in pool.map(_run_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_w31_benchmark(runs, checked, arms_order = arms_order)
    payload = {
        'wave': 31,
        'partner_experiment': 'R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'arms_order': list(arms_order),
        'bpe_vocab_size': 257 + len(bpe_merges),
        'bpe_merges_count': len(bpe_merges),
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summary,
        'runs': runs,
    }
    write_excl = (mode == 'held_out') if exclusive is None else exclusive
    if write_excl:
        write_json_excl(dest, payload)
    else:
        write_json_atomic(dest, payload)
    return payload


def _runs_for(payload: dict[str, Any], arm_prefix: str | None = None) -> list[dict[str, Any]]:
    rows = payload['runs']
    if arm_prefix is None:
        return rows
    return [row for row in rows if str(row['arm']).startswith(arm_prefix)]


def _mean(rows: Sequence[dict[str, Any]], metric: str) -> float:
    validation.require(len(rows) > 0, 'mean of empty run list')
    return sum(float(row['metrics'][metric]) for row in rows) / len(rows)


def _values(rows: Sequence[dict[str, Any]], metric: str) -> list[float]:
    return [float(row['metrics'][metric]) for row in sorted(rows, key = lambda r: int(r['seed']))]


def _bpe_savings_ok(hp: W31Hyperparams, tying: str) -> dict[str, float]:
    specs, _ = build_w31_arm_specs(hp, enforce_budget = True)
    out: dict[str, float] = {}
    for arch in ARCH_NAMES:
        out[arch] = float(specs[f'bpe1025:{arch}:{tying}']['param_savings_pct'])
    validation.require(all(v + 1e-12 >= MIN_BPE_SAVINGS for v in out.values()), f'{tying} dropped under 32% savings')
    return out


def _score_partial(k_byte: int, baseline: dict[str, Any], bpe_runs: list[dict[str, Any]], byte_runs: list[dict[str, Any]]) -> dict[str, Any]:
    hp = W31Hyperparams(partial_byte_prefix = k_byte, grad_byte_prefix = 0, grad_alpha = 0.25)
    savings = _bpe_savings_ok(hp, 'tied_partial_vocab')
    plain_live = _mean(_runs_for(baseline, 'bpe1025:tmt0x3+swa:tied_plain'), 'live_recall_choice')
    untied_live = _mean(_runs_for(baseline, 'bpe1025:tmt0x3+swa:untied'), 'live_recall_choice')
    cand_rows = [row for row in bpe_runs if row['arm'] == 'bpe1025:tmt0x3+swa:tied_partial_vocab']
    live = _mean(cand_rows, 'live_recall_choice')
    recovery = recall_gap_recovery(live, plain_live, untied_live)
    deltas: dict[str, float] = {}
    byte_means: dict[str, float] = {}
    plain_means: dict[str, float] = {}
    for arch in ARCH_NAMES:
        if k_byte == 0:
            cand = _runs_for(baseline, f'byte:{arch}:tied_plain')
        else:
            cand = [row for row in byte_runs if row['arm'] == f'byte:{arch}:tied_partial_vocab']
        plain = _runs_for(baseline, f'byte:{arch}:tied_plain')
        byte_means[arch] = _mean(cand, 'prose_bpb')
        plain_means[arch] = _mean(plain, 'prose_bpb')
        deltas[arch] = byte_means[arch] - plain_means[arch]
    delta_sum = deltas['tmt0'] + deltas['tmt0x3+swa']
    byte_safe = all(v <= 1e-12 for v in deltas.values())
    return {
        'arm': 'tied_partial_vocab',
        'k_byte': k_byte,
        'alpha': None,
        'live_recall': live,
        'live_per_seed': _values(cand_rows, 'live_recall_choice'),
        'live_plain': plain_live,
        'live_untied': untied_live,
        'recovery': recovery,
        'byte_bpb': byte_means,
        'plain_byte_bpb': plain_means,
        'byte_delta': deltas,
        'byte_delta_sum': delta_sum,
        'byte_safe': byte_safe,
        'bpe_savings': savings,
        'savings_ok': True,
        'byte_source': 'tied_plain reuse' if k_byte == 0 else 'trained',
    }


def _score_grad(
    alpha: float,
    k_byte: int,
    baseline: dict[str, Any],
    bpe_runs: list[dict[str, Any]],
    byte_runs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    hp = W31Hyperparams(grad_alpha = alpha, grad_byte_prefix = k_byte, partial_byte_prefix = 0)
    savings = _bpe_savings_ok(hp, 'tied_partial_vocab_grad_decoupled')
    plain_live = _mean(_runs_for(baseline, 'bpe1025:tmt0x3+swa:tied_plain'), 'live_recall_choice')
    untied_live = _mean(_runs_for(baseline, 'bpe1025:tmt0x3+swa:untied'), 'live_recall_choice')
    cand_rows = [row for row in bpe_runs if row['arm'] == 'bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled']
    live = _mean(cand_rows, 'live_recall_choice')
    recovery = recall_gap_recovery(live, plain_live, untied_live)
    deltas: dict[str, float] = {}
    byte_means: dict[str, float] = {}
    plain_means: dict[str, float] = {}
    for arch in ARCH_NAMES:
        assert byte_runs is not None
        cand = [row for row in byte_runs if row['arm'] == f'byte:{arch}:tied_partial_vocab_grad_decoupled']
        plain = _runs_for(baseline, f'byte:{arch}:tied_plain')
        byte_means[arch] = _mean(cand, 'prose_bpb')
        plain_means[arch] = _mean(plain, 'prose_bpb')
        deltas[arch] = byte_means[arch] - plain_means[arch]
    return {
        'arm': 'tied_partial_vocab_grad_decoupled',
        'k_byte': k_byte,
        'alpha': alpha,
        'live_recall': live,
        'live_per_seed': _values(cand_rows, 'live_recall_choice'),
        'live_plain': plain_live,
        'live_untied': untied_live,
        'recovery': recovery,
        'byte_bpb': byte_means,
        'plain_byte_bpb': plain_means,
        'byte_delta': deltas,
        'byte_delta_sum': deltas['tmt0'] + deltas['tmt0x3+swa'],
        'byte_safe': all(v <= 1e-12 for v in deltas.values()),
        'bpe_savings': savings,
        'savings_ok': True,
        'byte_source': 'trained',
    }


def select_partial_k_byte(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    validation.require(len(rows) == len(K_BYTE_GRID), f'partial selection expects {len(K_BYTE_GRID)} rows')

    def key(row: dict[str, Any]) -> tuple[float, ...]:
        eligible = 0.0 if row['byte_safe'] and row['savings_ok'] else 1.0
        savings = 0.0 if row['savings_ok'] else 1.0
        return (eligible, savings, float(row['byte_delta_sum']), float(row['k_byte']))

    chosen = min(rows, key = key)
    eligible = [int(row['k_byte']) for row in rows if row['byte_safe'] and row['savings_ok']]
    return {
        'k_byte': int(chosen['k_byte']),
        'fallback': None if eligible else 'no_byte_safe_partial',
        'eligible_k_byte': eligible,
        'chosen': chosen,
    }


def select_grad_config(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    validation.require(len(rows) == len(ALPHA_GRID) * len(K_BYTE_GRID), 'grad selection expects the full grid')

    def joint(row: dict[str, Any]) -> bool:
        recovery = row['recovery']
        return bool(
            row['savings_ok']
            and row['byte_safe']
            and recovery is not None
            and float(recovery) + 1e-12 >= RECOVERY_MIN
        )

    def rank_joint(row: dict[str, Any]) -> tuple[float, ...]:
        return (
            -float(row['recovery']),
            float(row['byte_delta_sum']),
            abs(float(row['alpha']) - 0.25),
            float(row['k_byte']),
        )

    def rank_safe(row: dict[str, Any]) -> tuple[float, ...]:
        recovery = row['recovery']
        rec = float(recovery) if recovery is not None else -1e9
        return (-rec, float(row['byte_delta_sum']), abs(float(row['alpha']) - 0.25), float(row['k_byte']))

    def rank_degraded(row: dict[str, Any]) -> tuple[float, ...]:
        recovery = row['recovery']
        rec = float(recovery) if recovery is not None else -1e9
        meets = 0.0 if rec + 1e-12 >= RECOVERY_MIN else 1.0
        return (meets, float(row['byte_delta_sum']), -rec, abs(float(row['alpha']) - 0.25), float(row['k_byte']))

    joint_rows = [row for row in rows if joint(row)]
    if joint_rows:
        chosen = min(joint_rows, key = rank_joint)
        fallback = None
    else:
        safe = [row for row in rows if row['byte_safe'] and row['savings_ok']]
        if safe:
            chosen = min(safe, key = rank_safe)
            fallback = 'no_joint_prefer_byte_safe_then_recovery'
        else:
            pool = [row for row in rows if row['savings_ok']] or list(rows)
            chosen = min(pool, key = rank_degraded)
            fallback = 'no_byte_safe_prefer_recovery_then_least_degradation'
    return {
        'alpha': float(chosen['alpha']),
        'k_byte': int(chosen['k_byte']),
        'fallback': fallback,
        'n_joint': len(joint_rows),
        'chosen': chosen,
    }


def _load_part(path: Path, *, seeds: Sequence[int], arms: Sequence[str], hp_expect: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded = checkpoint.read_json(path)
    validation.instance(loaded, dict, 'dev part')
    validation.require(loaded.get('mode') == 'dev', f'{path} is not a dev part')
    validation.require(list(loaded.get('seeds', [])) == list(seeds), f'{path} seed mismatch')
    got_arms = list(loaded.get('arms_order', []))
    validation.require(got_arms == list(arms), f'{path} arm mismatch: {got_arms}')
    hp = loaded['hyperparams']
    for key, value in hp_expect.items():
        got = hp[key]
        if isinstance(value, float):
            validation.require(abs(float(got) - value) < 1e-12, f'{path} hyperparams[{key}]={got} != {value}')
        else:
            validation.require(got == value, f'{path} hyperparams[{key}]={got} != {value}')
    print(f'[dev] reuse {path.name}', flush = True)
    return loaded


def _dev_part(
    path: Path,
    *,
    hp: W31Hyperparams,
    arms: Sequence[str],
    workers: int,
) -> dict[str, Any]:
    expect = {
        'grad_alpha': float(hp.grad_alpha),
        'bpe_untied_prefix': int(hp.bpe_untied_prefix),
        'partial_byte_prefix': int(hp.partial_byte_prefix),
        'grad_byte_prefix': int(hp.grad_byte_prefix),
    }
    loaded = _load_part(path, seeds = W31_DEV_SEEDS, arms = arms, hp_expect = expect)
    if loaded is not None:
        return loaded
    print(f'[dev] train {path.name} arms={len(arms)}', flush = True)
    return run_w31_benchmark(
        mode = 'dev',
        seeds = W31_DEV_SEEDS,
        output_path = path,
        hp = hp,
        workers = workers,
        arms_filter = arms,
        enforce_budget = True,
        exclusive = False,
    )


def _arms(vocab: str | None, tying: str) -> tuple[str, ...]:
    regimes = (vocab,) if vocab is not None else VOCAB_REGIMES
    return tuple(f'{regime}:{arch}:{tying}' for regime in regimes for arch in ARCH_NAMES)


def run_w31_dev_calibration(*, output_path: Path, workers: int = 1) -> dict[str, Any]:
    """Train the dev grid and freeze the selection record. Does not train held-out seeds."""
    workers = resolve_worker_flags([workers])
    dest = Path(output_path)
    validation.require(not dest.exists(), f'dev calibration output already exists at {dest}')
    parts = dest.with_name(dest.stem + '_parts')
    parts.mkdir(parents = True, exist_ok = True)
    t_start = time.perf_counter()

    baseline_arms = _arms(None, 'untied') + _arms(None, 'tied_plain')
    baseline = _dev_part(
        parts / 'baselines.json',
        hp = W31Hyperparams(partial_byte_prefix = 0, grad_byte_prefix = 0, grad_alpha = 0.25),
        arms = baseline_arms,
        workers = workers,
    )
    partial_bpe = _dev_part(
        parts / 'partial_bpe.json',
        hp = W31Hyperparams(partial_byte_prefix = 0, grad_byte_prefix = 0, grad_alpha = 0.25),
        arms = _arms('bpe1025', 'tied_partial_vocab'),
        workers = workers,
    )
    partial_byte: dict[int, dict[str, Any]] = {}
    for k_byte in K_BYTE_GRID:
        if k_byte == 0:
            continue
        partial_byte[k_byte] = _dev_part(
            parts / f'partial_byte_k{k_byte}.json',
            hp = W31Hyperparams(partial_byte_prefix = k_byte, grad_byte_prefix = 0, grad_alpha = 0.25),
            arms = _arms('byte', 'tied_partial_vocab'),
            workers = workers,
        )
    grad_bpe: dict[float, dict[str, Any]] = {}
    for alpha in ALPHA_GRID:
        grad_bpe[alpha] = _dev_part(
            parts / f'grad_bpe_a{alpha:.2f}.json',
            hp = W31Hyperparams(grad_alpha = alpha, grad_byte_prefix = 0, partial_byte_prefix = 0),
            arms = _arms('bpe1025', 'tied_partial_vocab_grad_decoupled'),
            workers = workers,
        )
    grad_byte: dict[tuple[float, int], dict[str, Any]] = {}
    for alpha in ALPHA_GRID:
        for k_byte in K_BYTE_GRID:
            grad_byte[(alpha, k_byte)] = _dev_part(
                parts / f'grad_byte_a{alpha:.2f}_k{k_byte}.json',
                hp = W31Hyperparams(grad_alpha = alpha, grad_byte_prefix = k_byte, partial_byte_prefix = 0),
                arms = _arms('byte', 'tied_partial_vocab_grad_decoupled'),
                workers = workers,
            )

    partial_rows = []
    for k_byte in K_BYTE_GRID:
        byte_payload = partial_byte.get(k_byte, {'runs': []})
        partial_rows.append(_score_partial(k_byte, baseline, partial_bpe['runs'], byte_payload['runs']))
    grad_rows = []
    for alpha in ALPHA_GRID:
        for k_byte in K_BYTE_GRID:
            grad_rows.append(_score_grad(
                alpha, k_byte, baseline, grad_bpe[alpha]['runs'], grad_byte[(alpha, k_byte)]['runs'],
            ))
    partial_choice = select_partial_k_byte(partial_rows)
    grad_choice = select_grad_config(grad_rows)
    envelope = {
        'wave': 31,
        'phase': 'dev_calibration',
        'partner_experiment': 'R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER',
        'seeds': list(W31_DEV_SEEDS),
        'held_out_seeds_not_trained': list(W31_HELD_OUT_SEEDS),
        'selection_rule': SELECTION_RULE,
        'wall_sec': time.perf_counter() - t_start,
        'workers': workers,
        'partial_rows': partial_rows,
        'grad_rows': grad_rows,
        'selection': {
            'tied_partial_vocab': {k: v for k, v in partial_choice.items() if k != 'chosen'},
            'tied_partial_vocab_grad_decoupled': {k: v for k, v in grad_choice.items() if k != 'chosen'},
            'partial_chosen': partial_choice['chosen'],
            'grad_chosen': grad_choice['chosen'],
        },
    }
    write_json_excl(dest, envelope)
    print(
        f"[dev] partial K_byte={partial_choice['k_byte']} fallback={partial_choice['fallback']}; "
        f"grad alpha={grad_choice['alpha']} K_byte={grad_choice['k_byte']} fallback={grad_choice['fallback']}",
        flush = True,
    )
    return envelope


def canonical_plan(hp: W31Hyperparams | None = None) -> dict[str, Any]:
    frozen = W31Hyperparams() if hp is None else hp
    return {
        'n': len(W31_HELD_OUT_SEEDS),
        'df': len(W31_HELD_OUT_SEEDS) - 1,
        'holm_m': W31_HOLM_M,
        'holm_alpha': HOLM_ALPHA,
        'dev_seeds': list(W31_DEV_SEEDS),
        'heldout_seeds': list(W31_HELD_OUT_SEEDS),
        'k_bpe': int(frozen.bpe_untied_prefix),
        'partial_byte_prefix': int(frozen.partial_byte_prefix),
        'grad_alpha': float(frozen.grad_alpha),
        'grad_byte_prefix': int(frozen.grad_byte_prefix),
        'min_bpe_param_savings': MIN_BPE_SAVINGS,
        'recovery_min': RECOVERY_MIN,
        'confirmatory': [
            {'panel': panel, 'metric': metric, 'candidate': left, 'baseline': right, 'gate': gate}
            for panel, metric, left, right, gate in CONFIRMATORY
        ],
        'formulas': FORMULAS,
        'selection_rule': SELECTION_RULE,
        'max_workers': MAX_WORKERS,
    }


def plan_sha256(hp: W31Hyperparams | None = None) -> str:
    raw = json.dumps(canonical_plan(hp), sort_keys = True, separators = (',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def lf_sha256(path: Path) -> str:
    data = Path(path).read_bytes()
    validation.require(b'\r\n' not in data, f'{path} contains CRLF bytes')
    return hashlib.sha256(data).hexdigest()


def format_w31_param_table(hp: W31Hyperparams = W31Hyperparams()) -> str:
    specs, _ = build_w31_arm_specs(hp, enforce_budget = True)
    lines = [f"{'arm':52s} {'dim':>4s} {'params':>8s} {'save%':>8s} {'mode':>16s} {'K':>5s} {'tied%':>7s}"]
    for arm in ARM_ORDER_W31:
        info = specs[arm]
        k = info['requested_prefix']
        tied = info['tied_vocab_fraction']
        mode = info['tied_head_mode'] or 'untied'
        lines.append(
            f"{arm:52s} {info['config']['dim']:4d} {info['estimated_params']:8d} "
            f"{info['param_savings_pct'] * 100:7.2f}% {mode:>16s} "
            f"{('-' if k is None else str(k)):>5s} "
            f"{('-' if tied is None else f'{tied * 100:.2f}%'):>7s}"
        )
    return '\n'.join(lines)


def format_w31_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s",
        f"{'arm':52s} {'dim':>3s} {'params':>7s} {'save%':>6s} {'bpb':>6s} {'live':>6s}",
    ]
    for arm in ARM_ORDER_W31:
        if arm not in arms:
            continue
        info = arms[arm]
        m = info['metrics']
        save = info['param_savings_pct'] or 0.0
        lines.append(
            f"{arm:52s} {info['dim']:3d} {info['param_count']:7d} {save * 100:5.1f}% "
            f"{m['prose_bpb']['mean']:6.3f} {m['live_recall_choice']['mean'] * 100:5.1f}%"
        )
    return '\n'.join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description = 'Wave 31 D#41 partial-vocabulary high-power benchmark')
    parser.add_argument('--mode', required = True, choices = ('dev', 'held-out', 'held_out', 'params'))
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, default = None)
    parser.add_argument(
        '--lock',
        type = Path,
        default = Path('runs/held_out_w31_d41_partial_vocab_high_power.lock'),
    )
    parser.add_argument('--workers', action = 'append', type = int, default = None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(None if argv is None else list(argv))
    mode = normalize_mode(args.mode)
    workers = resolve_worker_flags(args.workers)
    if mode == 'params':
        print(format_w31_param_table(W31Hyperparams()), flush = True)
        print(f'plan_sha256={plan_sha256()}', flush = True)
        return
    validation.require(args.output is not None, '--output is required for dev and held-out')
    if mode == 'dev':
        validation.require(
            args.seeds is None or tuple(args.seeds) == W31_DEV_SEEDS,
            f'dev calibration only trains {W31_DEV_SEEDS}',
        )
        run_w31_dev_calibration(output_path = args.output, workers = workers)
        return
    validation.require(args.seeds is None, 'held-out mode does not accept a seed override')
    payload = run_w31_benchmark(
        mode = 'held_out',
        seeds = W31_HELD_OUT_SEEDS,
        output_path = args.output,
        hp = W31Hyperparams(),
        workers = workers,
        lock_path = args.lock,
        arms_filter = None,
        enforce_budget = True,
        exclusive = True,
    )
    print(format_w31_summary_table(payload), flush = True)


if __name__ == '__main__':
    main()
