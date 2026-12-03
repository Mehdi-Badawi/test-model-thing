from __future__ import annotations

import concurrent.futures
import multiprocessing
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
    W27Hyperparams,
    _best_matched_dim,
    _make_arm_config,
    acquire_held_out_lock,
    build_w27_bpe_merges,
    build_w27_seed_datasets,
    run_w27_arm_seed,
)

W29_DEV_SEEDS: tuple[int, ...] = W27_DEV_SEEDS
W29_HELD_OUT_SEEDS: tuple[int, ...] = (27601, 27612, 27623, 27634, 27645)

TYING_REGIMES_W29: tuple[str, ...] = (
    'untied',
    'tied_plain',
    'tied_lowrank_hi',
    'tied_grad_decoupled',
)

ARM_ORDER_W29: tuple[str, ...] = tuple(
    f'{vocab}:{arch}:{tying}'
    for vocab in VOCAB_REGIMES
    for arch in ARCH_NAMES
    for tying in TYING_REGIMES_W29
)

# 4 panels × 6 pairwise contrasts among the 4 arms.
W29_HOLM_M: int = 24

LOW_RANK_CANDIDATES: tuple[int, ...] = (12, 16, 24)
GRAD_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5)
GRAD_ADAPTERS: tuple[int, ...] = (0, 8)
BYTE_BPB_TOL: float = 0.0
LIVE_RECALL_TIE_EPS: float = 0.01

_PAIR_ORDER: tuple[tuple[str, str], ...] = (
    ('tied_plain', 'untied'),
    ('tied_lowrank_hi', 'untied'),
    ('tied_grad_decoupled', 'untied'),
    ('tied_lowrank_hi', 'tied_plain'),
    ('tied_grad_decoupled', 'tied_plain'),
    ('tied_grad_decoupled', 'tied_lowrank_hi'),
)


@dataclass(frozen = True)
class W29Hyperparams(W27Hyperparams):
    # Frozen by dev seeds (11, 22, 33). Both picks used the byte-BPB fallback
    # (`fallback_no_byte_safe`); see docs/w29-d41-partial-hybrid-tying-prereg.md.
    # Held-out ignores CLI overrides and requires equality with this dataclass.
    lowrank_rank: int = 12
    lowrank_init_scale: float = 0.5
    grad_alpha: float = 0.25
    adapter_rank: int = 0
    adapter_init_scale: float = 0.5
    min_bpe_param_savings_pct: float = 0.35


def verify_w29_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(W29_DEV_SEEDS)
    held_set = set(W29_HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == W29_HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {W29_HELD_OUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked


def _validate_w29_hyperparams(hp: W29Hyperparams) -> None:
    validation.require(
        hp.lowrank_rank in LOW_RANK_CANDIDATES,
        f'lowrank_rank {hp.lowrank_rank} is outside the preregistered set {LOW_RANK_CANDIDATES}',
    )
    validation.require(
        hp.grad_alpha in GRAD_ALPHAS,
        f'grad_alpha {hp.grad_alpha} is outside the preregistered set {GRAD_ALPHAS}',
    )
    validation.require(
        hp.adapter_rank in GRAD_ADAPTERS,
        f'adapter_rank {hp.adapter_rank} is outside the preregistered set {GRAD_ADAPTERS}',
    )
    validation.require(hp.lowrank_init_scale == 0.5, 'lowrank_init_scale is frozen at the Wave 28 value 0.5')
    validation.require(hp.adapter_init_scale == 0.5, 'adapter_init_scale is frozen at 0.5')
    validation.require(
        abs(hp.min_bpe_param_savings_pct - 0.35) < 1e-12,
        'min_bpe_param_savings_pct is frozen at 0.35',
    )


def _make_w29_arm_config(
    *,
    arch: str,
    dim: int,
    tying: str,
    hp: W29Hyperparams,
) -> dict[str, Any]:
    if tying == 'untied':
        return _make_arm_config(arch = arch, dim = dim, tie_weights = False, hp = hp)

    cfg = _make_arm_config(arch = arch, dim = dim, tie_weights = True, hp = hp)
    if tying == 'tied_plain':
        cfg['tied_head_mode'] = 'plain'
    elif tying == 'tied_lowrank_hi':
        cfg['tied_head_mode'] = 'lowrank_proj'
        cfg['tied_head_rank'] = hp.lowrank_rank
        cfg['tied_head_init_scale'] = hp.lowrank_init_scale
    elif tying == 'tied_grad_decoupled':
        cfg['tied_head_mode'] = 'grad_decoupled'
        cfg['tied_head_alpha'] = hp.grad_alpha
        if hp.adapter_rank > 0:
            cfg['tied_head_rank'] = hp.adapter_rank
            cfg['tied_head_init_scale'] = hp.adapter_init_scale
    else:
        raise validation.ValidationError(f'unknown Wave 29 tying regime {tying!r}')
    return cfg


def build_w29_arm_specs(
    hp: W29Hyperparams = W29Hyperparams(),
    merges: Merges | None = None,
    *,
    enforce_budget: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, int]]]:
    _validate_w29_hyperparams(hp)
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
            plain_params = estimate_stack_params(
                _make_w29_arm_config(arch = arch, dim = base_dim, tying = 'tied_plain', hp = hp),
                vocab = vocab_size,
            )

            for tying in TYING_REGIMES_W29:
                cfg = _make_w29_arm_config(arch = arch, dim = base_dim, tying = tying, hp = hp)
                est_params = estimate_stack_params(cfg, vocab = vocab_size)
                param_savings_pct = (untied_params - est_params) / float(untied_params)
                head_extra_pct = (est_params - plain_params) / float(untied_params) if tying != 'untied' else 0.0

                if enforce_budget and tying in ('tied_lowrank_hi', 'tied_grad_decoupled') and vocab_regime == 'bpe1025':
                    validation.require(
                        param_savings_pct + 1e-12 >= hp.min_bpe_param_savings_pct,
                        f'{vocab_regime}:{arch}:{tying} savings {param_savings_pct * 100:.2f}% '
                        f'must be >= {hp.min_bpe_param_savings_pct * 100:.2f}%',
                    )

                arm_id = f'{vocab_regime}:{arch}:{tying}'
                specs[arm_id] = {
                    'arm': arm_id,
                    'vocab_regime': vocab_regime,
                    'vocab_size': vocab_size,
                    'arch': arch,
                    'tying': tying,
                    'tied_head_mode': cfg.get('tied_head_mode'),
                    'merges': regime_merges,
                    'config': cfg,
                    'estimated_params': est_params,
                    'untied_ref_params': untied_params,
                    'plain_ref_params': plain_params,
                    'param_savings_pct': param_savings_pct,
                    'head_extra_pct_vs_untied': head_extra_pct,
                }

    return specs, bpe_merges


def summarize_w29_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
    arms_order: Sequence[str] = ARM_ORDER_W29,
) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms_order}
    for row in runs:
        if row['arm'] in by_arm:
            by_arm[row['arm']][row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in arms_order:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'vocab_regime': ordered[0]['vocab_regime'],
            'vocab_size': ordered[0]['vocab_size'],
            'arch': ordered[0]['arch'],
            'tying': ordered[0]['tying'],
            'tie_weights': ordered[0]['tie_weights'],
            'tied_head_mode': ordered[0]['tied_head_mode'],
            'dim': ordered[0]['dim'],
            'param_breakdown': ordered[0]['param_breakdown'],
            'param_count': ordered[0]['param_count'],
            'param_savings_pct': ordered[0]['param_savings_pct'],
            'head_extra_pct_vs_untied': ordered[0]['head_extra_pct_vs_untied'],
            'train_tokens': ordered[0]['train_tokens'],
            'train_updates': ordered[0]['train_updates'],
            'metrics': {},
        }
        for name in metric_names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = (
                (sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
                if len(vals) > 1
                else 0.0
            )
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    pairs: list[tuple[str, str]] = []
    present = set(arms_order)
    for vocab in VOCAB_REGIMES:
        for arch in ARCH_NAMES:
            for left, right in _PAIR_ORDER:
                arm_a = f'{vocab}:{arch}:{left}'
                arm_b = f'{vocab}:{arch}:{right}'
                if arm_a in present and arm_b in present:
                    pairs.append((arm_a, arm_b))

    family_metrics = (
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
    )

    paired_holm: dict[str, list[dict[str, Any]]] = {}
    if pairs and len(seeds) >= 2:
        for metric in family_metrics:
            family: list[dict[str, Any]] = []
            for arm_a, arm_b in pairs:
                vals_a = [by_arm[arm_a][s]['metrics'][metric] for s in seeds]
                vals_b = [by_arm[arm_b][s]['metrics'][metric] for s in seeds]
                summary = paired_t_summary(vals_a, vals_b)
                summary['comparison'] = f'{arm_a} - {arm_b}'
                summary['arm_a'] = arm_a
                summary['arm_b'] = arm_b
                summary['metric'] = metric
                family.append(summary)
            paired_holm[metric] = holm_bonferroni(family)

    return {
        'seeds': list(seeds),
        'arms': arm_summaries,
        'paired_holm': paired_holm,
        'holm_m': len(pairs),
    }


def _run_seed_worker(
    args: tuple[int, dict[str, dict[str, Any]], list[tuple[int, int]], W29Hyperparams, tuple[str, ...]],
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
            f"[seed={seed} {arm:42s}] dim={row['dim']:2d} p={row['param_count']:6d} "
            f"save={row['param_savings_pct'] * 100:5.1f}% bpb={m['prose_bpb']:.3f} "
            f"1h={m['assoc_choice'] * 100:5.1f}% 2h={m['multihop_choice'] * 100:5.1f}% "
            f"live={m['live_recall_choice'] * 100:5.1f}% "
            f"B8={m['tput_b8_tok_s']:6.0f} B32={m['tput_b32_tok_s']:6.0f} ({m['train_sec']:.1f}s)",
            flush = True,
        )
    return rows


def run_w29_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W29Hyperparams = W29Hyperparams(),
    workers: int = 1,
    lock_path: Path | None = None,
    arms_filter: Sequence[str] | None = None,
    enforce_budget: bool = True,
) -> dict[str, Any]:
    checked_seeds = verify_w29_seed_split(seeds, mode)
    _validate_w29_hyperparams(hp)
    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(
            hp == W29Hyperparams(),
            'held-out mode requires the frozen W29Hyperparams defaults',
        )
        validation.require(
            arms_filter is None,
            'held-out mode cannot filter arms; full ARM_ORDER_W29 matrix is required',
        )
        validation.require(
            enforce_budget,
            'held-out mode requires enforce_budget=True',
        )
        validation.require(
            not dest.exists(),
            f'single-attempt held-out guard: output artifact already exists at {dest}',
        )
        validation.require(lock_path is not None, 'held-out mode requires an O_EXCL lock_path')
        acquire_held_out_lock(Path(lock_path))
    dest.parent.mkdir(parents = True, exist_ok = True)
    validation.positive(workers, 'workers')

    specs, bpe_merges = build_w29_arm_specs(hp, enforce_budget = enforce_budget)
    arms_order = tuple(arms_filter) if arms_filter is not None else ARM_ORDER_W29
    for arm in arms_order:
        validation.key_exists(arm, specs)

    runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    jobs = [(seed, specs, bpe_merges, hp, arms_order) for seed in checked_seeds]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for seed_rows in pool.map(_run_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_w29_benchmark(runs, checked_seeds, arms_order = arms_order)
    payload = {
        'wave': 29,
        'partner_experiment': 'R-W29-HYDROGEN-D41-PARTIAL-HYBRID-TYING',
        'mode': mode,
        'seeds': list(checked_seeds),
        'hyperparams': asdict(hp),
        'bpe_vocab_size': 257 + len(bpe_merges),
        'bpe_merges_count': len(bpe_merges),
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summary,
        'runs': runs,
    }

    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload


def _mean(payload: dict[str, Any], arm: str, metric: str) -> float:
    return float(payload['summary']['arms'][arm]['metrics'][metric]['mean'])


def _worst_byte_regression(row: dict[str, Any]) -> float:
    return max(
        row['byte_bpb'][arch] - row['plain_byte_bpb'][arch]
        for arch in ARCH_NAMES
    )


def _recall_better(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a['live_recall'] > b['live_recall'] + LIVE_RECALL_TIE_EPS


def select_lowrank_hi(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pick `r` on dev. Prefer byte-BPB-safe rows, then higher live recall, then smaller `r`."""
    validation.require(len(rows) == len(LOW_RANK_CANDIDATES), 'low-rank selection expects one row per candidate rank')
    got = tuple(sorted(int(row['rank']) for row in rows))
    validation.require(got == LOW_RANK_CANDIDATES, f'low-rank rows must cover {LOW_RANK_CANDIDATES}, got {got}')
    for row in rows:
        for arch in ARCH_NAMES:
            validation.require(
                float(row['bpe_savings'][arch]) + 1e-12 >= 0.35,
                f"rank {row['rank']} {arch} bpe savings fall under 35%",
            )

    eligible = [
        row for row in rows
        if all(row['byte_bpb'][arch] <= row['plain_byte_bpb'][arch] + BYTE_BPB_TOL for arch in ARCH_NAMES)
    ]
    pool = list(eligible) if eligible else list(rows)
    fallback = not eligible

    def better(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if fallback:
            wa, wb = _worst_byte_regression(a), _worst_byte_regression(b)
            if abs(wa - wb) > 1e-12:
                return wa < wb
        if _recall_better(a, b):
            return True
        if _recall_better(b, a):
            return False
        return int(a['rank']) < int(b['rank'])

    chosen = pool[0]
    for row in pool[1:]:
        if better(row, chosen):
            chosen = row
    return {
        'rank': int(chosen['rank']),
        'fallback_no_byte_safe': fallback,
        'eligible_ranks': [int(row['rank']) for row in eligible],
        'chosen': chosen,
    }


def select_grad_decoupled(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pick `(alpha, adapter_rank)` on dev. On a recall tie prefer no adapter, then higher alpha."""
    expected = {(alpha, adapter) for alpha in GRAD_ALPHAS for adapter in GRAD_ADAPTERS}
    got = {(float(row['alpha']), int(row['adapter_rank'])) for row in rows}
    validation.require(got == expected, f'grad rows must cover {sorted(expected)}, got {sorted(got)}')
    for row in rows:
        for arch in ARCH_NAMES:
            validation.require(
                float(row['bpe_savings'][arch]) + 1e-12 >= 0.35,
                f"alpha {row['alpha']} adapter {row['adapter_rank']} {arch} bpe savings fall under 35%",
            )

    eligible = [
        row for row in rows
        if all(row['byte_bpb'][arch] <= row['plain_byte_bpb'][arch] + BYTE_BPB_TOL for arch in ARCH_NAMES)
    ]
    pool = list(eligible) if eligible else list(rows)
    fallback = not eligible

    def better(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if fallback:
            wa, wb = _worst_byte_regression(a), _worst_byte_regression(b)
            if abs(wa - wb) > 1e-12:
                return wa < wb
        if _recall_better(a, b):
            return True
        if _recall_better(b, a):
            return False
        if int(a['adapter_rank']) != int(b['adapter_rank']):
            return int(a['adapter_rank']) < int(b['adapter_rank'])
        return float(a['alpha']) > float(b['alpha'])

    chosen = pool[0]
    for row in pool[1:]:
        if better(row, chosen):
            chosen = row
    return {
        'alpha': float(chosen['alpha']),
        'adapter_rank': int(chosen['adapter_rank']),
        'fallback_no_byte_safe': fallback,
        'eligible': [
            {'alpha': float(row['alpha']), 'adapter_rank': int(row['adapter_rank'])}
            for row in eligible
        ],
        'chosen': chosen,
    }


def score_tying_payload(
    payload: dict[str, Any],
    baseline: dict[str, Any],
    tying: str,
    *,
    identity: dict[str, Any],
) -> dict[str, Any]:
    return {
        **identity,
        'live_recall': _mean(payload, f'bpe1025:tmt0x3+swa:{tying}', 'live_recall_choice'),
        'live_plain': _mean(baseline, 'bpe1025:tmt0x3+swa:tied_plain', 'live_recall_choice'),
        'live_untied': _mean(baseline, 'bpe1025:tmt0x3+swa:untied', 'live_recall_choice'),
        'byte_bpb': {arch: _mean(payload, f'byte:{arch}:{tying}', 'prose_bpb') for arch in ARCH_NAMES},
        'plain_byte_bpb': {
            arch: _mean(baseline, f'byte:{arch}:tied_plain', 'prose_bpb') for arch in ARCH_NAMES
        },
        'bpe_savings': {
            arch: float(payload['summary']['arms'][f'bpe1025:{arch}:{tying}']['param_savings_pct'])
            for arch in ARCH_NAMES
        },
    }


def recall_gap_recovery(live_candidate: float, live_plain: float, live_untied: float) -> float | None:
    gap = live_untied - live_plain
    if gap <= 1e-12:
        return None
    return (live_candidate - live_plain) / gap


def _arms_for(tyings: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        f'{vocab}:{arch}:{tying}'
        for vocab in VOCAB_REGIMES
        for arch in ARCH_NAMES
        for tying in tyings
    )


def _load_or_run_dev(path: Path, **kwargs: Any) -> dict[str, Any]:
    if path.exists():
        print(f'[dev-sweep] reuse {path.name}', flush = True)
        loaded = checkpoint.read_json(path)
        validation.instance(loaded, dict, 'dev sweep partial')
        return loaded
    return run_w29_benchmark(output_path = path, **kwargs)


def run_w29_dev_sweep(
    *,
    output_path: Path,
    workers: int = 1,
) -> dict[str, Any]:
    """Full dev-seed sweep used to freeze `lowrank_rank`, `grad_alpha`, and `adapter_rank`."""
    dest = Path(output_path)
    validation.require(not dest.exists(), f'dev sweep output already exists at {dest}')
    seeds = W29_DEV_SEEDS
    t_start = time.perf_counter()

    print('[dev-sweep] baselines untied + tied_plain', flush = True)
    baseline = _load_or_run_dev(
        dest.with_name(dest.stem + '_baselines.json'),
        mode = 'dev',
        seeds = seeds,
        hp = W29Hyperparams(),
        workers = workers,
        arms_filter = _arms_for(('untied', 'tied_plain')),
        enforce_budget = True,
    )

    lowrank_rows: list[dict[str, Any]] = []
    for rank in LOW_RANK_CANDIDATES:
        print(f'[dev-sweep] tied_lowrank_hi r={rank}', flush = True)
        payload = _load_or_run_dev(
            dest.with_name(f'{dest.stem}_lowrank_r{rank}.json'),
            mode = 'dev',
            seeds = seeds,
            hp = W29Hyperparams(lowrank_rank = rank),
            workers = workers,
            arms_filter = _arms_for(('tied_lowrank_hi',)),
            enforce_budget = True,
        )
        lowrank_rows.append(score_tying_payload(
            payload, baseline, 'tied_lowrank_hi', identity = {'rank': rank},
        ))

    grad_rows: list[dict[str, Any]] = []
    for alpha in GRAD_ALPHAS:
        for adapter in GRAD_ADAPTERS:
            print(f'[dev-sweep] tied_grad_decoupled alpha={alpha} adapter={adapter}', flush = True)
            payload = _load_or_run_dev(
                dest.with_name(f'{dest.stem}_grad_a{alpha}_r{adapter}.json'),
                mode = 'dev',
                seeds = seeds,
                hp = W29Hyperparams(grad_alpha = alpha, adapter_rank = adapter),
                workers = workers,
                arms_filter = _arms_for(('tied_grad_decoupled',)),
                enforce_budget = True,
            )
            grad_rows.append(score_tying_payload(
                payload,
                baseline,
                'tied_grad_decoupled',
                identity = {'alpha': alpha, 'adapter_rank': adapter},
            ))

    lowrank_choice = select_lowrank_hi(lowrank_rows)
    grad_choice = select_grad_decoupled(grad_rows)
    selection = {
        'rule': (
            'On dev seeds (11, 22, 33), keep only candidates with >= 35% bpe1025 param savings. '
            'Prefer candidates whose mean byte prose BPB is <= tied_plain on both byte panels '
            f'(tol={BYTE_BPB_TOL}). Among that pool, maximize bpe1025:tmt0x3+swa live recall; '
            f'ties within {LIVE_RECALL_TIE_EPS:.0%} absolute recall take the smaller rank, or for the '
            'gradient arm the adapter-free setting and then the higher alpha. If no candidate is '
            'byte-safe, fall back to the smallest worst-panel byte BPB increase, then the same tie breaks.'
        ),
        'lowrank': {k: v for k, v in lowrank_choice.items() if k != 'chosen'},
        'grad_decoupled': {k: v for k, v in grad_choice.items() if k != 'chosen'},
        'lowrank_recovery': recall_gap_recovery(
            lowrank_choice['chosen']['live_recall'],
            lowrank_choice['chosen']['live_plain'],
            lowrank_choice['chosen']['live_untied'],
        ),
        'grad_recovery': recall_gap_recovery(
            grad_choice['chosen']['live_recall'],
            grad_choice['chosen']['live_plain'],
            grad_choice['chosen']['live_untied'],
        ),
    }
    envelope = {
        'wave': 29,
        'phase': 'dev_sweep',
        'seeds': list(seeds),
        'wall_sec': time.perf_counter() - t_start,
        'baseline_wall_sec': baseline['wall_sec'],
        'lowrank_rows': lowrank_rows,
        'grad_rows': grad_rows,
        'selection': selection,
    }
    checkpoint.write_json(dest, envelope, exclusive = True)
    print(
        f"[dev-sweep] selected lowrank r={selection['lowrank']['rank']} "
        f"recovery={selection['lowrank_recovery']:.3f}; "
        f"grad alpha={selection['grad_decoupled']['alpha']} "
        f"adapter={selection['grad_decoupled']['adapter_rank']} "
        f"recovery={selection['grad_recovery']:.3f}",
        flush = True,
    )
    return envelope


def format_w29_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    hp = payload['hyperparams']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"(lowrank_rank={hp['lowrank_rank']}, grad_alpha={hp['grad_alpha']}, adapter_rank={hp['adapter_rank']})",
        f"{'arm':42s} {'dim':>3s} {'params':>7s} {'save%':>6s} {'extra%':>6s} {'bpb':>6s} {'live':>6s} {'B8':>6s} {'B32':>6s}",
    ]
    order = [arm for arm in ARM_ORDER_W29 if arm in arms]
    for arm in order:
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"{arm:42s} {info['dim']:3d} {info['param_count']:7d} "
            f"{info['param_savings_pct'] * 100:5.1f}% "
            f"{info['head_extra_pct_vs_untied'] * 100:5.2f}% "
            f"{m['prose_bpb']['mean']:6.3f} "
            f"{m['live_recall_choice']['mean'] * 100:5.1f}% "
            f"{m['tput_b8_tok_s']['mean']:6.0f} "
            f"{m['tput_b32_tok_s']['mean']:6.0f}"
        )
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    defaults = W29Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 29 D#41 partial hybrid tying benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out', 'dev_sweep'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock', type = Path, default = Path('runs/held_out_w29_d41_partial_hybrid_tying.lock'))
    parser.add_argument('--lowrank-rank', type = int, default = defaults.lowrank_rank)
    parser.add_argument('--grad-alpha', type = float, default = defaults.grad_alpha)
    parser.add_argument('--adapter-rank', type = int, default = defaults.adapter_rank)
    parser.add_argument('--tyings', type = str, nargs = '+', default = None)
    parser.add_argument('--workers', type = int, default = 1)
    args = parser.parse_args(argv)

    if args.mode == 'dev_sweep':
        run_w29_dev_sweep(output_path = args.output, workers = args.workers)
        return

    seeds = tuple(args.seeds) if args.seeds is not None else (
        W29_DEV_SEEDS if args.mode == 'dev' else W29_HELD_OUT_SEEDS
    )
    if args.mode == 'held_out':
        hp = defaults
        lock_path = args.lock
        arms_filter = None
        enforce_budget = True
    else:
        hp = W29Hyperparams(
            lowrank_rank = args.lowrank_rank,
            grad_alpha = args.grad_alpha,
            adapter_rank = args.adapter_rank,
        )
        lock_path = None
        if args.tyings is not None:
            arms_filter = _arms_for(tuple(args.tyings))
        else:
            arms_filter = None
        enforce_budget = True

    payload = run_w29_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        hp = hp,
        workers = args.workers,
        lock_path = lock_path,
        arms_filter = arms_filter,
        enforce_budget = enforce_budget,
    )
    print(format_w29_summary_table(payload), flush = True)


if __name__ == '__main__':
    main()
