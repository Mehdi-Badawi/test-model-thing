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

W30_DEV_SEEDS: tuple[int, ...] = W27_DEV_SEEDS
W30_HELD_OUT_SEEDS: tuple[int, ...] = (28301, 28312, 28323, 28334, 28345)

TYING_REGIMES_W30: tuple[str, ...] = (
    'untied',
    'tied_plain',
    'tied_grad_decoupled',
    'tied_partial_vocab',
    'tied_partial_vocab_grad_decoupled',
)

ARM_ORDER_W30: tuple[str, ...] = tuple(
    f'{vocab}:{arch}:{tying}'
    for vocab in VOCAB_REGIMES
    for arch in ARCH_NAMES
    for tying in TYING_REGIMES_W30
)

# 4 panels × 10 pairwise contrasts among the 5 arms.
W30_HOLM_M: int = 40

# Intervals reported to the write-up are the unadjusted Student-t 95% paired
# intervals. Holm adjustment is applied to p-values (`p_holm`) only.
_PAIR_ORDER: tuple[tuple[str, str], ...] = (
    ('tied_plain', 'untied'),
    ('tied_grad_decoupled', 'untied'),
    ('tied_partial_vocab', 'untied'),
    ('tied_partial_vocab_grad_decoupled', 'untied'),
    ('tied_grad_decoupled', 'tied_plain'),
    ('tied_partial_vocab', 'tied_plain'),
    ('tied_partial_vocab_grad_decoupled', 'tied_plain'),
    ('tied_partial_vocab', 'tied_grad_decoupled'),
    ('tied_partial_vocab_grad_decoupled', 'tied_grad_decoupled'),
    ('tied_partial_vocab_grad_decoupled', 'tied_partial_vocab'),
)

PARTIAL_TYINGS: tuple[str, ...] = (
    'tied_partial_vocab',
    'tied_partial_vocab_grad_decoupled',
)


@dataclass(frozen = True)
class W30Hyperparams(W27Hyperparams):
    # Frozen before held-out. Prefix sizes are the preregistered byte/control
    # spans. They are kept only because both bpe1025 arches stay at or above
    # `min_bpe_param_savings_pct` and at least 75% of each vocabulary stays tied.
    # `grad_alpha` is the Wave 29 held-out pick and is not re-swept.
    grad_alpha: float = 0.25
    bpe_untied_prefix: int = 256
    byte_untied_prefix: int = 64
    min_bpe_param_savings_pct: float = 0.30
    min_tied_vocab_fraction: float = 0.75


def verify_w30_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(W30_DEV_SEEDS)
    held_set = set(W30_HELD_OUT_SEEDS)
    prior_held = set(W27_HELD_OUT_SEEDS) | set(W29_HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')
    validation.require(held_set.isdisjoint(prior_held), 'Wave 30 held-out seeds overlap an earlier held-out cohort')
    validation.require(dev_set.isdisjoint(prior_held), 'dev seeds overlap an earlier held-out cohort')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
        prior = sorted(set(checked) & prior_held)
        validation.require(not prior, f'earlier held-out seeds {prior} are forbidden in dev mode')
    else:
        validation.require(
            checked == W30_HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {W30_HELD_OUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked


def _validate_w30_hyperparams(hp: W30Hyperparams) -> None:
    validation.require(not isinstance(hp.grad_alpha, bool), 'grad_alpha cannot be boolean')
    validation.require(0.0 <= float(hp.grad_alpha) <= 1.0, f'grad_alpha ({hp.grad_alpha}) must be in [0, 1]')
    validation.require(abs(float(hp.grad_alpha) - 0.25) < 1e-12, 'grad_alpha is frozen at the Wave 29 value 0.25')
    validation.instance(hp.bpe_untied_prefix, int, 'bpe_untied_prefix')
    validation.require(not isinstance(hp.bpe_untied_prefix, bool), 'bpe_untied_prefix cannot be boolean')
    validation.positive(hp.bpe_untied_prefix, 'bpe_untied_prefix')
    validation.instance(hp.byte_untied_prefix, int, 'byte_untied_prefix')
    validation.require(not isinstance(hp.byte_untied_prefix, bool), 'byte_untied_prefix cannot be boolean')
    validation.positive(hp.byte_untied_prefix, 'byte_untied_prefix')
    validation.require(
        abs(hp.min_bpe_param_savings_pct - 0.30) < 1e-12,
        'min_bpe_param_savings_pct is frozen at 0.30',
    )
    validation.require(
        abs(hp.min_tied_vocab_fraction - 0.75) < 1e-12,
        'min_tied_vocab_fraction is frozen at 0.75',
    )


def prefix_for_regime(vocab_regime: str, hp: W30Hyperparams) -> int:
    if vocab_regime == 'bpe1025':
        return int(hp.bpe_untied_prefix)
    if vocab_regime == 'byte':
        return int(hp.byte_untied_prefix)
    raise validation.ValidationError(f'unknown vocab regime {vocab_regime!r}')


def _make_w30_arm_config(
    *,
    arch: str,
    dim: int,
    tying: str,
    vocab_regime: str,
    hp: W30Hyperparams,
) -> dict[str, Any]:
    if tying == 'untied':
        return _make_arm_config(arch = arch, dim = dim, tie_weights = False, hp = hp)

    cfg = _make_arm_config(arch = arch, dim = dim, tie_weights = True, hp = hp)
    if tying == 'tied_plain':
        cfg['tied_head_mode'] = 'plain'
    elif tying == 'tied_grad_decoupled':
        cfg['tied_head_mode'] = 'grad_decoupled'
        cfg['tied_head_alpha'] = hp.grad_alpha
    elif tying in PARTIAL_TYINGS:
        cfg['tied_head_mode'] = 'partial_vocab'
        cfg['untied_vocab_prefix'] = prefix_for_regime(vocab_regime, hp)
        if tying == 'tied_partial_vocab_grad_decoupled':
            cfg['tied_head_alpha'] = hp.grad_alpha
    else:
        raise validation.ValidationError(f'unknown Wave 30 tying regime {tying!r}')
    return cfg


def max_prefix_keeping_savings(
    *,
    arch: str,
    dim: int,
    vocab: int,
    vocab_regime: str,
    hp: W30Hyperparams,
    min_savings: float | None = None,
) -> int:
    """Largest K whose partial-vocab arm still meets the savings floor. No training."""
    floor = hp.min_bpe_param_savings_pct if min_savings is None else float(min_savings)
    untied_cfg = _make_w30_arm_config(
        arch = arch, dim = dim, tying = 'untied', vocab_regime = vocab_regime, hp = hp,
    )
    untied_params = estimate_stack_params(untied_cfg, vocab = vocab)
    best = 0
    lo, hi = 1, vocab - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        probe = W30Hyperparams(
            bpe_untied_prefix = mid if vocab_regime == 'bpe1025' else hp.bpe_untied_prefix,
            byte_untied_prefix = mid if vocab_regime == 'byte' else hp.byte_untied_prefix,
        )
        cfg = _make_w30_arm_config(
            arch = arch, dim = dim, tying = 'tied_partial_vocab', vocab_regime = vocab_regime, hp = probe,
        )
        params = estimate_stack_params(cfg, vocab = vocab)
        savings = (untied_params - params) / float(untied_params)
        if savings + 1e-12 >= floor:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_w30_arm_specs(
    hp: W30Hyperparams = W30Hyperparams(),
    merges: Merges | None = None,
    *,
    enforce_budget: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, int]]]:
    _validate_w30_hyperparams(hp)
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
        prefix_k = prefix_for_regime(vocab_regime, hp)
        validation.require(
            1 <= prefix_k < vocab_size,
            f'{vocab_regime} untied prefix {prefix_k} must satisfy 1 <= K < vocab ({vocab_size})',
        )
        tied_fraction = (vocab_size - prefix_k) / float(vocab_size)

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
                _make_w30_arm_config(
                    arch = arch, dim = base_dim, tying = 'tied_plain', vocab_regime = vocab_regime, hp = hp,
                ),
                vocab = vocab_size,
            )

            for tying in TYING_REGIMES_W30:
                cfg = _make_w30_arm_config(
                    arch = arch, dim = base_dim, tying = tying, vocab_regime = vocab_regime, hp = hp,
                )
                est_params = estimate_stack_params(cfg, vocab = vocab_size)
                param_savings_pct = (untied_params - est_params) / float(untied_params)
                head_extra_pct = (est_params - plain_params) / float(untied_params) if tying != 'untied' else 0.0

                if enforce_budget and tying in PARTIAL_TYINGS and vocab_regime == 'bpe1025':
                    validation.require(
                        param_savings_pct + 1e-12 >= hp.min_bpe_param_savings_pct,
                        f'{vocab_regime}:{arch}:{tying} savings {param_savings_pct * 100:.2f}% '
                        f'must be >= {hp.min_bpe_param_savings_pct * 100:.2f}%',
                    )
                if enforce_budget and tying in PARTIAL_TYINGS:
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
                    'tied_vocab_fraction': tied_fraction if tying in PARTIAL_TYINGS else None,
                    'merges': regime_merges,
                    'config': cfg,
                    'estimated_params': est_params,
                    'untied_ref_params': untied_params,
                    'plain_ref_params': plain_params,
                    'param_savings_pct': param_savings_pct,
                    'head_extra_pct_vs_untied': head_extra_pct,
                }

    return specs, bpe_merges


def summarize_w30_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
    arms_order: Sequence[str] = ARM_ORDER_W30,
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
            'untied_vocab_prefix': ordered[0].get('untied_vocab_prefix'),
            'tied_head_alpha': ordered[0].get('tied_head_alpha'),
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
        'ci_label': '95% Paired CI',
    }


def _run_seed_worker(
    args: tuple[int, dict[str, dict[str, Any]], list[tuple[int, int]], W30Hyperparams, tuple[str, ...]],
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
            f"1h={m['assoc_choice'] * 100:5.1f}% 2h={m['multihop_choice'] * 100:5.1f}% "
            f"live={m['live_recall_choice'] * 100:5.1f}% "
            f"B8={m['tput_b8_tok_s']:6.0f} B32={m['tput_b32_tok_s']:6.0f} ({m['train_sec']:.1f}s)",
            flush = True,
        )
    return rows


def run_w30_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W30Hyperparams = W30Hyperparams(),
    workers: int = 1,
    lock_path: Path | None = None,
    arms_filter: Sequence[str] | None = None,
    enforce_budget: bool = True,
) -> dict[str, Any]:
    checked_seeds = verify_w30_seed_split(seeds, mode)
    _validate_w30_hyperparams(hp)
    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(
            hp == W30Hyperparams(),
            'held-out mode requires the frozen W30Hyperparams defaults',
        )
        validation.require(
            arms_filter is None,
            'held-out mode cannot filter arms; full ARM_ORDER_W30 matrix is required',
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

    specs, bpe_merges = build_w30_arm_specs(hp, enforce_budget = enforce_budget)
    arms_order = tuple(arms_filter) if arms_filter is not None else ARM_ORDER_W30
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

    summary = summarize_w30_benchmark(runs, checked_seeds, arms_order = arms_order)
    payload = {
        'wave': 30,
        'partner_experiment': 'R-W30-GROK-D41-PARTIAL-VOCAB-SPLIT-TYING-V2',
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


def recall_gap_recovery(live_candidate: float, live_plain: float, live_untied: float) -> float | None:
    gap = live_untied - live_plain
    if gap <= 1e-12:
        return None
    return (live_candidate - live_plain) / gap


def format_w30_param_table(hp: W30Hyperparams = W30Hyperparams()) -> str:
    specs, _ = build_w30_arm_specs(hp, enforce_budget = True)
    lines = [
        f"{'arm':52s} {'dim':>4s} {'params':>8s} {'save%':>8s} {'K':>5s} {'tied%':>7s}",
    ]
    for arm in ARM_ORDER_W30:
        info = specs[arm]
        k = info['untied_vocab_prefix']
        tied = info['tied_vocab_fraction']
        lines.append(
            f"{arm:52s} {info['config']['dim']:4d} {info['estimated_params']:8d} "
            f"{info['param_savings_pct'] * 100:7.2f}% "
            f"{('-' if k is None else str(k)):>5s} "
            f"{('-' if tied is None else f'{tied * 100:.2f}%'):>7s}"
        )
    return '\n'.join(lines)


def format_w30_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    hp = payload['hyperparams']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"(grad_alpha={hp['grad_alpha']}, bpe_K={hp['bpe_untied_prefix']}, byte_K={hp['byte_untied_prefix']})",
        f"{'arm':52s} {'dim':>3s} {'params':>7s} {'save%':>6s} {'bpb':>6s} {'live':>6s} {'B8':>6s} {'B32':>6s}",
    ]
    order = [arm for arm in ARM_ORDER_W30 if arm in arms]
    for arm in order:
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"{arm:52s} {info['dim']:3d} {info['param_count']:7d} "
            f"{info['param_savings_pct'] * 100:5.1f}% "
            f"{m['prose_bpb']['mean']:6.3f} "
            f"{m['live_recall_choice']['mean'] * 100:5.1f}% "
            f"{m['tput_b8_tok_s']['mean']:6.0f} "
            f"{m['tput_b32_tok_s']['mean']:6.0f}"
        )
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    defaults = W30Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 30 D#41 partial-vocabulary split tying benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out', 'params'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, default = None)
    parser.add_argument('--lock', type = Path, default = Path('runs/held_out_w30_d41_partial_vocab_split_tying.lock'))
    parser.add_argument('--workers', type = int, default = 1)
    args = parser.parse_args(argv)

    if args.mode == 'params':
        print(format_w30_param_table(defaults), flush = True)
        return

    validation.require(args.output is not None, '--output is required for dev and held_out')
    seeds = tuple(args.seeds) if args.seeds is not None else (
        W30_DEV_SEEDS if args.mode == 'dev' else W30_HELD_OUT_SEEDS
    )
    if args.mode == 'held_out':
        hp = defaults
        lock_path = args.lock
    else:
        hp = defaults
        lock_path = None
        validation.require(
            seeds == W30_DEV_SEEDS,
            f'dev mode only trains the calibration cohort {W30_DEV_SEEDS}',
        )

    payload = run_w30_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        hp = hp,
        workers = args.workers,
        lock_path = lock_path,
        arms_filter = None,
        enforce_budget = True,
    )
    print(format_w30_summary_table(payload), flush = True)


if __name__ == '__main__':
    main()
