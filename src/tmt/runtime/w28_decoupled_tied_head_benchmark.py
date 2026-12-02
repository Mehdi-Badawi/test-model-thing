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

W28_DEV_SEEDS: tuple[int, ...] = W27_DEV_SEEDS
W28_HELD_OUT_SEEDS: tuple[int, ...] = (27101, 27112, 27123, 27134, 27145)

TYING_REGIMES_W28: tuple[str, ...] = (
    'untied',
    'tied_plain',
    'tied_rmsnorm_scale',
    'tied_lowrank_proj',
)

ARM_ORDER_W28: tuple[str, ...] = tuple(
    f'{vocab}:{arch}:{tying}'
    for vocab in VOCAB_REGIMES
    for arch in ARCH_NAMES
    for tying in TYING_REGIMES_W28
)

@dataclass(frozen = True)
class W28Hyperparams(W27Hyperparams):
    rmsnorm_init_scale: float = 1.5
    lowrank_rank: int = 4
    lowrank_init_scale: float = 0.5
    max_head_extra_pct_vs_untied: float = 0.02
    min_bpe_param_savings_pct: float = 0.40

def verify_w28_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(W28_DEV_SEEDS)
    held_set = set(W28_HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == W28_HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {W28_HELD_OUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked

def _make_w28_arm_config(
    *,
    arch: str,
    dim: int,
    tying: str,
    hp: W28Hyperparams,
) -> dict[str, Any]:
    if tying == 'untied':
        return _make_arm_config(arch = arch, dim = dim, tie_weights = False, hp = hp)

    cfg = _make_arm_config(arch = arch, dim = dim, tie_weights = True, hp = hp)
    if tying == 'tied_plain':
        cfg['tied_head_mode'] = 'plain'
    elif tying == 'tied_rmsnorm_scale':
        cfg['tied_head_mode'] = 'rmsnorm_scale'
        cfg['tied_head_init_scale'] = hp.rmsnorm_init_scale
    elif tying == 'tied_lowrank_proj':
        cfg['tied_head_mode'] = 'lowrank_proj'
        cfg['tied_head_rank'] = hp.lowrank_rank
        cfg['tied_head_init_scale'] = hp.lowrank_init_scale
    else:
        raise validation.ValidationError(f'unknown Wave 28 tying regime {tying!r}')
    return cfg

def build_w28_arm_specs(
    hp: W28Hyperparams = W28Hyperparams(),
    merges: Merges | None = None,
    *,
    enforce_budget: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, int]]]:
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
                _make_w28_arm_config(arch = arch, dim = base_dim, tying = 'tied_plain', hp = hp),
                vocab = vocab_size,
            )

            for tying in TYING_REGIMES_W28:
                cfg = _make_w28_arm_config(arch = arch, dim = base_dim, tying = tying, hp = hp)
                est_params = estimate_stack_params(cfg, vocab = vocab_size)
                param_savings_pct = (untied_params - est_params) / float(untied_params)
                head_extra_pct = (est_params - plain_params) / float(untied_params) if tying != 'untied' else 0.0

                if enforce_budget and tying in ('tied_rmsnorm_scale', 'tied_lowrank_proj'):
                    validation.require(
                        head_extra_pct <= hp.max_head_extra_pct_vs_untied,
                        f'{vocab_regime}:{arch}:{tying} head extra {head_extra_pct*100:.2f}% exceeds {hp.max_head_extra_pct_vs_untied*100:.2f}%',
                    )
                    if tying == 'tied_rmsnorm_scale':
                        validation.require(
                            head_extra_pct < 0.01,
                            f'{vocab_regime}:{arch}:{tying} head extra {head_extra_pct*100:.2f}% must be < 1%',
                        )
                    if vocab_regime == 'bpe1025':
                        validation.require(
                            param_savings_pct > hp.min_bpe_param_savings_pct,
                            f'{vocab_regime}:{arch}:{tying} savings {param_savings_pct*100:.2f}% must exceed {hp.min_bpe_param_savings_pct*100:.2f}%',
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

def summarize_w28_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
    arms_order: Sequence[str] = ARM_ORDER_W28,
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
            candidates = (
                (f'{vocab}:{arch}:tied_plain', f'{vocab}:{arch}:untied'),
                (f'{vocab}:{arch}:tied_rmsnorm_scale', f'{vocab}:{arch}:untied'),
                (f'{vocab}:{arch}:tied_lowrank_proj', f'{vocab}:{arch}:untied'),
                (f'{vocab}:{arch}:tied_rmsnorm_scale', f'{vocab}:{arch}:tied_plain'),
                (f'{vocab}:{arch}:tied_lowrank_proj', f'{vocab}:{arch}:tied_plain'),
                (f'{vocab}:{arch}:tied_lowrank_proj', f'{vocab}:{arch}:tied_rmsnorm_scale'),
            )
            for a, b in candidates:
                if a in present and b in present:
                    pairs.append((a, b))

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
    }

def _run_seed_worker(
    args: tuple[int, dict[str, dict[str, Any]], list[tuple[int, int]], W28Hyperparams, tuple[str, ...]],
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
            f"[seed={seed} {arm:36s}] dim={row['dim']:2d} p={row['param_count']:6d} "
            f"save={row['param_savings_pct']*100:5.1f}% bpb={m['prose_bpb']:.3f} "
            f"1h={m['assoc_choice']*100:5.1f}% 2h={m['multihop_choice']*100:5.1f}% "
            f"B8={m['tput_b8_tok_s']:6.0f} B32={m['tput_b32_tok_s']:6.0f} ({m['train_sec']:.1f}s)",
            flush = True,
        )
    return rows

def run_w28_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W28Hyperparams = W28Hyperparams(),
    workers: int = 1,
    lock_path: Path | None = None,
    arms_filter: Sequence[str] | None = None,
    enforce_budget: bool = True,
) -> dict[str, Any]:
    checked_seeds = verify_w28_seed_split(seeds, mode)
    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(
            arms_filter is None,
            'held_out mode cannot filter arms; full ARM_ORDER_W28 matrix is required',
        )
        validation.require(
            enforce_budget,
            'held_out mode requires enforce_budget=True',
        )
        validation.require(
            not dest.exists(),
            f'single-attempt held-out guard: output artifact already exists at {dest}',
        )
        validation.require(lock_path is not None, 'held_out mode requires an O_EXCL lock_path')
        acquire_held_out_lock(Path(lock_path))
    dest.parent.mkdir(parents = True, exist_ok = True)
    validation.positive(workers, 'workers')

    specs, bpe_merges = build_w28_arm_specs(hp, enforce_budget = enforce_budget)
    arms_order = tuple(arms_filter) if arms_filter is not None else ARM_ORDER_W28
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

    summary = summarize_w28_benchmark(runs, checked_seeds, arms_order = arms_order)
    payload = {
        'wave': 28,
        'partner_experiment': 'R-W28-HYDROGEN-D41-DECOUPLED-TIED-HEAD',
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

def format_w28_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    hp = payload['hyperparams']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"(rmsnorm_init_scale={hp['rmsnorm_init_scale']}, lowrank_rank={hp['lowrank_rank']}, lowrank_init_scale={hp['lowrank_init_scale']})",
        f"{'arm':36s} {'dim':>3s} {'params':>7s} {'save%':>6s} {'extra%':>6s} {'bpb':>6s} {'1hop':>6s} {'2hop':>6s} {'B8':>6s} {'B32':>6s} {'pkMB':>6s}",
    ]
    for arm in ARM_ORDER_W28:
        if arm not in arms:
            continue
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"{arm:36s} {info['dim']:3d} {info['param_count']:7d} "
            f"{info['param_savings_pct']*100:5.1f}% "
            f"{info['head_extra_pct_vs_untied']*100:5.2f}% "
            f"{m['prose_bpb']['mean']:6.3f} "
            f"{m['assoc_choice']['mean']*100:5.1f}% "
            f"{m['multihop_choice']['mean']*100:5.1f}% "
            f"{m['tput_b8_tok_s']['mean']:6.0f} "
            f"{m['tput_b32_tok_s']['mean']:6.0f} "
            f"{m['train_peak_mlx_mb']['mean']:6.2f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    defaults = W28Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 28 D#41 Decoupled Tied Output Head Benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock', type = Path, default = Path('runs/held_out_w28_d41_decoupled_tied_head.lock'))
    parser.add_argument('--rmsnorm-init-scale', type = float, default = defaults.rmsnorm_init_scale)
    parser.add_argument('--lowrank-rank', type = int, default = defaults.lowrank_rank)
    parser.add_argument('--lowrank-init-scale', type = float, default = defaults.lowrank_init_scale)
    parser.add_argument('--tyings', type = str, nargs = '+', default = None)
    parser.add_argument('--allow-over-budget', action = 'store_true')
    parser.add_argument('--workers', type = int, default = 1)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (W28_DEV_SEEDS if args.mode == 'dev' else W28_HELD_OUT_SEEDS)
    if args.mode == 'held_out':
        hp = defaults
        lock_path = args.lock
        arms_filter = None
        enforce_budget = True
    else:
        hp = W28Hyperparams(
            rmsnorm_init_scale = args.rmsnorm_init_scale,
            lowrank_rank = args.lowrank_rank,
            lowrank_init_scale = args.lowrank_init_scale,
        )
        lock_path = None
        if args.tyings is not None:
            arms_filter = tuple(
                f'{vocab}:{arch}:{tying}'
                for vocab in VOCAB_REGIMES
                for arch in ARCH_NAMES
                for tying in args.tyings
            )
        else:
            arms_filter = None
        enforce_budget = not args.allow_over_budget

    payload = run_w28_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        hp = hp,
        workers = args.workers,
        lock_path = lock_path,
        arms_filter = arms_filter,
        enforce_budget = enforce_budget,
    )
    print(format_w28_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
