from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.complex_rot import estimate_block_params as estimate_complex_rot_params
from tmt.model.complex_rot import halflives_from_logit
from tmt.model.hybrid import build_stack_model
from tmt.model.hybrid import estimate_block_params as estimate_hybrid_block_params
from tmt.model.model import Model
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ASSOC_KEYS,
    FILLER_WORDS,
    _weighted_example,
    bptt_batch_update,
    evaluate_assoc_probes,
    generate_prose_doc,
    holm_bonferroni,
    paired_t_summary,
)

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (26201, 26212, 26223, 26234, 26245)

SWA_WINDOW = 24
SPANS: tuple[int, ...] = (16, 48, 80)
CHANCE = 0.25

# arm -> (block stack, TMT0 `spread` / complex half-life ceiling)
ARM_SPECS: dict[str, tuple[tuple[str, ...], int]] = {
    'tmt0': (('tmt0',) * 4, 4),
    'tmt0_multiscale': (('tmt0',) * 4, 96),
    'tmt0x3+swa': (('tmt0',) * 3 + ('swa',), 4),
    'tmt0_multiscalex3+swa': (('tmt0',) * 3 + ('swa',), 96),
    'complex_rotx3+swa': (('complex_rot',) * 3 + ('swa',), 96),
    'complex_rot': (('complex_rot',) * 4, 96),
}
ARM_ORDER: tuple[str, ...] = tuple(ARM_SPECS)

# (arm_a, arm_b) paired comparisons, each reported as `a - b`
COMPARISONS: tuple[tuple[str, str], ...] = (
    ('tmt0_multiscale', 'tmt0'),
    ('tmt0_multiscalex3+swa', 'tmt0x3+swa'),
    ('complex_rotx3+swa', 'tmt0_multiscalex3+swa'),
    ('complex_rotx3+swa', 'tmt0x3+swa'),
    ('tmt0x3+swa', 'tmt0'),
    ('complex_rot', 'tmt0_multiscale'),
    ('complex_rotx3+swa', 'complex_rot'),
)

HOLM_METRICS: tuple[str, ...] = (
    'recall_span16',
    'recall_span48',
    'recall_span80',
    'recall_beyond',
    'prose_bpb',
    'train_tokens_per_sec',
    'eval_tokens_per_sec',
)

@dataclass(frozen = True)
class Hyperparams:
    base_dim: int = 56
    swa_window: int = SWA_WINDOW
    swa_heads: int = 4
    swa_head_dim: int = 8
    halflife_max: float = 96.0
    theta_max: float = 0.3  # dev-tuned on seeds (11, 22, 33); the I#10 default pi/2 rotates too fast to carry long-range content
    input_norm: bool = True
    lr: float = 5e-3
    updates: int = 800
    batch_mult: int = 8
    train_span_min: int = 8
    train_span_max: int = 96
    curriculum_frac: float = 0.4
    train_queries: int = 4
    assoc_pairs: int = 4
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 3
    grad_clip: float = 2.0
    eval_spans: tuple[int, ...] = SPANS
    eval_per_span: int = 128
    eval_prose_docs: int = 8
    eval_prose_sentences: int = 6
    max_param_spread: float = 0.03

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
        validation.require(
            checked == HELDOUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {HELDOUT_SEEDS}, got {checked}'
        )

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

# Parameter matching

def estimate_block(kind: str, config: Config) -> int:
    if kind == 'complex_rot': return estimate_complex_rot_params(config)
    return estimate_hybrid_block_params(kind, config)

def estimate_params(config: Config, vocab: int = 257) -> int:
    dim = int(config['dim'])
    return 2 * vocab * dim + vocab + sum(estimate_block(kind, config) for kind in config['block_stack'])

def arm_config(arm: str, dim: int, hp: Hyperparams, lr: tuple[int, int, float]) -> Config:
    stack, spread = ARM_SPECS[arm]
    config: Config = {
        'dim': dim,
        'layers': len(stack),
        'spread': spread,
        'block': stack[0],
        'block_stack': stack,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': lr,
    }
    if 'swa' in stack:
        config['swa_window'] = hp.swa_window
        config['swa_heads'] = hp.swa_heads
        config['swa_head_dim'] = hp.swa_head_dim
    if 'complex_rot' in stack:
        config['rot_halflife_max'] = float(hp.halflife_max)
        config['rot_theta_max'] = float(hp.theta_max)
        config['rot_input_norm'] = bool(hp.input_norm)
    return config

def build_arm_configs(hp: Hyperparams) -> dict[str, Config]:
    """Parameter-matched 4-layer configs for every arm (within `hp.max_param_spread`)."""

    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)
    target = estimate_params(arm_config('tmt0', hp.base_dim, hp, lr))

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for arm in ARM_ORDER:
        needs_even = 'complex_rot' in ARM_SPECS[arm][0]
        best: Config | None = None
        best_err = float('inf')
        for dim in range(max(8, hp.base_dim - 24), hp.base_dim + 25):
            if needs_even and dim % 2: continue
            candidate = arm_config(arm, dim, hp, lr)
            err = abs(estimate_params(candidate) - target)
            if err < best_err: best, best_err = candidate, err

        assert best is not None
        configs[arm] = best
        counts[arm] = estimate_params(best)

    spread = (max(counts.values()) - min(counts.values())) / float(min(counts.values()))
    validation.require(spread <= hp.max_param_spread, f'parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}')
    return configs

# Span-controlled associative recall

def _filler(rng: random.Random, length: int) -> str:
    if length <= 0: return ''

    parts: list[str] = []
    while len(' '.join(parts)) < length: parts.append(rng.choice(FILLER_WORDS))
    return ' '.join(parts)[:length]

def max_after(span: int, pairs: int) -> int:
    """Largest number of bindings that can follow the queried one so the exact `span` is reachable."""

    return max(0, min(pairs - 1, (span - 3) // 3))

def span_layout(rng: random.Random, span: int, pairs: int, query: int | None = None, value: str | None = None):
    """Bind `pairs` keys; the queried value sits exactly `span` tokens before the query-key token.

    Returns `(prefix, filler_length, keys, vals, queried_index)` where `prefix = bindings + filler + '?'`.
    The distance from the queried value token to the final key token (the answer position) is `span`.
    """

    validation.require(1 <= pairs <= len(ASSOC_KEYS), 'pairs out of range')
    validation.require(span >= 3, 'span must be >= 3')

    keys = rng.sample(ASSOC_KEYS, pairs)
    vals = [rng.choice(ANSWER_CHARS) for _ in range(pairs)]
    q = rng.randrange(pairs) if query is None else query % pairs
    if value is not None: vals[q] = value

    after = rng.randint(0, max_after(span, pairs))
    others = [i for i in range(pairs) if i != q]
    rng.shuffle(others)
    order = others[:len(others) - after] + [q] + others[len(others) - after:]

    fill = span - 3 - 3 * after
    prefix = ''.join(f'{keys[i]}{vals[i]};' for i in order) + _filler(rng, fill) + '?'
    return prefix, fill, keys, vals, q

def generate_span_episode(rng: random.Random, span: int, pairs: int = 4, query: int | None = None, value: str | None = None):
    """Return `(full_bytes, prompt_bytes, answer_char)` with an exact-span queried binding."""

    prefix, _, keys, vals, q = span_layout(rng, span, pairs, query, value)
    prompt = f'{prefix}{keys[q]}'
    return (prompt + vals[q]).encode('ascii'), prompt.encode('ascii'), vals[q]

def generate_span_train(rng: random.Random, span: int, pairs: int, queries: int) -> tuple[bytes, list[int]]:
    """Exact-span first query followed by `queries - 1` further queries on other bindings."""

    prefix, _, keys, vals, q = span_layout(rng, span, pairs)
    seq = prefix + keys[q]
    answers = [len(seq) - 1]
    seq += f'{vals[q]};'

    rest = [i for i in range(pairs) if i != q]
    rng.shuffle(rest)
    for i in rest[:max(0, queries - 1)]:
        seq += f'?{keys[i]}'
        answers.append(len(seq) - 1)
        seq += f'{vals[i]};'
    return seq.encode('ascii'), answers

def build_seed_datasets(seed: int, hp: Hyperparams) -> dict[str, Any]:
    validation.seed(seed)
    rng_train = random.Random(seed * 100003 + 1)
    rng_prose = random.Random(seed * 100003 + 2)
    rng_eval = random.Random(seed * 100003 + 3)

    batches = []
    for step in range(hp.updates):
        if hp.curriculum_frac > 0.0:
            progress = min(1.0, step / max(1.0, hp.curriculum_frac * hp.updates))
            top = int(round(hp.train_span_min + progress * (hp.train_span_max - hp.train_span_min)))
        else:
            top = hp.train_span_max

        batch = []
        for _ in range(hp.batch_mult):
            span = rng_train.randint(hp.train_span_min, top)
            seq, answers = generate_span_train(rng_train, span, hp.assoc_pairs, hp.train_queries)
            batch.append(_weighted_example(seq, answers, hp.context_loss_weight))
            batch.append(_weighted_example(generate_prose_doc(rng_prose, 'train', hp.prose_train_sentences), (), 1.0))
        batches.append(batch)

    eval_assoc = {}
    for span in hp.eval_spans:
        rng_span = random.Random(seed * 100003 + 10 + span)
        eval_assoc[span] = [
            generate_span_episode(rng_span, span, hp.assoc_pairs, query = (i // 4) % hp.assoc_pairs, value = ANSWER_CHARS[i % 4])
            for i in range(hp.eval_per_span)
        ]

    eval_prose = [generate_prose_doc(rng_eval, 'eval', hp.eval_prose_sentences) for _ in range(hp.eval_prose_docs)]
    return {'batches': batches, 'eval_assoc': eval_assoc, 'eval_prose': eval_prose}

# Half-life spectra

def quantiles(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def at(q: float) -> float:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])

    return {'min': ordered[0], 'q25': at(0.25), 'median': at(0.5), 'q75': at(0.75), 'max': ordered[-1]}

def collect_halflives(model: Model) -> dict[str, Any]:
    layers = []
    pooled: list[float] = []
    for index, block in enumerate(model.blocks):
        if hasattr(block, 'decay_logit'): kind, logit = 'complex_rot', block.decay_logit
        elif hasattr(block, 'decay') and hasattr(block, 'decaytrace'): kind, logit = 'tmt0', block.decay
        else: continue

        values = halflives_from_logit(logit)
        pooled.extend(values)
        layers.append({'index': index, 'kind': kind, **quantiles(values)})
    return {'layers': layers, 'pooled': quantiles(pooled)}

# Single arm + seed

def run_arm_seed(arm: str, config: Config, seed: int, datasets: dict[str, Any], hp: Hyperparams) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    param_count = model.count()
    init_halflives = collect_halflives(model)

    tokens = 0
    losses: list[float] = []
    t0 = time.perf_counter()
    for batch in datasets['batches']:
        loss, n_tok = bptt_batch_update(model, batch, grad_clip = hp.grad_clip)
        losses.append(loss)
        tokens += n_tok
    train_sec = max(time.perf_counter() - t0, 1e-9)

    recall: dict[str, float] = {}
    exact: dict[str, float] = {}
    for span in hp.eval_spans:
        result = evaluate_assoc_probes(model, datasets['eval_assoc'][span])
        recall[f'span{span}'] = result['choice_acc']
        exact[f'span{span}'] = result['exact_acc']

    t1 = time.perf_counter()
    prose = benchmark.bpb_score(model, datasets['eval_prose'])
    bpb_sec = max(time.perf_counter() - t1, 1e-9)

    in_window = [recall[f'span{s}'] for s in hp.eval_spans if s < hp.swa_window]
    beyond = [recall[f'span{s}'] for s in hp.eval_spans if s > hp.swa_window]

    metrics: dict[str, float] = {f'recall_{k}': v for k, v in recall.items()}
    metrics.update({f'exact_{k}': v for k, v in exact.items()})
    metrics['recall_in_window'] = sum(in_window) / len(in_window) if in_window else float('nan')
    metrics['recall_beyond'] = sum(beyond) / len(beyond) if beyond else float('nan')
    metrics['prose_bpb'] = float(prose['full']['bpb'])
    metrics['train_tokens_per_sec'] = tokens / train_sec
    metrics['eval_tokens_per_sec'] = float(prose['full']['targets']) / bpb_sec
    metrics['train_sec'] = train_sec
    metrics['final_loss'] = float(sum(losses[-10:]) / max(1, len(losses[-10:])))

    return {
        'arm': arm,
        'seed': seed,
        'dim': config['dim'],
        'block_stack': list(config['block_stack']),
        'param_count': param_count,
        'train_tokens_total': tokens,
        'train_updates_total': len(datasets['batches']),
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'metrics': metrics,
        'halflives_init': init_halflives,
        'halflives_final': collect_halflives(model),
    }

def _run_seed_worker(args: tuple[int, dict[str, Config], Hyperparams, tuple[str, ...]]) -> list[dict[str, Any]]:
    seed, configs, hp, arms = args
    datasets = build_seed_datasets(seed, hp)
    rows: list[dict[str, Any]] = []
    expected: tuple[int, int] | None = None
    for arm in arms:
        row = run_arm_seed(arm, configs[arm], seed, datasets, hp)
        budget = (row['train_tokens_total'], row['train_updates_total'])
        if expected is None: expected = budget
        validation.require(budget == expected, f'training budget mismatch on seed {seed}: {arm}')
        rows.append(row)

        m = row['metrics']
        print(
            f"[seed={seed} arm={arm:22s}] " + ' '.join(f"r{s}={m[f'recall_span{s}'] * 100:5.1f}%" for s in hp.eval_spans)
            + f" bpb={m['prose_bpb']:.3f} tok/s={m['train_tokens_per_sec']:.0f} ({m['train_sec']:.0f}s)",
            flush = True,
        )
    return rows

# Statistics

def summarize(runs: list[dict[str, Any]], seeds: Sequence[int], arms: Sequence[str]) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    for row in runs: by_arm[row['arm']][row['seed']] = row

    names = list(runs[0]['metrics'])
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'dim': ordered[0]['dim'],
            'block_stack': ordered[0]['block_stack'],
            'param_count': ordered[0]['param_count'],
            'train_tokens_total': ordered[0]['train_tokens_total'],
            'metrics': {},
        }
        for name in names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}

        for phase in ('halflives_init', 'halflives_final'):
            pooled = [row[phase]['pooled'] for row in ordered]
            stats[phase] = {key: sum(p[key] for p in pooled) / len(pooled) for key in ('min', 'q25', 'median', 'q75', 'max')}
        arm_summaries[arm] = stats

    metrics = [m for m in HOLM_METRICS if m in runs[0]['metrics']] if len(seeds) >= 2 else []
    paired: dict[str, list[dict[str, Any]]] = {}
    for metric in metrics:
        family = []
        for a, b in COMPARISONS:
            if a not in by_arm or b not in by_arm: continue
            summary = paired_t_summary([by_arm[a][s]['metrics'][metric] for s in seeds], [by_arm[b][s]['metrics'][metric] for s in seeds])
            summary.update({'comparison': f'{a} - {b}', 'arm_a': a, 'arm_b': b, 'metric': metric})
            family.append(summary)
        paired[metric] = holm_bonferroni(family)

    versus_chance: dict[str, list[dict[str, Any]]] = {}
    span_keys = sorted({int(k[len('recall_span'):]) for k in runs[0]['metrics'] if k.startswith('recall_span')}) if len(seeds) >= 2 else []
    for span in (f'recall_span{s}' for s in span_keys):
        family = []
        for arm in arms:
            summary = paired_t_summary([by_arm[arm][s]['metrics'][span] for s in seeds], [CHANCE] * len(seeds))
            summary.update({'comparison': f'{arm} - chance', 'arm_a': arm, 'arm_b': 'chance', 'metric': span})
            family.append(summary)
        versus_chance[span] = holm_bonferroni(family)

    counts = {arm: arm_summaries[arm]['param_count'] for arm in arms}
    return {
        'seeds': list(seeds),
        'param_counts': counts,
        'param_spread': (max(counts.values()) - min(counts.values())) / float(min(counts.values())),
        'arms': arm_summaries,
        'paired_holm': paired,
        'vs_chance_holm': versus_chance,
    }

# Driver

def run_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: Hyperparams = Hyperparams(),
    workers: int = 1,
    arms: Sequence[str] = ARM_ORDER,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked = verify_seed_split(seeds, mode)
    arms = tuple(arms)
    validation.require(all(a in ARM_SPECS for a in arms), f'unknown arm in {arms}')
    validation.positive(workers, 'workers')
    if mode == 'held_out': validation.require(arms == ARM_ORDER, 'held-out mode requires all arms')

    dest = Path(output_path)
    configs = build_arm_configs(hp)  # fail on parity before taking the lock

    if mode == 'held_out':
        validation.require(not dest.exists(), f'single-attempt held-out guard: output artifact already exists at {dest}')
        acquire_heldout_lock(lock_path if lock_path is not None else dest.with_suffix('.lock'))
    dest.parent.mkdir(parents = True, exist_ok = True)

    t_start = time.perf_counter()
    jobs = [(seed, configs, hp, arms) for seed in checked]
    runs: list[dict[str, Any]] = []
    if workers == 1 or len(jobs) == 1:
        for job in jobs: runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for rows in pool.map(_run_seed_worker, jobs): runs.extend(rows)

    payload = {
        'wave': 26,
        'issue': 'I#10+I#48',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'configs': {arm: {k: (list(v) if isinstance(v, tuple) else v) for k, v in configs[arm].items()} for arm in arms},
        'workers': min(workers, len(jobs)),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summarize(runs, checked, arms),
        'runs': runs,
    }
    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload

def format_summary_table(payload: dict[str, Any]) -> str:
    hp = payload['hyperparams']
    spans = hp['eval_spans']
    arms = payload['summary']['arms']
    head = f"{'arm':23s} {'dim':>3s} {'params':>7s} " + ' '.join(f'{"r" + str(s):>7s}' for s in spans) + f" {'bpb':>6s} {'tok/s':>7s} {'hl_med':>6s} {'hl_max':>6s}"
    lines = [f"mode={payload['mode']} seeds={payload['seeds']} spread={payload['summary']['param_spread'] * 100:.2f}% wall={payload['wall_sec']:.1f}s", head]
    for arm, info in arms.items():
        m = info['metrics']
        lines.append(
            f"{arm:23s} {info['dim']:3d} {info['param_count']:7d} "
            + ' '.join(f"{m[f'recall_span{s}']['mean'] * 100:6.1f}%" for s in spans)
            + f" {m['prose_bpb']['mean']:6.3f} {m['train_tokens_per_sec']['mean']:7.0f}"
            + f" {info['halflives_final']['median']:6.1f} {info['halflives_final']['max']:6.1f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    d = Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 26 I#10 x I#48 beyond-window complex-rotation + SWA hybrid benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--arms', nargs = '+', default = list(ARM_ORDER))
    parser.add_argument('--workers', type = int, default = 1)
    parser.add_argument('--base-dim', type = int, default = d.base_dim)
    parser.add_argument('--lr', type = float, default = d.lr)
    parser.add_argument('--updates', type = int, default = d.updates)
    parser.add_argument('--batch-mult', type = int, default = d.batch_mult)
    parser.add_argument('--train-span-max', type = int, default = d.train_span_max)
    parser.add_argument('--curriculum-frac', type = float, default = d.curriculum_frac)
    parser.add_argument('--train-queries', type = int, default = d.train_queries)
    parser.add_argument('--context-loss-weight', type = float, default = d.context_loss_weight)
    parser.add_argument('--eval-per-span', type = int, default = d.eval_per_span)
    parser.add_argument('--halflife-max', type = float, default = d.halflife_max)
    parser.add_argument('--theta-max', type = float, default = d.theta_max)
    parser.add_argument('--no-input-norm', action = 'store_true')
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS)
    if args.mode == 'held_out':
        hp = d  # frozen defaults only
    else:
        hp = Hyperparams(
            base_dim = args.base_dim, lr = args.lr, updates = args.updates, batch_mult = args.batch_mult,
            train_span_max = args.train_span_max, curriculum_frac = args.curriculum_frac,
            train_queries = args.train_queries, context_loss_weight = args.context_loss_weight,
            eval_per_span = args.eval_per_span, halflife_max = args.halflife_max,
            theta_max = args.theta_max, input_norm = not args.no_input_norm,
        )

    payload = run_benchmark(mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers, arms = tuple(args.arms))
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
