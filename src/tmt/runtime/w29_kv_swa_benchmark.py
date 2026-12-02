from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.blocks import Config
from tmt.model.dilated import SCHEDULES, validate_lags
from tmt.model.hybrid import build_stack_model
from tmt.model.hybrid import estimate_block_params as estimate_hybrid_block_params
from tmt.model.model import Model
from tmt.model.salience_kv import (
    LOCAL_WINDOW,
    MAX_SLOTS,
    MODE_SALIENCE,
    MODE_STRIDE,
    MODES,
    SalienceKVSWABlock,
    salience_selection,
    stride_selection,
)
from tmt.model.salience_kv import batched_forward as kv_forward
from tmt.model.salience_kv import estimate_block_params as estimate_kv_params
from tmt.runtime.i48_benchmark import _choice_correct, _clip_grads, _pad_batch, holm_bonferroni, paired_t_summary
from tmt.runtime.w26_benchmark import build_seed_datasets, collect_halflives
from tmt.runtime.w28_benchmark import DIAG_SPANS, SPANS, SWA_WINDOW, CHANCE
from tmt.runtime.w28_benchmark import estimate_block as estimate_w28_block
from tmt.runtime.w28_benchmark import forward_logits as w28_forward_logits

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (27401, 27412, 27423, 27434, 27445)

# arm -> (block stack, TMT0 `spread` half-life ceiling, kv bank variant name or None)
ARM_SPECS: dict[str, tuple[tuple[str, ...], int, str | None]] = {
    'tmt0_multiscalex3+swa': (('tmt0',) * 3 + ('swa',), 96, None),
    'tmt0_multiscalex3+dilated_swa': (('tmt0',) * 3 + ('dilated_swa',), 96, None),
    'tmt0_multiscalex3+swa+stride_kv': (('tmt0',) * 3 + ('salience_kv',), 96, 'stride'),
    'tmt0_multiscalex3+swa+salience_kv': (('tmt0',) * 3 + ('salience_kv',), 96, 'learned'),
    'tmt0x3+swa+salience_kv': (('tmt0',) * 3 + ('salience_kv',), 4, 'learned'),
}
ARM_ORDER: tuple[str, ...] = tuple(ARM_SPECS)

BASE_ARM = 'tmt0_multiscalex3+swa'
DILATED_ARM = 'tmt0_multiscalex3+dilated_swa'
STRIDE_ARM = 'tmt0_multiscalex3+swa+stride_kv'
SALIENCE_MS_ARM = 'tmt0_multiscalex3+swa+salience_kv'
SALIENCE_NARROW_ARM = 'tmt0x3+swa+salience_kv'
SALIENCE_ARMS: tuple[str, ...] = (SALIENCE_MS_ARM, SALIENCE_NARROW_ARM)

# (arm_a, arm_b), each reported as `a - b`; the first four are the preregistered primary contrasts
COMPARISONS: tuple[tuple[str, str], ...] = (
    (SALIENCE_MS_ARM, BASE_ARM),
    (SALIENCE_MS_ARM, STRIDE_ARM),
    (SALIENCE_NARROW_ARM, BASE_ARM),
    (SALIENCE_NARROW_ARM, STRIDE_ARM),
    (SALIENCE_MS_ARM, DILATED_ARM),
    (SALIENCE_NARROW_ARM, SALIENCE_MS_ARM),
    (STRIDE_ARM, BASE_ARM),
)

HOLM_METRICS: tuple[str, ...] = (
    'recall_span16',
    'recall_span48',
    'recall_span80',
    'recall_span128',
    'recall_beyond',
    'recall_offlattice',
    'prose_bpb',
    'train_tokens_per_sec',
    'eval_tokens_per_sec',
)

# preregistered success thresholds (see docs/w29-i48-d52-content-addressed-kv-swa-prereg.md)
CRITERION_ALPHA = 0.05
CRITERION_BEYOND_MIN = 0.60
CRITERION_IN_WINDOW_MIN = 0.90
CRITERION_BPB_MARGIN = 0.10

DEFAULT_KV_VARIANT = 'salience'  # dev-calibrated on seeds (11, 22, 33); see the prereg doc

@dataclass(frozen = True)
class Hyperparams:
    base_dim: int = 56
    swa_window: int = SWA_WINDOW
    swa_heads: int = 4
    swa_head_dim: int = 8
    kv_variant: str = DEFAULT_KV_VARIANT
    kv_slots: int = MAX_SLOTS
    kv_stride: int = 8
    dswa_schedule: str = 'geometric'
    lr: float = 5e-3
    updates: int = 800
    batch_mult: int = 8
    train_span_min: int = 8
    train_span_max: int = 128
    curriculum_frac: float = 0.4
    train_queries: int = 4
    assoc_pairs: int = 4
    context_loss_weight: float = 0.05
    prose_train_sentences: int = 3
    grad_clip: float = 2.0
    eval_spans: tuple[int, ...] = SPANS + DIAG_SPANS
    eval_per_span: int = 128
    eval_prose_docs: int = 8
    eval_prose_sentences: int = 6
    max_param_spread: float = 0.02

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
    if kind == 'salience_kv': return estimate_kv_params(config)
    if kind == 'dilated_swa': return estimate_w28_block(kind, config)
    return estimate_hybrid_block_params(kind, config)

def estimate_params(config: Config, vocab: int = 257) -> int:
    dim = int(config['dim'])
    return 2 * vocab * dim + vocab + sum(estimate_block(kind, config) for kind in config['block_stack'])

def resolve_variant(arm: str, hp: Hyperparams) -> str | None:
    variant = ARM_SPECS[arm][2]
    return hp.kv_variant if variant == 'learned' else variant

def arm_config(arm: str, dim: int, hp: Hyperparams, lr: tuple[int, int, float]) -> Config:
    stack, spread, _ = ARM_SPECS[arm]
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
    if 'swa' in stack or 'salience_kv' in stack or 'dilated_swa' in stack:
        config['swa_heads'] = hp.swa_heads
        config['swa_head_dim'] = hp.swa_head_dim
    if 'swa' in stack or 'salience_kv' in stack: config['swa_window'] = hp.swa_window
    if 'dilated_swa' in stack: config['dswa_lags'] = validate_lags(SCHEDULES[hp.dswa_schedule])
    if 'salience_kv' in stack:
        variant = resolve_variant(arm, hp)
        validation.require(variant in MODES, f'unknown kv variant {variant!r}')
        config['kv_mode'] = MODES[variant]
        config['kv_slots'] = hp.kv_slots
        config['kv_stride'] = hp.kv_stride
    return config

def reference_params(hp: Hyperparams, lr: tuple[int, int, float]) -> int:
    """Target count: the 4-layer pure `tmt0` model at `base_dim` (the Wave 25-28 parity anchor)."""

    config: Config = {
        'dim': hp.base_dim, 'layers': 4, 'spread': 4, 'block': 'tmt0', 'block_stack': ('tmt0',) * 4,
        'loss': 'ceonly', 'temp': 0.75, 'lr': lr,
    }
    return estimate_params(config)

def build_arm_configs(hp: Hyperparams, arms: Sequence[str] = ARM_ORDER) -> dict[str, Config]:
    """Parameter-matched 4-layer configs for every arm (within `hp.max_param_spread`)."""

    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)
    target = reference_params(hp, lr)

    configs: dict[str, Config] = {}
    counts: dict[str, int] = {}
    for arm in arms:
        best: Config | None = None
        best_err = float('inf')
        for dim in range(max(8, hp.base_dim - 24), hp.base_dim + 25):
            candidate = arm_config(arm, dim, hp, lr)
            err = abs(estimate_params(candidate) - target)
            if err < best_err: best, best_err = candidate, err

        assert best is not None
        configs[arm] = best
        counts[arm] = estimate_params(best)

    spread = (max(counts.values()) - min(counts.values())) / float(min(counts.values()))
    validation.require(spread <= hp.max_param_spread, f'parameter spread {spread:.4f} exceeds {hp.max_param_spread:.4f}: {counts}')
    return configs

# Batched causal forward (train + frozen probe evaluation)

def forward_logits(model: Model, token_ids: mx.array, capture: list[tuple[SalienceKVSWABlock, mx.array]] | None = None) -> mx.array:
    """`tmt0` + `salience_kv` batched forward; anything else defers to the Wave 28 (-> Wave 25/26) code.

    `capture` (optional) collects `(block, block-input x)` for every `salience_kv` block (diagnostics only).
    """

    from tmt.model.blocks import TMT0Block

    if not any(isinstance(block, SalienceKVSWABlock) for block in model.blocks): return w28_forward_logits(model, token_ids)

    seq_len = int(token_ids.shape[1])
    enc = model.encoder.embed(token_ids)
    x = enc

    idx = mx.arange(seq_len, dtype = mx.int32)
    dist = idx[:, None] - idx[None, :]
    causal_mask = dist >= 0
    nonneg_dist = mx.maximum(dist, 0).astype(enc.dtype)

    for block in model.blocks:
        if isinstance(block, TMT0Block):
            decay = mx.sigmoid(block.decay)
            log_d = mx.log(mx.maximum(decay, 1e-12))
            kernel = mx.where(
                causal_mask[:, :, None],
                mx.exp(nonneg_dist[:, :, None] * log_d[None, None, :]),
                mx.array(0.0, dtype = enc.dtype),
            )
            all_states = mx.transpose(
                mx.matmul(mx.transpose(kernel, (2, 0, 1)), mx.transpose(enc, (2, 1, 0))),
                (2, 1, 0),
            )
            x = x + block.silu(block.weights(block.norm(all_states)))
        elif isinstance(block, SalienceKVSWABlock):
            if capture is not None: capture.append((block, x))
            x = kv_forward(block, x)
        else:
            raise validation.ValidationError(f'unsupported block type in kv forward: {type(block).__name__}')

    return model.decoder.decode(x)

def train_update(model: Model, batch: Sequence[Any], *, grad_clip: float) -> tuple[float, int]:
    """One vectorized BPTT optimizer update through `forward_logits`."""

    in_ids, tgt_ids, weights, token_count = _pad_batch(batch)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    params = model.trainable_parameters()

    def loss_fn(current_params):
        model.update(current_params)
        logits = forward_logits(model, in_ids)
        nll = mx.logsumexp(logits, axis = -1) - logits[b_idx, t_idx, tgt_ids]
        return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)

    model.optimizer.apply(model, _clip_grads(grads, grad_clip))
    mx.eval(loss)
    return float(loss.item()), token_count

def bank_hits(block: SalienceKVSWABlock, x: mx.array, answer_pos: mx.array, value_pos: mx.array) -> mx.array:
    """Per episode: is the queried value token inside the bank at the answer position? `x` is the block input `(B, T, dim)`."""

    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    if block.mode == MODE_SALIENCE:
        normed = block.norm(x)
        normed_prev = mx.concatenate([mx.zeros((bsz, 1, normed.shape[-1]), dtype = normed.dtype), normed[:, :-1, :]], axis = 1)
        index, valid = salience_selection(block.salience(normed, normed_prev), block.window, block.slots)  # (B, T, M)
    else:
        index, valid = stride_selection(seq_len, block.window, block.slots, block.stride)
        index, valid = mx.broadcast_to(index[None], (bsz, *index.shape)), mx.broadcast_to(valid[None], (bsz, *valid.shape))

    rows = mx.arange(bsz, dtype = mx.int32)
    at_index, at_valid = index[rows, answer_pos], valid[rows, answer_pos]  # (B, M)
    return mx.any(at_valid & (at_index == value_pos[:, None]), axis = -1)

def evaluate_probes(model: Model, probes: Sequence[tuple[bytes, bytes, str]], span: int) -> dict[str, float]:
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    capture: list[tuple[SalienceKVSWABlock, mx.array]] = []
    logits = forward_logits(model, mx.array(rows, dtype = mx.int32), capture)
    mx.eval(logits)

    choice = exact = 0
    for i, (_, prompt, answer) in enumerate(probes):
        c_ok, e_ok = _choice_correct(logits[i, len(prompt) - 1], answer)
        choice += int(c_ok)
        exact += int(e_ok)

    result = {'choice_acc': choice / len(probes), 'exact_acc': exact / len(probes)}
    if capture and capture[-1][0].mode in (MODE_SALIENCE, MODE_STRIDE):
        block, hidden = capture[-1]
        answer_pos = mx.array([len(prompt) - 1 for _, prompt, _ in probes], dtype = mx.int32)
        hits = bank_hits(block, hidden, answer_pos, answer_pos - span)  # the queried value sits exactly `span` tokens before the answer position
        result['bank_hit'] = float(mx.mean(hits.astype(mx.float32)).item())
    return result

# Single arm + seed

def run_arm_seed(arm: str, config: Config, seed: int, datasets: dict[str, Any], hp: Hyperparams) -> dict[str, Any]:
    model = build_stack_model(config, model_seed = seed)
    param_count = model.count()
    init_halflives = collect_halflives(model)

    tokens = 0
    losses: list[float] = []
    t0 = time.perf_counter()
    for batch in datasets['batches']:
        loss, n_tok = train_update(model, batch, grad_clip = hp.grad_clip)
        losses.append(loss)
        tokens += n_tok
    train_sec = max(time.perf_counter() - t0, 1e-9)

    recall: dict[str, float] = {}
    exact: dict[str, float] = {}
    diagnostics: dict[str, float] = {}
    for span in hp.eval_spans:
        result = evaluate_probes(model, datasets['eval_assoc'][span], span)
        recall[f'span{span}'] = result['choice_acc']
        exact[f'span{span}'] = result['exact_acc']
        if 'bank_hit' in result: diagnostics[f'bank_hit_span{span}'] = result['bank_hit']

    t1 = time.perf_counter()
    prose = benchmark.bpb_score(model, datasets['eval_prose'])
    bpb_sec = max(time.perf_counter() - t1, 1e-9)

    def mean(spans: Sequence[int]) -> float:
        picked = [recall[f'span{s}'] for s in spans if f'span{s}' in recall]
        return sum(picked) / len(picked) if picked else float('nan')

    metrics: dict[str, float] = {f'recall_{k}': v for k, v in recall.items()}
    metrics.update({f'exact_{k}': v for k, v in exact.items()})
    metrics['recall_in_window'] = mean([s for s in SPANS if s < hp.swa_window])
    metrics['recall_beyond'] = mean([s for s in SPANS if s > hp.swa_window])
    metrics['recall_offlattice'] = mean(DIAG_SPANS)
    metrics['recall_primary'] = mean(SPANS)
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
        'diagnostics': diagnostics,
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
            f"[seed={seed} arm={arm:34s}] " + ' '.join(f"r{s}={m[f'recall_span{s}'] * 100:5.1f}%" for s in hp.eval_spans)
            + f" bpb={m['prose_bpb']:.3f} tok/s={m['train_tokens_per_sec']:.0f} ({m['train_sec']:.0f}s)"
            + (' hit=' + '/'.join(f'{v * 100:.0f}' for v in row['diagnostics'].values()) if row['diagnostics'] else ''),
            flush = True,
        )
    return rows

# Statistics + preregistered criterion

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
            'diagnostics': {},
        }
        for name in names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        for name in ordered[0].get('diagnostics', {}):
            vals = [row['diagnostics'][name] for row in ordered]
            stats['diagnostics'][name] = {'mean': sum(vals) / len(vals), 'values': vals}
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
        'criterion': evaluate_criterion({'arms': arm_summaries, 'paired_holm': paired}),
    }

def evaluate_criterion(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Preregistered verdict. A `salience_kv` arm breaks the beyond-window wall iff ALL hold:

    1. mean beyond-window recall (@48/@80/@128) beats BOTH `tmt0_multiscalex3+swa` and the `stride_kv` control with
       Holm-adjusted `p < 0.05` (paired t, `df = n - 1`) and a positive mean difference;
    2. its mean beyond-window recall exceeds 60%;
    3. mean in-window recall @16 is at least 90%;
    4. mean prose BPB is non-collapsed: at most `tmt0_multiscalex3+swa` BPB + 0.10.

    Returns `None` unless all five arms were run. `wall_broken` is true iff at least one `salience_kv` arm passes all four.
    """

    arms, holm = summary['arms'], summary['paired_holm']
    if any(arm not in arms for arm in ARM_ORDER) or 'recall_beyond' not in holm: return None

    def contrast(metric: str, a: str, b: str) -> dict[str, Any]:
        return next(row for row in holm[metric] if row['arm_a'] == a and row['arm_b'] == b)

    verdicts: dict[str, Any] = {}
    for arm in SALIENCE_ARMS:
        vs_base, vs_stride = contrast('recall_beyond', arm, BASE_ARM), contrast('recall_beyond', arm, STRIDE_ARM)
        m = arms[arm]['metrics']
        checks = {
            'beats_swa_holm': vs_base['mean_diff'] > 0.0 and vs_base['p_holm'] < CRITERION_ALPHA,
            'beats_stride_holm': vs_stride['mean_diff'] > 0.0 and vs_stride['p_holm'] < CRITERION_ALPHA,
            'beyond_above_60': m['recall_beyond']['mean'] > CRITERION_BEYOND_MIN,
            'in_window_at_least_90': m['recall_span16']['mean'] >= CRITERION_IN_WINDOW_MIN,
            'bpb_not_collapsed': m['prose_bpb']['mean'] <= arms[BASE_ARM]['metrics']['prose_bpb']['mean'] + CRITERION_BPB_MARGIN,
        }
        verdicts[arm] = {
            'checks': checks,
            'passes': all(checks.values()),
            'beyond_mean': m['recall_beyond']['mean'],
            'in_window_mean': m['recall_span16']['mean'],
            'prose_bpb_mean': m['prose_bpb']['mean'],
            'diff_vs_swa': vs_base['mean_diff'], 'p_holm_vs_swa': vs_base['p_holm'],
            'diff_vs_stride': vs_stride['mean_diff'], 'p_holm_vs_stride': vs_stride['p_holm'],
        }
    return {'arms': verdicts, 'wall_broken': any(v['passes'] for v in verdicts.values())}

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
    validation.require(hp.dswa_schedule in SCHEDULES, f'unknown dilated schedule {hp.dswa_schedule!r}')
    validation.require(hp.kv_variant in MODES, f'unknown kv variant {hp.kv_variant!r}')
    validation.positive(workers, 'workers')
    if mode == 'held_out': validation.require(arms == ARM_ORDER, 'held-out mode requires all arms')

    dest = Path(output_path)
    configs = build_arm_configs(hp, ARM_ORDER if mode == 'held_out' else arms)  # parity gate before the lock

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
        'wave': 29,
        'issue': 'I#48xI#10xD#52',
        'mode': mode,
        'seeds': list(checked),
        'hyperparams': asdict(hp),
        'dswa_lags': list(SCHEDULES[hp.dswa_schedule]),
        'kv_variant': hp.kv_variant,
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
    head = f"{'arm':35s} {'dim':>3s} {'params':>7s} " + ' '.join(f'{"r" + str(s):>7s}' for s in spans) + f" {'bpb':>6s} {'tok/s':>7s}"
    lines = [f"mode={payload['mode']} seeds={payload['seeds']} kv={hp['kv_variant']} spread={payload['summary']['param_spread'] * 100:.2f}% wall={payload['wall_sec']:.1f}s", head]
    for arm, info in arms.items():
        m = info['metrics']
        lines.append(
            f"{arm:35s} {info['dim']:3d} {info['param_count']:7d} "
            + ' '.join(f"{m[f'recall_span{s}']['mean'] * 100:6.1f}%" for s in spans)
            + f" {m['prose_bpb']['mean']:6.3f} {m['train_tokens_per_sec']['mean']:7.0f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    d = Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 29 I#48 x I#10 x D#52 content-addressed KV + dense causal SWA benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--arms', nargs = '+', default = list(ARM_ORDER))
    parser.add_argument('--workers', type = int, default = 1)
    parser.add_argument('--kv-variant', choices = tuple(MODES), default = d.kv_variant)
    parser.add_argument('--kv-slots', type = int, default = d.kv_slots)
    parser.add_argument('--base-dim', type = int, default = d.base_dim)
    parser.add_argument('--lr', type = float, default = d.lr)
    parser.add_argument('--updates', type = int, default = d.updates)
    parser.add_argument('--batch-mult', type = int, default = d.batch_mult)
    parser.add_argument('--train-span-max', type = int, default = d.train_span_max)
    parser.add_argument('--curriculum-frac', type = float, default = d.curriculum_frac)
    parser.add_argument('--train-queries', type = int, default = d.train_queries)
    parser.add_argument('--context-loss-weight', type = float, default = d.context_loss_weight)
    parser.add_argument('--eval-per-span', type = int, default = d.eval_per_span)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (DEV_SEEDS if args.mode == 'dev' else HELDOUT_SEEDS)
    if args.mode == 'held_out':
        hp = d  # frozen defaults only
    else:
        hp = replace(
            d, kv_variant = args.kv_variant, kv_slots = args.kv_slots, base_dim = args.base_dim, lr = args.lr, updates = args.updates,
            batch_mult = args.batch_mult, train_span_max = args.train_span_max, curriculum_frac = args.curriculum_frac,
            train_queries = args.train_queries, context_loss_weight = args.context_loss_weight, eval_per_span = args.eval_per_span,
        )

    payload = run_benchmark(mode = args.mode, seeds = seeds, output_path = args.output, hp = hp, workers = args.workers, arms = tuple(args.arms))
    print(format_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
