from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils as util

import tmt.model.blocks as blocks
from tmt.model.model import Model
from tmt.runtime.checkpoint import preserve_seed, seed as set_seed
from tmt.runtime.complex_rtrl_i10 import (
    ARMS,
    build_arm_model,
    learned_halflives,
)
from tmt.util import validation

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELDOUT_SEEDS: tuple[int, ...] = (7601, 7612, 7623, 7634, 7645)
MIN_HELDOUT_SEED = 7545

# Explicit interior LR grid for dev calibration
LR_GRID: tuple[float, ...] = (1e-3, 3e-3, 5e-3, 1e-2)

# Frozen per-arm LRs (updated after dev calibration before freeze commit)
FROZEN_LRS: dict[str, float] = {
    'tmt0': 5e-3,
    'tmt0_multiscale': 5e-3,
    'complex_diag_trace': 5e-3,
    'complex_rtrl_2x2': 3e-3,
    'gdn': 5e-3,
}

# Frozen architecture & task constants
MODEL_DIM = 32
MODEL_LAYERS = 1
MODEL_SPREAD = 64
RECALL_HORIZONS: tuple[int, ...] = (4, 16, 64)
RECALL_SCHEDULE: tuple[int, ...] = (4,) * 90 + (16,) * 90 + (64,) * 45
RECALL_EVAL_EPISODES = 20
RECALL_NUM_PAIRS = 1
BPB_TRAIN_STEPS = 96
CL_PHASE1_EPISODES = 12
CL_PHASE2_EPISODES = 12

KEYS = b'ABCD'
VALS = b'wxyz'
DISTRACTORS = b' .'

# Student-t df=4 two-sided 95% critical value
T_CRIT_DF4 = 2.7764451051977987


def student_t_df4_p_two_sided(t_stat: float) -> float:
    """Exact two-sided p-value for Student-t with df=4."""
    at = abs(t_stat)
    if not math.isfinite(at):
        return 0.0
    r = at * at + 4.0
    cdf = 0.5 + 0.5 * (at / math.sqrt(r)) * (1.0 + 2.0 / r)
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf)))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down correction to a dict of p-values."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    corrected: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        corrected[name] = running_max
    return corrected


def paired_stats(a: list[float], b: list[float]) -> dict[str, float]:
    """Compute paired difference mean, std, df=4 95% CI, t-stat, and raw p-value."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var_d / n)
    if se == 0.0:
        t_stat = 0.0 if mean_d == 0.0 else math.copysign(1e9, mean_d)
        p_raw = 1.0 if mean_d == 0.0 else 0.0
    else:
        t_stat = mean_d / se
        p_raw = student_t_df4_p_two_sided(t_stat)
    half_ci = T_CRIT_DF4 * se
    return {
        'mean_diff': mean_d,
        'std_diff': math.sqrt(var_d),
        'se': se,
        'ci95_low': mean_d - half_ci,
        'ci95_high': mean_d + half_ci,
        't_stat': t_stat,
        'p_raw': p_raw,
    }


def measure_gradient_parity() -> dict[str, dict[str, float]]:
    """Measure online RTRL vs exact BPTT cosine similarity, rel L2 error, and max abs diff."""
    tokens = [65, 66, 65, 67, 66, 68, 65, 69]
    target = 70
    results: dict[str, dict[str, float]] = {}

    for arm in ('tmt0', 'tmt0_multiscale', 'complex_diag_trace', 'complex_rtrl_2x2'):
        with preserve_seed():
            set_seed(42)
            model = build_arm_model(arm, dim=16, layers=1)
            if arm in ('complex_diag_trace', 'complex_rtrl_2x2'):
                blk = model.blocks[0]
                blk.w_g = mx.linspace(-0.3, 0.3, 16)
                blk.b_g = mx.linspace(0.2, -0.2, 16)
                blk.w_theta = mx.linspace(-0.4, 0.4, 8)
                blk.b_theta = mx.linspace(0.1, -0.1, 8)
                mx.eval(model.parameters())

        # Online RTRL final-step gradients
        model.reset()
        rtrl_grads = None
        for tok in tokens:
            byte = mx.array(tok)
            params = model.trainable_parameters()

            def fwd(p, probes):
                model.update(p)
                (x, states, auxiliary), (output, _) = model.step(byte, probes)
                tgt = mx.array(target)
                loss = model.loss.loss(
                    {'x': x, 'output': output, 'target': tgt, 'target_emb': mx.stop_gradient(model.encoder(tgt))}, {}
                )
                return loss, (states, auxiliary)

            (_, (states, auxiliary)), (grads, probegrads) = mx.value_and_grad(fwd, argnums=(0, 1))(
                params, [b.probe() for b in model.blocks]
            )
            model.update(params)
            for i, block in enumerate(model.blocks):
                grad = grads['blocks'][i]
                adjusted, traces, aux = block.grads((byte, states[i], auxiliary[i]), grad, probegrads[i])
                grads['blocks'][i] = adjusted
                ids, rows = aux.get('encoder_ids'), aux.get('encoder_rows')
                if ids is not None and rows is not None and ids.shape[0] > 0:
                    w = grads['encoder']['embed']['weight']
                    grads['encoder']['embed']['weight'] = w.at[ids].add(rows)
                block.commit(states[i], traces)
            rtrl_grads = grads
        mx.eval(rtrl_grads)

        # Exact BPTT final-step gradients
        params = model.trainable_parameters()

        def unroll(p):
            model.update(p)
            model.reset()
            x = output = None
            for tok in tokens:
                (x, states, _), (output, _) = model.step(mx.array(tok), frozen=False)
                for b, st in zip(model.blocks, states):
                    b.states = st['states']
            tgt = mx.array(target)
            return model.loss.loss(
                {'x': x, 'output': output, 'target': tgt, 'target_emb': mx.stop_gradient(model.encoder(tgt))}, {}
            )

        _, bptt_grads = mx.value_and_grad(unroll)(params)
        model.reset()
        mx.eval(bptt_grads)

        r_flat = mx.concatenate([v.reshape((-1,)) for _, v in util.tree_flatten(rtrl_grads)])
        b_flat = mx.concatenate([v.reshape((-1,)) for _, v in util.tree_flatten(bptt_grads)])
        dot = float(mx.sum(r_flat * b_flat).item())
        nr = float(mx.sqrt(mx.sum(r_flat * r_flat)).item())
        nb = float(mx.sqrt(mx.sum(b_flat * b_flat)).item())
        cos = dot / max(nr * nb, 1e-12)
        rel_l2 = float(mx.sqrt(mx.sum((r_flat - b_flat) ** 2)).item()) / max(nb, 1e-12)
        max_abs = float(mx.max(mx.abs(r_flat - b_flat)).item())
        results[arm] = {
            'cosine_sim': cos,
            'rel_l2_error': rel_l2,
            'max_abs_diff': max_abs,
        }

    return results


def _make_recall_episode(rng: random.Random, span: int) -> tuple[bytes, int, int]:
    """Generate a 4-choice associative recall episode: AwBx<dist>?A -> w."""
    vals = [rng.choice(VALS) for _ in range(RECALL_NUM_PAIRS)]
    pairs = b''.join(bytes([KEYS[i], vals[i]]) for i in range(RECALL_NUM_PAIRS))
    dist = bytes(rng.choice(DISTRACTORS) for _ in range(span))
    q_idx = rng.randrange(RECALL_NUM_PAIRS)
    seq = pairs + dist + bytes([ord('?'), KEYS[q_idx]])
    return seq, vals[q_idx], len(seq) - 1


def _train_recall_episode_online(
    model: Model, rng: random.Random, span: int, zero_grads: list[Any], zero_probes: list[mx.array]
) -> int:
    """Train online on one associative recall episode of distractor length `span`."""
    seq, tgt, _ = _make_recall_episode(rng, span)
    _train_episode_online(model, seq, tgt, zero_grads, zero_probes)
    return len(seq)


def _choice_correct(logits: mx.array, target_byte: int) -> bool:
    """Return True if target_byte has the highest logit among the 4 VALS candidates."""
    best_b = max(VALS, key=lambda b: float(logits[b].item()))
    return best_b == target_byte


def _make_zero_templates(model: Model) -> tuple[list[Any], list[mx.array]]:
    zero_grads = [util.tree_map(mx.zeros_like, b.trainable_parameters()) for b in model.blocks]
    zero_probes = [mx.zeros_like(b.probe()) for b in model.blocks]
    return zero_grads, zero_probes


def _advance_online_trace(model: Model, token: int, zero_grads: list[Any], zero_probes: list[mx.array]) -> None:
    """Advance model state and RTRL eligibility traces for one token without weight update."""
    byte = mx.array(token)
    (_, states, auxiliary), _ = model.step(byte, frozen=False)
    for i, block in enumerate(model.blocks):
        _, traces, _ = block.grads((byte, states[i], auxiliary[i]), zero_grads[i], zero_probes[i])
        block.commit(states[i], traces)


def _train_episode_online(
    model: Model, seq: bytes, target_byte: int, zero_grads: list[Any], zero_probes: list[mx.array]
) -> None:
    """Advance online state+RTRL traces over seq[:-1], then train_step at query seq[-1] -> target_byte."""
    model.reset()
    for cur in seq[:-1]:
        _advance_online_trace(model, cur, zero_grads, zero_probes)
    model.train_step((seq[-1], target_byte, False))


def _eval_episode_4choice(model: Model, seq: bytes, target_byte: int) -> bool:
    """Evaluate 4-choice recall accuracy with frozen parameters."""
    model.reset()
    logits = None
    for b in seq:
        _, (logits, _) = model.step(mx.array(b), frozen=True)
    mx.eval(logits)
    return _choice_correct(logits, target_byte)


def run_arm_seed(arm: str, run_seed: int, lr: float) -> dict[str, Any]:
    """Run all benchmarks for a single (arm, seed, lr) tuple."""
    rng = random.Random(run_seed)
    total_steps = len(RECALL_SCHEDULE) + BPB_TRAIN_STEPS + CL_PHASE1_EPISODES + CL_PHASE2_EPISODES

    with preserve_seed():
        set_seed(run_seed)
        model = build_arm_model(arm, dim=MODEL_DIM, layers=MODEL_LAYERS, lr=lr, lr_steps=total_steps, spread=MODEL_SPREAD)

    param_count = model.count()
    zero_grads, zero_probes = _make_zero_templates(model)
    t_start = time.perf_counter()
    tokens_processed = 0

    # 1. Online Multi-Timescale Associative Recall training
    for span in RECALL_SCHEDULE:
        tokens_processed += _train_recall_episode_online(model, rng, span, zero_grads, zero_probes)

    recall_by_horizon: dict[str, float] = {}
    for span in RECALL_HORIZONS:
        hits = 0
        for _ in range(RECALL_EVAL_EPISODES):
            seq, tgt, _ = _make_recall_episode(rng, span)
            if _eval_episode_4choice(model, seq, tgt):
                hits += 1
        recall_by_horizon[str(span)] = hits / RECALL_EVAL_EPISODES

    # 2. Streaming Next-Byte BPB
    stream_corpus = (
        b'A=w;B=x;C=y;D=z;0123456789abcdef?B=x|'
        b'The small boat crossed the lake before sunset. '
        b'The key is amber. Keep the key while reading. '
    ) * 6
    stream_bytes = stream_corpus[: BPB_TRAIN_STEPS + 1]
    model.reset()
    for cur, nxt in zip(stream_bytes[:-1], stream_bytes[1:]):
        model.train_step((cur, nxt, False))
        tokens_processed += 1

    eval_stream = (
        b'A=y;B=z;C=w;D=x;fedcba9876543210?C=w|'
        b'The crew followed the light and reached the dock. '
    )
    model.reset()
    nll_sum = 0.0
    nll_count = 0
    for cur, nxt in zip(eval_stream[:-1], eval_stream[1:]):
        _, (logits, _) = model.step(mx.array(cur), frozen=True)
        nll_sum += float((mx.logsumexp(logits) - logits[nxt]).item())
        nll_count += 1
    bpb = nll_sum / (math.log(2.0) * nll_count)

    # 3. Continual-Learning Shift & FormatControl
    # Base facts: A, B stay unchanged; C, D get revised in Phase 2
    base_vals = [rng.choice(VALS) for _ in range(4)]
    rev_c = VALS[(VALS.index(base_vals[2]) + 1) % 4]
    rev_d = VALS[(VALS.index(base_vals[3]) + 2) % 4]
    revised_vals = [base_vals[0], base_vals[1], rev_c, rev_d]

    def _cl_ep(vals: list[int], idx: int) -> tuple[bytes, int]:
        pairs = b''.join(bytes([KEYS[i], ord('='), vals[i], ord(';')]) for i in range(4))
        dist = bytes(rng.choice(DISTRACTORS) for _ in range(16))
        return pairs + dist + bytes([ord('?'), KEYS[idx], ord('=')]), vals[idx]

    for ep in range(CL_PHASE1_EPISODES):
        seq, tgt = _cl_ep(base_vals, ep % 4)
        _train_episode_online(model, seq, tgt, zero_grads, zero_probes)
        tokens_processed += len(seq)

    for ep in range(CL_PHASE2_EPISODES):
        idx = 2 + (ep % 2)
        seq, tgt = _cl_ep(revised_vals, idx)
        _train_episode_online(model, seq, tgt, zero_grads, zero_probes)
        tokens_processed += len(seq)

    unchanged_hits = 0
    revised_hits = 0
    format_hits = 0
    n_cl_eval = 16
    for i in range(n_cl_eval):
        seq_u, tgt_u = _cl_ep(base_vals, i % 2)
        if _eval_episode_4choice(model, seq_u, tgt_u):
            unchanged_hits += 1
        seq_r, tgt_r = _cl_ep(revised_vals, 2 + (i % 2))
        if _eval_episode_4choice(model, seq_r, tgt_r):
            revised_hits += 1
        # FormatControl: valid '=' separator vs corrupted '#' separator
        model.reset()
        logits_ok = None
        for b in b'A=w;0123?A=':
            _, (logits_ok, _) = model.step(mx.array(b), frozen=True)
        model.reset()
        logits_bad = None
        for b in b'A#w;0123?A#':
            _, (logits_bad, _) = model.step(mx.array(b), frozen=True)
        if float(logits_ok[ord('w')].item()) > float(logits_bad[ord('w')].item()):
            format_hits += 1

    dt = time.perf_counter() - t_start
    blk = model.blocks[0]
    logit_tensor = blk.decay if hasattr(blk, 'decay') else blk.decay_logit
    hl_q = learned_halflives(logit_tensor)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        'arm': arm,
        'seed': run_seed,
        'lr': lr,
        'params': param_count,
        'recall': recall_by_horizon,
        'recall_mean': sum(recall_by_horizon.values()) / len(recall_by_horizon),
        'bpb': bpb,
        'cl_unchanged': unchanged_hits / n_cl_eval,
        'cl_revised': revised_hits / n_cl_eval,
        'format_control': format_hits / n_cl_eval,
        'halflives': hl_q,
        'tok_per_sec': tokens_processed / max(dt, 1e-9),
        'wall_sec': dt,
        'peak_mb': peak_mb,
    }


def run_dev_calibration() -> dict[str, Any]:
    """Tune interior LR grid on DEV_SEEDS = (11, 22, 33)."""
    grid_results: dict[str, dict[str, Any]] = {}
    best_lrs: dict[str, float] = {}
    for arm in ARMS:
        arm_grid: dict[str, Any] = {}
        best_score = -1.0
        best_lr = LR_GRID[0]
        for lr in LR_GRID:
            runs = [run_arm_seed(arm, s, lr) for s in DEV_SEEDS]
            mean_recall = sum(r['recall_mean'] for r in runs) / len(runs)
            mean_med = sum(r['recall']['16'] for r in runs) / len(runs)
            mean_long = sum(r['recall']['64'] for r in runs) / len(runs)
            mean_bpb = sum(r['bpb'] for r in runs) / len(runs)
            arm_grid[str(lr)] = {
                'mean_recall': mean_recall,
                'recall_16': mean_med,
                'recall_64': mean_long,
                'mean_bpb': mean_bpb,
                'runs': runs,
            }
            if mean_recall > best_score:
                best_score = mean_recall
                best_lr = lr
        grid_results[arm] = arm_grid
        best_lrs[arm] = best_lr

    return {
        'mode': 'dev',
        'dev_seeds': list(DEV_SEEDS),
        'lr_grid': list(LR_GRID),
        'best_lrs': best_lrs,
        'grid_results': grid_results,
    }


def run_heldout(out_path: Path, lock_path: Path) -> dict[str, Any]:
    """Run single-attempt held-out evaluation on HELDOUT_SEEDS with O_EXCL lock."""
    for s in HELDOUT_SEEDS:
        validation.require(s > MIN_HELDOUT_SEED, f'Held-out seed {s} must be > {MIN_HELDOUT_SEED}')

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(f'Held-out lock already exists at {lock_path}; refusing duplicate run.') from exc
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(f'pid={os.getpid()} time={time.time()}\n')

    grad_parity = measure_gradient_parity()
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        lr = FROZEN_LRS[arm]
        by_arm[arm] = [run_arm_seed(arm, s, lr) for s in HELDOUT_SEEDS]

    # Paired statistical comparisons: complex_rtrl_2x2 vs each other arm
    base_arm = 'complex_rtrl_2x2'
    other_arms = [a for a in ARMS if a != base_arm]
    comparisons: dict[str, dict[str, Any]] = {}
    for metric_name, extractor in (
        ('recall_mean', lambda r: r['recall_mean']),
        ('recall_16', lambda r: r['recall']['16']),
        ('recall_64', lambda r: r['recall']['64']),
        ('bpb', lambda r: r['bpb']),
        ('cl_unchanged', lambda r: r['cl_unchanged']),
        ('cl_revised', lambda r: r['cl_revised']),
    ):
        a_vals = [extractor(r) for r in by_arm[base_arm]]
        raw_p: dict[str, float] = {}
        stats_map: dict[str, dict[str, float]] = {}
        for other in other_arms:
            b_vals = [extractor(r) for r in by_arm[other]]
            st = paired_stats(a_vals, b_vals)
            stats_map[other] = st
            raw_p[other] = st['p_raw']
        holm_p = holm_bonferroni(raw_p)
        for other in other_arms:
            stats_map[other]['p_holm'] = holm_p[other]
        comparisons[metric_name] = stats_map

    payload = {
        'mode': 'heldout',
        'heldout_seeds': list(HELDOUT_SEEDS),
        'frozen_lrs': FROZEN_LRS,
        'grad_parity': grad_parity,
        'by_arm': by_arm,
        'comparisons': comparisons,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description='Wave 25 Issue #10 Complex RTRL Ablation Runner')
    parser.add_argument('--mode', choices=('grad', 'probe', 'dev', 'heldout'), required=True)
    parser.add_argument('--arm', choices=ARMS, default=None)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--out', type=Path, default=Path('runs/i10_results.json'))
    parser.add_argument('--lock', type=Path, default=Path('runs/i10_heldout.lock'))
    args = parser.parse_args()

    if args.mode == 'grad':
        res = measure_gradient_parity()
        print(json.dumps(res, indent=2))
        return

    if args.mode == 'probe':
        arm = args.arm or 'complex_rtrl_2x2'
        r = run_arm_seed(arm, args.seed, args.lr)
        print(json.dumps(r, indent=2))
        return

    if args.mode == 'dev':
        if args.arm is not None:
            arm_grid = {}
            for lr in LR_GRID:
                runs = [run_arm_seed(args.arm, s, lr) for s in DEV_SEEDS]
                arm_grid[str(lr)] = {
                    'mean_recall': sum(r['recall_mean'] for r in runs) / len(runs),
                    'recall_16': sum(r['recall']['16'] for r in runs) / len(runs),
                    'recall_64': sum(r['recall']['64'] for r in runs) / len(runs),
                    'mean_bpb': sum(r['bpb'] for r in runs) / len(runs),
                    'runs': runs,
                }
            print(args.arm, {k: (round(v['recall_16'], 3), round(v['recall_64'], 3), round(v['mean_bpb'], 3)) for k, v in arm_grid.items()})
            return
        res = run_dev_calibration()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding='utf-8')
        print('BEST LRS:', res['best_lrs'])
        for arm, grid in res['grid_results'].items():
            summary = {lr: (round(v['recall_16'], 3), round(v['recall_64'], 3), round(v['mean_bpb'], 3)) for lr, v in grid.items()}
            print(f'{arm:20s}: {summary}')
        return

    res = run_heldout(args.out, args.lock)
    print('HELD-OUT COMPLETE:', args.out)


if __name__ == '__main__':
    main()
