from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import mlx.utils as util

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.hybrid import build_matched_stack_configs, build_stack_model
from tmt.model.model import Model
from tmt.ops import (
    GENERIC_MLX_BACKEND,
    BackendOps,
    CompiledChunkedBackend,
    forward_batched_logits_ops,
    get_backend,
    probe_device,
)
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    MULTIHOP_BRIDGES,
    _clip_grads,
    _weighted_example,
    generate_assoc_episode,
    generate_assoc_train_mqar,
    generate_multihop_episode,
    generate_multihop_train_mqar,
    generate_prose_doc,
    guard_output_path,
    holm_bonferroni,
    paired_t_summary,
)

DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
HELD_OUT_SEEDS: tuple[int, ...] = (26901, 26912, 26923, 26934, 26945)

BENCH_ARCHS: tuple[str, ...] = ('tmt0', 'gdn', 'tmt0x3+swa')
BENCH_BACKENDS: tuple[str, ...] = ('direct_no_registry', 'generic_mlx', 'compiled_chunked')
DEFAULT_SHAPE_LADDER: tuple[tuple[int, int], ...] = (
    (1, 16),
    (8, 32),
    (32, 32),
    (64, 32),
)
DEFAULT_HELD_OUT_LOCK = Path('runs/held_out_w28_d51_ops_dispatch.lock')


@dataclass(frozen = True)
class OpsBenchmarkConfig:
    base_dim: int = 56
    spread: int = 16
    gdn_heads: int = 2
    gdn_rank: int = 4
    cms_rank: int = 4
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    max_param_spread: float = 0.05

    # CompiledChunkedBackend calibrated chunk sizes
    tmt0_chunk_size: int = 8
    gdn_chunk_size: int = 16
    swa_chunk_size: int = 16
    lm_chunk_tokens: int = 2048

    # Suite A microbenchmark ladder & warmup policy
    shape_ladder: tuple[tuple[int, int], ...] = DEFAULT_SHAPE_LADDER
    warmup_iters: int = 2
    fwd_iters_small: int = 16
    fwd_iters_large: int = 8
    step_iters_small: int = 10
    step_iters_large: int = 5
    dispatch_probe_iters: int = 5000

    # Suite B training BPB + live recall equivalence
    lr: float = 5e-3
    train_updates: int = 200
    batch_mult: int = 3
    pad_multiple: int = 8
    assoc_pairs: int = 4
    assoc_filler_len: int = 10
    assoc_train_queries: int = 4
    multihop_chains: int = 4
    multihop_filler_len: int = 4
    multihop_train_queries: int = 2
    context_loss_weight: float = 0.05
    grad_clip: float = 2.0
    eval_assoc_count: int = 48
    eval_multihop_count: int = 48
    eval_prose_docs: int = 6


# --- Guards & Atomic O_EXCL Lock ---

def verify_ops_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(DEV_SEEDS)
    held_set = set(HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {HELD_OUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked


def _git_head_sha() -> str | None:
    for binary in ('git', 'git.exe'):
        try:
            res = subprocess.run(
                [binary, 'rev-parse', 'HEAD'],
                capture_output = True,
                text = True,
                check = False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except OSError:
            continue
    return None


def acquire_held_out_lock(
    lock_path: Path,
    *,
    seeds: Sequence[int],
    output_path: Path,
) -> Path:
    """Atomically acquire single-attempt `O_EXCL` held-out execution lock."""

    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents = True, exist_ok = True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt O_EXCL held-out lock already exists: {lock_path}'
        ) from exc

    meta = {
        'created_utc': checkpoint.stamp('iso'),
        'pid': os.getpid(),
        'git_head': _git_head_sha(),
        'seeds': [int(s) for s in seeds],
        'output_path': str(output_path),
    }
    try:
        payload = (json.dumps(meta, indent = 2) + '\n').encode('utf-8')
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    return lock_path


# --- Backend resolution helper ---

def _make_backend_obj(name: str, cfg: OpsBenchmarkConfig) -> str | BackendOps | None:
    if name == 'direct_no_registry':
        return None
    if name == 'generic_mlx':
        return 'generic_mlx'
    if name == 'compiled_chunked':
        return CompiledChunkedBackend(
            tmt0_chunk_size = cfg.tmt0_chunk_size,
            gdn_chunk_size = cfg.gdn_chunk_size,
            swa_chunk_size = cfg.swa_chunk_size,
            lm_chunk_tokens = cfg.lm_chunk_tokens,
            compile_enabled = True,
        )
    raise validation.ValidationError(f'unknown benchmark backend {name!r}')


def _tree_max_abs_diff(tree_a: Any, tree_b: Any) -> float:
    flat_a = dict(util.tree_flatten(tree_a))
    flat_b = dict(util.tree_flatten(tree_b))
    validation.require(flat_a.keys() == flat_b.keys(), 'parameter/gradient tree keys differ')
    max_diff = 0.0
    for key in flat_a:
        diff = float(mx.max(mx.abs(flat_a[key] - flat_b[key])).item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _measure_python_dispatch_micro_us(iters: int, layers: int = 4) -> dict[str, float]:
    """Isolate pure-Python registry lookup + supports() overhead per 4-layer step."""

    t0 = time.perf_counter()
    for _ in range(iters):
        for _ in range(layers):
            be = get_backend('generic_mlx')
            _ = be.supports('trace_scan', mode = 'tmt0', shape = (32, 32, 56), dtype = mx.float32)
        be = get_backend('generic_mlx')
        _ = be.supports('batched_lm_head', shape = (32, 32, 56), dtype = mx.float32)
    reg_us = (time.perf_counter() - t0) / iters * 1e6

    def _noop() -> bool:
        return True

    t0 = time.perf_counter()
    for _ in range(iters):
        for _ in range(layers):
            _ = _noop()
        _ = _noop()
    direct_us = (time.perf_counter() - t0) / iters * 1e6

    return {
        'registry_lookup_us_per_step': reg_us,
        'direct_call_baseline_us_per_step': direct_us,
        'pure_dispatch_overhead_us_per_step': reg_us - direct_us,
    }


# --- Suite A: Shape Ladder Throughput, Dispatch, Memory, Parity & Causality ---

def run_suite_a_seed(
    seed: int,
    configs: dict[str, dict[str, Any]],
    cfg: OpsBenchmarkConfig,
) -> dict[str, Any]:
    dispatch_micro = _measure_python_dispatch_micro_us(cfg.dispatch_probe_iters, layers = 4)
    cells: list[dict[str, Any]] = []

    for arch in BENCH_ARCHS:
        model = build_stack_model(configs[arch], model_seed = seed)
        params = model.trainable_parameters()
        param_count = model.count()

        # Rotate backend evaluation order deterministically by seed to mitigate drift
        rot = seed % len(BENCH_BACKENDS)
        ordered_backends = BENCH_BACKENDS[rot:] + BENCH_BACKENDS[:rot]

        for bsz, seq_len in cfg.shape_ladder:
            mx.random.seed(seed * 1009 + bsz * 37 + seq_len)
            tokens = mx.random.randint(32, 126, shape = (bsz, seq_len), dtype = mx.int32)
            targets = mx.random.randint(32, 126, shape = (bsz, seq_len), dtype = mx.int32)
            mx.eval(tokens, targets)

            b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
            t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]

            fwd_iters = cfg.fwd_iters_small if bsz <= 8 else cfg.fwd_iters_large
            step_iters = cfg.step_iters_small if bsz <= 8 else cfg.step_iters_large

            # Reference outputs, cold compile warmup, peak memory & causality per backend
            be_objs: dict[str, str | BackendOps | None] = {}
            vg_fns: dict[str, Any] = {}
            backend_outputs: dict[str, tuple[mx.array, float, Any]] = {}
            backend_metrics: dict[str, dict[str, Any]] = {}

            for be_name in ordered_backends:
                be_obj = _make_backend_obj(be_name, cfg)
                be_objs[be_name] = be_obj

                def make_vg(selected_be):
                    def loss_fn(cur_params):
                        model.update(cur_params)
                        lg = forward_batched_logits_ops(model, tokens, ops_backend = selected_be)
                        nll = mx.logsumexp(lg, axis = -1) - lg[b_idx, t_idx, targets]
                        return mx.mean(nll), lg

                    return mx.value_and_grad(loss_fn, argnums = 0)

                vg_fn = make_vg(be_obj)
                vg_fns[be_name] = vg_fn

                # 1) Cold forward call (captures first-time compile warmup for compiled_chunked)
                t_cold_f = time.perf_counter()
                lg0 = forward_batched_logits_ops(model, tokens, ops_backend = be_obj)
                mx.eval(lg0)
                cold_fwd_ms = (time.perf_counter() - t_cold_f) * 1e3

                for _ in range(cfg.warmup_iters):
                    lg_w = forward_batched_logits_ops(model, tokens, ops_backend = be_obj)
                    mx.eval(lg_w)

                # Isolated peak memory probe for forward
                mx.reset_peak_memory()
                lg_mem = forward_batched_logits_ops(model, tokens, ops_backend = be_obj)
                mx.eval(lg_mem)
                fwd_peak_bytes = int(mx.get_peak_memory())

                # 2) Cold fwd+bwd call (captures backward graph compile warmup)
                t_cold_s = time.perf_counter()
                (loss0, lg_step0), grads0 = vg_fn(params)
                model.update(params)
                mx.eval(loss0, lg_step0, grads0)
                cold_step_ms = (time.perf_counter() - t_cold_s) * 1e3

                for _ in range(cfg.warmup_iters):
                    (lw, _), gw = vg_fn(params)
                    model.update(params)
                    mx.eval(lw, gw)

                # Isolated peak memory probe for fwd+bwd
                mx.reset_peak_memory()
                (l_mem, _), g_mem = vg_fn(params)
                model.update(params)
                mx.eval(l_mem, g_mem)
                step_peak_bytes = int(mx.get_peak_memory())

                # 3) Causality verification on this shape & backend
                cutoff = max(0, (seq_len // 2) - 1)
                prefix = tokens[:, :cutoff + 1]
                suffix_mut = ((tokens[:, cutoff + 1:] + 17 - 32) % 94) + 32
                tokens_mut = mx.concatenate([prefix, suffix_mut], axis = 1)
                lg_mut = forward_batched_logits_ops(model, tokens_mut, ops_backend = be_obj)
                mx.eval(lg_mut)
                causality_diff = float(mx.max(mx.abs(lg0[:, :cutoff + 1, :] - lg_mut[:, :cutoff + 1, :])).item())

                backend_outputs[be_name] = (lg0, float(loss0.item()), grads0)
                backend_metrics[be_name] = {
                    'cold_fwd_ms': cold_fwd_ms,
                    'cold_step_ms': cold_step_ms,
                    'fwd_peak_mem_bytes': fwd_peak_bytes,
                    'step_peak_mem_bytes': step_peak_bytes,
                    'causality_max_abs_diff': causality_diff,
                    'fallback_count': int(getattr(be_obj, 'fallback_count', 0)),
                }

            # 4) Interleaved round-robin steady-state forward timing (isolates against shared-host load drift)
            fwd_totals = {be: 0.0 for be in ordered_backends}
            for it in range(fwd_iters):
                shift = it % len(ordered_backends)
                round_order = ordered_backends[shift:] + ordered_backends[:shift]
                for be_name in round_order:
                    t0 = time.perf_counter()
                    lg_run = forward_batched_logits_ops(model, tokens, ops_backend = be_objs[be_name])
                    mx.eval(lg_run)
                    fwd_totals[be_name] += time.perf_counter() - t0

            # 5) Interleaved round-robin steady-state fwd+bwd timing
            step_totals = {be: 0.0 for be in ordered_backends}
            for it in range(step_iters):
                shift = it % len(ordered_backends)
                round_order = ordered_backends[shift:] + ordered_backends[:shift]
                for be_name in round_order:
                    t0 = time.perf_counter()
                    (l_run, _), g_run = vg_fns[be_name](params)
                    model.update(params)
                    mx.eval(l_run, g_run)
                    step_totals[be_name] += time.perf_counter() - t0

            n_tokens = bsz * seq_len
            for be_name in ordered_backends:
                fwd_sec = fwd_totals[be_name] / fwd_iters
                step_sec = step_totals[be_name] / step_iters
                backend_metrics[be_name].update({
                    'fwd_us_per_step': fwd_sec * 1e6,
                    'fwd_tok_per_sec': n_tokens / max(fwd_sec, 1e-12),
                    'step_us_per_step': step_sec * 1e6,
                    'step_tok_per_sec': n_tokens / max(step_sec, 1e-12),
                })

            # Compute exact numerical parity vs generic_mlx and direct_no_registry
            ref_lg, ref_loss, ref_grads = backend_outputs['generic_mlx']
            dir_lg, dir_loss, dir_grads = backend_outputs['direct_no_registry']
            for be_name in BENCH_BACKENDS:
                lg_b, loss_b, grads_b = backend_outputs[be_name]
                backend_metrics[be_name]['fwd_max_abs_diff_vs_generic'] = float(mx.max(mx.abs(lg_b - ref_lg)).item())
                backend_metrics[be_name]['loss_abs_diff_vs_generic'] = abs(loss_b - ref_loss)
                backend_metrics[be_name]['grad_max_abs_diff_vs_generic'] = _tree_max_abs_diff(grads_b, ref_grads)
                backend_metrics[be_name]['fwd_max_abs_diff_vs_direct'] = float(mx.max(mx.abs(lg_b - dir_lg)).item())
                backend_metrics[be_name]['loss_abs_diff_vs_direct'] = abs(loss_b - dir_loss)
                backend_metrics[be_name]['grad_max_abs_diff_vs_direct'] = _tree_max_abs_diff(grads_b, dir_grads)

            cells.append({
                'seed': seed,
                'arch': arch,
                'dim': int(configs[arch]['dim']),
                'param_count': param_count,
                'B': bsz,
                'T': seq_len,
                'shape_key': f'{arch}|B{bsz}xT{seq_len}',
                'backends': {k: backend_metrics[k] for k in BENCH_BACKENDS},
            })

    return {
        'seed': seed,
        'dispatch_micro': dispatch_micro,
        'cells': cells,
    }


# --- Suite B: End-to-End Training BPB & Live Recall Equivalence ---

def _pad_batch_aligned(
    batch: Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]],
    pad_multiple: int = 8,
) -> tuple[mx.array, mx.array, mx.array, int]:
    raw_max = max(len(item[0]) for item in batch)
    if pad_multiple > 1:
        max_len = ((raw_max + pad_multiple - 1) // pad_multiple) * pad_multiple
    else:
        max_len = raw_max
    token_count = sum(len(item[0]) for item in batch)
    in_rows, tgt_rows, w_rows = [], [], []
    for inputs, targets, weights in batch:
        pad = max_len - len(inputs)
        in_rows.append(list(inputs) + [0] * pad)
        tgt_rows.append(list(targets) + [0] * pad)
        w_rows.append(list(weights) + [0.0] * pad)
    return (
        mx.array(in_rows, dtype = mx.int32),
        mx.array(tgt_rows, dtype = mx.int32),
        mx.array(w_rows, dtype = mx.float32),
        token_count,
    )


def build_ops_training_dataset(seed: int, cfg: OpsBenchmarkConfig) -> dict[str, Any]:
    validation.seed(seed)
    rng_train = random.Random(seed * 100003 + 11)
    rng_eval = random.Random(seed * 100003 + 13)

    batches: list[list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]] = []
    mult = max(1, int(cfg.batch_mult))
    for _ in range(cfg.train_updates):
        batch = []
        for _ in range(mult):
            seq_a, ans_a = generate_assoc_train_mqar(
                rng_train, cfg.assoc_pairs, cfg.assoc_filler_len, cfg.assoc_train_queries,
            )
            batch.append(_weighted_example(seq_a, ans_a, cfg.context_loss_weight))

            seq_m, ans_m = generate_multihop_train_mqar(
                rng_train, cfg.multihop_chains, cfg.multihop_filler_len, cfg.multihop_train_queries,
            )
            batch.append(_weighted_example(seq_m, ans_m, cfg.context_loss_weight))

            prose_doc = generate_prose_doc(rng_train, 'train', sentences = 1)
            batch.append(_weighted_example(prose_doc, (), 1.0))
        batches.append(batch)

    eval_assoc = [
        generate_assoc_episode(rng_eval, cfg.assoc_pairs, cfg.assoc_filler_len, query_slot = i % cfg.assoc_pairs)
        for i in range(cfg.eval_assoc_count)
    ]
    eval_multihop = [
        generate_multihop_episode(rng_eval, cfg.multihop_chains, cfg.multihop_filler_len, query_slot = i % cfg.multihop_chains)
        for i in range(cfg.eval_multihop_count)
    ]
    eval_prose = [generate_prose_doc(rng_eval, 'eval', sentences = 2) for _ in range(cfg.eval_prose_docs)]

    return {
        'batches': batches,
        'eval_assoc': eval_assoc,
        'eval_multihop': eval_multihop,
        'eval_prose': eval_prose,
    }


def _choice_correct(logits: mx.array, answer: str) -> tuple[bool, bool]:
    target_tok = ord(answer)
    ans_logits = mx.array([float(logits[tok].item()) for tok in ANSWER_TOKENS])
    choice_idx = int(mx.argmax(ans_logits).item())
    return (ANSWER_CHARS[choice_idx] == answer), (int(mx.argmax(logits).item()) == target_tok)


def _eval_assoc_with_ops(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str]],
    be_obj: str | BackendOps | None,
) -> dict[str, Any]:
    max_len = max(len(prompt) for _, prompt, _ in probes)
    rows = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _ in probes]
    logits = forward_batched_logits_ops(model, mx.array(rows, dtype = mx.int32), ops_backend = be_obj)
    mx.eval(logits)
    choice_hits = 0
    exact_hits = 0
    for i, (_, prompt, answer) in enumerate(probes):
        c_ok, e_ok = _choice_correct(logits[i, len(prompt) - 1], answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)
    total = len(probes)
    return {'choice_acc': choice_hits / total, 'exact_acc': exact_hits / total, 'total': total}


def _eval_multihop_with_ops(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str, str]],
    be_obj: str | BackendOps | None,
) -> dict[str, Any]:
    bridge_tokens = tuple(ord(ch) for ch in MULTIHOP_BRIDGES)
    max_len = max(len(prompt) for _, prompt, _, _ in probes)
    rows1 = [list(prompt) + [0] * (max_len - len(prompt)) for _, prompt, _, _ in probes]
    lg1 = forward_batched_logits_ops(model, mx.array(rows1, dtype = mx.int32), ops_backend = be_obj)
    mx.eval(lg1)

    pred_bridges: list[str] = []
    hop1_hits = 0
    for i, (_, prompt, true_bridge, _) in enumerate(probes):
        row_l = lg1[i, len(prompt) - 1]
        bridge_scores = mx.array([float(row_l[tok].item()) for tok in bridge_tokens])
        pred_b = MULTIHOP_BRIDGES[int(mx.argmax(bridge_scores).item())]
        pred_bridges.append(pred_b)
        hop1_hits += int(pred_b == true_bridge)

    rows2 = [
        list(prompt) + [ord(pb)] + [0] * (max_len - len(prompt))
        for (_, prompt, _, _), pb in zip(probes, pred_bridges)
    ]
    lg2 = forward_batched_logits_ops(model, mx.array(rows2, dtype = mx.int32), ops_backend = be_obj)
    mx.eval(lg2)

    choice_hits = 0
    exact_hits = 0
    for i, (_, prompt, _, true_answer) in enumerate(probes):
        c_ok, e_ok = _choice_correct(lg2[i, len(prompt)], true_answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)
    total = len(probes)
    return {
        'hop1_acc': hop1_hits / total,
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'total': total,
    }


def _bptt_step_with_ops(
    model: Model,
    batch: Sequence[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]],
    *,
    be_obj: str | BackendOps | None,
    pad_multiple: int,
    grad_clip: float,
) -> tuple[float, int]:
    in_ids, tgt_ids, weights, token_count = _pad_batch_aligned(batch, pad_multiple = pad_multiple)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype = mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype = mx.int32)[None, :]
    params = model.trainable_parameters()

    def loss_fn(current_params):
        model.update(current_params)
        logits = forward_batched_logits_ops(model, in_ids, ops_backend = be_obj)
        lse = mx.logsumexp(logits, axis = -1)
        picked = logits[b_idx, t_idx, tgt_ids]
        nll = lse - picked
        return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)

    grads = _clip_grads(grads, grad_clip)
    model.optimizer.apply(model, grads)
    mx.eval(loss)
    return float(loss.item()), token_count


def run_suite_b_seed(
    seed: int,
    configs: dict[str, dict[str, Any]],
    cfg: OpsBenchmarkConfig,
) -> list[dict[str, Any]]:
    dataset = build_ops_training_dataset(seed, cfg)
    rows: list[dict[str, Any]] = []

    for arch in BENCH_ARCHS:
        trained_params: dict[str, Any] = {}
        arch_rows: dict[str, dict[str, Any]] = {}
        rot = (seed + BENCH_ARCHS.index(arch)) % len(BENCH_BACKENDS)
        ordered_backends = BENCH_BACKENDS[rot:] + BENCH_BACKENDS[:rot]

        for be_name in ordered_backends:
            model = build_stack_model(configs[arch], model_seed = seed)
            be_obj = _make_backend_obj(be_name, cfg)

            mx.reset_peak_memory()
            t0 = time.perf_counter()
            total_tokens = 0
            losses: list[float] = []
            for batch in dataset['batches']:
                loss_val, n_tok = _bptt_step_with_ops(
                    model,
                    batch,
                    be_obj = be_obj,
                    pad_multiple = cfg.pad_multiple,
                    grad_clip = cfg.grad_clip,
                )
                losses.append(loss_val)
                total_tokens += n_tok
            train_sec = max(time.perf_counter() - t0, 1e-9)
            train_peak_bytes = int(mx.get_peak_memory())

            assoc = _eval_assoc_with_ops(model, dataset['eval_assoc'], be_obj)
            multihop = _eval_multihop_with_ops(model, dataset['eval_multihop'], be_obj)
            prose = benchmark.bpb_score(model, dataset['eval_prose'])
            live_choice = 0.5 * (assoc['choice_acc'] + multihop['choice_acc'])
            live_exact = 0.5 * (assoc['exact_acc'] + multihop['exact_acc'])

            trained_params[be_name] = {
                k: mx.array(v) for k, v in util.tree_flatten(model.trainable_parameters())
            }
            mx.eval(*trained_params[be_name].values())

            arch_rows[be_name] = {
                'seed': seed,
                'arch': arch,
                'backend': be_name,
                'dim': int(configs[arch]['dim']),
                'param_count': model.count(),
                'train_updates': len(dataset['batches']),
                'train_tokens': total_tokens,
                'train_sec': train_sec,
                'train_tokens_per_sec': total_tokens / train_sec,
                'train_peak_mem_bytes': train_peak_bytes,
                'final_train_loss': losses[-1],
                'fallback_count': int(getattr(be_obj, 'fallback_count', 0)),
                'metrics': {
                    'prose_bpb': float(prose['full']['bpb']),
                    'live_recall_choice': live_choice,
                    'live_recall_exact': live_exact,
                    'assoc_choice': assoc['choice_acc'],
                    'multihop_choice': multihop['choice_acc'],
                    'multihop_hop1': multihop['hop1_acc'],
                    'train_tokens_per_sec': total_tokens / train_sec,
                    'train_sec': train_sec,
                    'train_peak_mem_kib': train_peak_bytes / 1024.0,
                    'final_train_loss': losses[-1],
                },
            }
            print(
                f"[SuiteB seed={seed} arch={arch:10s} be={be_name:18s}] "
                f"bpb={arch_rows[be_name]['metrics']['prose_bpb']:.3f} "
                f"rec={live_choice*100:5.1f}% "
                f"tok/s={total_tokens / train_sec:7.1f} ({train_sec:.1f}s)",
                flush = True,
            )

        ref_params = trained_params['generic_mlx']
        dir_params = trained_params['direct_no_registry']
        for be_name in BENCH_BACKENDS:
            row = arch_rows[be_name]
            row['param_max_abs_diff_vs_generic'] = _tree_max_abs_diff(trained_params[be_name], ref_params)
            row['param_max_abs_diff_vs_direct'] = _tree_max_abs_diff(trained_params[be_name], dir_params)
            rows.append(row)
        print(
            f"[SuiteB seed={seed} arch={arch:10s} parity] "
            f"dp(gen,dir)={arch_rows['generic_mlx']['param_max_abs_diff_vs_direct']:.2e} "
            f"dp(cmp,gen)={arch_rows['compiled_chunked']['param_max_abs_diff_vs_generic']:.2e}",
            flush = True,
        )

    return rows


# --- Aggregation & Holm-Bonferroni Statistics ---

def _mean_sd(vals: Sequence[float]) -> dict[str, Any]:
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(n - 1, 1)) if n > 1 else 0.0
    return {'mean': mean, 'sd': sd, 'values': [float(v) for v in vals]}


def summarize_ops_benchmark(
    suite_a_seeds: list[dict[str, Any]],
    suite_b_rows: list[dict[str, Any]],
    seeds: Sequence[int],
    cfg: OpsBenchmarkConfig,
) -> dict[str, Any]:
    # Index Suite A by (shape_key, seed)
    cell_index: dict[str, dict[int, dict[str, Any]]] = {}
    shape_keys: list[str] = []
    for arch in BENCH_ARCHS:
        for bsz, seq_len in cfg.shape_ladder:
            key = f'{arch}|B{bsz}xT{seq_len}'
            shape_keys.append(key)
            cell_index[key] = {}

    for seed_blob in suite_a_seeds:
        s = int(seed_blob['seed'])
        for cell in seed_blob['cells']:
            cell_index[cell['shape_key']][s] = cell

    # Aggregate Suite A cells
    suite_a_summary: dict[str, Any] = {}
    fam_fwd_tok_s: list[dict[str, Any]] = []
    fam_step_tok_s: list[dict[str, Any]] = []
    fam_dispatch_fwd_us: list[dict[str, Any]] = []
    fam_dispatch_step_us: list[dict[str, Any]] = []
    fam_fwd_mem_kib: list[dict[str, Any]] = []
    fam_step_mem_kib: list[dict[str, Any]] = []

    for key in shape_keys:
        ordered = [cell_index[key][s] for s in seeds]
        be_agg: dict[str, Any] = {}
        for be in BENCH_BACKENDS:
            be_agg[be] = {
                'cold_fwd_ms': _mean_sd([c['backends'][be]['cold_fwd_ms'] for c in ordered]),
                'cold_step_ms': _mean_sd([c['backends'][be]['cold_step_ms'] for c in ordered]),
                'fwd_us_per_step': _mean_sd([c['backends'][be]['fwd_us_per_step'] for c in ordered]),
                'fwd_tok_per_sec': _mean_sd([c['backends'][be]['fwd_tok_per_sec'] for c in ordered]),
                'fwd_peak_mem_kib': _mean_sd([c['backends'][be]['fwd_peak_mem_bytes'] / 1024.0 for c in ordered]),
                'step_us_per_step': _mean_sd([c['backends'][be]['step_us_per_step'] for c in ordered]),
                'step_tok_per_sec': _mean_sd([c['backends'][be]['step_tok_per_sec'] for c in ordered]),
                'step_peak_mem_kib': _mean_sd([c['backends'][be]['step_peak_mem_bytes'] / 1024.0 for c in ordered]),
                'max_fwd_abs_diff_vs_generic': max(c['backends'][be]['fwd_max_abs_diff_vs_generic'] for c in ordered),
                'max_grad_abs_diff_vs_generic': max(c['backends'][be]['grad_max_abs_diff_vs_generic'] for c in ordered),
                'max_causality_diff': max(c['backends'][be]['causality_max_abs_diff'] for c in ordered),
            }
        suite_a_summary[key] = {
            'arch': ordered[0]['arch'],
            'B': ordered[0]['B'],
            'T': ordered[0]['T'],
            'param_count': ordered[0]['param_count'],
            'backends': be_agg,
        }

        if len(seeds) >= 2:
            # compiled_chunked vs generic_mlx throughput & memory
            cmp_fwd_tok = [c['backends']['compiled_chunked']['fwd_tok_per_sec'] for c in ordered]
            gen_fwd_tok = [c['backends']['generic_mlx']['fwd_tok_per_sec'] for c in ordered]
            r1 = paired_t_summary(cmp_fwd_tok, gen_fwd_tok)
            r1.update({'shape_key': key, 'comparison': 'compiled_chunked - generic_mlx', 'metric': 'fwd_tok_per_sec'})
            fam_fwd_tok_s.append(r1)

            cmp_step_tok = [c['backends']['compiled_chunked']['step_tok_per_sec'] for c in ordered]
            gen_step_tok = [c['backends']['generic_mlx']['step_tok_per_sec'] for c in ordered]
            r2 = paired_t_summary(cmp_step_tok, gen_step_tok)
            r2.update({'shape_key': key, 'comparison': 'compiled_chunked - generic_mlx', 'metric': 'step_tok_per_sec'})
            fam_step_tok_s.append(r2)

            # generic_mlx vs direct_no_registry dispatch overhead (us/step)
            gen_fwd_us = [c['backends']['generic_mlx']['fwd_us_per_step'] for c in ordered]
            dir_fwd_us = [c['backends']['direct_no_registry']['fwd_us_per_step'] for c in ordered]
            r3 = paired_t_summary(gen_fwd_us, dir_fwd_us)
            r3.update({'shape_key': key, 'comparison': 'generic_mlx - direct_no_registry', 'metric': 'fwd_dispatch_us'})
            fam_dispatch_fwd_us.append(r3)

            gen_step_us = [c['backends']['generic_mlx']['step_us_per_step'] for c in ordered]
            dir_step_us = [c['backends']['direct_no_registry']['step_us_per_step'] for c in ordered]
            r4 = paired_t_summary(gen_step_us, dir_step_us)
            r4.update({'shape_key': key, 'comparison': 'generic_mlx - direct_no_registry', 'metric': 'step_dispatch_us'})
            fam_dispatch_step_us.append(r4)

            cmp_fwd_mem = [c['backends']['compiled_chunked']['fwd_peak_mem_bytes'] / 1024.0 for c in ordered]
            gen_fwd_mem = [c['backends']['generic_mlx']['fwd_peak_mem_bytes'] / 1024.0 for c in ordered]
            r5f = paired_t_summary(cmp_fwd_mem, gen_fwd_mem)
            r5f.update({'shape_key': key, 'comparison': 'compiled_chunked - generic_mlx', 'metric': 'fwd_peak_mem_kib'})
            fam_fwd_mem_kib.append(r5f)

            cmp_mem = [c['backends']['compiled_chunked']['step_peak_mem_bytes'] / 1024.0 for c in ordered]
            gen_mem = [c['backends']['generic_mlx']['step_peak_mem_bytes'] / 1024.0 for c in ordered]
            r5 = paired_t_summary(cmp_mem, gen_mem)
            r5.update({'shape_key': key, 'comparison': 'compiled_chunked - generic_mlx', 'metric': 'step_peak_mem_kib'})
            fam_step_mem_kib.append(r5)

    dispatch_micro_summary = {
        k: _mean_sd([sb['dispatch_micro'][k] for sb in suite_a_seeds])
        for k in (
            'registry_lookup_us_per_step',
            'direct_call_baseline_us_per_step',
            'pure_dispatch_overhead_us_per_step',
        )
    }

    # Index & aggregate Suite B
    b_index: dict[tuple[str, str], dict[int, dict[str, Any]]] = {
        (arch, be): {} for arch in BENCH_ARCHS for be in BENCH_BACKENDS
    }
    for row in suite_b_rows:
        b_index[(row['arch'], row['backend'])][int(row['seed'])] = row

    suite_b_summary: dict[str, Any] = {}
    for arch in BENCH_ARCHS:
        suite_b_summary[arch] = {}
        for be in BENCH_BACKENDS:
            ordered = [b_index[(arch, be)][s] for s in seeds]
            metric_names = list(ordered[0]['metrics'].keys())
            suite_b_summary[arch][be] = {
                'param_count': ordered[0]['param_count'],
                'train_tokens': ordered[0]['train_tokens'],
                'train_updates': ordered[0]['train_updates'],
                'max_param_abs_diff_vs_generic': max(r['param_max_abs_diff_vs_generic'] for r in ordered),
                'max_param_abs_diff_vs_direct': max(r['param_max_abs_diff_vs_direct'] for r in ordered),
                'metrics': {
                    m: _mean_sd([r['metrics'][m] for r in ordered])
                    for m in metric_names
                },
            }

    suite_b_paired: dict[str, list[dict[str, Any]]] = {}
    if len(seeds) >= 2:
        for metric in ('prose_bpb', 'live_recall_choice', 'train_tokens_per_sec'):
            fam = []
            for arch in BENCH_ARCHS:
                for be_a, be_b in (
                    ('compiled_chunked', 'generic_mlx'),
                    ('generic_mlx', 'direct_no_registry'),
                ):
                    vals_a = [b_index[(arch, be_a)][s]['metrics'][metric] for s in seeds]
                    vals_b = [b_index[(arch, be_b)][s]['metrics'][metric] for s in seeds]
                    st = paired_t_summary(vals_a, vals_b)
                    st.update({'arch': arch, 'comparison': f'{be_a} - {be_b}', 'metric': metric})
                    fam.append(st)
            suite_b_paired[metric] = holm_bonferroni(fam)

    return {
        'seeds': list(seeds),
        'dispatch_micro': dispatch_micro_summary,
        'suite_a_cells': suite_a_summary,
        'suite_a_paired_holm': {
            'fwd_tok_per_sec': holm_bonferroni(fam_fwd_tok_s),
            'step_tok_per_sec': holm_bonferroni(fam_step_tok_s),
            'fwd_dispatch_us': holm_bonferroni(fam_dispatch_fwd_us),
            'step_dispatch_us': holm_bonferroni(fam_dispatch_step_us),
            'fwd_peak_mem_kib': holm_bonferroni(fam_fwd_mem_kib),
            'step_peak_mem_kib': holm_bonferroni(fam_step_mem_kib),
        },
        'suite_b': suite_b_summary,
        'suite_b_paired_holm': suite_b_paired,
    }


def run_ops_dispatch_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    cfg: OpsBenchmarkConfig = OpsBenchmarkConfig(),
    lock_path: Path = DEFAULT_HELD_OUT_LOCK,
    skip_suite_b: bool = False,
) -> dict[str, Any]:
    checked_seeds = verify_ops_seed_split(seeds, mode)
    dest = guard_output_path(Path(output_path), mode)
    if mode == 'held_out':
        validation.require(not skip_suite_b, 'held_out mode cannot skip Suite B')
        acquire_held_out_lock(lock_path, seeds = checked_seeds, output_path = dest)

    lr_lower = max(1, int(cfg.train_updates * 0.70))
    lr_upper = max(lr_lower + 1, cfg.train_updates)
    all_configs = build_matched_stack_configs(
        base_dim = cfg.base_dim,
        spread = cfg.spread,
        loss = 'ceonly',
        lr = (lr_lower, lr_upper, cfg.lr),
        gdn_heads = cfg.gdn_heads,
        gdn_rank = cfg.gdn_rank,
        cms_rank = cfg.cms_rank,
        swa_window = cfg.swa_window,
        swa_heads = cfg.swa_heads,
        swa_head_dim = cfg.swa_head_dim,
        max_spread = cfg.max_param_spread,
    )
    configs = {arch: all_configs[arch] for arch in BENCH_ARCHS}

    t_start = time.perf_counter()
    suite_a_seeds: list[dict[str, Any]] = []
    suite_b_rows: list[dict[str, Any]] = []

    for s in checked_seeds:
        t_sa = time.perf_counter()
        sa = run_suite_a_seed(s, configs, cfg)
        suite_a_seeds.append(sa)
        print(
            f"[SuiteA seed={s}] completed {len(sa['cells'])} cells in {time.perf_counter() - t_sa:.1f}s "
            f"(pure_dispatch={sa['dispatch_micro']['pure_dispatch_overhead_us_per_step']:.2f} us/step)",
            flush = True,
        )
        if not skip_suite_b:
            suite_b_rows.extend(run_suite_b_seed(s, configs, cfg))

    summary = summarize_ops_benchmark(suite_a_seeds, suite_b_rows, checked_seeds, cfg) if not skip_suite_b else None
    payload = {
        'wave': 28,
        'partner_id': 'D#51/D#41',
        'run_id': 'R-W28-NEON-D51-OPS-BACKEND-DISPATCH',
        'mode': mode,
        'git_head': _git_head_sha(),
        'device': asdict(probe_device()),
        'seeds': list(checked_seeds),
        'config': {
            **asdict(cfg),
            'shape_ladder': [list(pair) for pair in cfg.shape_ladder],
        },
        'wall_sec': time.perf_counter() - t_start,
        'suite_a_seeds': suite_a_seeds,
        'suite_b_rows': suite_b_rows,
        'summary': summary,
    }

    checkpoint.write_json(dest, payload, exclusive = (mode == 'held_out'))
    return payload
