from __future__ import annotations

import hashlib
import math
import os
import random
import resource
import struct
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
from tmt.runtime.i48_benchmark import (
    DEV_SEEDS,
    BenchmarkHyperparams,
    _clip_grads,
    _pad_batch,
    _weighted_example,
    build_seed_datasets,
    evaluate_assoc_probes,
    evaluate_cl_facts,
    evaluate_multihop_probes,
    forward_batched_logits,
    generate_assoc_train_mqar,
    generate_multihop_train_mqar,
    generate_prose_doc,
    holm_bonferroni,
    paired_t_summary,
)

MAX_AUX_BYTES: int = 25_000
HELD_OUT_SEEDS_W26: tuple[int, ...] = (7701, 7712, 7723, 7734, 7745)
MIN_HELD_OUT_SEED: int = 7646

CL_ARCHS: tuple[str, ...] = ('tmt0', 'tmt0x3+swa')
CL_STRATEGIES: tuple[str, ...] = (
    'online_zero_replay',
    'format_control',
    'ce_replay_25kb',
    'salience_micro_replay_25kb',
    'selective_rolling_lwf',
    'salience_kl_anchor_25kb',
)

WeightedExample = tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]


@dataclass(frozen=True)
class W26CLHyperparams:
    base_dim: int = 56
    spread: int = 16
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    lr: float = 5e-3
    phase1_updates: int = 260
    phase2_updates: int = 60
    batch_mult: int = 3
    assoc_pairs: int = 4
    assoc_filler_len: int = 10
    assoc_train_queries: int = 4
    multihop_chains: int = 4
    multihop_filler_len: int = 4
    multihop_train_queries: int = 2
    context_loss_weight: float = 0.05
    grad_clip: float = 2.0
    eval_assoc_count: int = 64
    eval_multihop_count: int = 64
    eval_prose_docs: int = 8
    cl_domain_size: int = 16
    max_param_spread: float = 0.03
    max_aux_bytes: int = MAX_AUX_BYTES
    # Calibrated CL hyperparameters (interior grid on dev seeds)
    p2_lr_scale: float = 0.8
    replay_weight: float = 1.0
    replay_batch_size: int = 12
    lwf_weight: float = 0.3
    lwf_temp: float = 2.0
    anchor_kl_weight: float = 0.50
    anchor_topk: int = 8
    anchor_prose_docs: int = 8

    def to_i48_hp(self) -> BenchmarkHyperparams:
        return BenchmarkHyperparams(
            base_dim=self.base_dim,
            spread=self.spread,
            swa_window=self.swa_window,
            swa_heads=self.swa_heads,
            swa_head_dim=self.swa_head_dim,
            lr=self.lr,
            phase1_updates=self.phase1_updates,
            phase2_updates=self.phase2_updates,
            batch_mult=self.batch_mult,
            assoc_pairs=self.assoc_pairs,
            assoc_filler_len=self.assoc_filler_len,
            assoc_train_queries=self.assoc_train_queries,
            multihop_chains=self.multihop_chains,
            multihop_filler_len=self.multihop_filler_len,
            multihop_train_queries=self.multihop_train_queries,
            context_loss_weight=self.context_loss_weight,
            grad_clip=self.grad_clip,
            eval_assoc_count=self.eval_assoc_count,
            eval_multihop_count=self.eval_multihop_count,
            eval_prose_docs=self.eval_prose_docs,
            cl_domain_size=self.cl_domain_size,
            max_param_spread=self.max_param_spread,
        )


def validate_byte_budget(
    bytes_replay: int,
    bytes_anchor: int,
    max_bytes: int = MAX_AUX_BYTES,
) -> dict[str, int]:
    """Enforce strict `bytes_replay + bytes_anchor <= max_bytes` auxiliary state cap."""

    validation.require(isinstance(bytes_replay, int) and bytes_replay >= 0, 'bytes_replay must be non-negative int')
    validation.require(isinstance(bytes_anchor, int) and bytes_anchor >= 0, 'bytes_anchor must be non-negative int')
    validation.positive(max_bytes, 'max_bytes')
    total = bytes_replay + bytes_anchor
    validation.require(
        total <= max_bytes,
        f'auxiliary byte budget overflow: replay={bytes_replay} + anchor={bytes_anchor} = {total} > {max_bytes}',
    )
    return {
        'bytes_replay': bytes_replay,
        'bytes_anchor': bytes_anchor,
        'bytes_total': total,
        'max_aux_bytes': max_bytes,
    }


def verify_w26_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')
    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)
    validation.require(len(set(checked)) == len(checked), f'duplicate seeds forbidden: {checked}')

    dev_set = set(DEV_SEEDS)
    held_set = set(HELD_OUT_SEEDS_W26)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} forbidden in dev mode')
        for s in checked:
            validation.require(s <= 7645, f'dev seed {s} must be <= 7645')
    else:
        for s in checked:
            validation.require(s >= MIN_HELD_OUT_SEED, f'held-out seed {s} must be > 7645')
        validation.require(
            checked == HELD_OUT_SEEDS_W26,
            f'held-out mode requires exact frozen seed cohort {HELD_OUT_SEEDS_W26}, got {checked}',
        )
    return checked


def acquire_held_out_marker(path: Path) -> Path:
    """Create a single-attempt exclusive `O_EXCL` marker file before held-out execution."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(path), flags)
    except FileExistsError as exc:
        raise validation.ValidationError(f'single-attempt held-out marker already exists: {path}') from exc
    os.close(fd)
    return path


def _peak_rss_bytes() -> int:
    """Return peak RSS in bytes on Linux/WSL (`ru_maxrss` is in KiB on Linux)."""

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


# Packed replay record encoding (uncompressed, exact raw byte accounting)

def encode_replay_record(example: WeightedExample) -> bytes:
    """Pack `(inputs, targets, weights)` into compact uncompressed bytes."""

    inputs, targets, weights = example
    validation.require(len(inputs) == len(targets) == len(weights), 'example length mismatch')
    n = len(inputs)
    validation.require(0 < n < 65535, 'sequence length out of uint16 range')

    seq = bytes(list(inputs) + [targets[-1]])
    max_w = max(weights)
    min_w = min(weights)
    if max_w > min_w + 1e-6:
        ans_pos = [i for i, w in enumerate(weights) if abs(w - max_w) <= 1e-6]
        n_ctx = n - len(ans_pos)
        ctx_w = min_w * n_ctx
    else:
        ans_pos = []
        ctx_w = max_w * n

    header = struct.pack('<HHf', n, len(ans_pos), float(ctx_w))
    pos_bytes = struct.pack(f'<{len(ans_pos)}H', *ans_pos) if ans_pos else b''
    return header + seq + pos_bytes


def decode_replay_record(blob: bytes) -> WeightedExample:
    n, n_ans, ctx_w = struct.unpack('<HHf', blob[:8])
    seq_end = 8 + n + 1
    seq = blob[8:seq_end]
    ans_pos = struct.unpack(f'<{n_ans}H', blob[seq_end:seq_end + 2 * n_ans]) if n_ans else ()
    return _weighted_example(seq, ans_pos, ctx_w)


def pack_replay_buffer(
    candidates: Sequence[tuple[float, WeightedExample]],
    *,
    max_bytes: int = MAX_AUX_BYTES,
    prioritize_by_score: bool = False,
    rng: random.Random | None = None,
) -> tuple[list[bytes], int]:
    """Pack candidate examples into an exact `<= max_bytes` list of serialized records."""

    if prioritize_by_score:
        if rng is not None:
            # Efraimidis-Spirakis weighted sampling without replacement (token-ID-agnostic)
            keyed = []
            for score, ex in candidates:
                w = max(0.5, min(2.0, float(score)))
                u = max(rng.random(), 1e-12)
                keyed.append((u ** (1.0 / w), ex))
            ordered = [ex for _, ex in sorted(keyed, key=lambda item: item[0], reverse=True)]
        else:
            ordered = [ex for _, ex in sorted(candidates, key=lambda item: item[0], reverse=True)]
    else:
        ordered = [ex for _, ex in candidates]
    records: list[bytes] = []
    used = 0
    for ex in ordered:
        rec = encode_replay_record(ex)
        if used + len(rec) <= max_bytes:
            records.append(rec)
            used += len(rec)
    validate_byte_budget(used, 0, max_bytes)
    return records, used


# Quantized int4 teacher anchor (0 B raw text/examples, <= 25,000 B total)

def quantize_model_int4(model: Model, max_bytes: int = MAX_AUX_BYTES) -> tuple[dict[str, tuple[bytes, bytes, tuple[int, ...], float, float]], int]:
    """Quantize trainable model weights to packed 4-bit nibbles + float32 scale/min."""

    flat = util.tree_flatten(model.trainable_parameters())
    packed: dict[str, tuple[bytes, bytes, tuple[int, ...], float, float]] = {}
    total_bytes = 0
    for name, arr in flat:
        mx.eval(arr)
        vals = [float(v) for v in arr.reshape((-1,)).tolist()]
        shape = tuple(int(s) for s in arr.shape)
        if not vals:
            continue
        vmin = min(vals)
        vmax = max(vals)
        scale = (vmax - vmin) / 15.0 if vmax > vmin else 1.0
        qvals = [max(0, min(15, int(round((v - vmin) / scale)))) for v in vals]
        # Pack two 4-bit nibbles per byte
        if len(qvals) % 2 == 1:
            qvals.append(0)
        nib_bytes = bytes((qvals[i] & 0x0F) | ((qvals[i + 1] & 0x0F) << 4) for i in range(0, len(qvals), 2))
        meta_bytes = struct.pack('<ff', float(scale), float(vmin))
        packed[name] = (nib_bytes, meta_bytes, shape, float(scale), float(vmin))
        total_bytes += len(nib_bytes) + len(meta_bytes)

    validate_byte_budget(0, total_bytes, max_bytes)
    return packed, total_bytes


def dequantize_model_int4(
    packed: dict[str, tuple[bytes, bytes, tuple[int, ...], float, float]],
) -> dict[str, mx.array]:
    """Restore flat parameter dictionary from packed 4-bit teacher state."""

    restored: dict[str, mx.array] = {}
    for name, (nib_bytes, _, shape, scale, vmin) in packed.items():
        n_elem = 1
        for d in shape:
            n_elem *= d
        vals: list[float] = []
        for b in nib_bytes:
            vals.append(vmin + (b & 0x0F) * scale)
            if len(vals) < n_elem:
                vals.append(vmin + ((b >> 4) & 0x0F) * scale)
        restored[name] = mx.array(vals[:n_elem], dtype=mx.float32).reshape(shape)
    return restored


# Top-K T0-logit prose anchor (strictly bounded byte ledger)

def build_topk_prose_anchor(
    model: Model,
    prose_examples: Sequence[WeightedExample],
    *,
    topk: int = 8,
    max_bytes: int = MAX_AUX_BYTES,
) -> tuple[list[dict[str, Any]], int]:
    """Capture frozen T0 top-K token IDs and log-probs for prose anchor sequences."""

    validation.positive(topk, 'topk')
    anchors: list[dict[str, Any]] = []
    total_bytes = 0
    for inputs, _, _ in prose_examples:
        seq_bytes = bytes(inputs)
        logits = forward_batched_logits(model, mx.array([list(inputs)], dtype=mx.int32))[0]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(log_probs)

        t_len = len(inputs)
        # Extract top-K indices and float16 log-probs per token
        top_ids = mx.argpartition(-log_probs, kth=topk - 1, axis=-1)[:, :topk]
        top_lp = mx.take_along_axis(log_probs, top_ids, axis=-1).astype(mx.float16)
        mx.eval(top_ids, top_lp)

        ids_list = [[int(x) for x in row] for row in top_ids.tolist()]
        lp_list = [[float(x) for x in row] for row in top_lp.tolist()]
        # Exact byte cost: 4B header + seq_bytes + t_len * topk * (2B uint16 id + 2B float16 lp)
        item_bytes = 4 + len(seq_bytes) + t_len * topk * 4
        if total_bytes + item_bytes > max_bytes:
            break
        anchors.append({
            'inputs': seq_bytes,
            'top_ids': ids_list,
            'top_lp': lp_list,
            'bytes': item_bytes,
        })
        total_bytes += item_bytes

    validate_byte_budget(0, total_bytes, max_bytes)
    return anchors, total_bytes


# Dataset extension with format_control stream (disjoint from eval)

def build_w26_seed_datasets(seed: int, hp: W26CLHyperparams) -> dict[str, Any]:
    i48_hp = hp.to_i48_hp()
    ds = build_seed_datasets(seed, i48_hp)

    # Fresh Phase-1-distribution stream for format_control (never overlaps eval_prose or Domain B)
    rng_fc = random.Random(seed * 100003 + 9)
    mult = max(1, int(hp.batch_mult))
    fc_batches: list[list[WeightedExample]] = []
    cl_domain_a = ds['cl_domain_a']
    for step_idx in range(hp.phase2_updates):
        batch: list[WeightedExample] = []
        for sub in range(mult):
            seq_a, ans_a = generate_assoc_train_mqar(
                rng_fc, hp.assoc_pairs, hp.assoc_filler_len, hp.assoc_train_queries,
            )
            batch.append(_weighted_example(seq_a, ans_a, hp.context_loss_weight))
            seq_m, ans_m = generate_multihop_train_mqar(
                rng_fc, hp.multihop_chains, hp.multihop_filler_len, hp.multihop_train_queries,
            )
            batch.append(_weighted_example(seq_m, ans_m, hp.context_loss_weight))
            prose_doc = generate_prose_doc(rng_fc, 'train', sentences=1)
            batch.append(_weighted_example(prose_doc, (), 1.0))
            fact_full, fact_prompt, _ = cl_domain_a[(step_idx * mult + sub) % len(cl_domain_a)]
            batch.append(_weighted_example(fact_full, [len(fact_prompt) - 1], hp.context_loss_weight))
        fc_batches.append(batch)

    ds['format_control_batches'] = fc_batches
    return ds


def _ce_loss_on_batch(model: Model, batch: Sequence[WeightedExample]) -> mx.array:
    in_ids, tgt_ids, weights, _ = _pad_batch(batch)
    bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
    b_idx = mx.arange(bsz, dtype=mx.int32)[:, None]
    t_idx = mx.arange(seq_len, dtype=mx.int32)[None, :]
    logits = forward_batched_logits(model, in_ids)
    lse = mx.logsumexp(logits, axis=-1)
    picked = logits[b_idx, t_idx, tgt_ids]
    nll = lse - picked
    return mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)


def _topk_anchor_kl_loss(model: Model, anchors: Sequence[dict[str, Any]]) -> mx.array:
    if not anchors:
        return mx.array(0.0)
    max_len = max(len(a['inputs']) for a in anchors)
    topk = len(anchors[0]['top_ids'][0])
    in_rows = []
    id_rows = []
    lp_rows = []
    mask_rows = []
    for a in anchors:
        seq = list(a['inputs'])
        pad = max_len - len(seq)
        in_rows.append(seq + [0] * pad)
        id_rows.append(a['top_ids'] + [[0] * topk] * pad)
        lp_rows.append(a['top_lp'] + [[0.0] * topk] * pad)
        mask_rows.append([1.0] * len(seq) + [0.0] * pad)

    in_arr = mx.array(in_rows, dtype=mx.int32)
    id_arr = mx.array(id_rows, dtype=mx.int32)
    t_lp = mx.array(lp_rows, dtype=mx.float32)
    mask = mx.array(mask_rows, dtype=mx.float32)

    logits = forward_batched_logits(model, in_arr)
    s_lp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    s_lp = mx.take_along_axis(s_lp_all, id_arr, axis=-1)

    t_probs = mx.exp(t_lp)
    t_probs = t_probs / mx.maximum(mx.sum(t_probs, axis=-1, keepdims=True), 1e-8)
    kl_per_tok = mx.sum(t_probs * (t_lp - s_lp), axis=-1)
    return mx.sum(kl_per_tok * mask) / mx.maximum(mx.sum(mask), 1e-8)


def _apply_step_with_loss(
    model: Model,
    loss_fn,
    *,
    grad_clip: float,
) -> float:
    params = model.trainable_parameters()
    loss, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    grads = _clip_grads(grads, grad_clip)
    model.optimizer.apply(model, grads)
    mx.eval(loss)
    return float(loss.item())


def _clone_tree(tree: Any) -> Any:
    return util.tree_map(lambda x: mx.array(x), tree)


def run_arch_cl_suite(
    arch: str,
    config: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: W26CLHyperparams,
) -> list[dict[str, Any]]:
    """Run Phase 1 once for `(arch, seed)`, then branch into all 6 matched-update CL strategies."""

    model = build_stack_model(config, model_seed=seed)
    param_count = model.count()

    # Phase 1 training + online token-ID-agnostic salience scoring
    p1_tokens = 0
    p1_losses: list[float] = []
    salience_candidates: list[tuple[float, WeightedExample]] = []
    uniform_candidates: list[tuple[float, WeightedExample]] = []
    prose_candidates: list[WeightedExample] = []
    ema_loss: float | None = None

    t_p1 = time.perf_counter()
    for step_idx, batch in enumerate(datasets['phase1_batches']):
        in_ids, tgt_ids, weights, n_tok = _pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        b_idx = mx.arange(bsz, dtype=mx.int32)[:, None]
        t_idx = mx.arange(seq_len, dtype=mx.int32)[None, :]
        params = model.trainable_parameters()

        def p1_loss_fn(current_params):
            model.update(current_params)
            logits = forward_batched_logits(model, in_ids)
            lse = mx.logsumexp(logits, axis=-1)
            picked = logits[b_idx, t_idx, tgt_ids]
            nll = lse - picked
            per_ex = mx.sum(nll * weights, axis=-1) / mx.maximum(mx.sum(weights, axis=-1), 1e-8)
            total = mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)
            return total, per_ex

        (loss_val_arr, per_ex_arr), grads = mx.value_and_grad(p1_loss_fn)(params)
        model.update(params)
        grads = _clip_grads(grads, hp.grad_clip)
        model.optimizer.apply(model, grads)
        mx.eval(loss_val_arr, per_ex_arr)

        loss_val = float(loss_val_arr.item())
        p1_losses.append(loss_val)
        p1_tokens += n_tok

        ema_loss = loss_val if ema_loss is None else (0.9 * ema_loss + 0.1 * loss_val)
        per_ex_scores = [float(v) for v in per_ex_arr.tolist()]
        for ex, ex_loss in zip(batch, per_ex_scores):
            # Token-ID-agnostic salience: relative surprise normalized by running EMA loss
            sal_score = ex_loss / max(ema_loss, 1e-4)
            salience_candidates.append((sal_score, ex))
            uniform_candidates.append((float(step_idx), ex))
            # Prose examples have uniform weights (min(w) == max(w))
            if abs(max(ex[2]) - min(ex[2])) <= 1e-6:
                prose_candidates.append(ex)

    p1_train_sec = max(time.perf_counter() - t_p1, 1e-9)

    # Phase 1 frozen evaluation (shared T0 baseline across all 6 strategies)
    p1_assoc = evaluate_assoc_probes(model, datasets['eval_assoc'])
    p1_multihop = evaluate_multihop_probes(model, datasets['eval_multihop'])
    p1_cl_prior = evaluate_cl_facts(model, datasets['cl_domain_a'])
    t_bpb1 = time.perf_counter()
    p1_prose = benchmark.bpb_score(model, datasets['eval_prose'])
    p1_bpb_sec = max(time.perf_counter() - t_bpb1, 1e-9)

    p1_live_choice = 0.5 * (p1_assoc['choice_acc'] + p1_multihop['choice_acc'])
    p1_live_exact = 0.5 * (p1_assoc['exact_acc'] + p1_multihop['exact_acc'])

    # Snapshot T0 trainable parameters & optimizer state
    t0_params = _clone_tree(model.trainable_parameters())
    t0_opt_state = _clone_tree(model.optimizer.opt.state)

    # Pre-build bounded auxiliary states from T0
    rng_buf = random.Random(seed * 100003 + 17)
    shuffled_uniform = list(uniform_candidates)
    rng_buf.shuffle(shuffled_uniform)
    ce_records, ce_bytes = pack_replay_buffer(shuffled_uniform, max_bytes=hp.max_aux_bytes, prioritize_by_score=False)

    sal_records, sal_bytes = pack_replay_buffer(
        salience_candidates, max_bytes=hp.max_aux_bytes, prioritize_by_score=True, rng=rng_buf,
    )

    # Top-K prose anchor + remaining budget for salience micro-replay
    selected_prose = prose_candidates[-hp.anchor_prose_docs:]
    anchor_items, anchor_bytes = build_topk_prose_anchor(
        model, selected_prose, topk=hp.anchor_topk, max_bytes=hp.max_aux_bytes,
    )
    rem_budget = hp.max_aux_bytes - anchor_bytes
    hybrid_sal_records, hybrid_sal_bytes = pack_replay_buffer(
        salience_candidates, max_bytes=rem_budget, prioritize_by_score=True, rng=rng_buf,
    )

    # Int4 quantized T0 teacher for buffer-free selective rolling LwF
    teacher_int4, lwf_anchor_bytes = quantize_model_int4(model, max_bytes=hp.max_aux_bytes)
    teacher_flat = dequantize_model_int4(teacher_int4)
    teacher_model = build_stack_model(config, model_seed=seed)
    teacher_model.update(util.tree_unflatten(list(teacher_flat.items())))

    results: list[dict[str, Any]] = []
    orig_lr_cfg = tuple(model.config['lr'])
    base_lr = float(orig_lr_cfg[2])
    p2_lr = base_lr * hp.p2_lr_scale

    for strat_idx, strategy in enumerate(CL_STRATEGIES):
        # Restore exact T0 state and reset compiled optimizer handle
        model.update(_clone_tree(t0_params))
        model.config['lr'] = (orig_lr_cfg[0], orig_lr_cfg[1], p2_lr)
        model.optimizer.compiled = None
        model.optimizer.opt.state = _clone_tree(t0_opt_state)
        model.optimizer.opt.learning_rate = p2_lr

        rng_strat = random.Random(seed * 100003 + 100 + strat_idx)

        if strategy == 'online_zero_replay':
            ledger = validate_byte_budget(0, 0, hp.max_aux_bytes)
        elif strategy == 'format_control':
            ledger = validate_byte_budget(0, 0, hp.max_aux_bytes)
        elif strategy == 'ce_replay_25kb':
            ledger = validate_byte_budget(ce_bytes, 0, hp.max_aux_bytes)
        elif strategy == 'salience_micro_replay_25kb':
            ledger = validate_byte_budget(sal_bytes, 0, hp.max_aux_bytes)
        elif strategy == 'selective_rolling_lwf':
            ledger = validate_byte_budget(0, lwf_anchor_bytes, hp.max_aux_bytes)
        elif strategy == 'salience_kl_anchor_25kb':
            ledger = validate_byte_budget(hybrid_sal_bytes, anchor_bytes, hp.max_aux_bytes)
        else:
            raise validation.ValidationError(f'unknown CL strategy {strategy!r}')

        p2_batches = datasets['format_control_batches'] if strategy == 'format_control' else datasets['phase2_batches']
        p2_tokens = 0
        p2_losses: list[float] = []
        t_p2 = time.perf_counter()

        for batch in p2_batches:
            p2_tokens += sum(len(ex[0]) for ex in batch)

            if strategy in ('online_zero_replay', 'format_control'):
                def loss_fn(current_params):
                    model.update(current_params)
                    return _ce_loss_on_batch(model, batch)

            elif strategy in ('ce_replay_25kb', 'salience_micro_replay_25kb'):
                pool = ce_records if strategy == 'ce_replay_25kb' else sal_records
                k_rep = min(hp.replay_batch_size, len(pool))
                rep_batch = [decode_replay_record(rec) for rec in rng_strat.sample(pool, k_rep)]

                def loss_fn(current_params):
                    model.update(current_params)
                    return _ce_loss_on_batch(model, batch) + hp.replay_weight * _ce_loss_on_batch(model, rep_batch)

            elif strategy == 'selective_rolling_lwf':
                in_ids, tgt_ids, weights, _ = _pad_batch(batch)
                bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
                b_idx = mx.arange(bsz, dtype=mx.int32)[:, None]
                t_idx = mx.arange(seq_len, dtype=mx.int32)[None, :]
                t_logits = mx.stop_gradient(forward_batched_logits(teacher_model, in_ids))
                inv_temp = 1.0 / hp.lwf_temp
                t_probs = mx.softmax(t_logits * inv_temp, axis=-1)
                t_lp = mx.log(mx.maximum(t_probs, 1e-8))
                # Conflict mask: downweight KL on supervised Domain-B answer positions (weights > 0.1)
                non_conflict = (weights <= 0.1).astype(mx.float32) * (weights > 0.0).astype(mx.float32)

                def loss_fn(current_params):
                    model.update(current_params)
                    s_logits = forward_batched_logits(model, in_ids)
                    lse = mx.logsumexp(s_logits, axis=-1)
                    nll = lse - s_logits[b_idx, t_idx, tgt_ids]
                    ce = mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)

                    s_scaled = s_logits * inv_temp
                    s_lp = s_scaled - mx.logsumexp(s_scaled, axis=-1, keepdims=True)
                    kl = mx.sum(t_probs * (t_lp - s_lp), axis=-1) * (hp.lwf_temp * hp.lwf_temp)
                    kl_masked = mx.sum(kl * non_conflict) / mx.maximum(mx.sum(non_conflict), 1e-8)
                    return ce + hp.lwf_weight * kl_masked

            elif strategy == 'salience_kl_anchor_25kb':
                k_rep = min(hp.replay_batch_size, len(hybrid_sal_records))
                rep_batch = [decode_replay_record(rec) for rec in rng_strat.sample(hybrid_sal_records, k_rep)]

                def loss_fn(current_params):
                    model.update(current_params)
                    ce_cur = _ce_loss_on_batch(model, batch)
                    ce_rep = _ce_loss_on_batch(model, rep_batch) if rep_batch else mx.array(0.0)
                    kl_anc = _topk_anchor_kl_loss(model, anchor_items)
                    return ce_cur + hp.replay_weight * ce_rep + hp.anchor_kl_weight * kl_anc

            loss_val = _apply_step_with_loss(model, loss_fn, grad_clip=hp.grad_clip)
            p2_losses.append(loss_val)

        p2_train_sec = max(time.perf_counter() - t_p2, 1e-9)

        # Post-Phase-2 frozen evaluation
        p2_cl_prior = evaluate_cl_facts(model, datasets['cl_domain_a'])
        p2_cl_new = evaluate_cl_facts(model, datasets['cl_domain_b'])
        p2_assoc = evaluate_assoc_probes(model, datasets['eval_assoc'])
        p2_multihop = evaluate_multihop_probes(model, datasets['eval_multihop'])
        t_bpb2 = time.perf_counter()
        p2_prose = benchmark.bpb_score(model, datasets['eval_prose'])
        p2_bpb_sec = max(time.perf_counter() - t_bpb2, 1e-9)

        p2_live_choice = 0.5 * (p2_assoc['choice_acc'] + p2_multihop['choice_acc'])
        p2_live_exact = 0.5 * (p2_assoc['exact_acc'] + p2_multihop['exact_acc'])

        total_train_tokens = p1_tokens + p2_tokens
        total_train_sec = p1_train_sec + p2_train_sec
        total_updates = len(datasets['phase1_batches']) + len(p2_batches)

        arm_name = f'{arch}::{strategy}'
        results.append({
            'arm': arm_name,
            'arch': arch,
            'strategy': strategy,
            'seed': seed,
            'dim': config['dim'],
            'block_stack': list(config['block_stack']),
            'param_count': param_count,
            'opt_step': int(model.optimizer.opt.state['step'].item()),
            'train_tokens_p1': p1_tokens,
            'train_tokens_p2': p2_tokens,
            'train_tokens_total': total_train_tokens,
            'train_updates_p1': len(datasets['phase1_batches']),
            'train_updates_p2': len(p2_batches),
            'train_updates_total': total_updates,
            'byte_ledger': ledger,
            'peak_rss_bytes': _peak_rss_bytes(),
            'p1_final_loss': p1_losses[-1],
            'p2_final_loss': p2_losses[-1],
            'metrics': {
                'p1_live_recall_choice': p1_live_choice,
                'p1_live_recall_exact': p1_live_exact,
                'p1_prose_bpb': float(p1_prose['full']['bpb']),
                'p1_cl_prior_choice': p1_cl_prior['choice_acc'],
                'p2_cl_prior_choice': p2_cl_prior['choice_acc'],
                'p2_cl_prior_exact': p2_cl_prior['exact_acc'],
                'p2_cl_new_choice': p2_cl_new['choice_acc'],
                'p2_cl_new_exact': p2_cl_new['exact_acc'],
                'cl_forgetting_choice': p1_cl_prior['choice_acc'] - p2_cl_prior['choice_acc'],
                'p2_live_recall_choice': p2_live_choice,
                'p2_live_recall_exact': p2_live_exact,
                'p2_assoc_choice': p2_assoc['choice_acc'],
                'p2_multihop_hop1': p2_multihop['hop1_acc'],
                'p2_multihop_choice': p2_multihop['choice_acc'],
                'p2_prose_bpb': float(p2_prose['full']['bpb']),
                'prose_bpb_drift': float(p2_prose['full']['bpb']) - float(p1_prose['full']['bpb']),
                'train_tokens_per_sec': total_train_tokens / total_train_sec,
                'p2_train_tokens_per_sec': p2_tokens / p2_train_sec,
                'train_sec': total_train_sec,
                'p2_train_sec': p2_train_sec,
                'p2_bpb_sec': p2_bpb_sec,
                'bytes_total': float(ledger['bytes_total']),
                'peak_rss_mb': _peak_rss_bytes() / (1024.0 * 1024.0),
            },
        })

    return results


def summarize_w26_benchmark(runs: Sequence[dict[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    arm_names = [f'{arch}::{strat}' for arch in CL_ARCHS for strat in CL_STRATEGIES]
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arm_names}
    for row in runs:
        by_arm[row['arm']][row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'arch': ordered[0]['arch'],
            'strategy': ordered[0]['strategy'],
            'dim': ordered[0]['dim'],
            'param_count': ordered[0]['param_count'],
            'byte_ledger': ordered[0]['byte_ledger'],
            'metrics': {},
        }
        for name in metric_names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    comparisons = (
        ('tmt0x3+swa::salience_kl_anchor_25kb', 'tmt0x3+swa::online_zero_replay'),
        ('tmt0x3+swa::salience_micro_replay_25kb', 'tmt0x3+swa::online_zero_replay'),
        ('tmt0x3+swa::ce_replay_25kb', 'tmt0x3+swa::online_zero_replay'),
        ('tmt0x3+swa::selective_rolling_lwf', 'tmt0x3+swa::online_zero_replay'),
        ('tmt0x3+swa::salience_kl_anchor_25kb', 'tmt0x3+swa::ce_replay_25kb'),
        ('tmt0x3+swa::salience_micro_replay_25kb', 'tmt0x3+swa::ce_replay_25kb'),
        ('tmt0x3+swa::salience_kl_anchor_25kb', 'tmt0::salience_kl_anchor_25kb'),
        ('tmt0x3+swa::salience_micro_replay_25kb', 'tmt0::salience_micro_replay_25kb'),
    )
    key_metrics = (
        'p2_cl_prior_choice',
        'p2_cl_new_choice',
        'p2_live_recall_choice',
        'p2_prose_bpb',
    )

    paired: dict[str, list[dict[str, Any]]] = {}
    if len(seeds) >= 2:
        for metric in key_metrics:
            family = []
            for arm_a, arm_b in comparisons:
                vals_a = [by_arm[arm_a][s]['metrics'][metric] for s in seeds]
                vals_b = [by_arm[arm_b][s]['metrics'][metric] for s in seeds]
                summary = paired_t_summary(vals_a, vals_b)
                summary['comparison'] = f'{arm_a} - {arm_b}'
                summary['arm_a'] = arm_a
                summary['arm_b'] = arm_b
                summary['metric'] = metric
                family.append(summary)
            paired[metric] = holm_bonferroni(family)

    param_counts = {arch: arm_summaries[f'{arch}::online_zero_replay']['param_count'] for arch in CL_ARCHS}
    min_p, max_p = min(param_counts.values()), max(param_counts.values())
    return {
        'seeds': list(seeds),
        'param_counts': param_counts,
        'param_spread': (max_p - min_p) / float(min_p),
        'arms': arm_summaries,
        'paired_holm': paired,
    }


def _run_w26_seed_worker(args: tuple[int, dict[str, dict[str, Any]], W26CLHyperparams]) -> list[dict[str, Any]]:
    seed, configs, hp = args
    datasets = build_w26_seed_datasets(seed, hp)
    seed_rows: list[dict[str, Any]] = []
    for arch in CL_ARCHS:
        arch_rows = run_arch_cl_suite(arch, configs[arch], seed, datasets, hp)
        seed_rows.extend(arch_rows)
        for row in arch_rows:
            m = row['metrics']
            print(
                f"[seed={seed} {row['arm']:36s}] A={m['p2_cl_prior_choice']*100:5.1f}% "
                f"B={m['p2_cl_new_choice']*100:5.1f}% rec={m['p2_live_recall_choice']*100:5.1f}% "
                f"bpb2={m['p2_prose_bpb']:.3f} bytes={row['byte_ledger']['bytes_total']:5d}B",
                flush=True,
            )
    return seed_rows


def run_w26_cl_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W26CLHyperparams = W26CLHyperparams(),
    marker_path: Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    checked_seeds = verify_w26_seed_split(seeds, mode)
    validation.positive(workers, 'workers')
    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(not dest.exists(), f'single-attempt held-out guard: {dest} already exists')
        if marker_path is not None:
            acquire_held_out_marker(marker_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_updates = hp.phase1_updates + hp.phase2_updates
    lr_lower = max(1, int(total_updates * 0.70))
    lr_upper = max(lr_lower + 1, total_updates)
    configs = build_matched_stack_configs(
        base_dim=hp.base_dim,
        spread=hp.spread,
        loss='ceonly',
        lr=(lr_lower, lr_upper, hp.lr),
        swa_window=hp.swa_window,
        swa_heads=hp.swa_heads,
        swa_head_dim=hp.swa_head_dim,
        max_spread=hp.max_param_spread,
    )

    runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    jobs = [(seed, configs, hp) for seed in checked_seeds]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_w26_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
            for seed_rows in pool.map(_run_w26_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_w26_benchmark(runs, checked_seeds)
    payload = {
        'wave': 26,
        'mode': mode,
        'seeds': list(checked_seeds),
        'hyperparams': asdict(hp),
        'wall_sec': time.perf_counter() - t_start,
        'summary': summary,
        'runs': runs,
    }
    checkpoint.write_json(dest, payload, exclusive=(mode == 'held_out'))
    return payload


def sha256_lf_file(path: Path) -> str:
    """Compute LF-normalized SHA-256 digest of a file."""

    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(raw).hexdigest()
