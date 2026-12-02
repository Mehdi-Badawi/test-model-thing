"""Wave 26B: four-domain eviction-pressure continual learning on ``tmt0x3+swa``.

Sequential domains D1 -> D2 -> D3 -> D4 (16 facts each, 64 total) under exact
serialized ledgers capped at 4,000 B, 10,000 B, and 25,000 B.

Replay record bytes match Wave 26 code, not the off-by-one doc formula::

    len(rec) = 8 + len(seq) + 2 * n_ans

``seq`` is the input tokens plus the final target byte (the original example
bytes). The 8-byte header is ``<HHf``: ``uint16`` length, ``uint16`` answer
count, ``float32`` context weight.

Anchor docs store top-K ids as ``uint16`` and log-probs as ``float32``::

    len(blob) = 4 + len(seq) + n_pos * topk * 6

Dev-only calibration (never the held-out seeds) picks
``p2_lr_scale``, ``p3_lr_scale``, ``p4_lr_scale``, ``anchor_kl_weight``, and
``anchor_fraction`` by maximizing ``tmt0x3+swa::salience_kl_anchor_10kb`` mean
prior retention ``mean(D1, D2, D3)`` after D4, subject to D4 acquisition
``>= 0.90`` when any grid point meets it. Ties break toward lower Phase-4 prose
BPB, then higher ``uniform_ce_replay_4kb`` prior retention.
"""

from __future__ import annotations

import math
import os
import random
import re
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.hybrid import build_matched_stack_configs, build_stack_model
from tmt.model.model import Model
from tmt.runtime.hybrid_swa_cl import (
    _ce_loss_on_batch,
    _clone_tree,
    _peak_rss_bytes,
    _topk_anchor_kl_loss,
    acquire_held_out_marker,
    decode_replay_record,
    encode_replay_record,
    validate_byte_budget,
)
from tmt.runtime.i48_benchmark import (
    DEV_SEEDS,
    _clip_grads,
    _pad_batch,
    _weighted_example,
    build_cl_domain,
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

BYTE_CAPS: tuple[int, ...] = (4_000, 10_000, 25_000)
DOMAIN_PREFIXES: tuple[str, ...] = ('fa', 'fb', 'fc', 'fd')
N_DOMAINS: int = 4
HELD_OUT_SEEDS_W26B: tuple[int, ...] = (26301, 26312, 26323, 26334, 26345)
MIN_HELD_OUT_SEED: int = 7646
REPLAY_KINDS: tuple[str, ...] = (
    'uniform_ce_replay',
    'salience_micro_replay',
    'salience_kl_anchor',
)
ZERO_STRATEGIES: tuple[str, ...] = ('online_zero_replay', 'format_control')

_FACT_RE = re.compile(rb'fact:([a-z]{2}\d{2})=')

WeightedExample = tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]


def _kb_label(cap: int) -> str:
    validation.require(cap in BYTE_CAPS, f'unsupported cap {cap}')
    return f'{cap // 1000}kb'


def strategy_name(kind: str, cap: int | None = None) -> str:
    if kind in ZERO_STRATEGIES:
        validation.require(cap is None, f'{kind} does not take a byte cap')
        return kind
    validation.require(kind in REPLAY_KINDS, f'unknown strategy kind {kind!r}')
    validation.require(cap in BYTE_CAPS, f'unsupported cap {cap}')
    return f'{kind}_{_kb_label(cap)}'


def iter_frozen_arms() -> tuple[tuple[str, str], ...]:
    """Return ``(arch, strategy)`` in table order. Twelve arms."""

    swa = 'tmt0x3+swa'
    arms: list[tuple[str, str]] = [
        (swa, 'online_zero_replay'),
        (swa, 'format_control'),
    ]
    for cap in BYTE_CAPS:
        for kind in REPLAY_KINDS:
            arms.append((swa, strategy_name(kind, cap)))
    arms.append(('tmt0', strategy_name('salience_kl_anchor', 10_000)))
    return tuple(arms)


FROZEN_ARMS: tuple[tuple[str, str], ...] = iter_frozen_arms()


def strategy_kind(strategy: str) -> str:
    if strategy in ZERO_STRATEGIES:
        return strategy
    for kind in REPLAY_KINDS:
        prefix = kind + '_'
        if strategy.startswith(prefix) and strategy.endswith('kb'):
            return kind
    raise validation.ValidationError(f'unknown CL strategy {strategy!r}')


def strategy_cap(strategy: str) -> int:
    if strategy in ZERO_STRATEGIES:
        return 0
    kb_token = strategy.rsplit('_', 1)[-1]
    validation.require(kb_token.endswith('kb'), f'bad cap label in {strategy!r}')
    cap = int(kb_token[:-2]) * 1000
    validation.require(cap in BYTE_CAPS, f'strategy {strategy!r} cap {cap} is not frozen')
    return cap


def replay_record_nbytes(n_seq: int, n_ans: int) -> int:
    """Exact replay ledger size: ``8 + len(seq) + 2 * n_ans``."""

    validation.require(isinstance(n_seq, int) and n_seq > 0, 'len(seq) must be a positive int')
    validation.require(isinstance(n_ans, int) and n_ans >= 0, 'n_ans must be a non-negative int')
    return 8 + n_seq + 2 * n_ans


def anchor_record_nbytes(n_seq: int, n_pos: int, topk: int) -> int:
    """Exact float32 top-K anchor size: ``4 + len(seq) + n_pos * topk * 6``."""

    validation.require(isinstance(n_seq, int) and n_seq > 0, 'len(seq) must be a positive int')
    validation.require(isinstance(n_pos, int) and n_pos > 0, 'n_pos must be a positive int')
    validation.positive(topk, 'topk')
    return 4 + n_seq + n_pos * topk * 6


def anchor_doc_fits(*, index: int, nbytes: int, used: int, soft_limit: int, cap: int) -> bool:
    """Keep the first doc when it fits in ``cap``; later docs must fit in ``soft_limit``."""

    if nbytes <= 0 or used + nbytes > cap:
        return False
    if index == 0:
        return True
    return used + nbytes <= soft_limit


def encode_anchor_record(
    inputs: bytes,
    top_ids: Sequence[Sequence[int]],
    top_lp: Sequence[Sequence[float]],
) -> bytes:
    """Pack one prose anchor. Log-probs are stored as exact ``float32``."""

    validation.instance(inputs, (bytes, bytearray), 'anchor inputs')
    n_pos = len(inputs)
    validation.require(0 < n_pos < 65535, 'anchor sequence length out of uint16 range')
    validation.require(len(top_ids) == n_pos and len(top_lp) == n_pos, 'anchor row count mismatch')
    topk = len(top_ids[0])
    validation.positive(topk, 'topk')
    parts = [struct.pack('<HH', n_pos, topk), bytes(inputs)]
    for row_ids, row_lp in zip(top_ids, top_lp):
        validation.require(len(row_ids) == topk and len(row_lp) == topk, 'anchor topk mismatch')
        for tok_id, lp in zip(row_ids, row_lp):
            parts.append(struct.pack('<Hf', int(tok_id), float(lp)))
    blob = b''.join(parts)
    validation.require(
        len(blob) == anchor_record_nbytes(n_pos, n_pos, topk),
        'anchor byte formula drifted from len(blob)',
    )
    return blob


def decode_anchor_record(blob: bytes) -> dict[str, Any]:
    """Unpack a float32 anchor record. Log-probs round-trip through ``<f``."""

    validation.require(len(blob) >= 4, 'anchor blob too short')
    n_pos, topk = struct.unpack('<HH', blob[:4])
    validation.require(len(blob) == anchor_record_nbytes(n_pos, n_pos, topk), 'anchor blob length mismatch')
    seq = blob[4:4 + n_pos]
    offset = 4 + n_pos
    top_ids: list[list[int]] = []
    top_lp: list[list[float]] = []
    for _ in range(n_pos):
        ids: list[int] = []
        lps: list[float] = []
        for _k in range(topk):
            tok_id, lp = struct.unpack('<Hf', blob[offset:offset + 6])
            offset += 6
            ids.append(int(tok_id))
            lps.append(float(lp))
        top_ids.append(ids)
        top_lp.append(lps)
    return {
        'inputs': seq,
        'top_ids': top_ids,
        'top_lp': top_lp,
        'bytes': len(blob),
    }


def float32_roundtrip(value: float) -> float:
    """Return the exact ``float32`` value a ledger would store."""

    return struct.unpack('<f', struct.pack('<f', float(value)))[0]


def select_replay_records(
    candidates: Sequence[tuple[float, WeightedExample]],
    *,
    max_bytes: int,
    mode: Literal['uniform', 'salience'],
    rng: random.Random,
) -> tuple[list[bytes], int, list[tuple[float, WeightedExample]]]:
    """Pack ``candidates`` into an exact ``<= max_bytes`` ledger.

    Uniform mode shuffles then fills. Salience mode is Efraimidis-Spirakis
    weighted sampling without replacement, with surprise weights clamped to
    ``[0.5, 2.0]`` (token-ID agnostic). Records that do not fit are evicted.
    """

    validation.require(mode in ('uniform', 'salience'), f'unknown packing mode {mode!r}')
    if max_bytes <= 0 or not candidates:
        return [], 0, []
    validation.positive(max_bytes, 'max_bytes')

    if mode == 'uniform':
        ordered = list(candidates)
        rng.shuffle(ordered)
    else:
        keyed: list[tuple[float, float, WeightedExample]] = []
        for score, example in candidates:
            weight = max(0.5, min(2.0, float(score)))
            draw = max(rng.random(), 1e-12)
            keyed.append((draw ** (1.0 / weight), float(score), example))
        keyed.sort(key=lambda item: item[0], reverse=True)
        ordered = [(score, example) for _key, score, example in keyed]

    records: list[bytes] = []
    kept: list[tuple[float, WeightedExample]] = []
    used = 0
    for score, example in ordered:
        rec = encode_replay_record(example)
        if used + len(rec) <= max_bytes:
            records.append(rec)
            kept.append((float(score), decode_replay_record(rec)))
            used += len(rec)
    validate_byte_budget(used, 0, max_bytes)
    return records, used, kept


def fact_ids_in_records(records: Sequence[bytes]) -> dict[str, int]:
    """Count replay records whose serialized text contains ``fact:<id>=``."""

    counts: dict[str, int] = {}
    for rec in records:
        example = decode_replay_record(rec)
        full = bytes(list(example[0]) + [example[1][-1]])
        for match in _FACT_RE.finditer(full):
            key = match.group(1).decode('ascii')
            counts[key] = counts.get(key, 0) + 1
    return counts


def _enforce_host_tmpdir() -> None:
    os.environ['TMPDIR'] = '/var/tmp'
    os.environ.setdefault('MLX_CPU_CACHE_DIR', '/var/tmp/tmt-mlx-cache')


@dataclass(frozen=True)
class W26BHyperparams:
    base_dim: int = 56
    spread: int = 16
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    lr: float = 5e-3
    phase1_updates: int = 260
    phase2_updates: int = 60
    phase3_updates: int = 60
    phase4_updates: int = 60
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
    # Frozen from the dev grid on seeds (11, 22, 33). Point B won on
    # salience_kl_anchor_10kb mean prior retention with D4 acquisition >= 0.90.
    p2_lr_scale: float = 0.5
    p3_lr_scale: float = 0.5
    p4_lr_scale: float = 0.5
    replay_weight: float = 1.0
    replay_batch_size: int = 12
    anchor_kl_weight: float = 0.25
    anchor_topk: int = 8
    anchor_fraction: float = 0.25
    anchor_prose_docs: int = 8

    def phase_updates(self) -> tuple[int, int, int, int]:
        return (
            self.phase1_updates,
            self.phase2_updates,
            self.phase3_updates,
            self.phase4_updates,
        )

    def total_updates(self) -> int:
        return sum(self.phase_updates())


@dataclass(frozen=True)
class DevCandidate:
    name: str
    prior_mean: float
    d4_acq: float
    prose_bpb: float
    uniform4_prior: float


def validate_w26b_hyperparams(hp: W26BHyperparams) -> W26BHyperparams:
    validation.positive(hp.phase1_updates, 'phase1_updates')
    validation.positive(hp.phase2_updates, 'phase2_updates')
    validation.positive(hp.phase3_updates, 'phase3_updates')
    validation.positive(hp.phase4_updates, 'phase4_updates')
    validation.positive(hp.batch_mult, 'batch_mult')
    validation.positive(hp.replay_batch_size, 'replay_batch_size')
    validation.positive(hp.anchor_topk, 'anchor_topk')
    validation.positive(hp.anchor_prose_docs, 'anchor_prose_docs')
    validation.positive(hp.cl_domain_size, 'cl_domain_size')
    validation.require(hp.cl_domain_size % 4 == 0, 'cl_domain_size must be divisible by 4')
    validation.require(hp.p2_lr_scale > 0.0, 'p2_lr_scale must be positive')
    validation.require(hp.p3_lr_scale > 0.0, 'p3_lr_scale must be positive')
    validation.require(hp.p4_lr_scale > 0.0, 'p4_lr_scale must be positive')
    validation.require(hp.replay_weight >= 0.0, 'replay_weight must be non-negative')
    validation.require(hp.anchor_kl_weight >= 0.0, 'anchor_kl_weight must be non-negative')
    validation.require(0.0 < hp.anchor_fraction <= 1.0, 'anchor_fraction must be in (0, 1]')
    return hp


def verify_w26b_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')
    checked = tuple(int(s) for s in seeds)
    for seed in checked:
        validation.seed(seed)
    validation.require(len(set(checked)) == len(checked), f'duplicate seeds forbidden: {checked}')

    dev_set = set(DEV_SEEDS)
    held_set = set(HELD_OUT_SEEDS_W26B)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} forbidden in dev mode')
        for seed in checked:
            validation.require(seed <= 7645, f'dev seed {seed} must be <= 7645')
    else:
        for seed in checked:
            validation.require(seed >= MIN_HELD_OUT_SEED, f'held-out seed {seed} must be > 7645')
        validation.require(
            checked == HELD_OUT_SEEDS_W26B,
            f'held-out mode requires exact frozen seed cohort {HELD_OUT_SEEDS_W26B}, got {checked}',
        )
    return checked


def select_dev_config(
    candidates: Sequence[DevCandidate],
    *,
    min_d4: float = 0.90,
) -> dict[str, Any]:
    """Pick the dev grid point. Held-out seeds must never enter this function's inputs."""

    validation.require(len(candidates) > 0, 'dev calibration candidates are empty')
    validation.require(0.0 < min_d4 <= 1.0, 'min_d4 out of range')
    eligible = [row for row in candidates if row.d4_acq >= min_d4]
    constraint_met = bool(eligible)
    pool = eligible if constraint_met else list(candidates)
    ranking = sorted(
        pool,
        key=lambda row: (row.prior_mean, -row.prose_bpb, row.uniform4_prior, row.name),
        reverse=True,
    )
    best = ranking[0]
    return {
        'selected': best.name,
        'constraint_met': constraint_met,
        'min_d4': min_d4,
        'selected_prior_mean': best.prior_mean,
        'selected_d4_acq': best.d4_acq,
        'selected_prose_bpb': best.prose_bpb,
        'selected_uniform4_prior': best.uniform4_prior,
        'ranking': [row.name for row in ranking],
    }


def _phase_scale(hp: W26BHyperparams, phase: int) -> float:
    return {2: hp.p2_lr_scale, 3: hp.p3_lr_scale, 4: hp.p4_lr_scale}[phase]


def _set_phase_lr(model: Model, orig_lr_cfg: tuple, scaled_base: float) -> None:
    """Scale the schedule base. The optimizer re-reads ``config['lr']`` every step."""

    model.config['lr'] = (orig_lr_cfg[0], orig_lr_cfg[1], float(scaled_base))
    model.optimizer.compiled = None
    model.optimizer.opt.learning_rate = float(scaled_base)


def _is_prose_example(example: WeightedExample) -> bool:
    weights = example[2]
    return abs(max(weights) - min(weights)) <= 1e-6


def _acquisition_batches(
    rng: random.Random,
    n_updates: int,
    domain: Sequence[tuple[bytes, bytes, str]],
    hp: W26BHyperparams,
) -> list[list[WeightedExample]]:
    mult = max(1, int(hp.batch_mult))
    batches: list[list[WeightedExample]] = []
    for step_idx in range(n_updates):
        batch: list[WeightedExample] = []
        for sub in range(mult):
            seq_a, ans_a = generate_assoc_train_mqar(
                rng, hp.assoc_pairs, hp.assoc_filler_len, hp.assoc_train_queries,
            )
            batch.append(_weighted_example(seq_a, ans_a, hp.context_loss_weight))
            seq_m, ans_m = generate_multihop_train_mqar(
                rng, hp.multihop_chains, hp.multihop_filler_len, hp.multihop_train_queries,
            )
            batch.append(_weighted_example(seq_m, ans_m, hp.context_loss_weight))
            prose_doc = generate_prose_doc(rng, 'train', sentences=1)
            batch.append(_weighted_example(prose_doc, (), 1.0))
            fact_full, fact_prompt, _ = domain[(step_idx * mult + sub) % len(domain)]
            batch.append(_weighted_example(fact_full, [len(fact_prompt) - 1], hp.context_loss_weight))
        batches.append(batch)
    return batches


def _shift_batches(
    rng: random.Random,
    n_updates: int,
    domain: Sequence[tuple[bytes, bytes, str]],
    hp: W26BHyperparams,
) -> list[list[WeightedExample]]:
    mult = max(1, int(hp.batch_mult))
    batches: list[list[WeightedExample]] = []
    for step_idx in range(n_updates):
        batch: list[WeightedExample] = []
        for sub in range(2 * mult):
            fact_full, fact_prompt, _ = domain[(step_idx * 2 * mult + sub) % len(domain)]
            batch.append(_weighted_example(fact_full, [len(fact_prompt) - 1], hp.context_loss_weight))
        for _ in range(2 * mult):
            shift_doc = generate_prose_doc(rng, 'shift', sentences=1)
            batch.append(_weighted_example(shift_doc, (), 1.0))
        batches.append(batch)
    return batches


def build_w26b_seed_datasets(seed: int, hp: W26BHyperparams) -> dict[str, Any]:
    """Build four disjoint fact domains and the matched D1..D4 streams for one seed."""

    validation.seed(seed)
    hp = validate_w26b_hyperparams(hp)
    rng_cl = random.Random(seed * 100003 + 4)
    domains = [build_cl_domain(rng_cl, prefix, hp.cl_domain_size) for prefix in DOMAIN_PREFIXES]
    validation.require(len(domains) == N_DOMAINS, 'expected 4 domains')

    acquire = _acquisition_batches(random.Random(seed * 100003 + 1), hp.phase1_updates, domains[0], hp)
    shift: list[list[list[WeightedExample]] | None] = [None]
    format_batches: list[list[list[WeightedExample]] | None] = [None]
    for phase, n_updates in enumerate(hp.phase_updates()[1:], start=1):
        shift.append(_shift_batches(random.Random(seed * 100003 + 20 + phase), n_updates, domains[phase], hp))
        format_batches.append(
            _acquisition_batches(random.Random(seed * 100003 + 40 + phase), n_updates, domains[0], hp)
        )

    rng_eval = random.Random(seed * 100003 + 3)
    eval_assoc = [
        generate_assoc_episode_safe(rng_eval, hp)
        for i in range(hp.eval_assoc_count)
    ]
    eval_multihop = [
        generate_multihop_episode_safe(rng_eval, hp, i)
        for i in range(hp.eval_multihop_count)
    ]
    eval_prose = [generate_prose_doc(rng_eval, 'eval', sentences=2) for _ in range(hp.eval_prose_docs)]
    return {
        'domains': domains,
        'acquire_batches': acquire,
        'shift_batches': shift,
        'format_batches': format_batches,
        'eval_assoc': eval_assoc,
        'eval_multihop': eval_multihop,
        'eval_prose': eval_prose,
    }


def generate_assoc_episode_safe(rng: random.Random, hp: W26BHyperparams):
    from tmt.runtime.i48_benchmark import generate_assoc_episode

    return generate_assoc_episode(rng, hp.assoc_pairs, hp.assoc_filler_len, query_slot=None)


def generate_multihop_episode_safe(rng: random.Random, hp: W26BHyperparams, index: int):
    from tmt.runtime.i48_benchmark import generate_multihop_episode

    return generate_multihop_episode(
        rng,
        hp.multihop_chains,
        hp.multihop_filler_len,
        query_slot=index % hp.multihop_chains,
    )


def build_float32_prose_anchor(
    model: Model,
    prose_examples: Sequence[WeightedExample],
    *,
    topk: int,
    cap: int,
    soft_limit: int,
) -> tuple[list[dict[str, Any]], int]:
    """Greedy most-recent-first anchor whose serialized blobs fit the cap rules."""

    validation.positive(topk, 'topk')
    validation.positive(cap, 'cap')
    items: list[dict[str, Any]] = []
    used = 0
    index = 0
    for example in reversed(list(prose_examples)):
        seq = bytes(example[0])
        if not seq or len(seq) >= 65535:
            continue
        logits = forward_batched_logits(model, mx.array([list(seq)], dtype=mx.int32))[0]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(log_probs)
        k = min(int(topk), int(log_probs.shape[-1]))
        top_ids_mx = mx.argpartition(-log_probs, kth=k - 1, axis=-1)[:, :k]
        top_lp_mx = mx.take_along_axis(log_probs, top_ids_mx, axis=-1).astype(mx.float32)
        mx.eval(top_ids_mx, top_lp_mx)
        ids_list = [[int(x) for x in row] for row in top_ids_mx.tolist()]
        lp_list = [[float32_roundtrip(float(x)) for x in row] for row in top_lp_mx.tolist()]
        blob = encode_anchor_record(seq, ids_list, lp_list)
        if not anchor_doc_fits(index=index, nbytes=len(blob), used=used, soft_limit=soft_limit, cap=cap):
            break
        decoded = decode_anchor_record(blob)
        for row_src, row_dec in zip(lp_list, decoded['top_lp']):
            for src, dec in zip(row_src, row_dec):
                validation.require(src == dec, 'float32 anchor log-prob failed to round-trip')
        items.append(decoded)
        used += len(blob)
        index += 1
    validate_byte_budget(0, used, cap)
    return items, used


def _train_scored_phase(
    model: Model,
    batches: Sequence[Sequence[WeightedExample]],
    hp: W26BHyperparams,
    *,
    replay_records: Sequence[bytes],
    replay_rng: random.Random,
    anchor_items: Sequence[dict[str, Any]],
    use_replay: bool,
    use_anchor: bool,
) -> tuple[int, list[float], float, list[tuple[float, WeightedExample]]]:
    tokens = 0
    losses: list[float] = []
    scored: list[tuple[float, WeightedExample]] = []
    ema: float | None = None
    t0 = time.perf_counter()
    for batch in batches:
        rep_batch: list[WeightedExample] = []
        if use_replay and replay_records:
            k_rep = min(hp.replay_batch_size, len(replay_records))
            if k_rep > 0:
                rep_batch = [decode_replay_record(rec) for rec in replay_rng.sample(list(replay_records), k_rep)]
        in_ids, tgt_ids, weights, n_tok = _pad_batch(batch)
        bsz, seq_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        b_idx = mx.arange(bsz, dtype=mx.int32)[:, None]
        t_idx = mx.arange(seq_len, dtype=mx.int32)[None, :]
        anchors = list(anchor_items) if use_anchor and anchor_items else []

        def loss_fn(current_params, rep=rep_batch, anc=anchors):
            model.update(current_params)
            logits = forward_batched_logits(model, in_ids)
            lse = mx.logsumexp(logits, axis=-1)
            nll = lse - logits[b_idx, t_idx, tgt_ids]
            per_ex = mx.sum(nll * weights, axis=-1) / mx.maximum(mx.sum(weights, axis=-1), 1e-8)
            total = mx.sum(nll * weights) / mx.maximum(mx.sum(weights), 1e-8)
            if rep:
                total = total + hp.replay_weight * _ce_loss_on_batch(model, rep)
            if anc:
                total = total + hp.anchor_kl_weight * _topk_anchor_kl_loss(model, anc)
            return total, per_ex

        params = model.trainable_parameters()
        (loss_arr, per_ex_arr), grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        grads = _clip_grads(grads, hp.grad_clip)
        model.optimizer.apply(model, grads)
        mx.eval(loss_arr, per_ex_arr)
        loss_val = float(loss_arr.item())
        losses.append(loss_val)
        tokens += n_tok
        ema = loss_val if ema is None else (0.9 * ema + 0.1 * loss_val)
        for example, ex_loss in zip(batch, [float(v) for v in per_ex_arr.tolist()]):
            scored.append((ex_loss / max(ema, 1e-4), example))
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return tokens, losses, elapsed, scored


def _ledger(
    *,
    records: Sequence[bytes],
    anchor_bytes: int,
    cap: int,
    evicted: int,
    seen: int,
) -> dict[str, Any]:
    used = sum(len(rec) for rec in records)
    validation.require(used + anchor_bytes <= cap or cap == 0, 'ledger exceeded cap')
    if cap > 0:
        checked = validate_byte_budget(used, anchor_bytes, cap)
    else:
        checked = validate_byte_budget(0, 0, 1)
        checked = {'bytes_replay': 0, 'bytes_anchor': 0, 'bytes_total': 0, 'max_aux_bytes': 0}
    fact_counts = fact_ids_in_records(records)
    by_domain = {prefix: 0 for prefix in DOMAIN_PREFIXES}
    for key in fact_counts:
        by_domain[key[:2]] = by_domain.get(key[:2], 0) + 1
    checked.update({
        'cap': cap,
        'records_kept': len(records),
        'records_seen': seen,
        'records_evicted': evicted,
        'unique_facts_kept': len(fact_counts),
        'unique_facts_by_domain': by_domain,
        'bytes_replay': used if cap > 0 else 0,
        'bytes_anchor': anchor_bytes if cap > 0 else 0,
        'bytes_total': (used + anchor_bytes) if cap > 0 else 0,
        'max_aux_bytes': cap,
    })
    return checked


def _empty_ledger() -> dict[str, Any]:
    return _ledger(records=[], anchor_bytes=0, cap=0, evicted=0, seen=0)


def run_arch_suite(
    arch: str,
    config: dict[str, Any],
    seed: int,
    datasets: dict[str, Any],
    hp: W26BHyperparams,
    strategies: Sequence[str],
) -> list[dict[str, Any]]:
    """Train D1 once, then branch into the requested matched-update strategies."""

    _enforce_host_tmpdir()
    hp = validate_w26b_hyperparams(hp)
    model = build_stack_model(config, model_seed=seed)
    param_count = model.count()
    orig_lr_cfg = tuple(model.config['lr'])
    base_lr = float(orig_lr_cfg[2])

    d1_tokens, d1_losses, d1_sec, d1_scored = _train_scored_phase(
        model,
        datasets['acquire_batches'],
        hp,
        replay_records=[],
        replay_rng=random.Random(seed),
        anchor_items=[],
        use_replay=False,
        use_anchor=False,
    )
    prose = [example for _score, example in d1_scored if _is_prose_example(example)]
    prose = prose[-hp.anchor_prose_docs:]

    t0_params = _clone_tree(model.trainable_parameters())
    t0_opt_state = _clone_tree(model.optimizer.opt.state)
    print(
        f'[seed={seed} {arch} D1] loss={d1_losses[-1]:.3f} tok/s={d1_tokens / d1_sec:.0f} examples={len(d1_scored)}',
        flush=True,
    )

    needed_caps = sorted({strategy_cap(name) for name in strategies if strategy_kind(name) == 'salience_kl_anchor'})
    anchors: dict[int, tuple[list[dict[str, Any]], int]] = {}
    for cap in needed_caps:
        soft = min(cap, max(1, int(math.floor(cap * hp.anchor_fraction))))
        anchors[cap] = build_float32_prose_anchor(
            model, prose, topk=hp.anchor_topk, cap=cap, soft_limit=soft,
        )

    results: list[dict[str, Any]] = []
    for strat_idx, strategy in enumerate(strategies):
        kind = strategy_kind(strategy)
        cap = strategy_cap(strategy)
        model.update(_clone_tree(t0_params))
        model.optimizer.compiled = None
        model.optimizer.opt.state = _clone_tree(t0_opt_state)

        rng = random.Random(seed * 100003 + 100 + strat_idx)
        anchor_items: list[dict[str, Any]] = []
        anchor_bytes = 0
        evicted = 0
        seen = 0
        records: list[bytes] = []
        kept: list[tuple[float, WeightedExample]] = []
        use_replay = kind in REPLAY_KINDS
        use_anchor = kind == 'salience_kl_anchor'
        if use_anchor:
            anchor_items, anchor_bytes = anchors[cap]
            replay_cap = cap - anchor_bytes
        elif use_replay:
            replay_cap = cap
        else:
            replay_cap = 0

        if use_replay:
            seen += len(d1_scored)
            records, _used, kept = select_replay_records(
                d1_scored,
                max_bytes=replay_cap,
                mode='uniform' if kind == 'uniform_ce_replay' else 'salience',
                rng=rng,
            )
            evicted += len(d1_scored) - len(kept)
            validate_byte_budget(sum(len(rec) for rec in records), anchor_bytes, cap)

        phase_tokens = [d1_tokens]
        phase_secs = [d1_sec]
        last_loss = d1_losses[-1]
        for phase in (2, 3, 4):
            _set_phase_lr(model, orig_lr_cfg, base_lr * _phase_scale(hp, phase))
            if kind == 'format_control':
                batches = datasets['format_batches'][phase - 1]
            else:
                batches = datasets['shift_batches'][phase - 1]
            tokens, losses, sec, scored_new = _train_scored_phase(
                model,
                batches,
                hp,
                replay_records=records,
                replay_rng=rng,
                anchor_items=anchor_items,
                use_replay=use_replay,
                use_anchor=use_anchor,
            )
            phase_tokens.append(tokens)
            phase_secs.append(sec)
            last_loss = losses[-1]
            if use_replay:
                pool = list(kept) + scored_new
                seen += len(scored_new)
                records, _used, kept = select_replay_records(
                    pool,
                    max_bytes=replay_cap,
                    mode='uniform' if kind == 'uniform_ce_replay' else 'salience',
                    rng=rng,
                )
                evicted += len(pool) - len(kept)
                validate_byte_budget(sum(len(rec) for rec in records), anchor_bytes, cap)

        if use_replay or use_anchor:
            ledger = _ledger(
                records=records,
                anchor_bytes=anchor_bytes,
                cap=cap,
                evicted=evicted,
                seen=seen,
            )
        else:
            ledger = _empty_ledger()

        domain_scores = [evaluate_cl_facts(model, datasets['domains'][i]) for i in range(N_DOMAINS)]
        assoc = evaluate_assoc_probes(model, datasets['eval_assoc'])
        multihop = evaluate_multihop_probes(model, datasets['eval_multihop'])
        t_bpb = time.perf_counter()
        prose_score = benchmark.bpb_score(model, datasets['eval_prose'])
        bpb_sec = max(time.perf_counter() - t_bpb, 1e-9)
        d_choice = [float(row['choice_acc']) for row in domain_scores]
        prior_mean = (d_choice[0] + d_choice[1] + d_choice[2]) / 3.0
        live = 0.5 * (assoc['choice_acc'] + multihop['choice_acc'])
        total_tokens = sum(phase_tokens)
        total_sec = sum(phase_secs)
        arm = f'{arch}::{strategy}'
        row = {
            'arm': arm,
            'arch': arch,
            'strategy': strategy,
            'seed': seed,
            'dim': config['dim'],
            'block_stack': list(config['block_stack']),
            'param_count': param_count,
            'opt_step': int(model.optimizer.opt.state['step'].item()),
            'train_updates_total': hp.total_updates(),
            'byte_ledger': ledger,
            'peak_rss_bytes': _peak_rss_bytes(),
            'p4_final_loss': last_loss,
            'metrics': {
                'd1_ret_choice': d_choice[0],
                'd2_ret_choice': d_choice[1],
                'd3_ret_choice': d_choice[2],
                'd4_acq_choice': d_choice[3],
                'prior_mean_choice': prior_mean,
                'd1_ret_exact': float(domain_scores[0]['exact_acc']),
                'd2_ret_exact': float(domain_scores[1]['exact_acc']),
                'd3_ret_exact': float(domain_scores[2]['exact_acc']),
                'd4_acq_exact': float(domain_scores[3]['exact_acc']),
                'p4_live_recall_choice': float(live),
                'p4_assoc_choice': float(assoc['choice_acc']),
                'p4_multihop_choice': float(multihop['choice_acc']),
                'p4_multihop_hop1': float(multihop['hop1_acc']),
                'p4_prose_bpb': float(prose_score['full']['bpb']),
                'train_tokens_per_sec': total_tokens / total_sec,
                'train_sec': total_sec,
                'p4_bpb_sec': bpb_sec,
                'bytes_replay': float(ledger['bytes_replay']),
                'bytes_anchor': float(ledger['bytes_anchor']),
                'bytes_total': float(ledger['bytes_total']),
                'unique_facts_kept': float(ledger['unique_facts_kept']),
                'records_kept': float(ledger['records_kept']),
                'records_evicted': float(ledger['records_evicted']),
                'peak_rss_mb': _peak_rss_bytes() / (1024.0 * 1024.0),
            },
        }
        results.append(row)
        m = row['metrics']
        print(
            f"[seed={seed} {arm:42s}] prior={m['prior_mean_choice'] * 100:5.1f}% "
            f"D4={m['d4_acq_choice'] * 100:5.1f}% rec={m['p4_live_recall_choice'] * 100:5.1f}% "
            f"bpb={m['p4_prose_bpb']:.3f} bytes={ledger['bytes_total']:5d}B "
            f"facts={ledger['unique_facts_kept']:2d} evict={ledger['records_evicted']}",
            flush=True,
        )
    return results


def _mean_sd(values: Sequence[float]) -> dict[str, Any]:
    mean = sum(values) / len(values)
    if len(values) > 1:
        var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        sd = math.sqrt(var)
    else:
        sd = 0.0
    return {
        'mean': mean,
        'sd': sd,
        'min': min(values),
        'max': max(values),
        'values': list(values),
    }


def holm_families() -> dict[str, tuple[tuple[str, str], ...]]:
    """Pre-registered paired contrasts. Each metric is a separate Holm family."""

    swa = 'tmt0x3+swa'
    zero = f'{swa}::online_zero_replay'

    def arm(kind: str, cap: int) -> str:
        return f'{swa}::{strategy_name(kind, cap)}'

    versus_zero: list[tuple[str, str]] = []
    for cap in BYTE_CAPS:
        for kind in REPLAY_KINDS:
            versus_zero.append((arm(kind, cap), zero))
    versus_zero.append((f'{swa}::format_control', zero))

    within: list[tuple[str, str]] = []
    for cap in BYTE_CAPS:
        uniform = arm('uniform_ce_replay', cap)
        salience = arm('salience_micro_replay', cap)
        kl = arm('salience_kl_anchor', cap)
        within.append((salience, uniform))
        within.append((kl, uniform))
        within.append((kl, salience))
    within.append((arm('uniform_ce_replay', 10_000), arm('uniform_ce_replay', 4_000)))
    within.append((arm('uniform_ce_replay', 25_000), arm('uniform_ce_replay', 10_000)))
    within.append((arm('uniform_ce_replay', 25_000), arm('uniform_ce_replay', 4_000)))

    architecture = ((arm('salience_kl_anchor', 10_000), 'tmt0::salience_kl_anchor_10kb'),)
    return {
        'versus_zero': tuple(versus_zero),
        'within_cap': tuple(within),
        'architecture': architecture,
    }


HOLM_METRICS: tuple[str, ...] = (
    'prior_mean_choice',
    'd1_ret_choice',
    'd2_ret_choice',
    'd3_ret_choice',
    'd4_acq_choice',
    'p4_live_recall_choice',
    'p4_prose_bpb',
)


def summarize_w26b_benchmark(runs: Sequence[dict[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    present = []
    seen = set()
    for arch, strategy in FROZEN_ARMS:
        name = f'{arch}::{strategy}'
        if any(row['arm'] == name for row in runs):
            present.append(name)
            seen.add(name)
    for row in runs:
        validation.require(row['arm'] in seen, f'unexpected arm {row["arm"]}')

    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in present}
    for row in runs:
        by_arm[row['arm']][row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in present:
        ordered = [by_arm[arm][seed] for seed in seeds]
        stats = {
            'arch': ordered[0]['arch'],
            'strategy': ordered[0]['strategy'],
            'dim': ordered[0]['dim'],
            'param_count': ordered[0]['param_count'],
            'byte_ledger_seed0': ordered[0]['byte_ledger'],
            'metrics': {name: _mean_sd([row['metrics'][name] for row in ordered]) for name in metric_names},
        }
        arm_summaries[arm] = stats

    paired: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if len(seeds) >= 2:
        families = holm_families()
        for metric in HOLM_METRICS:
            paired[metric] = {}
            for family_name, pairs in families.items():
                family_rows = []
                for arm_a, arm_b in pairs:
                    if arm_a not in by_arm or arm_b not in by_arm:
                        continue
                    vals_a = [by_arm[arm_a][seed]['metrics'][metric] for seed in seeds]
                    vals_b = [by_arm[arm_b][seed]['metrics'][metric] for seed in seeds]
                    summary = paired_t_summary(vals_a, vals_b)
                    summary['comparison'] = f'{arm_a} - {arm_b}'
                    summary['arm_a'] = arm_a
                    summary['arm_b'] = arm_b
                    summary['metric'] = metric
                    summary['family'] = family_name
                    family_rows.append(summary)
                if family_rows:
                    paired[metric][family_name] = holm_bonferroni(family_rows)

    param_counts = {}
    for arm, stats in arm_summaries.items():
        param_counts.setdefault(stats['arch'], stats['param_count'])
    counts = list(param_counts.values())
    spread = (max(counts) - min(counts)) / float(min(counts)) if counts else 0.0
    return {
        'seeds': list(seeds),
        'arms_present': present,
        'param_counts': param_counts,
        'param_spread': spread,
        'arms': arm_summaries,
        'paired_holm': paired,
    }


def _run_w26b_seed_worker(
    args: tuple[int, dict[str, dict[str, Any]], W26BHyperparams, tuple[tuple[str, str], ...]],
) -> list[dict[str, Any]]:
    seed, configs, hp, arms = args
    _enforce_host_tmpdir()
    datasets = build_w26b_seed_datasets(seed, hp)
    by_arch: dict[str, list[str]] = {}
    for arch, strategy in arms:
        by_arch.setdefault(arch, []).append(strategy)
    rows: list[dict[str, Any]] = []
    for arch, strategies in by_arch.items():
        rows.extend(run_arch_suite(arch, configs[arch], seed, datasets, hp, strategies))
    return rows


def run_w26b_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W26BHyperparams | None = None,
    marker_path: Path | None = None,
    workers: int = 1,
    arms: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    _enforce_host_tmpdir()
    hp = validate_w26b_hyperparams(hp or W26BHyperparams())
    checked_seeds = verify_w26b_seed_split(seeds, mode)
    validation.positive(workers, 'workers')
    selected = tuple(arms) if arms is not None else FROZEN_ARMS
    validation.require(len(selected) > 0, 'arms must be non-empty')
    known = set(FROZEN_ARMS)
    for item in selected:
        validation.require(item in known, f'unknown arm {item!r}')
    if mode == 'held_out':
        validation.require(arms is None, 'held-out runs the full frozen arm set')
        validation.require(marker_path is not None, 'held-out requires an O_EXCL marker path')

    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(not dest.exists(), f'single-attempt held-out guard: {dest} already exists')
        acquire_held_out_marker(Path(marker_path))
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_updates = hp.total_updates()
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
    jobs = [(seed, configs, hp, selected) for seed in checked_seeds]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_w26b_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
            for seed_rows in pool.map(_run_w26b_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_w26b_benchmark(runs, checked_seeds)
    for row in runs:
        cap = row['byte_ledger']['max_aux_bytes']
        if cap > 0:
            validation.require(row['byte_ledger']['bytes_total'] <= cap, f"{row['arm']} exceeded its byte cap")
    payload = {
        'wave': '26B',
        'mode': mode,
        'seeds': list(checked_seeds),
        'hyperparams': asdict(hp),
        'arms': [f'{arch}::{strategy}' for arch, strategy in selected],
        'wall_sec': time.perf_counter() - t_start,
        'workers': workers,
        'summary': summary,
        'runs': runs,
    }
    checkpoint.write_json(dest, payload, exclusive=(mode == 'held_out'))
    return payload
