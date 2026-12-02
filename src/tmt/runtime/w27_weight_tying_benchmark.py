from __future__ import annotations

import collections
import concurrent.futures
import functools
import gc
import math
import multiprocessing
import os
import random
import re
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx

import tmt.runtime.benchmark as benchmark
import tmt.runtime.checkpoint as checkpoint
import tmt.util.validation as validation
from tmt.model.hybrid import (
    build_stack_model,
    estimate_stack_params,
)
from tmt.model.model import Model
from tmt.model.tokenizers import BPE, Merges, Tokenizer
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    ASSOC_KEYS,
    MULTIHOP_BRIDGES,
    _choice_correct,
    bptt_batch_update,
    forward_batched_logits,
    generate_assoc_episode,
    generate_assoc_train_mqar,
    generate_multihop_episode,
    generate_multihop_train_mqar,
    holm_bonferroni,
    paired_t_summary,
    sha256_file,
)

W27_DEV_SEEDS: tuple[int, ...] = (11, 22, 33)
W27_HELD_OUT_SEEDS: tuple[int, ...] = (26601, 26612, 26623, 26634, 26645)

VOCAB_REGIMES: tuple[str, ...] = ('byte', 'bpe1025')
ARCH_NAMES: tuple[str, ...] = ('tmt0', 'tmt0x3+swa')
TYING_REGIMES: tuple[str, ...] = ('untied', 'tied_iso_dim', 'tied_iso_total')

ARM_ORDER_W27: tuple[str, ...] = tuple(
    f'{vocab}:{arch}:{tying}'
    for vocab in VOCAB_REGIMES
    for arch in ARCH_NAMES
    for tying in TYING_REGIMES
)

# Rich deterministic prose templates (strictly disjoint train vs eval by index sum mod 4)
W27_SUBJS: tuple[str, ...] = (
    'The small', 'A quiet', 'That silver', 'Each wooden', 'One narrow', 'This steady',
    'The warm', 'A bright', 'An ancient', 'Each clever', 'The distant', 'A gentle',
    'That golden', 'This hollow', 'One humble', 'The lively', 'A mellow', 'Each modern',
    'The patient', 'A rugged', 'That silent', 'Each northern', 'One eager', 'This rapid',
    'The amber', 'A bold', 'That copper', 'Each daring', 'One faint', 'This grand',
)
W27_NOUNS: tuple[str, ...] = (
    'boat', 'train', 'lantern', 'ferry', 'barge', 'crew', 'beacon', 'compass',
    'harbor', 'bridge', 'station', 'valley', 'forest', 'river', 'market', 'village',
    'captain', 'scholar', 'merchant', 'sailor', 'mason', 'weaver', 'painter', 'baker',
    'warden', 'courier', 'pilot', 'miller', 'carter', 'herald', 'miner', 'ranger',
    'vessel', 'signal', 'anchor', 'rudder', 'timber', 'candle', 'parcel', 'ledger',
    'skiff', 'wagon', 'trestle', 'canal', 'wharf', 'quarry', 'orchard', 'pasture',
    'porter', 'tanner', 'glazier', 'cooper', 'potter', 'chandler', 'drover', 'forester',
)
W27_VERBS: tuple[str, ...] = (
    'crossed', 'reached', 'passed', 'followed', 'cleared', 'tracked',
    'carried', 'guided', 'mapped', 'watched', 'entered', 'guarded',
    'visited', 'repaired', 'charted', 'measured', 'sorted', 'painted',
    'checked', 'opened', 'sealed', 'folded', 'stacked', 'hailed',
    'loaded', 'moored', 'steered', 'tended', 'linked', 'marked',
)
W27_PLACES: tuple[str, ...] = (
    'the calm lake', 'the dark shore', 'the stone pier', 'the wide bay',
    'the old bridge', 'the blue channel', 'the fog ridge', 'the gray dock',
    'the deep valley', 'the green meadow', 'the north harbor', 'the south gate',
    'the narrow alley', 'the quiet square', 'the timber wharf', 'the high tower',
    'the east road', 'the west ridge', 'the red barn', 'the white mill',
    'the clear creek', 'the pine trail', 'the iron lock', 'the dry ford',
    'the salt marsh', 'the moss bank', 'the sand spit', 'the lime kiln',
    'the brick yard', 'the oak grove', 'the slate roof', 'the stone arch',
)

_FORBIDDEN_BPE_BYTES = frozenset(b'?1234;=:')
_FORBIDDEN_BPE_PAIRS = frozenset(
    (ord(k), ord(b)) for k in ASSOC_KEYS for b in MULTIHOP_BRIDGES
)

@dataclass(frozen = True)
class W27Hyperparams:
    tmt0_base_dim: int = 48
    spread: int = 16
    swa_window: int = 48
    swa_heads: int = 4
    swa_head_dim: int = 8
    lr: float = 4e-3
    updates: int = 320
    batch_mult: int = 3  # 3 * (1 assoc + 1 multihop + 2 prose) = B=12 per step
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
    bpe_merges: int = 768
    bpe_max_piece_bytes: int = 16
    max_iso_total_spread: float = 0.03
    throughput_batches: tuple[int, ...] = (1, 8, 32)
    throughput_seq_len: int = 32
    throughput_warmup: int = 3
    throughput_iters: int = 15

# Guards

def verify_w27_seed_split(seeds: Sequence[int], mode: Literal['dev', 'held_out']) -> tuple[int, ...]:
    validation.require(mode in ('dev', 'held_out'), f'invalid benchmark mode {mode!r}')
    validation.require(len(seeds) > 0, 'seeds must be non-empty')

    checked = tuple(int(s) for s in seeds)
    for s in checked:
        validation.seed(s)

    validation.require(len(set(checked)) == len(checked), f'duplicate seeds are forbidden: {checked}')

    dev_set = set(W27_DEV_SEEDS)
    held_set = set(W27_HELD_OUT_SEEDS)
    validation.require(dev_set.isdisjoint(held_set), 'dev and held-out seed sets must be disjoint')

    if mode == 'dev':
        overlap = sorted(set(checked) & held_set)
        validation.require(not overlap, f'held-out seeds {overlap} are forbidden in dev mode')
    else:
        validation.require(
            checked == W27_HELD_OUT_SEEDS,
            f'held-out mode requires exact frozen seed cohort {W27_HELD_OUT_SEEDS}, got {checked}',
        )
        overlap = sorted(set(checked) & dev_set)
        validation.require(not overlap, f'dev seeds {overlap} are forbidden in held-out mode')

    return checked

def acquire_held_out_lock(lock_path: Path) -> Path:
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents = True, exist_ok = True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except FileExistsError as exc:
        raise validation.ValidationError(
            f'single-attempt held-out O_EXCL lock already exists at {lock_path}'
        ) from exc
    try:
        os.write(fd, f'pid={os.getpid()} started={checkpoint.stamp("iso")}\n'.encode('ascii'))
    finally:
        os.close(fd)
    return lock_path

# Deterministic rich prose & BPE vocabulary

def generate_w27_prose_doc(
    rng: random.Random,
    split: Literal['train', 'eval'],
    sentences: int = 1,
) -> bytes:
    parts: list[str] = []
    for _ in range(sentences):
        while True:
            i_s = rng.randrange(len(W27_SUBJS))
            i_n = rng.randrange(len(W27_NOUNS))
            i_v = rng.randrange(len(W27_VERBS))
            i_p = rng.randrange(len(W27_PLACES))
            is_eval = ((i_s + i_n + i_v + i_p) % 4 == 0)
            if (split == 'eval') == is_eval:
                parts.append(
                    f'{W27_SUBJS[i_s]} {W27_NOUNS[i_n]} '
                    f'{W27_VERBS[i_v]} {W27_PLACES[i_p]}.'
                )
                break
    return (' '.join(parts) + '\n').encode('ascii')

@functools.lru_cache(maxsize = 8)
def build_w27_bpe_merges(
    num_merges: int = 768,
    max_piece_bytes: int = 16,
    corpus_seed: int = 2026041,
    corpus_docs: int = 1200,
) -> tuple[tuple[int, int], ...]:
    """Deterministically learn BPE merges strictly from train-split prose."""

    validation.positive(num_merges, 'num_merges')
    validation.positive(max_piece_bytes, 'max_piece_bytes')

    rng = random.Random(corpus_seed)
    chunk_counts: collections.Counter[tuple[int, ...]] = collections.Counter()
    span_pat = re.compile(rb' ?[A-Za-z.,\n]+(?: [A-Za-z.,\n]+){0,2}')
    for _ in range(corpus_docs):
        doc = generate_w27_prose_doc(rng, 'train', sentences = 2)
        for piece in span_pat.findall(doc):
            chunk_counts[tuple(piece)] += 1

    seqs: list[list[int]] = []
    freqs: list[int] = []
    for seq, freq in chunk_counts.items():
        seqs.append(list(seq))
        freqs.append(freq)

    vocab_bytes = [bytes([b]) for b in range(256)] + [b'']
    counts: collections.Counter[tuple[int, int]] = collections.Counter()
    pair_to_seqs: dict[tuple[int, int], set[int]] = collections.defaultdict(set)

    def _allowed(a: int, b: int) -> bool:
        if a in _FORBIDDEN_BPE_BYTES or b in _FORBIDDEN_BPE_BYTES:
            return False
        if (a, b) in _FORBIDDEN_BPE_PAIRS:
            return False
        return len(vocab_bytes[a]) + len(vocab_bytes[b]) <= max_piece_bytes

    for sid, (seq, freq) in enumerate(zip(seqs, freqs)):
        for a, b in zip(seq, seq[1:]):
            if _allowed(a, b):
                counts[(a, b)] += freq
                pair_to_seqs[(a, b)].add(sid)

    merges: list[tuple[int, int]] = []
    for _ in range(num_merges):
        # Drop stale zero/negative entries and find max-frequency pair
        best_pair = None
        best_freq = 1
        stale: list[tuple[int, int]] = []
        for pair, freq in counts.items():
            if freq <= 0:
                stale.append(pair)
            elif freq > best_freq or (freq == best_freq and best_pair is not None and (-pair[0], -pair[1]) > (-best_pair[0], -best_pair[1])):
                best_pair = pair
                best_freq = freq
        for pair in stale:
            del counts[pair]
        if best_pair is None or best_freq < 2:
            break

        new_tok = 257 + len(merges)
        merges.append(best_pair)
        vocab_bytes.append(vocab_bytes[best_pair[0]] + vocab_bytes[best_pair[1]])
        p0, p1 = best_pair

        affected = list(pair_to_seqs.pop(best_pair, ()))
        counts.pop(best_pair, None)

        for sid in affected:
            seq = seqs[sid]
            freq = freqs[sid]
            # Remove old pair contributions for this sequence
            for a, b in zip(seq, seq[1:]):
                if (a, b) in counts:
                    counts[(a, b)] -= freq
                    if counts[(a, b)] <= 0:
                        counts.pop((a, b), None)
                if (a, b) in pair_to_seqs:
                    pair_to_seqs[(a, b)].discard(sid)

            out: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == p0 and seq[i + 1] == p1:
                    out.append(new_tok)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seqs[sid] = out

            for a, b in zip(out, out[1:]):
                if _allowed(a, b):
                    counts[(a, b)] += freq
                    pair_to_seqs[(a, b)].add(sid)

    validation.require(
        len(merges) == num_merges,
        f'expected exactly {num_merges} BPE merges, learned {len(merges)}',
    )
    return tuple(merges)

# Arm config matrix (iso-dim + iso-total within <= 3%)

def _make_arm_config(
    *,
    arch: str,
    dim: int,
    tie_weights: bool,
    hp: W27Hyperparams,
) -> dict[str, Any]:
    stack = ('tmt0', 'tmt0', 'tmt0', 'tmt0') if arch == 'tmt0' else ('tmt0', 'tmt0', 'tmt0', 'swa')
    lr_lower = max(1, int(hp.updates * 0.70))
    lr_upper = max(lr_lower + 1, hp.updates)
    cfg: dict[str, Any] = {
        'dim': dim,
        'layers': len(stack),
        'spread': hp.spread,
        'block': stack[0],
        'block_stack': stack,
        'loss': 'ceonly',
        'temp': 0.75,
        'lr': (lr_lower, lr_upper, hp.lr),
        'tie_weights': tie_weights,
    }
    if arch == 'tmt0x3+swa':
        cfg['swa_window'] = hp.swa_window
        cfg['swa_heads'] = hp.swa_heads
        cfg['swa_head_dim'] = hp.swa_head_dim
    return cfg

def _best_matched_dim(
    *,
    arch: str,
    tie_weights: bool,
    target_params: int,
    vocab: int,
    low_dim: int,
    high_dim: int,
    hp: W27Hyperparams,
) -> tuple[dict[str, Any], int]:
    best_cfg: dict[str, Any] | None = None
    best_count = 0
    best_err = float('inf')
    for dim in range(low_dim, high_dim + 1):
        cfg = _make_arm_config(arch = arch, dim = dim, tie_weights = tie_weights, hp = hp)
        count = estimate_stack_params(cfg, vocab = vocab)
        err = abs(count - target_params)
        if err < best_err:
            best_err = err
            best_cfg = cfg
            best_count = count
    assert best_cfg is not None
    return best_cfg, best_count

def build_w27_arm_specs(
    hp: W27Hyperparams = W27Hyperparams(),
    merges: Merges | None = None,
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
            'tmt0': (hp.tmt0_base_dim, tmt0_untied_cfg, tmt0_untied_params),
            'tmt0x3+swa': (swa_base_dim, swa_untied_cfg, swa_untied_params),
        }

        for arch in ARCH_NAMES:
            base_dim, untied_cfg, untied_params = arch_bases[arch]
            tied_iso_dim_cfg = _make_arm_config(
                arch = arch, dim = base_dim, tie_weights = True, hp = hp,
            )
            tied_iso_total_cfg, tied_iso_total_params = _best_matched_dim(
                arch = arch,
                tie_weights = True,
                target_params = untied_params,
                vocab = vocab_size,
                low_dim = base_dim,
                high_dim = base_dim + 80,
                hp = hp,
            )

            rel_err = abs(tied_iso_total_params - untied_params) / float(untied_params)
            validation.require(
                rel_err <= hp.max_iso_total_spread,
                f'{vocab_regime}:{arch} iso-total spread {rel_err:.4f} exceeds {hp.max_iso_total_spread:.4f}',
            )

            for tying, cfg in (
                ('untied', untied_cfg),
                ('tied_iso_dim', tied_iso_dim_cfg),
                ('tied_iso_total', tied_iso_total_cfg),
            ):
                arm_id = f'{vocab_regime}:{arch}:{tying}'
                specs[arm_id] = {
                    'arm': arm_id,
                    'vocab_regime': vocab_regime,
                    'vocab_size': vocab_size,
                    'arch': arch,
                    'tying': tying,
                    'merges': regime_merges,
                    'config': cfg,
                    'estimated_params': estimate_stack_params(cfg, vocab = vocab_size),
                    'untied_ref_params': untied_params,
                }

    return specs, bpe_merges

# Tokenized dataset construction & evaluation

def _weighted_tokens(
    tokens: Sequence[int],
    answer_positions: Sequence[int],
    context_weight: float,
    *,
    answer_total_weight: float = 1.0,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    inputs = tuple(int(t) for t in tokens[:-1])
    targets = tuple(int(t) for t in tokens[1:])
    n = len(targets)
    ans_set = set(answer_positions)
    n_ans = len(ans_set)
    n_ctx = n - n_ans
    w_ans = (answer_total_weight / n_ans) if n_ans > 0 else 0.0
    w_ctx = (context_weight / n_ctx) if n_ctx > 0 else 0.0
    weights = tuple(w_ans if idx in ans_set else w_ctx for idx in range(n))
    return inputs, targets, weights

def _tokenize_with_answer_alignment(
    tokenizer: Tokenizer,
    raw_bytes: bytes,
    raw_ans_positions: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Map raw byte answer positions to token positions in `tokenizer.encode(raw_bytes)`."""

    if not isinstance(tokenizer, BPE):
        tokens = tokenizer.encode(raw_bytes)
        return tokens, list(raw_ans_positions)

    tokens = tokenizer.encode(raw_bytes)
    ans_token_positions: list[int] = []
    for byte_pos in raw_ans_positions:
        # `byte_pos` is the index of the query key byte in `raw_bytes`;
        # the answer byte sits at `byte_pos + 1`.
        prefix_tokens = tokenizer.encode(raw_bytes[:byte_pos + 1])
        ans_idx = len(prefix_tokens) - 1
        validation.require(
            tokens[:len(prefix_tokens)] == prefix_tokens,
            'BPE merge crossed query-answer boundary',
        )
        ans_token_positions.append(ans_idx)
    return tokens, ans_token_positions

def build_w27_seed_datasets(
    seed: int,
    hp: W27Hyperparams,
    bpe_merges: Sequence[tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    """Build identical raw tasks per seed, then tokenize for both `byte` and `bpe1025`."""

    validation.seed(seed)
    rng_p1 = random.Random(seed * 100003 + 1)
    rng_eval = random.Random(seed * 100003 + 3)

    raw_batches: list[list[tuple[bytes, list[int], float]]] = []
    for _ in range(hp.updates):
        batch_raw: list[tuple[bytes, list[int], float]] = []
        for _ in range(hp.batch_mult):
            seq_a, ans_a = generate_assoc_train_mqar(
                rng_p1, hp.assoc_pairs, hp.assoc_filler_len, hp.assoc_train_queries,
            )
            batch_raw.append((seq_a, ans_a, hp.context_loss_weight))

            seq_m, ans_m = generate_multihop_train_mqar(
                rng_p1, hp.multihop_chains, hp.multihop_filler_len, hp.multihop_train_queries,
            )
            batch_raw.append((seq_m, ans_m, hp.context_loss_weight))

            for _ in range(2):
                prose_doc = generate_w27_prose_doc(rng_p1, 'train', sentences = 1)
                batch_raw.append((prose_doc, [], 1.0))
        raw_batches.append(batch_raw)

    eval_assoc = [
        generate_assoc_episode(rng_eval, hp.assoc_pairs, hp.assoc_filler_len, query_slot = i % hp.assoc_pairs)
        for i in range(hp.eval_assoc_count)
    ]
    eval_multihop = [
        generate_multihop_episode(rng_eval, hp.multihop_chains, hp.multihop_filler_len, query_slot = i % hp.multihop_chains)
        for i in range(hp.eval_multihop_count)
    ]
    eval_prose = [generate_w27_prose_doc(rng_eval, 'eval', sentences = 2) for _ in range(hp.eval_prose_docs)]

    tokenizers_by_regime: dict[str, Tokenizer] = {
        'byte': Tokenizer(),
        'bpe1025': BPE(bpe_merges),
    }

    by_regime: dict[str, dict[str, Any]] = {}
    for regime, tok in tokenizers_by_regime.items():
        batches: list[list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]] = []
        for batch_raw in raw_batches:
            batch = []
            for raw_bytes, raw_ans, ctx_w in batch_raw:
                toks, ans_pos = _tokenize_with_answer_alignment(tok, raw_bytes, raw_ans)
                batch.append(_weighted_tokens(toks, ans_pos, ctx_w))
            batches.append(batch)

        by_regime[regime] = {
            'batches': batches,
            'eval_assoc': eval_assoc,
            'eval_multihop': eval_multihop,
            'eval_prose': eval_prose,
        }

    return by_regime

def evaluate_w27_assoc_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    encoded = [model.tokenizer.encode(prompt) for _, prompt, _ in probes]
    max_len = max(len(toks) for toks in encoded)
    rows = [toks + [0] * (max_len - len(toks)) for toks in encoded]
    tokens = sum(len(toks) for toks in encoded)

    logits = forward_batched_logits(model, mx.array(rows, dtype = mx.int32))
    mx.eval(logits)

    choice_hits = 0
    exact_hits = 0
    for i, (toks, (_, _, answer)) in enumerate(zip(encoded, probes)):
        c_ok, e_ok = _choice_correct(logits[i, len(toks) - 1], answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    total = len(probes)
    return {
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'choice_hits': choice_hits,
        'exact_hits': exact_hits,
        'total': total,
        'eval_tokens': tokens,
        'eval_sec': elapsed,
    }

def evaluate_w27_multihop_probes(
    model: Model,
    probes: Sequence[tuple[bytes, bytes, str, str]],
) -> dict[str, Any]:
    bridge_tokens = tuple(ord(ch) for ch in MULTIHOP_BRIDGES)
    t0 = time.perf_counter()
    encoded = [model.tokenizer.encode(prompt) for _, prompt, _, _ in probes]
    max_len = max(len(toks) for toks in encoded)
    rows1 = [toks + [0] * (max_len - len(toks)) for toks in encoded]
    lg1 = forward_batched_logits(model, mx.array(rows1, dtype = mx.int32))
    mx.eval(lg1)

    pred_bridges: list[str] = []
    hop1_hits = 0
    for i, (toks, (_, _, true_bridge, _)) in enumerate(zip(encoded, probes)):
        row_l = lg1[i, len(toks) - 1]
        bridge_scores = mx.array([float(row_l[tok].item()) for tok in bridge_tokens])
        pred_b = MULTIHOP_BRIDGES[int(mx.argmax(bridge_scores).item())]
        pred_bridges.append(pred_b)
        hop1_hits += int(pred_b == true_bridge)

    rows2 = [
        toks + [ord(pb)] + [0] * (max_len - len(toks))
        for toks, pb in zip(encoded, pred_bridges)
    ]
    lg2 = forward_batched_logits(model, mx.array(rows2, dtype = mx.int32))
    mx.eval(lg2)

    choice_hits = 0
    exact_hits = 0
    for i, (toks, (_, _, _, true_answer)) in enumerate(zip(encoded, probes)):
        c_ok, e_ok = _choice_correct(lg2[i, len(toks)], true_answer)
        choice_hits += int(c_ok)
        exact_hits += int(e_ok)

    tokens = sum(len(toks) + 1 for toks in encoded)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    total = len(probes)
    return {
        'hop1_acc': hop1_hits / total,
        'choice_acc': choice_hits / total,
        'exact_acc': exact_hits / total,
        'choice_hits': choice_hits,
        'exact_hits': exact_hits,
        'total': total,
        'eval_tokens': tokens,
        'eval_sec': elapsed,
    }

def measure_batched_throughput(
    config: dict[str, Any],
    merges: Merges | None,
    seed: int,
    hp: W27Hyperparams,
) -> dict[str, float]:
    """Measure isolated batched training tok/s and peak MLX memory at B=1, 8, 32."""

    vocab = 257 if merges is None else (257 + len(list(merges)))
    rng = random.Random(seed * 997 + 17)
    seq_len = hp.throughput_seq_len

    results: dict[str, float] = {}
    for bsz in hp.throughput_batches:
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()

        probe_model = build_stack_model(config, model_seed = seed, merges = merges)
        batch = []
        for _ in range(bsz):
            toks = [rng.randrange(min(vocab, 256)) for _ in range(seq_len + 1)]
            batch.append((
                tuple(toks[:-1]),
                tuple(toks[1:]),
                tuple([1.0 / seq_len] * seq_len),
            ))

        for _ in range(hp.throughput_warmup):
            bptt_batch_update(probe_model, batch, grad_clip = hp.grad_clip)

        t0 = time.perf_counter()
        total_toks = 0
        for _ in range(hp.throughput_iters):
            _, n_tok = bptt_batch_update(probe_model, batch, grad_clip = hp.grad_clip)
            total_toks += n_tok
        dt = max(time.perf_counter() - t0, 1e-9)

        results[f'tput_b{bsz}_tok_s'] = total_toks / dt
        results[f'peak_mlx_mb_b{bsz}'] = mx.get_peak_memory() / (1024.0 * 1024.0)
        results[f'active_mlx_mb_b{bsz}'] = mx.get_active_memory() / (1024.0 * 1024.0)
        del probe_model

    gc.collect()
    mx.clear_cache()
    return results

def run_w27_arm_seed(
    spec: dict[str, Any],
    seed: int,
    dataset: dict[str, Any],
    hp: W27Hyperparams,
) -> dict[str, Any]:
    config = spec['config']
    merges = spec['merges']

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    model = build_stack_model(config, model_seed = seed, merges = merges)
    breakdown = model.param_breakdown()
    total_params = breakdown['total']
    enc_dec_share = breakdown['enc_dec'] / float(total_params)
    param_opt_mb = (3.0 * 4.0 * total_params) / (1024.0 * 1024.0)

    train_tokens = 0
    losses: list[float] = []
    t_train = time.perf_counter()
    for batch in dataset['batches']:
        loss_val, n_tok = bptt_batch_update(model, batch, grad_clip = hp.grad_clip)
        losses.append(loss_val)
        train_tokens += n_tok
    train_sec = max(time.perf_counter() - t_train, 1e-9)
    train_peak_mlx_mb = mx.get_peak_memory() / (1024.0 * 1024.0)

    assoc = evaluate_w27_assoc_probes(model, dataset['eval_assoc'])
    multihop = evaluate_w27_multihop_probes(model, dataset['eval_multihop'])
    t_bpb = time.perf_counter()
    prose = benchmark.bpb_score(model, dataset['eval_prose'])
    bpb_sec = max(time.perf_counter() - t_bpb, 1e-9)

    live_choice = 0.5 * (assoc['choice_acc'] + multihop['choice_acc'])
    live_exact = 0.5 * (assoc['exact_acc'] + multihop['exact_acc'])
    opt_step = int(model.optimizer.opt.state['step'].item())
    del model

    tput = measure_batched_throughput(config, merges, seed, hp)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        'arm': spec['arm'],
        'vocab_regime': spec['vocab_regime'],
        'vocab_size': spec['vocab_size'],
        'arch': spec['arch'],
        'tying': spec['tying'],
        'tie_weights': bool(config['tie_weights']),
        'seed': seed,
        'dim': int(config['dim']),
        'block_stack': list(config['block_stack']),
        'param_breakdown': breakdown,
        'param_count': total_params,
        'opt_step': opt_step,
        'train_tokens': train_tokens,
        'train_updates': len(dataset['batches']),
        'final_loss': losses[-1],
        'metrics': {
            'total_params': float(total_params),
            'enc_dec_params': float(breakdown['enc_dec']),
            'trunk_params': float(breakdown['trunk']),
            'enc_dec_share': enc_dec_share,
            'param_opt_mb': param_opt_mb,
            'train_peak_mlx_mb': train_peak_mlx_mb,
            'peak_rss_mb': rss_mb,
            'prose_bpb': float(prose['full']['bpb']),
            'live_recall_choice': live_choice,
            'live_recall_exact': live_exact,
            'assoc_choice': assoc['choice_acc'],
            'assoc_exact': assoc['exact_acc'],
            'multihop_hop1': multihop['hop1_acc'],
            'multihop_choice': multihop['choice_acc'],
            'multihop_exact': multihop['exact_acc'],
            'train_tokens_per_sec': train_tokens / train_sec,
            'train_sec': train_sec,
            'eval_sec': assoc['eval_sec'] + multihop['eval_sec'] + bpb_sec,
            **tput,
        },
        'raw_counts': {
            'assoc': {k: assoc[k] for k in ('choice_hits', 'exact_hits', 'total')},
            'multihop': {k: multihop[k] for k in ('choice_hits', 'exact_hits', 'total')},
        },
    }

def summarize_w27_benchmark(
    runs: list[dict[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    by_arm: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARM_ORDER_W27}
    for row in runs:
        by_arm[row['arm']][row['seed']] = row

    metric_names = list(runs[0]['metrics'].keys())
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER_W27:
        ordered = [by_arm[arm][s] for s in seeds]
        stats: dict[str, Any] = {
            'vocab_regime': ordered[0]['vocab_regime'],
            'vocab_size': ordered[0]['vocab_size'],
            'arch': ordered[0]['arch'],
            'tying': ordered[0]['tying'],
            'tie_weights': ordered[0]['tie_weights'],
            'dim': ordered[0]['dim'],
            'param_breakdown': ordered[0]['param_breakdown'],
            'param_count': ordered[0]['param_count'],
            'train_tokens': ordered[0]['train_tokens'],
            'train_updates': ordered[0]['train_updates'],
            'metrics': {},
        }
        for name in metric_names:
            vals = [row['metrics'][name] for row in ordered]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
            stats['metrics'][name] = {'mean': mean, 'sd': sd, 'values': vals}
        arm_summaries[arm] = stats

    # Within each (vocab, arch): tied_iso_dim vs untied, tied_iso_total vs untied, tied_iso_total vs tied_iso_dim
    # Plus cross-arch at matched param budget: tmt0x3+swa:untied vs tmt0:untied, tmt0x3+swa:tied_iso_total vs tmt0:tied_iso_total
    pairs: list[tuple[str, str]] = []
    for vocab in VOCAB_REGIMES:
        for arch in ARCH_NAMES:
            pairs.append((f'{vocab}:{arch}:tied_iso_dim', f'{vocab}:{arch}:untied'))
            pairs.append((f'{vocab}:{arch}:tied_iso_total', f'{vocab}:{arch}:untied'))
            pairs.append((f'{vocab}:{arch}:tied_iso_total', f'{vocab}:{arch}:tied_iso_dim'))
        pairs.append((f'{vocab}:tmt0x3+swa:untied', f'{vocab}:tmt0:untied'))
        pairs.append((f'{vocab}:tmt0x3+swa:tied_iso_total', f'{vocab}:tmt0:tied_iso_total'))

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

    iso_total_spreads: dict[str, float] = {}
    for vocab in VOCAB_REGIMES:
        for arch in ARCH_NAMES:
            u = arm_summaries[f'{vocab}:{arch}:untied']['param_count']
            t = arm_summaries[f'{vocab}:{arch}:tied_iso_total']['param_count']
            iso_total_spreads[f'{vocab}:{arch}'] = abs(t - u) / float(u)

    return {
        'seeds': list(seeds),
        'iso_total_spreads': iso_total_spreads,
        'arms': arm_summaries,
        'paired_holm': paired_holm,
    }

def _run_seed_worker(args: tuple[int, dict[str, dict[str, Any]], list[tuple[int, int]], W27Hyperparams]) -> list[dict[str, Any]]:
    seed, specs, bpe_merges, hp = args
    datasets = build_w27_seed_datasets(seed, hp, bpe_merges)
    rows: list[dict[str, Any]] = []
    tokens_by_regime: dict[str, int] = {}

    for arm in ARM_ORDER_W27:
        spec = specs[arm]
        regime = spec['vocab_regime']
        row = run_w27_arm_seed(spec, seed, datasets[regime], hp)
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
            f"[seed={seed} {arm:32s}] dim={row['dim']:2d} p={row['param_count']:6d} "
            f"share={m['enc_dec_share']*100:4.1f}% bpb={m['prose_bpb']:.3f} "
            f"1h={m['assoc_choice']*100:5.1f}% 2h={m['multihop_choice']*100:5.1f}% "
            f"B32={m['tput_b32_tok_s']:6.0f} ({m['train_sec']:.1f}s)",
            flush = True,
        )
    return rows

def run_w27_benchmark(
    *,
    mode: Literal['dev', 'held_out'],
    seeds: Sequence[int],
    output_path: Path,
    hp: W27Hyperparams = W27Hyperparams(),
    workers: int = 1,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    checked_seeds = verify_w27_seed_split(seeds, mode)
    dest = Path(output_path)
    if mode == 'held_out':
        validation.require(
            not dest.exists(),
            f'single-attempt held-out guard: output artifact already exists at {dest}',
        )
        validation.require(lock_path is not None, 'held_out mode requires an O_EXCL lock_path')
        acquire_held_out_lock(Path(lock_path))
    dest.parent.mkdir(parents = True, exist_ok = True)
    validation.positive(workers, 'workers')

    specs, bpe_merges = build_w27_arm_specs(hp)

    runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    jobs = [(seed, specs, bpe_merges, hp) for seed in checked_seeds]
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            runs.extend(_run_seed_worker(job))
    else:
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = min(workers, len(jobs)), mp_context = ctx) as pool:
            for seed_rows in pool.map(_run_seed_worker, jobs):
                runs.extend(seed_rows)

    summary = summarize_w27_benchmark(runs, checked_seeds)
    payload = {
        'wave': 27,
        'partner_experiment': 'R-W27-HYDROGEN-D41-WEIGHT-TYING-BATCH',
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

def format_w27_summary_table(payload: dict[str, Any]) -> str:
    arms = payload['summary']['arms']
    spreads = payload['summary']['iso_total_spreads']
    lines = [
        f"mode={payload['mode']} seeds={payload['seeds']} wall={payload['wall_sec']:.1f}s "
        f"spreads={{ {', '.join(f'{k}: {v*100:.2f}%' for k, v in spreads.items())} }}",
        f"{'arm':32s} {'dim':>3s} {'params':>7s} {'share':>6s} {'bpb':>6s} {'1hop':>6s} {'2hop':>6s} {'B1':>6s} {'B8':>6s} {'B32':>6s} {'pkMB':>6s}",
    ]
    for arm in ARM_ORDER_W27:
        info = arms[arm]
        m = info['metrics']
        lines.append(
            f"{arm:32s} {info['dim']:3d} {info['param_count']:7d} "
            f"{m['enc_dec_share']['mean']*100:5.1f}% "
            f"{m['prose_bpb']['mean']:6.3f} "
            f"{m['assoc_choice']['mean']*100:5.1f}% "
            f"{m['multihop_choice']['mean']*100:5.1f}% "
            f"{m['tput_b1_tok_s']['mean']:6.0f} "
            f"{m['tput_b8_tok_s']['mean']:6.0f} "
            f"{m['tput_b32_tok_s']['mean']:6.0f} "
            f"{m['train_peak_mlx_mb']['mean']:6.2f}"
        )
    return '\n'.join(lines)

def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    defaults = W27Hyperparams()
    parser = argparse.ArgumentParser(description = 'Wave 27 D#41 Weight Tying + Batching Benchmark')
    parser.add_argument('--mode', choices = ('dev', 'held_out'), required = True)
    parser.add_argument('--seeds', type = int, nargs = '+', default = None)
    parser.add_argument('--output', type = Path, required = True)
    parser.add_argument('--lock', type = Path, default = Path('runs/held_out_w27_d41_weight_tying.lock'))
    parser.add_argument('--lr', type = float, default = defaults.lr)
    parser.add_argument('--updates', type = int, default = defaults.updates)
    parser.add_argument('--batch-mult', type = int, default = defaults.batch_mult)
    parser.add_argument('--tmt0-base-dim', type = int, default = defaults.tmt0_base_dim)
    parser.add_argument('--workers', type = int, default = 1)
    args = parser.parse_args(argv)

    seeds = tuple(args.seeds) if args.seeds is not None else (W27_DEV_SEEDS if args.mode == 'dev' else W27_HELD_OUT_SEEDS)
    if args.mode == 'held_out':
        hp = defaults
        lock_path = args.lock
    else:
        hp = W27Hyperparams(
            tmt0_base_dim = args.tmt0_base_dim,
            lr = args.lr,
            updates = args.updates,
            batch_mult = args.batch_mult,
        )
        lock_path = None

    payload = run_w27_benchmark(
        mode = args.mode,
        seeds = seeds,
        output_path = args.output,
        hp = hp,
        workers = args.workers,
        lock_path = lock_path,
    )
    print(format_w27_summary_table(payload), flush = True)

if __name__ == '__main__':
    main()
