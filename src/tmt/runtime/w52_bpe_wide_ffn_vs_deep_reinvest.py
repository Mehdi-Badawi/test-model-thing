"""Wave 52 protocol: BPE tokenizer, single-use held-out journal, and statistics."""

import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import errno
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.w52_bpe_wide_ffn_vs_deep_reinvest import (
    ARMS, BANK_ARMS, BLOCK_PLAN, DIM, KEY_DIM, MERGES, SLOTS, STOP, VOCAB,
    DEEP, PURE_UNTIED, REGISTERED_COUNTS, RESHEAD_BASE, SOFT_UNTIED, WIDE_FFN, WIDE_GDN,
    TokenModel, gates_from_counts, parameter_count, training_loss,
)
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = '3c28e2cd7ab53fa3931715945b63bc4e272bfb97'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest')
LOCK = ROOT / 'held_out_w52.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest.md'
PREREG = 'docs/w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w52_bpe_wide_ffn_vs_deep_reinvest.py', 'src/tmt/runtime/w52_bpe_wide_ffn_vs_deep_reinvest.py',
    'scripts/run_w52_bpe_wide_ffn_vs_deep_reinvest.py', 'test/runtime/test_w52_bpe_wide_ffn_vs_deep_reinvest.py', PREREG,
)
HELDOUT_SEEDS = (9941001, 9941012, 9941023, 9941034, 9941045, 9941056, 9941067, 9941078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
GATE_LAGS = (48, 80, 128)
MAX_CONTROL_RECALL = 0.45
COLLAPSE_RECALL = 0.40
_PATH_MAX = 4095
HELDOUT_WORKERS = 2
HELDOUT_SECONDS = 2400
HELDOUT_ARM_ORDER = (WIDE_GDN, DEEP, WIDE_FFN, RESHEAD_BASE, SOFT_UNTIED, PURE_UNTIED)
DF = len(HELDOUT_SEEDS) - 1
QUERY = 176
QUERY_MARKER = ord('?')
SUPPORT_STRIDE = 3
TRAIN_JITTER = (4, 8, 8, 8)
KEYS = b'ABCDEFGHIJKLMNOP'
TARGET_MARKER = ord(':')
DECOY_MARKER = ord(';')
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,:;'
# Keys, values and the three markers must each stay one token under any BPE merge list.
RESERVED = frozenset(KEYS + VALUES + bytes((TARGET_MARKER, DECOY_MARKER, QUERY_MARKER)))
CONTRASTS = (
    (WIDE_FFN, DEEP), (WIDE_GDN, DEEP), (WIDE_FFN, WIDE_GDN),
    (WIDE_FFN, SOFT_UNTIED), (WIDE_GDN, SOFT_UNTIED), (DEEP, SOFT_UNTIED),
    (WIDE_FFN, RESHEAD_BASE), (WIDE_GDN, RESHEAD_BASE), (DEEP, RESHEAD_BASE),
    (RESHEAD_BASE, SOFT_UNTIED), (SOFT_UNTIED, PURE_UNTIED),
)
OVERWRITE_METRICS = ('overwrite_latest', 'overwrite_stale', 'overwrite_pair')
ALPHA = 0.05
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': (*RECALL_METRICS, 'beyond_window', *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 16
STREAM_TOKENS = 256
READER_KINDS = dict(zip(ARMS, ('none', *('soft_ortho',) * 5), strict=True))
HEAD_KINDS = dict(zip(ARMS, ('untied', 'untied', *('reshead',) * 4), strict=True))
PROSE_SOURCES = {
    'train': (
        'docs/w26-d51-diffusion-blocks-recurrent.md',
        'docs/w27-d51-unequal-blocks-hnet.md',
        'docs/w28-d41-decoupled-tied-head.md',
        'docs/w29-i48-d52-content-addressed-kv-swa.md',
        'docs/w30-d52-salience-kv-overload-multibind.md',
        'docs/w31-d41-partial-vocab-high-power.md',
        'docs/w33-d52-nonadjacent-layout-generalization.md',
        'docs/w36-d49-hard-span-kv-starvation.md',
    ),
    'dev': ('docs/w38b-i15-d52-kg-2hop-clean.md',),
    'held_out': ('docs/w39-d41-bpe-long-horizon-tying.md', 'docs/w28-i48-beyond-window-landmark-swa.md'),
}
SMOOTHING = 0.5


@dataclass(frozen=True)
class Settings:
    updates: int = 500
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 24
    per_lag: int = 128
    learning_rate: float = 0.003
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False
    max_wall_seconds: int = HELDOUT_SECONDS


SETTINGS = Settings()


# Deterministic byte-level BPE, fit on training prose only ---------------------------------

PRETOKEN = re.compile(rb' ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+')


def fit_bpe(records):
    """Learn exactly MERGES merges from training records. Reserved bytes never join a merge."""
    words = collections.Counter()
    for record in records:
        words.update(PRETOKEN.findall(record.encode('utf-8') + b'\n'))
    blocked = [value in RESERVED for value in range(256)] + [False] * (1 + MERGES)
    sequences = {word: list(word) for word in sorted(words)}
    counts = collections.Counter()
    where = collections.defaultdict(set)

    def pairs(sequence):
        return [pair for pair in zip(sequence, sequence[1:]) if not (blocked[pair[0]] or blocked[pair[1]])]

    for word, sequence in sequences.items():
        for pair in pairs(sequence):
            counts[pair] += words[word]
            where[pair].add(word)
    merges = []
    for _ in range(MERGES):
        live = [pair for pair, count in counts.items() if count > 0]
        require(bool(live), f'training prose supports only {len(merges)} merges')
        pair = max(live, key=lambda item: (counts[item], -item[0], -item[1]))
        require(counts[pair] >= 2, f'training prose supports only {len(merges)} merges')
        new_id = 257 + len(merges)
        merges.append(pair)
        for word in sorted(where.pop(pair)):
            sequence = sequences[word]
            if pair not in zip(sequence, sequence[1:]):
                continue
            for old in pairs(sequence):
                counts[old] -= words[word]
            merged, cursor = [], 0
            while cursor < len(sequence):
                if cursor + 1 < len(sequence) and (sequence[cursor], sequence[cursor + 1]) == pair:
                    merged.append(new_id)
                    cursor += 2
                else:
                    merged.append(sequence[cursor])
                    cursor += 1
            sequences[word] = merged
            for new in pairs(merged):
                counts[new] += words[word]
                where[new].add(word)
        counts.pop(pair, None)
    return tuple(merges)


class Tokenizer:
    """Lossless byte-level BPE. Token 256 is the stop/boundary token and never appears in text."""

    def __init__(self, merges):
        merges = tuple((int(left), int(right)) for left, right in merges)
        require(len(merges) == MERGES, f'tokenizer needs exactly {MERGES} merges')
        self.merges = merges
        self.rank = {pair: index for index, pair in enumerate(merges)}
        self.pieces = [bytes([value]) for value in range(256)] + [b'']
        for index, (left, right) in enumerate(merges):
            require(max(left, right) < 257 + index and STOP not in (left, right), 'invalid merge list')
            self.pieces.append(self.pieces[left] + self.pieces[right])
        require(len(self.pieces) == VOCAB, 'tokenizer vocabulary size mismatch')
        self._cache = {}

    def _word(self, word):
        cached = self._cache.get(word)
        if cached is None:
            sequence = list(word)
            while len(sequence) > 1:
                best = min(zip(sequence, sequence[1:]), key=lambda pair: self.rank.get(pair, MERGES))
                if best not in self.rank:
                    break
                merged, cursor = [], 0
                while cursor < len(sequence):
                    if cursor + 1 < len(sequence) and (sequence[cursor], sequence[cursor + 1]) == best:
                        merged.append(257 + self.rank[best])
                        cursor += 2
                    else:
                        merged.append(sequence[cursor])
                        cursor += 1
                sequence = merged
            cached = self._cache[word] = tuple(sequence)
        return cached

    def encode(self, data):
        words = PRETOKEN.findall(data)
        require(b''.join(words) == data, 'pretokenizer dropped bytes')
        return [token for word in words for token in self._word(word)]

    def decode(self, tokens):
        return b''.join(self.pieces[token] for token in tokens)

    def sha256(self):
        return hashlib.sha256(_json({'merges': self.merges})).hexdigest()


def verify_reserved_tokens(tokenizer):
    """Every key, value and marker byte is exactly one unmerged token, whatever surrounds it."""
    require(all(RESERVED.isdisjoint(piece) for piece in tokenizer.pieces[257:]),
            'a merge contains a reserved byte')
    for value in sorted(RESERVED):
        for context in (b'', b'a', b'ab ', b' the ', b'\n', b'.', b'Q', b'12'):
            data = context + bytes([value]) + context
            tokens = tokenizer.encode(data)
            require(tokenizer.decode(tokens) == data and tokens.count(value) == 1,
                    f'reserved byte {value} merged')
    return True


def _record_tokens(tokenizer, record):
    data = record.encode('utf-8') + b'\n'
    tokens = [STOP, *tokenizer.encode(data)]
    require(tokenizer.decode(tokens) == data, 'BPE encoding is not lossless')
    return tokens


# Prose, baselines and episodes ------------------------------------------------------------

def _read_prose(split, *, freeze=None, audit=False):
    """Read pinned documents for calibration, the lock owner, or journal verification."""
    if split == 'held_out':
        pin = recover_freeze()
        require(pin['freeze'] == freeze and (audit or pin['pid'] == os.getpid()),
                'held-out prose requires the acquired freeze lock')
    documents = {}
    for path in PROSE_SOURCES[split]:
        text = _git('show', f'{BASE}:{path}')
        text = re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*', '', text)
        records = []
        for paragraph in re.split(r'\n\s*\n', text):
            if not paragraph or not paragraph[0].isalpha():
                continue
            paragraph = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', paragraph)
            paragraph = ' '.join(paragraph.replace('`', '').replace('**', '').split())
            if len(paragraph.encode('utf-8')) >= 64 and paragraph[-1:] in '.!?':
                records.append(paragraph)
        require(bool(records), f'no prose records in {path}')
        documents[path] = tuple(records)
    return documents


def _paragraphs(documents):
    return tuple(record for document in documents.values() for record in document)


def _prose_overlap(record, earlier):
    candidate = record.casefold().encode('utf-8')
    sentences = set(re.split(rb'(?<=[.!?])\s+', candidate))
    return any(candidate in old or old in candidate or sentences.intersection(
        re.split(rb'(?<=[.!?])\s+', old)) for old in earlier)


def _check_disjoint(scoring, *seen):
    require(all(scoring.keys().isdisjoint(documents) for documents in seen),
            'prose splits reuse a source document')
    earlier = [record.casefold().encode('utf-8') for documents in seen for record in _paragraphs(documents)]
    require(not any(_prose_overlap(record, earlier) for record in _paragraphs(scoring)),
            'prose splits overlap in normalized paragraph or sentence bytes')


def _heldout_prose(freeze, train, dev, *, audit=False):
    candidates = _read_prose('held_out', freeze=freeze, audit=audit)
    prior = [record.casefold().encode('utf-8') for record in (*_paragraphs(train), *_paragraphs(dev))]
    filtered = {}
    for path, records in candidates.items():
        kept = tuple(record for record in records if not _prose_overlap(record, prior))
        filtered[path] = kept
        prior.extend(record.casefold().encode('utf-8') for record in kept)
    require(len(filtered) == 2 and all(filtered.values()), 'held-out prose needs two disjoint documents')
    _check_disjoint(filtered, train, dev)
    first, second = ({path: records} for path, records in filtered.items())
    _check_disjoint(first, second)
    excluded = len(_paragraphs(candidates)) - len(_paragraphs(filtered))
    return filtered, excluded


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _corpus_manifest(documents):
    return {path: {'records': len(records), 'bytes': len(_corpus_bytes(records)),
                   'sha256': hashlib.sha256(_corpus_bytes(records)).hexdigest()}
            for path, records in documents.items()}


def _baseline_prose(train, corpus):
    """Training-only add-0.5 byte unigram and bigram scores over every byte of each record.

    A record is its UTF-8 bytes plus one LF. The first byte conditions on the boundary context
    (token 256), exactly like the model. Token boundaries never change which bytes are scored.
    """
    unigram = [0] * 256
    bigram = [[0] * 256 for _ in range(257)]
    for record in train:
        data = record.encode('utf-8') + b'\n'
        for byte in data:
            unigram[byte] += 1
        for context, byte in zip((STOP, *data), data):
            bigram[context][byte] += 1
    total = sum(unigram) + 256 * SMOOTHING
    context_totals = [sum(counts) + 256 * SMOOTHING for counts in bigram]
    unigram_nats, bigram_nats = [], []
    for record in corpus:
        data = record.encode('utf-8') + b'\n'
        for context, byte in zip((STOP, *data), data):
            unigram_nats.append(math.log(total / (unigram[byte] + SMOOTHING)))
            bigram_nats.append(math.log(context_totals[context] / (bigram[context][byte] + SMOOTHING)))
    unats = math.fsum(unigram_nats)
    return {'bytes': len(unigram_nats), 'unigram_nll_nats': unats, 'ubits': unats / math.log(2),
            'bigram_nll_nats': math.fsum(bigram_nats)}


def episode(rng, lag, answer, overwrite):
    """Generate one query, with independent current values and two genuine revisions.

    Every symbol is one reserved token, so all six arms see the identical token episode.
    """
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    order = rng.sample(list(KEYS), len(KEYS))
    keys, decoys = order[:4], order[4:]
    queried = rng.choice(keys)
    other_keys = [key for key in keys if key != queried]
    revised = (queried, rng.choice(other_keys)) if overwrite else rng.sample(other_keys, 2)
    anchor = QUERY - lag
    # Place all current bindings on the same randomly filled grid. The revision
    # positions precede every current binding, regardless of role.
    grid = range(2 + (anchor - 2) % SUPPORT_STRIDE, QUERY - 1, SUPPORT_STRIDE)
    stale_limit = min(anchor - 24, grid[-17])
    stale_positions = rng.sample([position for position in grid if position <= stale_limit], 2)
    available = [position for position in grid if position > max(stale_positions) and position != anchor]
    positions = dict(zip(other_keys + decoys, rng.sample(available, len(KEYS) - 1), strict=True))
    positions[queried] = anchor
    latest = [positions[key] for key in keys]
    values = {key: VALUES[answer] if key == queried else rng.choice(VALUES) for key in keys}
    records = dict(zip(latest, ((key, TARGET_MARKER, values[key]) for key in keys), strict=True))
    old_values = {}
    for key, position in zip(revised, stale_positions, strict=True):
        old_values[key] = rng.choice([value for value in VALUES if value != values[key]])
        records[position] = (key, TARGET_MARKER, old_values[key])

    for key in decoys:
        records[positions[key]] = (key, DECOY_MARKER, rng.choice(VALUES))
    occupied = {QUERY - 1, QUERY}
    for position in records:
        occupied.update((position - 2, position - 1, position))
    for position in rng.sample([i for i in range(QUERY) if i not in occupied], 12):
        tokens[position] = rng.choice(VALUES)
    for position, binding in records.items():
        tokens[position - 2:position + 1] = bytes(binding)
    tokens[QUERY - 1] = QUERY_MARKER
    tokens[QUERY] = queried
    supports = sorted(records)
    return list(tokens), supports, supports.index(QUERY - lag), latest, (
        VALUES.index(old_values[queried]) if overwrite else -1)


def _evaluation_batches(seed, per_lag, *, repeat=False):
    # Primary streams retain the Wave 49 namespace for dev comparability.
    namespace = 'w52:recall-control-repeat' if repeat else 'w49:recall-eval'
    rng = random.Random(f'{namespace}:{seed}')
    for lag in LAGS:
        grid = [(answer, overwrite) for answer in range(4) for overwrite in (False, True)] * (per_lag // 8)
        rng.shuffle(grid)
        probes = [episode(rng, lag, answer, overwrite) for answer, overwrite in grid]
        yield str(lag), mx.array([probe[0] for probe in probes]), mx.array([answer for answer, _ in grid]), (
            mx.array([probe[-1] for probe in probes]))


def _count(correct, total):
    return {'correct': correct, 'total': total, 'rate': correct / total}


def _recall(model, seed, per_lag, *, repeat=False):
    counts = {}
    latest = stale = pair = 0
    choices = mx.array(list(VALUES))
    for lag, tokens, labels, old in _evaluation_batches(seed, per_lag, repeat=repeat):
        correct = 0
        for start in range(0, len(tokens), RECALL_EVAL_BATCH):
            batch = slice(start, start + RECALL_EVAL_BATCH)
            logits = model.decode(model.features(tokens[batch])[:, -1])[:, choices]
            predicted = mx.argmax(logits, axis=-1)
            revised = old[batch] >= 0
            right = predicted == labels[batch]
            correct += int(mx.sum(right).item())
            latest += int(mx.sum(revised & right).item())
            stale += int(mx.sum(revised & (predicted == old[batch])).item())
            index = mx.arange(logits.shape[0])
            latest_logit = logits[index, labels[batch]]
            stale_logit = logits[index, mx.maximum(old[batch], 0)]
            wins = (latest_logit > stale_logit) | ((latest_logit == stale_logit) & (labels[batch] < old[batch]))
            pair += int(mx.sum(revised & wins).item())
        counts[lag] = _count(correct, len(tokens))
    counts.update({name: _count(value, len(LAGS) * per_lag // 2)
                   for name, value in zip(OVERWRITE_METRICS, (latest, stale, pair), strict=True)})
    return counts


def _prose(model, corpus_tokens, corpus_bytes):
    """Total token NLL. Every token, hence every raw byte, is scored from the boundary context."""
    nats, count = 0.0, 0
    for tokens, size in zip(corpus_tokens, corpus_bytes, strict=True):
        sequence = mx.array([tokens])
        logits = model(sequence[:, :-1])
        nats += float(nn.losses.cross_entropy(logits, sequence[:, 1:], reduction='sum').item())
        count += size
    return {'nll_nats': nats, 'bytes': count}


def _array_bytes(tree):
    if isinstance(tree, mx.array):
        return tree.nbytes
    if tree is None:
        return 0
    return sum(_array_bytes(item) for item in tree)


def _stream(model, tokens):
    require(len(tokens) >= STREAM_TOKENS, 'prose corpus is too short for the registered stream')
    tokens = mx.array(tokens[:STREAM_TOKENS])
    state = model.initial_state()
    logits, warmup_state = model.step(tokens[0], state)
    mx.eval(logits, warmup_state)
    started = time.perf_counter()
    attention_peak = recurrent_peak = 0
    for position in range(STREAM_TOKENS):
        logits, state = model.step(tokens[position], state)
        mx.eval(logits, state)
        attention_peak = max(attention_peak, _array_bytes(state[2]))
        recurrent_peak = max(recurrent_peak, _array_bytes(state[:2]))
    seconds = time.perf_counter() - started
    used = int(mx.sum(state[2][1][:, -1] > 0).item()) if model.attention is not None else 0
    return {'tokens': STREAM_TOKENS, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


PARITY_SIGMA = 0.5


def parity_report(arms=ARMS, length=QUERY + 1, seed=11):
    """Future-token influence and streaming-versus-sequence parity for each arm.

    Reports the maximum absolute logit difference in float32 and float64, at default initialisation and after
    additive Gaussian noise (sigma 0.5), and the maximum change in earlier logits when later tokens change.
    """
    report = {}
    sequence, *_ = episode(random.Random(89), 128, 2, True)
    cut = 120 * length // len(sequence)
    tokens = mx.array(sequence[:cut] + [300 + 11 * index % 700 for index in range(length - cut)])
    pivots = sorted({1, length // 6, length // 3, length // 2, length - 1})
    for arm in arms:
        entry = {'future_influence': 0.0}
        for dtype, name in ((mx.float32, 'float32'), (mx.float64, 'float64')):
            for sigma, label in ((0.0, 'init'), (PARITY_SIGMA, 'noise')):
                mx.random.seed(seed)
                model = TokenModel(arm)
                if sigma:
                    model.update(tree_unflatten([
                        (name_, value + sigma * mx.random.normal(value.shape))
                        for name_, value in tree_flatten(model.trainable_parameters())]))
                if dtype == mx.float64:
                    model.set_dtype(mx.float64, lambda current: current == mx.float32)
                expected = model(tokens[None, :])[0]
                require(expected.dtype == dtype and mx.all(mx.isfinite(expected)).item(),
                        f'invalid {name} parity output for {arm}')
                for pivot in pivots:
                    changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % VOCAB])
                    drift = mx.max(mx.abs(model(changed[None, :])[0][:pivot] - expected[:pivot])).item()
                    require(math.isfinite(drift), f'nonfinite causality drift for {arm}')
                    entry['future_influence'] = max(entry['future_influence'], drift)
                state = model.initial_state()
                logits = []
                for token in tokens:
                    output, state = model.step(token, state)
                    mx.eval(output, state)
                    logits.append(output)
                error = mx.max(mx.abs(mx.stack(logits) - expected)).item()
                require(math.isfinite(error), f'nonfinite stream parity error for {arm}')
                entry[f'{name}_{label}'] = error
        report[arm] = entry
    return report


def _control(model, seed, arm, per_lag, *, repeat=False):
    counts = _recall(model, seed, per_lag, repeat=repeat)
    lags = {str(lag) for lag in LAGS}
    require(lags.issubset(counts) and all(_valid_rate(counts[lag], per_lag)
                                        and counts[lag]['rate'] < MAX_CONTROL_RECALL for lag in lags),
            f'untrained recall control reached 45% or has invalid counts for seed {seed}, arm {arm}')
    return counts


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(TokenModel(arm), seed, arm, SETTINGS.per_lag, repeat=mode == 'dev_repeat')}


def _scoring_inputs(tokenizer, corpus):
    tokens = [_record_tokens(tokenizer, record) for record in corpus]
    return tokens, [len(record.encode('utf-8')) + 1 for record in corpus]


def _run_arm(job):
    seed, arm, settings, merges, train, corpus, expected_control = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = TokenModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, arm, settings.per_lag)
    require(control == expected_control, 'untrained control differs from the pre-training check')
    tokenizer = Tokenizer(merges)
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w49:recall-train:{seed}')
    prose_rng = random.Random(f'w49:prose-train:{seed}')
    prose = [tokens for tokens in (_record_tokens(tokenizer, record) for record in train)
             if len(tokens) > settings.prose_window + 1]
    require(len(prose) > 0, 'no training record is long enough for the prose window')
    train_started = time.perf_counter()
    for update in range(settings.updates):
        grid = [(LAGS[(update + i) % 4], i // 4, bool((update // 4 + i // 4) % 2))
                for i in range(settings.recall_batch)]
        # Cycle all answer/revision combinations across successive batches.
        grid = [(lag, (target + update) % 4, overwrite) for lag, target, overwrite in grid]
        training.shuffle(grid)
        sampled = (episode(training, lag + training.randint(-TRAIN_JITTER[LAGS.index(lag)],
                                                          TRAIN_JITTER[LAGS.index(lag)]), target, overwrite)
                   for lag, target, overwrite in grid)
        recall = [probe[0] for probe in sampled]
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(line[start:start + settings.prose_window + 1])
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array([target for _, target, _ in grid]),
                                        mx.array(excerpts), choices)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    corpus_tokens, corpus_bytes = _scoring_inputs(tokenizer, corpus)
    stream = _stream(model, [token for tokens in corpus_tokens for token in tokens if token != STOP])
    used = stream.pop('bank_slots_used')
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.per_lag), 'prose': _prose(model, corpus_tokens, corpus_bytes),
           'stream': stream, 'train_seconds': train_seconds, 'last_loss': loss.item(),
           'bank': {'capacity': SLOTS if arm in BANK_ARMS else 0, 'used': used},
           'reader': {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'untrained': control}
    row['wall_seconds'] = time.perf_counter() - started
    return row


# Artifact paths, lock and journal ---------------------------------------------------------

def _raw_path(raw):
    require(isinstance(raw, str) and raw and '\x00' not in raw, 'path must be a nonempty raw string')
    try:
        encoded = raw.encode('utf-8', errors='strict')
    except UnicodeEncodeError as exc:
        raise ValidationError('path contains a UTF-16 surrogate') from exc
    require(len(encoded) <= _PATH_MAX, f'raw path exceeds {_PATH_MAX} UTF-8 bytes')
    path = Path(raw)
    require(path.name, 'path must name a file')
    require(raw.startswith('/'), 'path must be absolute')
    parts = raw[1:].split('/')
    require(all(part not in ('', '.', '..') for part in parts), 'path must be canonical and name a file')
    require(all(len(part.encode('utf-8')) <= 255 for part in parts), 'path component exceeds 255 UTF-8 bytes')
    return path


def _lstat_scan(path, *, new):
    for entry in (*reversed(path.parents), path):
        try:
            mode = entry.lstat().st_mode
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(mode), f'symlink in artifact path {entry}')
        if entry == path:
            require(stat.S_ISREG(mode), f'artifact must name a regular file: {entry}')
            if new:
                raise FileExistsError(f'artifact already exists: {entry}')
        else:
            require(stat.S_ISDIR(mode), f'artifact parent is not a directory: {entry}')


def preflight_output(raw, *, nonce=None):
    output = _raw_path(raw)
    nonce = secrets.token_hex(8) if nonce is None else nonce
    require(re.fullmatch('[0-9a-f]{16}', nonce) is not None, 'sibling nonce must be 16 lowercase hex digits')
    _resolved_budget(output)
    _lstat_scan(output, new=True)
    require(not output.name.startswith(('.w40tmp', '.w45tmp', '.w46tmp', '.w52tmp')),
            'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w52tmp.{nonce}')
    _resolved_budget(temporary)
    _lstat_scan(temporary, new=True)
    return output, temporary


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=False)
    _resolved_budget(path)
    return path


def ensure_root(root, *, create=False):
    if create:
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            # mkdir honours the process umask. Pin the registered mode on a root this call created.
            # An existing root is never repaired. The checks below reject it unless it is already 0700.
            root.chmod(0o700)
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and info.st_mode & 0o022 == 0 and stat.S_IMODE(info.st_mode) == 0o700,
            'artifact root must be a non-symlink directory owned by the effective user with mode 0700')


def _resolved_budget(path):
    require(len(os.fsencode(path)) <= _PATH_MAX, f'artifact path exceeds {_PATH_MAX} filesystem bytes')
    require(len(os.fsencode(path.resolve())) <= _PATH_MAX, f'resolved path exceeds {_PATH_MAX} filesystem bytes')


def _json(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _write_all(fd, data):
    unwritten = memoryview(data)
    while unwritten:
        used = os.write(fd, unwritten)
        if used <= 0:
            raise OSError(errno.EIO, 'write made no progress')
        unwritten = unwritten[used:]


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _exclusive(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        # The creation mode is masked by the umask. Fix the registered 0600 on the descriptor itself.
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd


def publish(output, temporary, data):
    output = _raw_path(os.fspath(output))
    temporary = _raw_path(os.fspath(temporary))
    require(temporary.parent == output.parent and temporary != output, 'staging file must be a distinct sibling')
    _lstat_scan(output, new=True)
    ensure_root(output.parent)
    _resolved_budget(output)
    _resolved_budget(temporary)
    fd = _exclusive(temporary)
    failed = False
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(temporary, output)
    except BaseException:
        failed = True
        raise
    finally:
        try:
            temporary.unlink()
        except OSError:
            if not failed:
                raise
    _sync_directory(output.parent)


def write_json_excl(output, payload, *, temporary=None):
    if temporary is None:
        output, temporary = preflight_output(os.fspath(output))
    publish(output, temporary, _json(payload))


def acquire_lock(path, freeze, control_sha, dev_sha):
    require(_sha(freeze) and _digest(control_sha) and _digest(dev_sha), 'invalid execution lock digests')
    path = _raw_path(os.fspath(path))
    _resolved_budget(path)
    _lstat_scan(path, new=False)
    ensure_root(path.parent)
    fd = _exclusive(path)
    try:
        _write_all(fd, _json({'freeze': freeze, 'pid': os.getpid(), 'seeds': HELDOUT_SEEDS,
                              'controls_sha256': control_sha, 'dev_sha256': dev_sha}))
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(path.parent)


class JournalError(ValidationError):
    """The locked evidence could not be decoded or verified."""


def _loads(raw, message):
    """Parse strict JSON. Nesting, size and encoding failures become JournalError."""
    try:
        return json.loads(
            raw, parse_constant=_reject_constant, object_pairs_hook=_unique_object,
        )
    except (ValueError, UnicodeError, RecursionError, OverflowError, MemoryError) as exc:
        raise JournalError(message) from exc


def _reject_constant(name):
    raise ValueError(f'non-finite JSON constant {name}')


def _unique_object(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate JSON key')
    return dict(pairs)


def recover_freeze():
    ensure_root(ROOT)
    try:
        _lstat_scan(LOCK, new=False)
        info = LOCK.lstat()
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600,
                'execution lock must be owned by the effective user with mode 0600')
        raw = LOCK.read_bytes()
    except OSError as exc:
        raise JournalError('cannot read the execution lock') from exc
    pin = _loads(raw, 'cannot read the execution lock')
    if not (isinstance(pin, dict) and pin.keys() == {'freeze', 'pid', 'seeds', 'controls_sha256', 'dev_sha256'}
            and _sha(pin['freeze']) and _digest(pin['controls_sha256']) and _digest(pin['dev_sha256'])
            and type(pin['pid']) is int and pin['pid'] > 0
            and pin['seeds'] == list(HELDOUT_SEEDS) and _json(pin) == raw):
        raise JournalError('invalid execution lock')
    return pin


def _git(*args):
    git = shutil.which('git')
    require(git is not None, 'git executable unavailable for freeze verification')
    result = subprocess.run([git, *args], cwd=REPO, capture_output=True, encoding='utf-8')
    require(result.returncode == 0, f'git {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def verify_commit(freeze):
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', freeze).split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
    require(actual == {f'A\t{name}' for name in FREEZE_FILES}, 'freeze must contain exactly the five registered additions')
    require(_git('show', '-s', '--format=%an <%ae>', freeze)
            == 'Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>', 'unexpected freeze author')


def verify_freeze(freeze):
    verify_commit(freeze)
    require(_git('rev-parse', 'HEAD') == freeze, 'execution HEAD must equal the freeze commit')
    require(not _git('status', '--porcelain', '--untracked-files=all'), 'freeze checkout must be clean')


# Journal validation and statistics --------------------------------------------------------

def _metric(row, name):
    if name == 'beyond_window':
        return sum(_metric(row, f'recall@{lag}') for lag in GATE_LAGS) / len(GATE_LAGS)
    if name == 'prose_bpb':
        return row['prose']['nll_nats'] / (row['prose']['bytes'] * math.log(2))
    counts = row['counts'][name.removeprefix('recall@')]
    return counts['correct'] / counts['total']


def _valid_rate(record, total):
    if not isinstance(record, dict):
        return False
    hits, trials, rate = (record.get(name) for name in ('correct', 'total', 'rate'))
    if type(hits) is not int or type(trials) is not int or not 0 <= hits <= trials == total or trials == 0:
        return False
    return type(rate) in (int, float) and rate == hits / trials and set(record) == {'correct', 'total', 'rate'}


MAX_NLL_PER_BYTE = 64.0
MAX_SECONDS = 1e7
MAX_LOSS = 1e6


def _numeric(value):
    """A finite int or float. Python compares an arbitrarily large int to a float exactly, so 10**400 fails."""
    return (type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max
            and (value == 0 or abs(value) >= sys.float_info.min))


def _bounded(value, low, high):
    return _numeric(value) and low < value <= high


def _sha(text):
    return isinstance(text, str) and re.fullmatch('[0-9a-f]{40}', text) is not None


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _validate_counts(counts, per_lag, *, control=False):
    expected = {**dict.fromkeys(map(str, LAGS), per_lag),
                **dict.fromkeys(OVERWRITE_METRICS, len(LAGS) * per_lag // 2)}
    require(isinstance(counts, dict) and counts.keys() == expected.keys()
            and all(_valid_rate(counts[name], total) for name, total in expected.items()),
            'invalid journal recall counts or rate')
    latest, stale, pair = (counts[name]['correct'] for name in OVERWRITE_METRICS)
    require(latest + stale <= expected['overwrite_latest'] and latest <= pair
            and pair + stale <= expected['overwrite_latest'], 'inconsistent overwrite counts')
    hits = [counts[str(lag)]['correct'] for lag in LAGS]
    half = per_lag // 2
    require(sum(max(0, hit - half) for hit in hits) <= latest <= sum(min(hit, half) for hit in hits),
            'revised hits violate lag count bounds')
    if control:
        require(all(counts[str(lag)]['rate'] < MAX_CONTROL_RECALL for lag in LAGS),
                'invalid journal untrained control')


def _validate_baseline(baseline):
    require(isinstance(baseline, dict) and baseline.keys() == {'bytes', 'unigram_nll_nats', 'bigram_nll_nats', 'ubits'}
            and type(baseline['bytes']) is int and 0 < baseline['bytes'] < MAX_LOSS and all(
                _numeric(baseline[key]) and baseline[key] > 0 for key in ('unigram_nll_nats', 'bigram_nll_nats')
            ) and all(baseline[key] <= MAX_NLL_PER_BYTE * baseline['bytes'] for key in ('unigram_nll_nats', 'bigram_nll_nats'))
            and _numeric(baseline['ubits'])
            and baseline['ubits'] == baseline['unigram_nll_nats'] / math.log(2),
            'invalid journal prose baselines')


def _state_budget(arm):
    depth, rank, heads, _ = BLOCK_PLAN[arm]
    recurrent = 4 * (DIM + depth * heads * rank ** 2)
    if arm in BANK_ARMS:
        return 4 * (DIM + SLOTS * (2 * KEY_DIM + 1)), recurrent
    return 0, recurrent


def _validate_row(row, settings, *, mode, freeze, expected_bytes):
    fields = {'status', 'mode', 'freeze', 'arm', 'seed', 'params', 'backbone_params', 'bank', 'reader',
              'counts', 'untrained', 'prose', 'stream', 'train_seconds', 'wall_seconds', 'last_loss', 'baselines'}
    require(isinstance(row, dict) and row.keys() == fields, 'invalid journal row schema')
    require(row['status'] == 'complete' and row['mode'] == mode and row['freeze'] == freeze,
            'invalid journal status, mode or freeze')
    arm = row['arm']
    require(isinstance(arm, str) and arm in ARMS and type(row['seed']) is int, 'invalid journal seed or arm')
    require(all(type(row[name]) is int and row[name] > 0 for name in ('params', 'backbone_params'))
            and (row['params'], row['backbone_params']) == REGISTERED_COUNTS[arm],
            'invalid journal parameter counts')
    capacity = SLOTS if arm in BANK_ARMS else 0
    bank = row['bank']
    require(isinstance(bank, dict) and bank.keys() == {'capacity', 'used'}
            and all(type(value) is int for value in bank.values())
            and bank['capacity'] == capacity and bank['used'] == capacity,
            'invalid journal bank slot counts')
    require(row['reader'] == {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'invalid journal reader kind')
    _validate_counts(row['counts'], settings.per_lag)
    _validate_counts(row['untrained'], settings.per_lag, control=True)
    _validate_baseline(row['baselines'])
    require(row['baselines']['bytes'] == expected_bytes, 'inconsistent baseline bytes')
    prose = row['prose']
    require(isinstance(prose, dict) and prose.keys() == {'bytes', 'nll_nats'}
            and type(prose['bytes']) is int and prose['bytes'] == expected_bytes
            and _bounded(prose['nll_nats'], 0, MAX_NLL_PER_BYTE * expected_bytes)
            and prose['nll_nats'] < MAX_LOSS,
            'invalid journal prose totals')
    stream = row['stream']
    require(isinstance(stream, dict) and stream.keys() == {
        'tokens', 'seconds', 'attention_peak_bytes', 'recurrent_peak_bytes',
    } and type(stream['tokens']) is int and stream['tokens'] == STREAM_TOKENS
            and _bounded(stream['seconds'], 0, MAX_SECONDS), 'invalid journal streaming counts')
    attention, recurrent = _state_budget(arm)
    require(all(type(stream[key]) is int and stream[key] == expected for key, expected in (
        ('attention_peak_bytes', attention), ('recurrent_peak_bytes', recurrent)
    )), 'invalid journal state byte counts')
    require(_bounded(row['last_loss'], 0, MAX_LOSS)
            and all(_bounded(row[key], 0, MAX_SECONDS) for key in ('train_seconds', 'wall_seconds'))
            and row['wall_seconds'] >= row['train_seconds'] + stream['seconds'], 'invalid journal loss or timing')


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None):
    require(type(expected_bytes) is int and 0 < expected_bytes < MAX_LOSS, 'invalid expected prose byte count')
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    require(_sha(freeze) if held_out else freeze is None, 'invalid journal freeze')
    for row in rows:
        _validate_row(row, settings, mode='held_out' if held_out else 'dev',
                      freeze=freeze, expected_bytes=expected_bytes)
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    cells = {(row['seed'], row['arm']): row for row in rows}
    require(set(cells) == expected and len(rows) == len(expected), 'journal is missing or duplicating seed/arm cells')
    arms = {}
    for arm in ARMS:
        group = [cells[seed, arm] for seed in seeds]
        for name in ('params', 'backbone_params'):
            require(all(type(row[name]) is type(group[0][name]) and row[name] == group[0][name]
                        for row in group), f'inconsistent parameter counts for {arm}')
        arms[arm] = {name: group[0][name] for name in ('params', 'backbone_params')}
        arms[arm].update({name: sum(_metric(row, name) for row in group) / len(group)
                          for name in (*FAMILIES['recall'], 'prose_bpb')})
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        for field in ('attention_peak_bytes', 'recurrent_peak_bytes'):
            arms[arm][field] = max(row['stream'][field] for row in group)
        arms[arm]['untrained_max'] = max(
            count['correct'] / count['total'] for row in group for lag, count in row['untrained'].items() if lag.isdigit()
        )
    spread = gates_from_counts([arms[arm]['params'] for arm in ARMS], [arms[arm]['backbone_params'] for arm in ARMS])
    tests = {}
    if held_out:
        for family, metrics in FAMILIES.items():
            tests[family] = holm_bonferroni([
                {'arm': arm, 'baseline': baseline, 'metric': metric, **paired_t_summary(
                    [_metric(cells[seed, arm], metric) for seed in seeds],
                    [_metric(cells[seed, baseline], metric) for seed in seeds],
                    alpha=ALPHA,
                )} for metric in metrics for arm, baseline in CONTRASTS
            ], alpha=ALPHA)
    return {'arms': arms, 'spread': spread, 'families': tests}


def read_journal(data):
    try:
        rows = [_loads(line, 'journal must contain valid finite JSON lines') for line in data.splitlines()]
        canonical = b''.join(_json(row) for row in rows)
    except (ValueError, UnicodeError, RecursionError, OverflowError) as exc:
        raise JournalError('journal must contain valid finite JSON lines') from exc
    if canonical != data or not rows or not all(isinstance(row, dict) for row in rows):
        raise JournalError('journal must contain canonical JSON objects')
    return rows


def _read_journal_file():
    _resolved_budget(JOURNAL)
    try:
        _lstat_scan(JOURNAL, new=False)
        return JOURNAL.read_bytes()
    except OSError as exc:
        raise JournalError('cannot read the held-out journal') from exc


def audit_journal(*, evidence=False):
    try:
        return _audit_journal(evidence=evidence)
    except JournalError:
        raise
    except (ValidationError, OSError, RecursionError, OverflowError, ValueError, TypeError, KeyError) as exc:
        raise JournalError(str(exc)) from exc


def _audit_journal(*, evidence):
    pin = recover_freeze()
    freeze = pin['freeze']
    raw = _read_journal_file()
    *rows, trailer = read_journal(raw)
    require(trailer.keys() == {'run_metadata'} and isinstance(trailer['run_metadata'], dict),
            'journal is missing run metadata')
    metadata = trailer['run_metadata']
    require(metadata.keys() == {
        'baselines', 'training_prose_sha256', 'mode', 'freeze', 'workers', 'seeds', 'settings', 'wall_seconds',
        'scoring_prose_sha256', 'scoring_prose_records', 'overlapping_scoring_records_excluded',
        'controls_sha256', 'dev_sha256', 'training_documents', 'scoring_documents', 'bpe',
    } and rows, 'invalid journal run metadata')
    baseline = rows[0].get('baselines')
    _validate_baseline(baseline)
    require(all(row.get('baselines') == baseline for row in rows), 'inconsistent journal prose baselines')
    summary = summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline['bytes'], freeze=freeze)
    require(metadata['mode'] == 'held_out' and metadata['freeze'] == freeze
            and _json(metadata['seeds']) == _json(HELDOUT_SEEDS) and type(metadata['workers']) is int
            and metadata['workers'] == HELDOUT_WORKERS and _bounded(metadata['wall_seconds'], 0, HELDOUT_SECONDS)
            and _json(metadata['settings']) == _json(asdict(SETTINGS))
            and metadata['controls_sha256'] == pin['controls_sha256']
            and metadata['dev_sha256'] == pin['dev_sha256']
            and _json(metadata['baselines']) == _json(baseline), 'journal metadata differs from pinned run')
    require(metadata['wall_seconds'] >= max(row['wall_seconds'] for row in rows)
            and metadata['wall_seconds'] * HELDOUT_WORKERS >= sum(row['wall_seconds'] for row in rows),
            'journal run time cannot cover completed cells')
    if not evidence:
        return summary
    _lstat_scan(OUTPUT, new=False)
    try:
        published_bytes = OUTPUT.read_bytes()
    except OSError as exc:
        raise JournalError('cannot read the held-out payload') from exc
    published = _loads(published_bytes, 'cannot read the held-out payload')
    try:
        canonical = isinstance(published, dict) and _json(published) == published_bytes
    except (ValueError, RecursionError, OverflowError) as exc:
        raise JournalError('the held-out payload is not canonical JSON') from exc
    if not canonical:
        raise JournalError('the held-out payload is not canonical JSON')
    verify_commit(freeze)
    prereg = _git('show', f'{freeze}:{PREREG}')
    require(f"Controls LF SHA-256 `{pin['controls_sha256']}`" in prereg
            and f"Dev LF SHA-256 `{pin['dev_sha256']}`" in prereg, 'lock evidence differs from freeze')
    train, dev = _read_prose('train'), _read_prose('dev')
    _check_disjoint(dev, train)
    corpus, excluded = _heldout_prose(freeze, train, dev, audit=True)
    training_records, scoring_records = map(_paragraphs, (train, corpus))
    tokenizer = Tokenizer(fit_bpe(training_records))
    verify_reserved_tokens(tokenizer)
    pinned = {
        'training_prose_sha256': hashlib.sha256(_corpus_bytes(training_records)).hexdigest(),
        'scoring_prose_sha256': hashlib.sha256(_corpus_bytes(scoring_records)).hexdigest(),
        'scoring_prose_records': len(scoring_records),
        'overlapping_scoring_records_excluded': excluded,
        'training_documents': _corpus_manifest(train),
        'scoring_documents': _corpus_manifest(corpus),
        'bpe': _bpe_info(tokenizer, train, scoring_records),
        'baselines': _baseline_prose(training_records, scoring_records),
    }
    require(all(_json(metadata[key]) == _json(value) for key, value in pinned.items()),
            'corpus and tokenizer metadata differ from the pinned corpus and refit')
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    reconstructed = dict(metadata, rows=ordered, summary=summary, journal_sha256=hashlib.sha256(raw).hexdigest())
    require(_json(reconstructed) == published_bytes, 'held-out payload differs from pinned journal')
    return ordered, published


def _read_artifact(raw):
    path = _raw_path(raw)
    require(not path.is_relative_to(ROOT), 'pre-freeze evidence must be outside the held-out root')
    _lstat_scan(path, new=False)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise JournalError('invalid evidence artifact') from exc
    value = _loads(data, 'invalid evidence artifact')
    try:
        canonical = isinstance(value, dict) and _json(value) == data
    except (ValueError, RecursionError, OverflowError) as exc:
        raise JournalError('noncanonical evidence artifact') from exc
    if not canonical:
        raise JournalError('noncanonical evidence artifact')
    return value, hashlib.sha256(data).hexdigest()


def _control_cells(payload):
    require(isinstance(payload, dict) and payload.keys() == {'rows', 'max_rate'}, 'invalid controls schema')
    expected = {(mode, seed, arm) for mode, seeds in (('dev', DEV_SEEDS), ('dev_repeat', DEV_SEEDS[:2]),
                                                    ('held_out', HELDOUT_SEEDS))
                for seed in seeds for arm in ARMS}
    rows = payload.get('rows')
    require(isinstance(rows, list), 'invalid control evidence')
    cells = {}
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {'mode', 'seed', 'arm', 'untrained'}
                and isinstance(row['mode'], str) and isinstance(row['arm'], str) and type(row['seed']) is int,
                'invalid control evidence row')
        key = (row['mode'], row['seed'], row['arm'])
        require(key in expected and key not in cells, 'unexpected or duplicate control cell')
        _validate_counts(row['untrained'], SETTINGS.per_lag, control=True)
        cells[key] = row['untrained']
    require(cells.keys() == expected, f'all {len(expected)} untrained cells are required')
    maximum = max(counts[str(lag)]['rate'] for counts in cells.values() for lag in LAGS)
    require(_numeric(payload['max_rate']) and payload['max_rate'] == maximum, 'control maximum differs from counts')
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and 1 <= workers <= HELDOUT_WORKERS,
            f'workers must be between 1 and {HELDOUT_WORKERS}')
    jobs = [(mode, seed, arm) for mode, seeds in (('dev', DEV_SEEDS), ('dev_repeat', DEV_SEEDS[:2]),
                                                    ('held_out', HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][str(lag)]['rate'] for row in rows for lag in LAGS)
    payload = {'rows': rows, 'max_rate': maximum}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
    return maximum


def _execution_order(seeds, *, held_out):
    if held_out:
        return [(seed, arm) for arm in HELDOUT_ARM_ORDER for seed in seeds]
    return [(seed, arm) for seed in seeds for arm in ARMS]


def schedule_seconds(by_arm):
    """Greedy two-worker makespan of the held-out cell sequence, from mean per-arm dev wall seconds."""
    loads = [0.0] * HELDOUT_WORKERS
    for _, arm in _execution_order(HELDOUT_SEEDS, held_out=True):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    return max(loads)


def dev_gates(rows, baseline):
    """Pre-freeze calibration over all three dev seeds and all six arms (18 trained cells)."""
    require(len(rows) == len(DEV_SEEDS) * len(ARMS)
            and {(row['seed'], row['arm']) for row in rows} == {(seed, arm) for seed in DEV_SEEDS for arm in ARMS},
            'dev calibration requires all six arms on seeds 11, 22 and 33')
    cells = {(row['seed'], row['arm']): row for row in rows}
    beyond = {arm: [_metric(cells[seed, arm], 'beyond_window') for seed in DEV_SEEDS] for arm in ARMS}
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bigram = baseline['bigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bpb = {arm: [_metric(cells[seed, arm], 'prose_bpb') for seed in DEV_SEEDS] for arm in ARMS}
    gains = {arm: [unigram - value for value in values] for arm, values in bpb.items()}
    bigram_gains = {arm: [bigram - value for value in values] for arm, values in bpb.items()}
    walls = {arm: sum(cells[seed, arm]['wall_seconds'] for seed in DEV_SEEDS) / len(DEV_SEEDS) for arm in ARMS}
    seconds = schedule_seconds(walls)
    control_max = max(count['correct'] / count['total'] for row in rows
                      for lag, count in row['untrained'].items() if lag.isdigit())
    return {
        'beyond_window': beyond,
        'prose_gain_bpb': gains, 'bigram_gain_bpb': bigram_gains,
        'prose_pass': all(gain > 0 for values in bigram_gains.values() for gain in values),
        'untrained_max': control_max, 'control_pass': control_max < MAX_CONTROL_RECALL,
        'mean_wall_seconds': walls, 'predicted_held_out_seconds': seconds,
        'budget_pass': seconds <= HELDOUT_SECONDS,
    }


def _open_journal():
    ensure_root(ROOT)
    _lstat_scan(JOURNAL, new=True)
    return _exclusive(JOURNAL)


def _verify_dev_evidence(development, cells, control_sha, settings):
    require(development.get('mode') == 'dev' and development.get('seeds') == list(DEV_SEEDS)
            and development.get('settings') == _loads(_json(asdict(settings)), 'invalid settings')
            and development.get('controls_sha256') == control_sha
            and development.get('workers') == HELDOUT_WORKERS
            and _bounded(development.get('wall_seconds'), 0, HELDOUT_SECONDS),
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS, settings, held_out=False, expected_bytes=baseline['bytes'])
    require(all(row['baselines'] == baseline and row['untrained'] == cells['dev', row['seed'], row['arm']]
                for row in rows), 'development evidence disagrees with baselines or controls')
    gates = dev_gates(rows, baseline)
    require(development.get('summary') == summary and development.get('dev_gates') == gates
            and gates['prose_pass'] and gates['control_pass'],
            'development evidence must pass the registered prose and control gates')
    require(gates['budget_pass'], 'development evidence must pass the registered runtime budget')


def _bpe_info(tokenizer, train, scoring_records):
    tokens, sizes = _scoring_inputs(tokenizer, scoring_records)
    return {'vocab': VOCAB, 'merges': MERGES, 'merges_sha256': tokenizer.sha256(),
            'fit_documents': sorted(train), 'scoring_tokens': sum(len(item) - 1 for item in tokens),
            'scoring_bytes': sum(sizes)}


def _build_payload(mode, freeze, workers, seeds, settings, wall_seconds, rows, summary,
                   baseline, journal, train, corpus, scoring_records, excluded, control_sha, dev_sha=None,
                   bpe=None):
    require((_sha(freeze) and isinstance(journal, bytes)) if mode == 'held_out'
            else mode == 'dev' and freeze is None and journal is None, 'invalid payload freeze')
    train_sha = hashlib.sha256(_corpus_bytes(_paragraphs(train))).hexdigest()
    score_sha = hashlib.sha256(_corpus_bytes(scoring_records)).hexdigest()
    journal_sha = hashlib.sha256(journal).hexdigest() if journal is not None else None
    require(all(_digest(value) for value in (train_sha, score_sha, control_sha))
            and (_digest(journal_sha) and _digest(dev_sha) if mode == 'held_out' else dev_sha is None),
            'invalid payload SHA-256')
    result = {'baselines': baseline, 'training_prose_sha256': train_sha,
              'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': wall_seconds,
              'journal_sha256': journal_sha,
              'scoring_prose_sha256': score_sha,
              'scoring_prose_records': len(scoring_records), 'overlapping_scoring_records_excluded': excluded,
              'rows': rows, 'summary': summary, 'controls_sha256': control_sha,
              'training_documents': _corpus_manifest(train), 'scoring_documents': _corpus_manifest(corpus),
              'bpe': bpe}
    if mode == 'dev':
        result['dev_gates'] = dev_gates(rows, baseline)
    else:
        result['dev_sha256'] = dev_sha
    return result


def run_benchmark(mode, workers, raw_output, *, controls, dev_artifact=None, lock=None, freeze=None, settings=SETTINGS):
    require(mode in ('dev', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    held_out = mode == 'held_out'
    require(output.suffix == '.json', 'output must be a JSON file')
    if held_out:
        require(output == OUTPUT, f'held-out output must be {OUTPUT}')
    else:
        require(not output.is_relative_to(ROOT), f'{ROOT} is reserved for the held-out run')
    require(type(workers) is int and 1 <= workers <= HELDOUT_WORKERS,
            f'workers must be between 1 and {HELDOUT_WORKERS}')
    evidence, control_sha = _read_artifact(controls)
    cells = _control_cells(evidence)
    dev_sha = None
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS,
                'held-out settings must match preregistration')
        require(os.nice(0) == 10, 'held-out mode requires nice -n 10')
        verify_freeze(freeze)
        development, dev_sha = _read_artifact(dev_artifact)
        prereg = _git('show', f'{freeze}:{PREREG}')
        require(f'Controls LF SHA-256 `{control_sha}`' in prereg
                and f'Dev LF SHA-256 `{dev_sha}`' in prereg, 'evidence differs from the freeze pins')
        _verify_dev_evidence(development, cells, control_sha, settings)
        _lstat_scan(JOURNAL, new=True)
        seeds = HELDOUT_SEEDS
    else:
        require(lock is None and freeze is None and dev_artifact is None, 'dev accepts no freeze, lock or dev artifact')
        require(type(settings.updates) is int and settings.updates > 0
                and settings == replace(SETTINGS, updates=settings.updates), 'invalid development settings')
        require(workers == HELDOUT_WORKERS and os.nice(0) == 10,
                'dev calibration requires two workers and nice -n 10')
        ensure_root(output.parent)
        seeds = DEV_SEEDS
    models = list(map(TokenModel, ARMS))
    gates_from_counts([parameter_count(model) for model in models],
                      [parameter_count(model, backbone_only=True) for model in models])
    train = _read_prose('train')
    dev = _read_prose('dev')
    _check_disjoint(dev, train)
    # The tokenizer sees training prose only. It is fit before any held-out text can be read.
    tokenizer = Tokenizer(fit_bpe(_paragraphs(train)))
    verify_reserved_tokens(tokenizer)
    if held_out:
        for arm, parity in parity_report().items():
            require(parity['future_influence'] == parity['float64_init'] == parity['float64_noise'] == 0.0
                    and parity['float32_init'] <= 1e-5 and parity['float32_noise'] <= 1e-3,
                    f'causality or streaming parity gate failed for {arm}')
    started = time.perf_counter()
    if held_out:
        ensure_root(ROOT, create=True)
        acquire_lock(pinned_lock, freeze, control_sha, dev_sha)
        corpus, excluded = _heldout_prose(freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    training_records, scoring_records = map(_paragraphs, (train, corpus))
    baseline = _baseline_prose(training_records, scoring_records)
    bpe = _bpe_info(tokenizer, train, scoring_records)
    jobs = [(seed, arm, settings, tokenizer.merges, training_records, scoring_records, cells[mode, seed, arm])
            for seed, arm in _execution_order(seeds, held_out=held_out)]
    rows = []
    fd = _open_journal() if held_out else None
    try:
        if fd is not None:
            _sync_directory(ROOT)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_run_arm, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    row = future.result()
                    row.update(mode=mode, freeze=freeze, status='complete', baselines=baseline)
                    _validate_row(row, settings, mode=mode, freeze=freeze, expected_bytes=baseline['bytes'])
                    rows.append(row)
                    if fd is not None:
                        _write_all(fd, _json(row))
                        os.fsync(fd)
                    print(f"{mode} {row['seed']}/{row['arm']} {row['wall_seconds']:.2f}s", flush=True)
            finally:
                for future in futures:
                    future.cancel()
        journal = _read_journal_file() if held_out else None
        if journal is not None:
            reloaded = read_journal(journal)
            require(reloaded == rows, 'journal differs from completed cells')
            rows = reloaded
        rows.sort(key=lambda row: (row['seed'], ARMS.index(row['arm'])))
        summary = summarize(rows, seeds, settings, held_out=held_out,
                            expected_bytes=baseline['bytes'], freeze=freeze)
        result = _build_payload(
            mode, freeze, workers, seeds, settings, time.perf_counter() - started,
            rows, summary, baseline, journal, train, corpus, scoring_records, excluded, control_sha, dev_sha, bpe,
        )
        if fd is not None:
            metadata = {key: value for key, value in result.items() if key not in ('rows', 'summary', 'journal_sha256')}
            trailer = _json({'run_metadata': metadata})
            _write_all(fd, trailer)
            os.fsync(fd)
            require(_read_journal_file() == journal + trailer, 'journal differs from completed run')
            result['journal_sha256'] = hashlib.sha256(journal + trailer).hexdigest()
    finally:
        if fd is not None:
            os.close(fd)
    if held_out:
        require(result['wall_seconds'] <= HELDOUT_SECONDS, 'held-out run exceeded max_wall_seconds')
    write_json_excl(output, result, temporary=temporary)
    return result


run = run_benchmark
