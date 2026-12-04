"""Wave 57 exchangeable recall, training-only BPE and held-out evidence."""

import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import errno
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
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

from tmt.model.w57_bpe_surprisal_content_write_symmetry import (
    ARMS, BANK_ARMS, DIM, HEADS, MERGES, PLAN, STOP, VOCAB, TokenModel, gates_from_counts,
    BASELINE, COMBINED, CONTENT, KEY_START, ORACLE, PURE_UNTIED, SURPRISAL, SURPRISAL_ARMS,
    key_dim_of, parameter_count, slots_of, training_loss,
)
from tmt.runtime.checkpoint import preserve_seed
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary, student_t_critical
from tmt.util.validation import ValidationError, require


BASE = 'a727d0f7bd3fee62075cf13c8da885d647fe8e66'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w57-d41-i48-d52-bpe-surprisal-content-write-symmetry')
LOCK = ROOT / 'held_out_w57.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
DEV_ROOT = Path('/var/tmp/tmt-w57-dev')
CONTROLS = DEV_ROOT / 'controls.json'
DEVELOPMENT = DEV_ROOT / 'dev.json'
KEY_BLIND = DEV_ROOT / 'key_blind.json'
REPORT = 'docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry.md'
PREREG = 'docs/w57-d41-i48-d52-bpe-surprisal-content-write-symmetry-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w57_bpe_surprisal_content_write_symmetry.py', 'src/tmt/runtime/w57_bpe_surprisal_content_write_symmetry.py',
    'scripts/run_w57_bpe_surprisal_content_write_symmetry.py', 'test/runtime/test_w57_bpe_surprisal_content_write_symmetry.py',
    PREREG,
)
HELDOUT_SEEDS = (9995001, 9995012, 9995023, 9995034, 9995045, 9995056, 9995067, 9995078)
LOCKED_COHORT = HELDOUT_SEEDS
DEV_SEEDS = (11, 22, 33)
KNOWN_SEEDS = (*DEV_SEEDS, *HELDOUT_SEEDS)
# Lag bands over the queried key's latest binding: lag = QUERY - (index of its value byte).
BANDS = ('in_window', 'mid', 'far', 'deep')
BAND_BOUNDS = dict(zip(BANDS, (24, 64, 104, 156), strict=True))
BEYOND = BANDS[1:]
_PATH_MAX = 4095
HELDOUT_WORKERS = 2
MAX_WALL_SECONDS = 2400
PROJECTION_LIMIT = 2150
MAX_UPDATES = 900
FROZEN_UPDATES = 325
HELDOUT_SECONDS = MAX_WALL_SECONDS
QUERY = 158
MIN_LAG = 16
MAX_LAG = 156
QUERY_MARKER = ord('?')
BINDINGS = 12
NOISE = 12
MAX_JOURNAL_ROWS = len(HELDOUT_SEEDS) * len(ARMS) + 1
MAX_JOURNAL_LINE = 16 * 1024
MAX_JOURNAL_DEPTH = 8
MAX_JOURNAL_BYTES = MAX_JOURNAL_ROWS * MAX_JOURNAL_LINE
MAX_RECORDED_SECONDS = 86400
HELDOUT_CORPUS = {
    'records': 11, 'exclusions': 1, 'vocab': 1025, 'merges': 768,
    'scored_tokens': 1463, 'total_tokens': 1474, 'bytes': 3374,
}
MAX_BYTES = 10**6
MAX_NATS = 1_000_000
KEYS = b'ABCDEFGH'
BINDING_MARKER = ord(':')
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,'
RESERVED = frozenset(KEYS + VALUES + bytes((BINDING_MARKER, QUERY_MARKER)))
REGISTERED_COUNTS = dict(zip(ARMS, (
    (31087, 1334), *((17268, 1739),) * 5,
), strict=True))
TREATMENTS = (SURPRISAL, CONTENT, COMBINED)
CONTRASTS = (
    (BASELINE, PURE_UNTIED),
    *((arm, reference) for arm in TREATMENTS for reference in (BASELINE, PURE_UNTIED)),
    (ORACLE, COMBINED), (ORACLE, BASELINE),
)
OVERWRITE_METRICS = ('overwrite_latest', 'overwrite_stale', 'overwrite_pair')
ALPHA = 0.05
RECALL_METRICS = (*BANDS, 'beyond_window')
FAMILIES = {'recall': (*RECALL_METRICS, *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 64
STREAM_TOKENS = 256
READER_KINDS = dict(zip(ARMS, ('none', 'soft_hadamard', 'surprisal_hadamard', 'content_overwrite', 'surprisal_content_overwrite', 'oracle_inplace'), strict=True))
HEAD_KINDS = dict(HEADS)
KEY_BLIND_EPISODES = 4096
KEY_BLIND_FIT_EPISODES = 2048
MAX_KEY_BLIND = 0.30
MAX_CUTOFF_KEY_BLIND = 0.35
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
    updates: int = FROZEN_UPDATES
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 24
    eval_episodes: int = 1024
    learning_rate: float = 0.005
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False
    max_wall_seconds: int = MAX_WALL_SECONDS


SETTINGS = Settings()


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


def _read_prose(split, *, freeze=None, audit_pin=None):
    """Read pinned documents after the execution lock, or verify a completed journal."""
    if split == 'held_out':
        pin = recover_freeze() if audit_pin is None else audit_pin
        require(pin['freeze'] == freeze and (audit_pin is not None or pin['pid'] == os.getpid()),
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


def _heldout_prose(freeze, train, dev, *, audit_pin=None):
    candidates = _read_prose('held_out', freeze=freeze, audit_pin=audit_pin)
    prior = [record.casefold().encode('utf-8') for record in (*_paragraphs(train), *_paragraphs(dev))]
    filtered = {path: tuple(record for record in records if not _prose_overlap(record, prior))
                for path, records in candidates.items()}
    require(len(filtered) == 2 and all(filtered.values()), 'held-out prose needs two disjoint documents')
    _check_disjoint(filtered, train, dev)
    excluded = len(_paragraphs(candidates)) - len(_paragraphs(filtered))
    return filtered, excluded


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


def _verify_heldout_corpus(scoring, excluded, bpe):
    observed = {'records': len(scoring), 'exclusions': excluded}
    observed.update({field: bpe[field] for field in HELDOUT_CORPUS if field not in observed})
    require(_json(observed) == _json(HELDOUT_CORPUS)
            and bpe['total_tokens'] - bpe['scored_tokens'] == len(scoring),
            f'held-out prose differs from the registered BPE or paragraph counts: {observed}')


def band_of(lag):
    """Name the registered lag band, or None outside lags 16 through 156."""
    for band in BANDS:
        if MIN_LAG <= lag <= BAND_BOUNDS[band]:
            return band
    return None


def _binding_ends(rng, cap=MAX_LAG):
    """Sample uniformly over nonoverlapping triples with value lags in [MIN_LAG, cap]."""
    low, high = QUERY - cap, QUERY - MIN_LAG
    free = high - low + 1 - 2 * (BINDINGS - 1)
    compressed = sorted(rng.sample(range(free), BINDINGS))
    return [low + position + 2 * index for index, position in enumerate(compressed)]


def episode(rng, answer, overwrite, *, queried=None, tokens_only=False, cap=MAX_LAG):
    """Generate one exchangeable all-colon episode.

    Twelve bindings occupy uniformly sampled non-overlapping windows. A uniform shuffle assigns the eight
    keys plus four revised duplicates to the windows, and the eight latest values hold each value twice.
    No stride, anchor or delimiter reveals which key is queried.
    """
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    if queried is None:
        queried = rng.choice(KEYS)
    others = [key for key in KEYS if key != queried]
    revised = [*rng.sample(others, 3), queried] if overwrite else rng.sample(others, 4)
    labels = [*KEYS, *revised]
    rng.shuffle(labels)
    ends = _binding_ends(rng, cap)
    remaining = [value for value in range(len(VALUES)) if value != answer]
    pool = [answer, *remaining, *remaining]
    rng.shuffle(pool)
    values = {queried: answer, **{key: pool.pop() for key in others}}
    # A repeated key's second occurrence is its latest write.
    current = dict(zip(labels, ends, strict=True))
    records, latest, stale = {}, [], -1
    for position, label in zip(ends, labels, strict=True):
        if position == current[label]:
            records[position] = (label, BINDING_MARKER, VALUES[values[label]])
            latest.append(position)
        else:
            old = rng.choice([value for value in range(len(VALUES)) if value != values[label]])
            records[position] = (label, BINDING_MARKER, VALUES[old])
            if label == queried:
                stale = old
    occupied = {QUERY - 1, QUERY}
    for position, binding in records.items():
        occupied.update((position - 2, position - 1, position))
        tokens[position - 2:position + 1] = bytes(binding)
    for position in rng.sample([i for i in range(QUERY) if i not in occupied], NOISE):
        tokens[position] = rng.choice(VALUES)
    tokens[QUERY - 1:QUERY + 1] = bytes((QUERY_MARKER, queried))
    if tokens_only:
        return list(tokens)
    supports = sorted(records)
    return list(tokens), supports, supports.index(current[queried]), sorted(latest), stale


def _balanced_grid(rng, episodes):
    grid = [(key, answer, revised) for key in KEYS for answer in range(len(VALUES)) for revised in (False, True)]
    require(episodes > 0 and episodes % len(grid) == 0, 'evaluation episodes must balance key, answer and revision')
    grid *= episodes // len(grid)
    rng.shuffle(grid)
    return grid


@lru_cache(maxsize=1)
def _verified_execution_freeze(freeze):
    verify_freeze_commit(freeze)


@lru_cache(maxsize=24)
def _evaluation_set(seed, episodes, *, verified_freeze=None):
    if seed in LOCKED_COHORT and verified_freeze is None:
        _verified_execution_freeze(recover_freeze()['freeze'])
    rng = random.Random(f'w56:recall-eval:{seed}')
    tokens, labels, stale, lags = [], [], [], []
    for key, answer, revised in _balanced_grid(rng, episodes):
        row, supports, address, _, old = episode(rng, answer, revised, queried=key)
        tokens.append(row)
        labels.append(answer)
        stale.append(old)
        lags.append(QUERY - supports[address])
    return tuple(tokens), tuple(labels), tuple(stale), tuple(lags)


def _evaluation_batches(seed, episodes):
    tokens, labels, stale, lags = _evaluation_set(seed, episodes)
    return mx.array(list(tokens)), mx.array(list(labels)), mx.array(list(stale)), lags


@lru_cache(maxsize=24)
def eval_totals(seed, episodes, *, verified_freeze=None):
    """Per-band (episodes, revised episodes) for the registered evaluation set."""
    _, _, stale, lags = _evaluation_set(seed, episodes, verified_freeze=verified_freeze)
    totals = {band: [0, 0] for band in BANDS}
    for lag, old in zip(lags, stale, strict=True):
        band = band_of(lag)
        require(band is not None, 'evaluation lag outside the registered bands')
        totals[band][0] += 1
        totals[band][1] += old >= 0
    return {band: tuple(total) for band, total in totals.items()}


def _count(correct, total):
    return {'correct': correct, 'total': total, 'rate': correct / total}


def _recall(model, seed, episodes):
    tokens, labels, old, lags = _evaluation_batches(seed, episodes)
    choices = mx.array(list(VALUES))
    hits = {band: [0, 0, 0, 0] for band in BANDS}
    for start in range(0, len(tokens), RECALL_EVAL_BATCH):
        batch = slice(start, start + RECALL_EVAL_BATCH)
        logits = model.decode(model.features(tokens[batch], last_only=True)[:, -1])[:, choices]
        predicted = mx.argmax(logits, axis=-1)
        revised = old[batch] >= 0
        right = predicted == labels[batch]
        index = mx.arange(logits.shape[0])
        latest_logit = logits[index, labels[batch]]
        stale_logit = logits[index, mx.maximum(old[batch], 0)]
        wins = (latest_logit > stale_logit) | ((latest_logit == stale_logit) & (labels[batch] < old[batch]))
        flags = mx.stack([right, revised & right, revised & (predicted == old[batch]), revised & wins]).tolist()
        for offset, lag in enumerate(lags[batch]):
            for slot, flag in enumerate(flags):
                hits[band_of(lag)][slot] += flag[offset]
    totals = eval_totals(seed, episodes)
    counts = {}
    for band in BANDS:
        counts[band] = _count(hits[band][0], totals[band][0])
        for name, value in zip(OVERWRITE_METRICS, hits[band][1:], strict=True):
            counts[f'{band}/{name}'] = _count(value, totals[band][1])
    counts['beyond_window'] = _count(sum(counts[band]['correct'] for band in BEYOND),
                                     sum(totals[band][0] for band in BEYOND))
    for name in OVERWRITE_METRICS:
        counts[name] = _count(sum(counts[f'{band}/{name}']['correct'] for band in BANDS),
                              sum(totals[band][1] for band in BANDS))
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
    used = model.attention.used_slots(state[2]) if model.attention is not None else 0
    return {'tokens': STREAM_TOKENS, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


PARITY_SIGMA = 0.5


def parity_report(arms=ARMS, length=QUERY + 1, seed=11):
    """Future-token influence and streaming-versus-sequence parity for each arm.

    Reports the maximum absolute logit difference in float32 and float64, at default initialisation and after
    additive Gaussian noise (sigma 0.5), and the maximum change in earlier logits when later tokens change.
    """
    report = {}
    sequence, *_ = episode(random.Random(f'w56:parity:{seed}'), 2, True)
    cut = 120 * length // len(sequence)
    tokens = mx.array(sequence[:cut] + [300 + 11 * index % 700 for index in range(length - cut)])
    pivots = sorted({1, length // 6, length // 3, length // 2, length - 1})
    for arm in arms:
        entry = {'future_influence': 0.0, 'surprisal_future_influence': 0.0}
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
                if arm in SURPRISAL_ARMS:
                    _, trace = model.features(tokens[None, :], trace_surprisal=True)
                for pivot in pivots:
                    changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % VOCAB])
                    drift = mx.max(mx.abs(model(changed[None, :])[0][:pivot] - expected[:pivot])).item()
                    entry['future_influence'] = max(entry['future_influence'], drift)
                    if arm in SURPRISAL_ARMS:
                        _, counterfactual = model.features(changed[None, :], trace_surprisal=True)
                        drift = mx.max(mx.abs(counterfactual[:, :pivot] - trace[:, :pivot])).item()
                        entry['surprisal_future_influence'] = max(entry['surprisal_future_influence'], drift)
                state = model.initial_state()
                logits = []
                for token in tokens:
                    output, state = model.step(token, state)
                    mx.eval(output, state)
                    logits.append(output)
                entry[f'{name}_{label}'] = mx.max(mx.abs(mx.stack(logits) - expected)).item()
        report[arm] = entry
    return report


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _control(model, seed, episodes):
    counts = _recall(model, seed, episodes)
    _validate_counts(counts, seed, episodes)
    return counts


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(TokenModel(arm), seed, SETTINGS.eval_episodes)}


def _scoring_inputs(tokenizer, corpus):
    tokens = [_record_tokens(tokenizer, record) for record in corpus]
    return tokens, [len(record.encode('utf-8')) + 1 for record in corpus]


def _run_arm(job):
    seed, arm, settings, merges, train, corpus, expected_control, deadline = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = TokenModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, settings.eval_episodes)
    require(expected_control is None or control == expected_control, 'untrained control differs from the pre-training check')
    tokenizer = Tokenizer(merges)
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w56:recall-train:{seed}')
    prose_rng = random.Random(f'w56:prose-train:{seed}')
    prose = [tokens for tokens in (_record_tokens(tokenizer, record) for record in train)
             if len(tokens) > settings.prose_window + 1]
    require(len(prose) > 0, 'no training record is long enough for the prose window')
    train_started = time.perf_counter()
    for update in range(settings.updates):
        require(time.perf_counter() < deadline, 'Wave 57 run exceeded its wall cap')
        targets = [training.randrange(len(VALUES)) for _ in range(settings.recall_batch)]
        teacher = None
        if arm == ORACLE:
            examples = [episode(training, target, bool(training.getrandbits(1)))
                        for target in targets]
            recall, supports, address, _, _ = zip(*examples, strict=True)
            slots = [[tokens[index - 2] - KEY_START if index in positions else -1
                      for index in range(len(tokens))] for tokens, positions in zip(recall, supports, strict=True)]
            teacher = (mx.array(slots), mx.array(supports), mx.array(address))
        else:
            recall = [episode(training, target, bool(training.getrandbits(1)), tokens_only=True)
                      for target in targets]
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(line[start:start + settings.prose_window + 1])
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array(targets), mx.array(excerpts), choices, teacher)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    corpus_tokens, corpus_bytes = _scoring_inputs(tokenizer, corpus)
    stream = _stream(model, [token for tokens in corpus_tokens for token in tokens if token != STOP])
    used = stream.pop('bank_slots_used')
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.eval_episodes), 'prose': _prose(model, corpus_tokens, corpus_bytes),
           'stream': stream, 'train_seconds': train_seconds, 'last_loss': loss.item(),
           'bank': {'capacity': slots_of(arm), 'used': used},
           'reader': {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'untrained': control}
    row['wall_seconds'] = time.perf_counter() - started
    return row


# Artifact paths, lock and journal ---------------------------------------------------------

def _view(tokens):
    """The key-blind observer's decoding of an episode, excluding the queried key byte."""
    colons = [index for index in range(1, QUERY - 1) if tokens[index] == BINDING_MARKER]
    bound = [(colon + 1, tokens[colon - 1], tokens[colon + 1]) for colon in colons]
    latest = {}
    for position, key, value in bound:
        latest[key] = (position, value)
    kept = {position for position, _ in latest.values()}
    occupied = {index for colon in colons for index in (colon - 1, colon, colon + 1)}
    return {
        'bound': bound,
        'eligible': [VALUES.index(value) for position, value in latest.values()
                     if QUERY - position > BAND_BOUNDS['in_window']],
        'latest': [VALUES.index(value) for _, value in latest.values()],
        'stale': [VALUES.index(value) for position, _, value in bound if position not in kept],
        'noise': [VALUES.index(tokens[index]) for index in range(QUERY - 1)
                  if tokens[index] in VALUES and index not in occupied],
    }


ORDINAL_READERS = tuple(('ordinal', j) for j in range(BINDINGS))
LAG_READERS = tuple(('lag', t) for t in range(MIN_LAG, MAX_LAG + 1))
SCORE_READERS = tuple(('score', a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1))
# Position-only readers see where bindings sit and read the value of one by position. Full-context readers also
# weigh latest, stale and unbound value bytes. Neither is shown the queried key.
POSITION_READERS = (*ORDINAL_READERS, *LAG_READERS)
FULL_CONTEXT_READERS = (*POSITION_READERS, *SCORE_READERS)


def _reader_name(reader):
    return ':'.join(str(part) for part in reader)


def _predictions(view):
    """Every reader's four-choice prediction for one episode, in FULL_CONTEXT_READERS order."""
    ordered = sorted(view['bound'], reverse=True)
    lags = [QUERY - position for position, _, _ in ordered]
    values = [VALUES.index(value) for _, _, value in ordered]
    predictions = values[:BINDINGS]
    nearest = 0
    for target in range(MIN_LAG, MAX_LAG + 1):
        while nearest + 1 < len(lags) and abs(lags[nearest + 1] - target) < abs(lags[nearest] - target):
            nearest += 1
        predictions.append(values[nearest])
    tallies = [[group.count(value) for value in range(len(VALUES))]
               for group in (view['latest'], view['stale'], view['noise'])]
    for _, *weights in SCORE_READERS:
        totals = [sum(weight * tally[value] for weight, tally in zip(weights, tallies, strict=True))
                  for value in range(len(VALUES))]
        predictions.append(max(range(len(VALUES)), key=lambda value: (totals[value], -value)))
    return predictions


def _key_blind_set(label, episodes):
    rng = random.Random(f'w56:key-blind:{DEV_SEEDS[label % len(DEV_SEEDS)]}:{label}')
    rows = []
    for key, answer, revised in _balanced_grid(rng, episodes):
        tokens, supports, address, _, _ = episode(rng, answer, revised, queried=key)
        view = _view(tokens[:-1])
        # Predict from colon locations alone. Each coordinate supplies a four-way bucket
        # through a fixed residues map. Fit picks a coordinate, never inspecting any value.
        colon_only = [position % len(VALUES) for position in supports]
        eligible = view['eligible']
        preferred = max(range(len(VALUES)), key=eligible.count)
        rows.append((colon_only + _predictions(view), answer, QUERY - supports[address],
                     len(eligible), eligible.count(preferred), preferred))
    return rows


def _reader_hits(rows, keep):
    chosen = [row for row in rows if keep(row[2])]
    hits = [0] * (BINDINGS + len(FULL_CONTEXT_READERS))
    for predictions, answer, *_ in chosen:
        for index, predicted in enumerate(predictions):
            hits[index] += predicted == answer
    return hits, len(chosen)


def key_blind_control(episodes=KEY_BLIND_EPISODES, fit_episodes=KEY_BLIND_FIT_EPISODES):
    """Cap key-blind predictors on fresh episodes, choosing each predictor on a disjoint fit set."""
    fit, test = _key_blind_set(0, fit_episodes), _key_blind_set(1, episodes)
    scopes = {'overall': lambda lag: True, 'beyond_window': lambda lag: lag > BAND_BOUNDS['in_window']}
    # The Bayes rate conditional on the beyond-window subset is separate from
    # the held-out accuracy of the registered empirical readers.
    result = {'episodes': episodes, 'fit_episodes': fit_episodes,
              'given_beyond_membership_bayes_rate': sum(row[4] for row in test) / sum(row[3] for row in test)}
    colon_only = tuple(('colon-residue', index) for index in range(BINDINGS))
    all_readers = (*colon_only, *FULL_CONTEXT_READERS)
    families = {'position_only': (0, BINDINGS),
                'position_then_value': (BINDINGS, BINDINGS + len(POSITION_READERS)),
                'full_context': (0, len(all_readers))}
    for family, (lo, hi) in families.items():
        outcome = {}
        for scope, keep in scopes.items():
            fit_hits, _ = _reader_hits(fit, keep)
            test_hits, total = _reader_hits(test, keep)
            best = max(range(lo, hi), key=lambda index: (fit_hits[index], -index))
            outcome[scope] = {'reader': _reader_name(all_readers[best]), 'correct': test_hits[best], 'total': total,
                              'rate': test_hits[best] / total}
        result[family] = outcome
    return result


@lru_cache(maxsize=1)
def exact_pigeonhole_floor():
    """Integrate the number of eligible latest bindings over positions and duplicate assignments."""
    free = MAX_LAG - MIN_LAG + 1 - 2 * (BINDINGS - 1)
    all_layouts = math.comb(free, BINDINGS)

    def at_least(count):
        if count == 0:
            return all_layouts
        if count > BINDINGS:
            return 0
        # In compressed coordinates the count-th value must be strictly beyond lag 24.
        left = min(free, MAX_LAG - BAND_BOUNDS['in_window'] - 2 * (count - 1))
        return sum(math.comb(left, early) * math.comb(free - left, BINDINGS - early)
                   for early in range(count, BINDINGS + 1))

    numerator, denominator = Fraction(0), Fraction(0)
    labels = (*KEYS, *KEYS[:4])
    for early in range(BINDINGS + 1):
        layouts = at_least(early) - at_least(early + 1)
        for indices in combinations(range(BINDINGS), early):
            keys = [labels[index] for index in indices]
            eligible = sum(keys.count(key) == labels.count(key) for key in KEYS)
            weight = Fraction(layouts, math.comb(BINDINGS, early))
            numerator += weight * ((eligible + len(VALUES) - 1) // len(VALUES))
            denominator += weight * eligible
    return numerator / denominator


def cutoff_control(episodes=KEY_BLIND_EPISODES):
    """Score the key-blind predictor optimized for the declared beyond-window subset.

    This predictor always chooses the modal value among keys with eligible latest
    positions. It needs the cutoff but receives neither the query key nor the
    membership of an individual episode.
    """
    rows = _key_blind_set(1, episodes)
    scoped = [row for row in rows if row[2] > BAND_BOUNDS['in_window']]
    eligible_total = sum(row[3] for row in rows)
    return {
        'overall': _count(sum(row[1] == row[5] for row in rows), len(rows)),
        'beyond_window': _count(sum(row[1] == row[5] for row in scoped), len(scoped)),
        'conditional_bayes_rate': sum(row[4] for row in rows) / eligible_total,
        'exact_pigeonhole_floor': str(exact_pigeonhole_floor()),
        'conditional_pigeonhole_floor': sum((row[3] + len(VALUES) - 1) // len(VALUES)
                                            for row in rows) / eligible_total,
    }


def _verify_key_blind(record):
    require(isinstance(record, dict) and record.keys() == {'episodes', 'fit_episodes', 'position_only', 'position_then_value', 'full_context',
                'given_beyond_membership_bayes_rate'}
            and type(record['episodes']) is int and record['episodes'] >= KEY_BLIND_EPISODES
            and type(record['fit_episodes']) is int and record['fit_episodes'] >= KEY_BLIND_FIT_EPISODES
            and _numeric(record['given_beyond_membership_bayes_rate'])
            and 0.25 <= record['given_beyond_membership_bayes_rate'] <= 1,
            'invalid key-blind control evidence')
    for family in ('position_only', 'position_then_value', 'full_context'):
        outcome = record[family]
        require(isinstance(outcome, dict) and outcome.keys() == {'overall', 'beyond_window'}, 'invalid key-blind control family')
        for scope, entry in outcome.items():
            require(isinstance(entry, dict) and entry.keys() == {'reader', 'correct', 'total', 'rate'}
                    and isinstance(entry['reader'], str) and type(entry['correct']) is int
                    and type(entry['total']) is int and 0 <= entry['correct'] <= entry['total'] <= record['episodes']
                    and entry['total'] > 0 and entry['rate'] == entry['correct'] / entry['total']
                    and (scope == 'beyond_window' or entry['total'] == record['episodes']),
                    'invalid key-blind control counts')
            require(entry['rate'] <= MAX_KEY_BLIND, f'key-blind {family} predictor exceeds 30% {scope} accuracy')


def _verify_cutoff_control(record, fitted):
    require(isinstance(record, dict) and record.keys() == {
        'overall', 'beyond_window', 'conditional_bayes_rate', 'conditional_pigeonhole_floor', 'exact_pigeonhole_floor',
    }, 'invalid cutoff-aware control evidence')
    totals = {scope: value['total'] for scope, value in fitted['full_context'].items()}
    require(all(_valid_rate(record[scope], total) for scope, total in totals.items()),
            'invalid cutoff-aware control counts')
    floor, bayes = (record[key] for key in ('conditional_pigeonhole_floor', 'conditional_bayes_rate'))
    require(_numeric(floor) and _numeric(bayes) and 0.25 <= floor <= bayes <= 1
            and bayes == fitted['given_beyond_membership_bayes_rate'],
            'invalid cutoff-aware control bounds')
    require(record['exact_pigeonhole_floor'] == str(exact_pigeonhole_floor()),
            'invalid exact pigeonhole floor')
    require(record['beyond_window']['rate'] <= MAX_CUTOFF_KEY_BLIND,
            'cutoff-aware predictor exceeds 35% beyond_window accuracy')


def _verify_registered_controls(controls):
    require(isinstance(controls, dict) and controls.keys() == {'key_blind', 'cutoff_control'},
            'invalid registered key-blind controls')
    _verify_key_blind(controls['key_blind'])
    _verify_cutoff_control(controls['cutoff_control'], controls['key_blind'])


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
    require(not output.name.startswith('.w57tmp'),
            'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w57tmp.{nonce}')
    _resolved_budget(temporary)
    _lstat_scan(temporary, new=True)
    return output, temporary


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=True)
    _resolved_budget(path)
    return path


def ensure_root(root, *, create=False):
    if create:
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            # umask may remove owner bits too. Restore them only on the directory we created.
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
        os.fchmod(fd, 0o600)
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        finally:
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


def _decode_integer(text):
    if len(text.lstrip('-')) > 10:
        raise ValueError('integer exceeds evidence bounds')
    return int(text)


def _decode_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('nonfinite JSON float')
    if 0 < abs(value) < sys.float_info.min:
        raise ValueError('subnormal JSON float')
    return value


def _reject_constant(name):
    raise ValueError(f'non-finite JSON constant {name}')


def _unique_object(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate JSON key')
    return dict(pairs)


def decode_json(raw):
    try:
        return json.loads(raw, parse_int=_decode_integer, parse_float=_decode_float,
                          parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except (ValueError, OverflowError, RecursionError) as exc:
        raise JournalError('cannot decode journal or evidence JSON') from exc


def recover_freeze():
    try:
        ensure_root(ROOT)
        _lstat_scan(LOCK, new=False)
        with LOCK.open('rb') as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid(),
                    'execution lock must be owned by the effective user with mode 0600')
            raw = stream.read(MAX_JOURNAL_LINE + 1)
        require(len(raw) <= MAX_JOURNAL_LINE, 'execution lock exceeds byte bounds')
        pin = decode_json(raw)
    except (ValidationError, ValueError, OSError, OverflowError, RecursionError) as exc:
        raise JournalError('cannot read the execution lock') from exc
    if not (isinstance(pin, dict) and pin.keys() == {'freeze', 'pid', 'seeds', 'controls_sha256', 'dev_sha256'}
            and _sha(pin['freeze']) and _digest(pin['controls_sha256']) and _digest(pin['dev_sha256'])
            and type(pin['pid']) is int and 0 < pin['pid'] <= 4194304
            and isinstance(pin['seeds'], list) and all(type(seed) is int for seed in pin['seeds'])
            and tuple(pin['seeds']) == HELDOUT_SEEDS and _json(pin) == raw):
        raise JournalError('invalid execution lock')
    return pin


def _git(*args):
    git = shutil.which('git')
    require(git is not None, 'git executable unavailable for freeze verification')
    result = subprocess.run([git, *args], cwd=REPO, capture_output=True, encoding='utf-8')
    require(result.returncode == 0, f'git {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def verify_freeze_commit(freeze):
    """The freeze is a real direct child of the pinned base that adds exactly the five registered files."""
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', freeze).split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
    require(actual == {f'A\t{name}' for name in FREEZE_FILES}, 'freeze must contain exactly the five registered additions')


def verify_freeze(freeze):
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', 'HEAD').split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    verify_freeze_commit(freeze)
    require(not _git('status', '--porcelain', '--untracked-files=all'), 'freeze checkout must be clean')


def _verify_audit_checkout(freeze, head):
    require(not _git('status', '--porcelain', '--untracked-files=all'), 'audit checkout must be clean')
    require(not _git('diff', '--name-only', head, '--'), 'audit checkout differs from its resolved commit')
    if head == freeze:
        return
    require(_git('rev-list', '--parents', '-n', '1', head).split() == [head, freeze],
            'audit requires the freeze or its direct report commit')
    require(_git('diff', '--name-status', '--no-renames', freeze, head) == f'A\t{REPORT}',
            'post-freeze commit must add only the held-out report')


def _metric(row, name):
    if name == 'prose_bpb':
        return row['prose']['nll_nats'] / (row['prose']['bytes'] * math.log(2))
    counts = row['counts'][name]
    return counts['correct'] / counts['total']


def _valid_rate(record, total):
    if not isinstance(record, dict):
        return False
    hits, trials, rate = (record.get(name) for name in ('correct', 'total', 'rate'))
    if type(hits) is not int or type(trials) is not int or not 0 <= hits <= trials == total or trials == 0:
        return False
    return type(rate) in (int, float) and rate == hits / trials and set(record) == {'correct', 'total', 'rate'}


def _numeric(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _sha(text):
    return isinstance(text, str) and re.fullmatch('[0-9a-f]{40}', text) is not None


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _validate_counts(counts, seed, episodes, *, verified_freeze=None):
    require(type(seed) is int and seed in KNOWN_SEEDS and type(episodes) is int and episodes > 0,
            'invalid journal recall seed or episode count')
    totals = eval_totals(seed, episodes, verified_freeze=verified_freeze)
    expected = {}
    for band in BANDS:
        expected[band] = totals[band][0]
        expected.update({f'{band}/{name}': totals[band][1] for name in OVERWRITE_METRICS})
    expected['beyond_window'] = sum(totals[band][0] for band in BEYOND)
    expected.update({name: sum(totals[band][1] for band in BANDS) for name in OVERWRITE_METRICS})
    require(isinstance(counts, dict) and counts.keys() == expected.keys()
            and all(_valid_rate(counts[name], total) for name, total in expected.items()),
            'invalid journal recall counts or rate')
    for band in BANDS:
        n, revised = totals[band]
        hits = counts[band]['correct']
        latest, stale, pair = (counts[f'{band}/{name}']['correct'] for name in OVERWRITE_METRICS)
        require(latest <= pair <= revised - stale and stale <= min(revised - latest, n - hits)
                and max(0, hits - (n - revised)) <= latest <= min(hits, revised),
                'inconsistent lag band and overwrite counts')
    require(counts['beyond_window']['correct'] == sum(counts[band]['correct'] for band in BEYOND),
            'inconsistent pooled beyond-window counts')
    require(all(counts[name]['correct'] == sum(counts[f'{band}/{name}']['correct'] for band in BANDS)
                for name in OVERWRITE_METRICS), 'inconsistent pooled overwrite counts')


def _validate_baseline(baseline):
    require(isinstance(baseline, dict) and baseline.keys() == {'bytes', 'unigram_nll_nats', 'bigram_nll_nats', 'ubits'}
            and type(baseline['bytes']) is int and 0 < baseline['bytes'] <= MAX_BYTES and all(
                _numeric(baseline[key]) and 0 < baseline[key] < MAX_NATS
                and baseline[key] <= 1000 * baseline['bytes']
                for key in ('unigram_nll_nats', 'bigram_nll_nats')
            ) and _numeric(baseline['ubits'])
            and baseline['ubits'] == baseline['unigram_nll_nats'] / math.log(2),
            'invalid journal prose baselines')


def _state_budget(arm):
    depth, rank = PLAN[arm][:2]
    recurrent = 4 * (DIM + depth * rank ** 2)
    slots, key = slots_of(arm), key_dim_of(arm)
    if arm not in BANK_ARMS:
        return 0, recurrent
    # The oracle additionally caches the previous two raw token IDs to recognize K:V.
    surprise = 4 * (VOCAB + 1) + 1 if arm in SURPRISAL_ARMS else 0
    return 4 * (DIM + slots * (2 * key + 1) + (2 if arm == ORACLE else 0)) + surprise, recurrent


@lru_cache(maxsize=len(ARMS))
def _model_counts(arm):
    with preserve_seed():
        model = TokenModel(arm)
        counts = parameter_count(model), parameter_count(model, backbone_only=True)
    require(counts == REGISTERED_COUNTS[arm], f'fresh model counts differ from preregistration for {arm}')
    return counts


def _validate_row(row, settings, *, mode, freeze, expected_bytes, verified_freeze=None):
    fields = {'status', 'mode', 'freeze', 'arm', 'seed', 'params', 'backbone_params', 'bank', 'reader',
              'counts', 'untrained', 'prose', 'stream', 'train_seconds', 'wall_seconds', 'last_loss', 'baselines'}
    require(isinstance(row, dict) and row.keys() == fields, 'invalid journal row schema')
    require(row['status'] == 'complete' and row['mode'] == mode and row['freeze'] == freeze,
            'invalid journal status, mode or freeze')
    arm = row['arm']
    require(isinstance(arm, str) and arm in ARMS and type(row['seed']) is int, 'invalid journal seed or arm')
    params = row['params'], row['backbone_params']
    require(all(type(value) is int for value in params) and params == _model_counts(arm),
            'invalid journal parameter counts for fresh model')
    capacity = slots_of(arm)
    bank = row['bank']
    require(isinstance(bank, dict) and bank.keys() == {'capacity', 'used'}
            and all(type(value) is int for value in bank.values())
            and bank['capacity'] == capacity
            and (0 <= bank['used'] <= capacity if arm == ORACLE else bank['used'] == capacity),
            'invalid journal bank slot counts')
    require(row['reader'] == {'kind': READER_KINDS[arm], 'head': HEAD_KINDS[arm]}, 'invalid journal reader kind')
    _validate_counts(row['counts'], row['seed'], settings.eval_episodes, verified_freeze=verified_freeze)
    _validate_counts(row['untrained'], row['seed'], settings.eval_episodes, verified_freeze=verified_freeze)
    require(max(row['untrained'][metric]['rate'] for metric in RECALL_METRICS) < 0.45,
            'untrained recall must be strictly below 45%')
    _validate_baseline(row['baselines'])
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES
            and row['baselines']['bytes'] == expected_bytes, 'inconsistent baseline bytes')
    prose = row['prose']
    require(isinstance(prose, dict) and prose.keys() == {'bytes', 'nll_nats'}
            and type(prose['bytes']) is int and 0 < prose['bytes'] <= MAX_BYTES and prose['bytes'] == expected_bytes
            and _numeric(prose['nll_nats']) and sys.float_info.min <= prose['nll_nats'] < MAX_NATS
            and prose['nll_nats'] <= 1000 * expected_bytes,
            'invalid journal prose totals')
    stream = row['stream']
    require(isinstance(stream, dict) and stream.keys() == {
        'tokens', 'seconds', 'attention_peak_bytes', 'recurrent_peak_bytes',
    } and type(stream['tokens']) is int and stream['tokens'] == STREAM_TOKENS
            and type(stream['seconds']) is float
            and sys.float_info.min <= stream['seconds'] <= MAX_RECORDED_SECONDS,
            'invalid journal streaming counts')
    require(math.isfinite(STREAM_TOKENS / stream['seconds']), 'invalid journal streaming throughput')
    attention, recurrent = _state_budget(arm)
    require(all(type(stream[key]) is int and stream[key] == expected for key, expected in (
        ('attention_peak_bytes', attention), ('recurrent_peak_bytes', recurrent)
    )), 'invalid journal state byte counts')
    require(_numeric(row['last_loss']) and 0 < row['last_loss'] < MAX_NATS
            and all(type(row[key]) is float and sys.float_info.min <= row[key] <= MAX_WALL_SECONDS
                    for key in ('train_seconds', 'wall_seconds'))
            and row['wall_seconds'] >= row['train_seconds'] + stream['seconds'], 'invalid journal loss or timing')


# Positive nodes and weights for the symmetric 16-point Gauss–Legendre rule.
_GAUSS_NODES = (
    (0.095012509837637441, 0.1894506104550685),
    (0.28160355077925892, 0.18260341504492358),
    (0.45801677765722737, 0.16915651939500254),
    (0.61787624440264377, 0.14959598881657674),
    (0.755404408355003, 0.12462897125553388),
    (0.86563120238783176, 0.095158511682492786),
    (0.9445750230732326, 0.062253523938647894),
    (0.98940093499164994, 0.027152459411754096),
)


def student_t_tail(statistic, df):
    """Integrate the two-sided tail without losing small t statistics to rounding."""
    if isinstance(statistic, str):
        return 0.0
    if statistic == 0.0:
        return 1.0
    # t = sqrt(df) * cot(theta) maps the infinite tail to a finite interval.
    mid = math.atan2(math.sqrt(df), abs(statistic)) / 2
    scale = 2 * math.gamma((df + 1) / 2) / (math.sqrt(math.pi) * math.gamma(df / 2))
    area = mid * math.fsum(
        weight * (math.sin(mid * (1 - node)) ** (df - 1) + math.sin(mid * (1 + node)) ** (df - 1))
        for node, weight in _GAUSS_NODES)
    return min(1.0, scale * area)


def _paired_with_stable_tail(left, right):
    result = paired_t_summary(left, right, alpha=ALPHA)
    result['p_raw'] = student_t_tail(result['t_stat'], result['df'])
    return result


def registered_decisions(rows, arms, families):
    """Apply the preregistered joint criterion to each label-free treatment."""
    paired = {(item['arm'], item['baseline'], item['metric']): item
              for family in families.values() for item in family}
    collapses = {arm: sum(_metric(row, 'beyond_window') < 0.40
                          for row in rows if row['arm'] == arm) for arm in arms}
    treatments = {}
    for arm in TREATMENTS:
        prose = paired[arm, BASELINE, 'prose_bpb']
        upper = prose['mean_diff'] + student_t_critical(0.10, prose['df']) * prose['se_diff']
        flags = {'recall_pass': arms[arm]['beyond_window'] >= 0.65,
                 'collapse_pass': collapses[arm] <= 2,
                 'prose_noninferior': upper <= 0.05}
        for reference, label in ((BASELINE, 'baseline'), (PURE_UNTIED, 'pure_gdn')):
            recall = paired[arm, reference, 'beyond_window']
            flags[f'positive_and_holm_significant_vs_{label}'] = (
                recall['mean_diff'] > 0 and recall['p_holm'] < ALPHA
            )
        treatments[arm] = dict(flags, joint_pass=all(flags.values()), prose_ci90_upper=upper)
    return {'primary_pass': treatments[COMBINED]['joint_pass'], 'collapse_counts': collapses,
            'treatments': treatments,
            'oracle_recall_gap': paired[ORACLE, COMBINED, 'beyond_window']['mean_diff']}


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None, verified_freeze=None):
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES, 'invalid expected prose byte count')
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    else:
        require(tuple(seeds) == DEV_SEEDS, 'development statistics require the three registered dev seeds')
    require(_sha(freeze) if held_out else freeze is None, 'invalid journal freeze')
    for row in rows:
        _validate_row(row, settings, mode='held_out' if held_out else 'dev',
                      freeze=freeze, expected_bytes=expected_bytes, verified_freeze=verified_freeze)
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    cells = {(row['seed'], row['arm']): row for row in rows}
    require(set(cells) == expected and len(rows) == len(expected), 'journal is missing or duplicating seed/arm cells')
    arms = {}
    for arm in ARMS:
        group = [cells[seed, arm] for seed in seeds]
        arms[arm] = {name: group[0][name] for name in ('params', 'backbone_params')}
        arms[arm].update({name: sum(_metric(row, name) for row in group) / len(group)
                          for name in (*FAMILIES['recall'], 'prose_bpb')})
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        require(math.isfinite(arms[arm]['stream_tok_s']), 'invalid aggregate streaming throughput')
        for field in ('attention_peak_bytes', 'recurrent_peak_bytes'):
            arms[arm][field] = max(row['stream'][field] for row in group)
        arms[arm]['untrained_max'] = max(
            row['untrained'][name]['correct'] / row['untrained'][name]['total'] for row in group
            for name in RECALL_METRICS
        )
    budgets = gates_from_counts([arms[arm]['params'] for arm in ARMS],
                                [arms[arm]['backbone_params'] for arm in ARMS])
    tests = {}
    if held_out:
        for family, metrics in FAMILIES.items():
            tests[family] = holm_bonferroni([
                {'arm': arm, 'baseline': baseline, 'metric': metric, **_paired_with_stable_tail(
                    [_metric(cells[seed, arm], metric) for seed in seeds],
                    [_metric(cells[seed, baseline], metric) for seed in seeds],
                )} for metric in metrics for arm, baseline in CONTRASTS
            ], alpha=ALPHA)
    summary = {'arms': arms, 'parameter_gates': budgets, 'families': tests}
    if held_out:
        summary['decisions'] = registered_decisions(rows, arms, tests)
    return summary


def read_journal(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_JOURNAL_BYTES:
        raise JournalError('journal exceeds byte bounds or has no records')
    lines = data.splitlines()
    if len(lines) > MAX_JOURNAL_ROWS or any(len(line) > MAX_JOURNAL_LINE for line in lines):
        raise JournalError('journal exceeds record bounds')
    try:
        rows = [decode_json(line) for line in lines]
        pending = [(row, 1) for row in rows]
        while pending:
            node, depth = pending.pop()
            if depth > MAX_JOURNAL_DEPTH:
                raise JournalError('journal exceeds nesting bounds')
            if isinstance(node, dict):
                pending.extend((child, depth + 1) for child in node.values())
            elif isinstance(node, list):
                pending.extend((child, depth + 1) for child in node)
        canonical = b''.join(_json(row) for row in rows)
    except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
        raise JournalError('journal must contain valid finite JSON lines') from exc
    if canonical != data or not rows or not all(isinstance(row, dict) for row in rows):
        raise JournalError('journal must contain canonical JSON objects')
    return rows


def _read_journal_file():
    _resolved_budget(JOURNAL)
    try:
        _lstat_scan(JOURNAL, new=False)
        with JOURNAL.open('rb') as stream:
            data = stream.read(MAX_JOURNAL_BYTES + 1)
        if len(data) > MAX_JOURNAL_BYTES:
            raise JournalError('journal exceeds byte bounds')
        return data
    except OSError as exc:
        raise JournalError('cannot read the held-out journal') from exc


def _verify_run_manifest(metadata, rows, baseline, freeze, *, audit_pin=None):
    wall = metadata['wall_seconds']
    require(type(wall) is float and sys.float_info.min <= wall <= MAX_WALL_SECONDS
            and wall >= max(row['wall_seconds'] for row in rows)
            and wall >= math.fsum(row['wall_seconds'] for row in rows) / HELDOUT_WORKERS,
            'invalid journal wall_seconds')
    projected = metadata['projected_wall_seconds']
    require(_numeric(projected) and sys.float_info.min <= projected < PROJECTION_LIMIT, 'invalid projected_wall_seconds')
    require(all(_digest(metadata[key]) for key in ('training_prose_sha256', 'scoring_prose_sha256')),
            'invalid journal corpus SHAs')
    train, dev = map(_read_prose, ('train', 'dev'))
    corpus, excluded = _heldout_prose(freeze, train, dev, audit_pin=audit_pin)
    require(len(train) == 8 and len(corpus) == 2, 'invalid training or scoring document count')
    training, scoring = map(_paragraphs, (train, corpus))
    tokenizer = Tokenizer(fit_bpe(training))
    verify_reserved_tokens(tokenizer)
    bpe = _bpe_info(tokenizer, train, scoring)
    _verify_heldout_corpus(scoring, excluded, bpe)
    expected = {
        'bpe': bpe,
        'training_prose_sha256': hashlib.sha256(_corpus_bytes(training)).hexdigest(),
        'scoring_prose_sha256': hashlib.sha256(_corpus_bytes(scoring)).hexdigest(),
        'scoring_prose_records': len(scoring),
        'overlapping_scoring_records_excluded': excluded,
        'training_documents': _corpus_manifest(train),
        'scoring_documents': _corpus_manifest(corpus),
    }
    require(all(_json(metadata[key]) == _json(value) for key, value in expected.items()),
            'journal corpus SHAs or record counts differ from the pinned corpus')
    require(_json(baseline) == _json(_baseline_prose(training, scoring)),
            'journal prose baselines differ from the pinned corpus')


def _verify_prereg_pins(freeze, pin, controls):
    _verify_registered_controls(controls)
    prereg = _git('show', f'{freeze}:{PREREG}')
    digests = {'Controls': pin['controls_sha256'], 'Dev': pin['dev_sha256'],
               'Key-blind': hashlib.sha256(_json(controls)).hexdigest()}
    for kind, expected in digests.items():
        pins = re.findall(rf'(?m)^(?:- )?{kind} LF SHA-256 `([0-9a-f]{{64}})`$', prereg)
        require(pins == [expected], 'preregistration at the freeze does not pin the locked evidence digests')


def audit_journal(*, evidence=False, verify_published=True):
    """Verify the locked journal. Any stray fault is reported as a JournalError."""
    try:
        return _audit_journal(evidence=evidence, verify_published=verify_published)
    except JournalError:
        raise
    except ValidationError as exc:
        raise JournalError(str(exc)) from exc
    except (ArithmeticError, AttributeError, IndexError, KeyError, LookupError, OSError, RecursionError,
            TypeError, ValueError, UnicodeError) as exc:
        raise JournalError(f'journal audit failed with {type(exc).__name__}') from exc


def _audit_journal(*, evidence=False, verify_published=True):
    pin = recover_freeze()
    freeze = pin['freeze']
    verify_freeze_commit(freeze)
    head = _git('rev-parse', 'HEAD')
    _verify_audit_checkout(freeze, head)
    raw = _read_journal_file()
    records = read_journal(raw)
    require(len(records) == MAX_JOURNAL_ROWS, 'journal is missing or duplicating registered records')
    *rows, trailer = records
    require(trailer.keys() == {'run_metadata'} and isinstance(trailer['run_metadata'], dict),
            'journal is missing run metadata')
    metadata = trailer['run_metadata']
    require(metadata.keys() == {
        'baselines', 'training_prose_sha256', 'mode', 'freeze', 'workers', 'seeds', 'settings', 'wall_seconds',
        'scoring_prose_sha256', 'scoring_prose_records', 'overlapping_scoring_records_excluded',
        'controls_sha256', 'dev_sha256', 'training_documents', 'scoring_documents', 'bpe', 'registered_controls',
        'projected_wall_seconds',
    } and rows, 'invalid journal run metadata')
    _verify_prereg_pins(freeze, pin, metadata['registered_controls'])
    baseline = rows[0].get('baselines')
    _validate_baseline(baseline)
    require(all(row.get('baselines') == baseline for row in rows), 'inconsistent journal prose baselines')
    require(metadata['mode'] == 'held_out' and metadata['freeze'] == freeze
            and _json(metadata['seeds']) == _json(HELDOUT_SEEDS)
            and type(metadata['workers']) is int and metadata['workers'] == HELDOUT_WORKERS
            and _json(metadata['settings']) == _json(asdict(SETTINGS))
            and metadata['controls_sha256'] == pin['controls_sha256']
            and metadata['dev_sha256'] == pin['dev_sha256']
            and _json(metadata['baselines']) == _json(baseline), 'journal metadata differs from pinned run')
    require(all(isinstance(row.get('wall_seconds'), float) and
                sys.float_info.min <= row['wall_seconds'] <= MAX_WALL_SECONDS for row in rows),
            'invalid journal row wall_seconds')
    summary = summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline['bytes'],
                        freeze=freeze, verified_freeze=freeze)
    _verify_run_manifest(metadata, rows, baseline, freeze, audit_pin=pin)
    if evidence:
        _verify_archived_dev(pin, metadata)
    if not evidence and not verify_published:
        return summary
    _resolved_budget(OUTPUT)
    _lstat_scan(OUTPUT, new=False)
    try:
        with OUTPUT.open('rb') as stream:
            published_bytes = stream.read(4 * MAX_JOURNAL_BYTES + 1)
        require(len(published_bytes) <= 4 * MAX_JOURNAL_BYTES, 'held-out payload exceeds byte bounds')
        published = decode_json(published_bytes)
        if not isinstance(published, dict) or _json(published) != published_bytes:
            raise JournalError('the held-out payload is not canonical JSON')
    except (ValidationError, OSError, ValueError, OverflowError, RecursionError) as exc:
        raise JournalError('cannot read the held-out payload') from exc
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    reconstructed = dict(metadata, rows=ordered, summary=summary, journal_sha256=hashlib.sha256(raw).hexdigest())
    require(_json(reconstructed) == published_bytes, 'held-out payload differs from pinned journal')
    if verify_published:
        _verify_report_digests(head, reconstructed['journal_sha256'], hashlib.sha256(published_bytes).hexdigest())
    return (ordered, published) if evidence else summary


def _verify_report_digests(head, journal_digest, payload_digest):
    require(REPORT in _git('ls-tree', '-r', '--name-only', head, '--', REPORT).splitlines(),
            'committed held-out report is missing')
    report = _git('show', f'{head}:{REPORT}')
    for field, expected in (('journal_sha256', journal_digest), ('payload_sha256', payload_digest)):
        pins = re.findall(rf'(?m)^- {field} `([0-9a-f]{{64}})`$', report)
        require(pins == [expected], f'published {field} differs from the locked evidence')


def _verify_archived_dev(pin, metadata):
    controls, control_sha = _read_artifact(os.fspath(CONTROLS))
    development, dev_sha = _read_artifact(os.fspath(DEVELOPMENT))
    key_blind, key_sha = _read_artifact(os.fspath(KEY_BLIND))
    require(control_sha == pin['controls_sha256'] and dev_sha == pin['dev_sha256'],
            'archived controls or development digest differs from the execution lock')
    require(key_blind == metadata['registered_controls']
            and key_sha == hashlib.sha256(_json(metadata['registered_controls'])).hexdigest()
            and key_blind == {key: controls[key] for key in ('key_blind', 'cutoff_control')},
            'archived key-blind evidence differs from the pinned controls')
    gates = _verify_dev_evidence(development, _control_cells(controls), control_sha, SETTINGS)
    require(gates['predicted_held_out_seconds'] == metadata['projected_wall_seconds'],
            'journal projection differs from the frozen development timings')


def _read_artifact(raw):
    path = _raw_path(raw)
    require(not path.is_relative_to(ROOT), 'pre-freeze evidence must be outside the held-out root')
    _lstat_scan(path, new=False)
    try:
        with path.open('rb') as stream:
            data = stream.read(MAX_JOURNAL_BYTES + 1)
        require(len(data) <= MAX_JOURNAL_BYTES, 'evidence artifact exceeds byte bounds')
        value = decode_json(data)
        if not isinstance(value, dict) or _json(value) != data:
            raise JournalError('noncanonical evidence artifact')
    except (ValidationError, OSError, ValueError, OverflowError, RecursionError) as exc:
        raise JournalError('invalid evidence artifact') from exc
    return value, hashlib.sha256(data).hexdigest()


def _control_cells(payload):
    expected = {('dev', seed, arm) for seed in DEV_SEEDS for arm in ARMS}
    require(isinstance(payload, dict) and payload.keys() == {'rows', 'max_rate', 'key_blind', 'cutoff_control'},
            'invalid control evidence')
    rows = payload['rows']
    require(isinstance(rows, list), 'invalid control evidence')
    cells = {}
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {'mode', 'seed', 'arm', 'untrained'}
                and isinstance(row['mode'], str) and isinstance(row['arm'], str) and type(row['seed']) is int,
                'invalid control evidence row')
        key = (row['mode'], row['seed'], row['arm'])
        require(key in expected and key not in cells, 'unexpected or duplicate control cell')
        _validate_counts(row['untrained'], row['seed'], SETTINGS.eval_episodes)
        cells[key] = row['untrained']
    require(cells.keys() == expected, 'all 18 development untrained cells are required')
    maximum = max(counts[name]['rate'] for counts in cells.values() for name in RECALL_METRICS)
    require(payload.get('max_rate') == maximum, 'control maximum differs from counts')
    require(maximum < 0.45, 'untrained recall must be strictly below 45%')
    _verify_registered_controls({key: payload[key] for key in ('key_blind', 'cutoff_control')})
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 57 requires --workers 2 under nice -n 10')
    ensure_root(output.parent)
    controls = {'key_blind': key_blind_control(), 'cutoff_control': cutoff_control()}
    _verify_registered_controls(controls)
    jobs = [('dev', seed, arm) for seed in DEV_SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][name]['rate'] for row in rows for name in RECALL_METRICS)
    payload = {'rows': rows, 'max_rate': maximum, **controls}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
    if output == CONTROLS:
        write_json_excl(KEY_BLIND, controls)
    return maximum


def dev_gates(rows, summary, baseline):
    """Pre-freeze gates: finite training and a projected 48-cell wall time within the cap."""
    require(len(rows) == len(DEV_SEEDS) * len(ARMS)
            and {(row['seed'], row['arm']) for row in rows} == {(seed, arm) for seed in DEV_SEEDS for arm in ARMS},
            'development calibration requires all six arms on all three dev seeds')
    by_arm = {arm: math.fsum(row['wall_seconds'] for row in rows if row['arm'] == arm) / len(DEV_SEEDS)
              for arm in ARMS}
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    seconds = max(loads)
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bigram = baseline['bigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    return {'finite_pass': all(math.isfinite(row['last_loss']) and row['last_loss'] > 0 for row in rows),
            'beyond_window': {arm: metrics['beyond_window'] for arm, metrics in summary['arms'].items()},
            'prose_gain_bpb': {arm: unigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()},
            'bigram_gain_bpb': {arm: bigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()},
            'predicted_held_out_seconds': seconds,
            'budget_pass': 0 < seconds < PROJECTION_LIMIT}


def _open_journal():
    ensure_root(ROOT)
    _lstat_scan(JOURNAL, new=True)
    return _exclusive(JOURNAL)


def _verify_dev_evidence(development, cells, control_sha, settings):
    wall = development.get('wall_seconds')
    require(_numeric(wall) and 0 < wall <= MAX_WALL_SECONDS, 'invalid development wall_seconds')
    require(development.get('mode') == 'dev' and development.get('seeds') == list(DEV_SEEDS)
            and _json(development.get('settings')) == _json(asdict(settings))
            and development.get('controls_sha256') == control_sha
            and type(development.get('workers')) is int and development['workers'] == HELDOUT_WORKERS,
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS, settings, held_out=False, expected_bytes=baseline['bytes'])
    require(all(row['baselines'] == baseline and row['untrained'] == cells['dev', row['seed'], row['arm']]
                for row in rows), 'development evidence disagrees with baselines or controls')
    gates = dev_gates(rows, summary, baseline)
    require(development.get('summary') == summary and _json(development.get('dev_gates')) == _json(gates),
            'development evidence differs from its recomputed summary and gates')
    require(gates['finite_pass'], 'development evidence must have finite training losses')
    require(gates['budget_pass'], 'development evidence must pass the registered runtime budget')
    return gates


def _bpe_info(tokenizer, train, scoring_records):
    tokens, sizes = _scoring_inputs(tokenizer, scoring_records)
    return {'vocab': VOCAB, 'merges': MERGES, 'merges_sha256': tokenizer.sha256(),
            'fit_documents': sorted(train), 'scored_tokens': sum(len(item) - 1 for item in tokens),
            'total_tokens': sum(map(len, tokens)), 'bytes': sum(sizes)}


def _build_payload(mode, freeze, workers, seeds, settings, wall_seconds, rows, summary,
                   baseline, journal, train, corpus, scoring_records, excluded, control_sha, bpe, dev_sha=None, *, registered_controls=None, projected_wall_seconds=None):
    require((_sha(freeze) and isinstance(journal, bytes)) if mode == 'held_out'
            else mode == 'dev' and freeze is None and journal is None, 'invalid payload freeze')
    require(type(wall_seconds) is float and 0 < wall_seconds <= min(settings.max_wall_seconds, MAX_WALL_SECONDS),
            'invalid payload wall_seconds')
    if mode == 'held_out':
        require(_numeric(projected_wall_seconds) and sys.float_info.min <= projected_wall_seconds < PROJECTION_LIMIT,
                'invalid payload projected_wall_seconds')
    train_sha = hashlib.sha256(_corpus_bytes(_paragraphs(train))).hexdigest()
    score_sha = hashlib.sha256(_corpus_bytes(scoring_records)).hexdigest()
    journal_sha = hashlib.sha256(journal).hexdigest() if journal is not None else None
    require(all(_digest(value) for value in (train_sha, score_sha, control_sha))
            and (_digest(journal_sha) and _digest(dev_sha) if mode == 'held_out' else dev_sha is None),
            'invalid payload SHA-256')
    result = {'bpe': bpe, 'baselines': baseline, 'training_prose_sha256': train_sha,
              'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': wall_seconds,
              'journal_sha256': journal_sha,
              'scoring_prose_sha256': score_sha,
              'scoring_prose_records': len(scoring_records), 'overlapping_scoring_records_excluded': excluded,
              'rows': rows, 'summary': summary, 'controls_sha256': control_sha,
              'training_documents': _corpus_manifest(train), 'scoring_documents': _corpus_manifest(corpus)}
    if mode == 'dev':
        result['dev_gates'] = dev_gates(rows, summary, baseline)
        require(result['dev_gates']['budget_pass'], 'development projects a held-out run at or above 2150 seconds')
    else:
        result['dev_sha256'] = dev_sha
        result['registered_controls'] = registered_controls
        result['projected_wall_seconds'] = projected_wall_seconds
    return result


def run_benchmark(mode, workers, raw_output, *, controls, dev_artifact=None,
                  lock=None, freeze=None, settings=SETTINGS):
    started = time.perf_counter()
    deadline = started + settings.max_wall_seconds
    require(mode in ('dev', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    held_out = mode == 'held_out'
    row_mode = 'held_out' if held_out else 'dev'
    require(output.suffix == '.json', 'output must be a JSON file')
    if held_out:
        require(output == OUTPUT, f'held-out output must be {OUTPUT}')
    else:
        require(not output.is_relative_to(ROOT), f'{ROOT} is reserved for the held-out run')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 57 requires --workers 2 under nice -n 10')
    evidence, control_sha = _read_artifact(controls)
    cells = _control_cells(evidence)
    dev_sha = projected = None
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        ensure_root(ROOT, create=True)
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS,
                'held-out settings must match preregistration')
        verify_freeze(freeze)
        require(Path(controls) == CONTROLS and _raw_path(dev_artifact) == DEVELOPMENT,
                'held-out execution requires the registered development artifacts')
        development, dev_sha = _read_artifact(dev_artifact)
        registered_controls = {key: evidence[key] for key in ('key_blind', 'cutoff_control')}
        _verify_prereg_pins(freeze, {'controls_sha256': control_sha, 'dev_sha256': dev_sha}, registered_controls)
        key_blind, _ = _read_artifact(os.fspath(KEY_BLIND))
        require(key_blind == registered_controls, 'key-blind artifact differs from the registered controls')
        gates = _verify_dev_evidence(development, cells, control_sha, settings)
        projected = gates['predicted_held_out_seconds']
        seeds = HELDOUT_SEEDS
    else:
        require(all(value is None for value in (lock, freeze, dev_artifact)),
                'development accepts no freeze, lock or evidence artifacts')
        require(type(settings.updates) is int and 0 < settings.updates <= MAX_UPDATES
                and settings == replace(SETTINGS, updates=settings.updates), 'invalid development settings')
        ensure_root(output.parent)
        seeds = DEV_SEEDS
    counts = [_model_counts(arm) for arm in ARMS]
    gates_from_counts(*(list(column) for column in zip(*counts, strict=True)))
    train = _read_prose('train')
    dev = _read_prose('dev')
    _check_disjoint(dev, train)
    training_records = _paragraphs(train)
    tokenizer = Tokenizer(fit_bpe(training_records))
    verify_reserved_tokens(tokenizer)
    if held_out:
        acquire_lock(pinned_lock, freeze, control_sha, dev_sha)
        corpus, excluded = _heldout_prose(freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    scoring_records = _paragraphs(corpus)
    baseline = _baseline_prose(training_records, scoring_records)
    bpe = _bpe_info(tokenizer, train, scoring_records)
    if held_out:
        require(len(train) == 8 and len(corpus) == 2, 'invalid training or scoring document count')
        _verify_heldout_corpus(scoring_records, excluded, bpe)
    jobs = [(seed, arm, settings, tokenizer.merges, training_records, scoring_records,
             None if held_out else cells[row_mode, seed, arm], deadline)
            for seed in seeds for arm in ARMS]
    rows = []
    fd = _open_journal() if held_out else None
    try:
        if fd is not None:
            _sync_directory(ROOT)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_run_arm, job) for job in jobs]
            try:
                for future in as_completed(futures, timeout=max(0.0, deadline - time.perf_counter())):
                    row = future.result()
                    row.update(mode=row_mode, freeze=freeze, status='complete', baselines=baseline)
                    _validate_row(row, settings, mode=row_mode, freeze=freeze, expected_bytes=baseline['bytes'])
                    rows.append(row)
                    if fd is not None:
                        _write_all(fd, _json(row))
                        os.fsync(fd)
                    print(f"{mode} {row['seed']}/{row['arm']} {row['wall_seconds']:.2f}s", flush=True)
            except BaseException:
                terminate = getattr(pool, 'terminate_workers', None)
                if terminate is not None:
                    terminate()
                raise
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
            rows, summary, baseline, journal, train, corpus, scoring_records, excluded, control_sha, bpe, dev_sha,
            registered_controls=registered_controls if held_out else None,
            projected_wall_seconds=projected,
        )
        require(0 < result['wall_seconds'] <= settings.max_wall_seconds, 'Wave 57 run exceeded its wall cap')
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
    write_json_excl(output, result, temporary=temporary)
    return result


run = run_benchmark
