"""Wave 51 protocol: BPE tokenizer, single-use held-out journal, and statistics."""

import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import errno
import functools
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

from tmt.model.w51_bpe_reshead_allcolon_s16 import (
    ARMS, BANK_ARMS, DIM, HEADS, MERGES, PLAN, STOP, VOCAB, TokenModel, gates_from_counts,
    key_dim_of, non_backbone_count, parameter_count, slots_of, training_loss,
)
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = '3c28e2cd7ab53fa3931715945b63bc4e272bfb97'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w51-d41-i48-d52-bpe-reshead-allcolon-s16')
LOCK = ROOT / 'held_out_w51.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w51-d41-i48-d52-bpe-reshead-allcolon-s16.md'
PREREG = 'docs/w51-d41-i48-d52-bpe-reshead-allcolon-s16-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w51_bpe_reshead_allcolon_s16.py', 'src/tmt/runtime/w51_bpe_reshead_allcolon_s16.py',
    'scripts/run_w51_bpe_reshead_allcolon_s16.py', 'test/runtime/test_w51_bpe_reshead_allcolon_s16.py', PREREG,
)
HELDOUT_SEEDS = (9961001, 9961012, 9961023, 9961034, 9961045, 9961056, 9961067, 9961078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
GATE_LAGS = (48, 80, 128)
MIN_DEV_RECALL = 0.65
MAX_CONTROL_RECALL = 0.45
COLLAPSE_RECALL = 0.40
BARRIER_RECALL = 0.60
NONINFERIORITY_BPB = 0.05
MAX_COLLAPSE_FRACTION = 0.40
_PATH_MAX = 4095
HELDOUT_WORKERS = 2
HELDOUT_SECONDS = 2400
HELDOUT_CELLS = 48
DF = len(HELDOUT_SEEDS) - 1
QUERY = 176
QUERY_MARKER = ord('?')
SUPPORT_STRIDE = 3
TRAIN_JITTER = (4, 8, 8, 8)
KEYS = b'ABCDEFGH'
BINDING_MARKER = ord(':')
VALUES = b'WXYZ'
# No colon or semicolon in the filler: the colon marks bindings only and no arm sees a semicolon cue.
FILLER = b'abcdefghijklnopqrstuv .,'
NOISE_BYTES = 12
# Keys, values and the two markers must each stay one token under any BPE merge list.
RESERVED = frozenset(KEYS + VALUES + bytes((BINDING_MARKER, QUERY_MARKER)))
PURE_UNTIED, HARD_S8, SOFT_S8, SOFT_S16, SOFT_S16_FULL, SOFT_S16_RESHEAD = ARMS
GATED_ARMS = (SOFT_S16, SOFT_S16_RESHEAD)
CONTRASTS = (
    (SOFT_S16, HARD_S8), (SOFT_S16, SOFT_S8), (SOFT_S8, HARD_S8), (SOFT_S16, PURE_UNTIED),
    (SOFT_S8, PURE_UNTIED), (SOFT_S16_RESHEAD, SOFT_S16), (SOFT_S16_RESHEAD, SOFT_S16_FULL),
    (SOFT_S16_FULL, SOFT_S16), (SOFT_S16_RESHEAD, HARD_S8),
)
OVERWRITE_METRICS = ('overwrite_latest', 'overwrite_stale', 'overwrite_pair')
ALPHA = 0.05
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': (*RECALL_METRICS, 'beyond_window', *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 16
STREAM_TOKENS = 256
READER_KINDS = dict(zip(ARMS, ('none', 'hard_topk', *('soft_ortho',) * 4), strict=True))
HEAD_KINDS = dict(HEADS)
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
# The locked Wave 51 corpus and BPE, pinned independently of the journal being audited.
PINNED_TRAINING_SHA256 = 'e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6'
PINNED_SCORING_SHA256 = '838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba'
PINNED_JOURNAL_SHA256 = '2081121681dbd3554db18516d1840a53426aaf7e1e38d4382c61153835ac239c'
PINNED_PAYLOAD_SHA256 = 'ab5fe47fd8810e9b3648c6a2b92d1b5a7e4bee3e901f8355000b5fa3771341c7'
PINNED_MERGES_SHA256 ='cabf81e4d66a7e537b8ada5093a9321db6eb8f740bad67b645ba8a9c60d2eaac'
PINNED_SCORING_RECORDS = 11
PINNED_SCORING_EXCLUDED = 1
PINNED_SCORING_BYTES = 3374
PINNED_SCORING_TARGETS = 1463
PINNED_SEQUENCE_TOKENS = 1474
PINNED_BASELINES = {'bigram_nll_nats': 9563.355876045644, 'bytes': 3374, 'ubits': 16411.284750663537,
                    'unigram_nll_nats': 11375.435754288856}
PINNED_TRAINING_DOCUMENTS = {
    'docs/w26-d51-diffusion-blocks-recurrent.md': (2, 173, '36e4b325576323cf34c5bab5abcb64bca398fb6a77483d5cb95f7c96fb471e46'),
    'docs/w27-d51-unequal-blocks-hnet.md': (3, 1584, '923a49fd5b30985b002a467da9aeaf2bedc3b567bfcdde8623f3862bf9b1314b'),
    'docs/w28-d41-decoupled-tied-head.md': (4, 2139, '531c15a02ccc426a10b619003acae05e6d4ec2487387403729097a9c8e9ead39'),
    'docs/w29-i48-d52-content-addressed-kv-swa.md': (6, 2107, '0e1a1ad3184f06fb89c6d1e1cfa5a69cddc8467c884bebd7852ff5e9f7489ea4'),
    'docs/w30-d52-salience-kv-overload-multibind.md': (6, 2094, 'e52df0745c3926f8d3a6b89e478a645ee428c67bc73115d5941f18c73129efe3'),
    'docs/w31-d41-partial-vocab-high-power.md': (14, 4941, '8df11b2671779b4e89aca27b14c10dec77499be9f61e478818a483cff72be3c9'),
    'docs/w33-d52-nonadjacent-layout-generalization.md': (17, 6734, '049a16f79920e20b5f3a710b263af319bdd05168d136bbf0b7bb7d5e41e408ee'),
    'docs/w36-d49-hard-span-kv-starvation.md': (12, 4156, 'c9cdda0d6e5dc22975ec97160c73d9a37ca6d611b6e78ec5c53ea89ba897bedb'),
}
PINNED_SCORING_DOCUMENTS = {
    'docs/w28-i48-beyond-window-landmark-swa.md': (3, 1062, '52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697'),
    'docs/w39-d41-bpe-long-horizon-tying.md': (8, 2301, '2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354'),
}
MIN_PROSE_GAIN = 0.50
SMOOTHING = 0.5


@dataclass(frozen=True)
class Settings:
    updates: int = 900
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 24
    per_lag: int = 128
    learning_rate: float = 0.005
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False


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

def _read_prose(split, *, freeze=None):
    """Read pinned documents. Held-out reads require this process's execution lock."""
    if split == 'held_out':
        pin = recover_freeze()
        require(pin['freeze'] == freeze and pin['pid'] == os.getpid(),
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


def _heldout_prose(freeze, train, dev):
    candidates = _read_prose('held_out', freeze=freeze)
    prior = [record.casefold().encode('utf-8') for record in (*_paragraphs(train), *_paragraphs(dev))]
    filtered = {path: tuple(record for record in records if not _prose_overlap(record, prior))
                for path, records in candidates.items()}
    require(len(filtered) == 2 and all(filtered.values()), 'held-out prose needs two disjoint documents')
    _check_disjoint(filtered, train, dev)
    excluded = len(_paragraphs(candidates)) - len(_paragraphs(filtered))
    return filtered, excluded


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _corpus_manifest(documents):
    return {path: {'records': len(records), 'bytes': sum(len(record.encode('utf-8')) for record in records),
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


def episode(rng, lag, answer, overwrite, *, queried=None):
    """Generate eight current bindings, four genuine revisions and twelve noise bytes.

    Every binding is K:V with one shared colon, so no byte marks a role, a decoy or a stale write. Every symbol
    is one reserved token, so all six arms see the identical token episode.
    """
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    if queried is None:
        queried = rng.choice(KEYS)
    others = [key for key in KEYS if key != queried]
    revised = set(rng.sample(others, 3 if overwrite else 4))
    anchor = QUERY - lag
    grid = [position for position in range(2 + (anchor - 2) % SUPPORT_STRIDE,
                                           QUERY - 1, SUPPORT_STRIDE) if position != anchor]
    query_stale = rng.choice([position for position in grid if position < anchor]) if overwrite else None
    positions = iter(rng.sample([position for position in grid if position != query_stale],
                                10 if overwrite else 11))
    records = {}
    latest = []
    stale = -1
    for key in KEYS:
        if key == queried:
            old, current, value = query_stale, anchor, VALUES[answer]
        elif key in revised:
            old, current = sorted((next(positions), next(positions)))
            value = rng.choice(VALUES)
        else:
            old, current, value = None, next(positions), rng.choice(VALUES)
        records[current] = (key, BINDING_MARKER, value)
        latest.append(current)
        if old is not None:
            previous = rng.choice([option for option in VALUES if option != value])
            records[old] = (key, BINDING_MARKER, previous)
            if key == queried:
                stale = VALUES.index(previous)
    occupied = {QUERY - 1, QUERY}
    for position, binding in records.items():
        occupied.update((position - 2, position - 1, position))
        tokens[position - 2:position + 1] = bytes(binding)
    for position in rng.sample([i for i in range(QUERY) if i not in occupied], NOISE_BYTES):
        tokens[position] = rng.choice(VALUES)
    tokens[QUERY - 1:QUERY + 1] = bytes((QUERY_MARKER, queried))
    supports = sorted(records)
    return list(tokens), supports, supports.index(anchor), latest, stale


def _evaluation_batches(seed, per_lag):
    rng = random.Random(f'w51:recall-eval:{seed}')
    for lag in LAGS:
        grid = [(key, answer, revised) for key in KEYS for answer in range(4) for revised in (False, True)]
        require(per_lag % len(grid) == 0, 'evaluation probes must balance key, answer and revision')
        grid *= per_lag // len(grid)
        rng.shuffle(grid)
        probes = [episode(rng, lag, answer, revised, queried=key) for key, answer, revised in grid]
        yield str(lag), mx.array([probe[0] for probe in probes]), mx.array([answer for _, answer, _ in grid]), (
            mx.array([probe[-1] for probe in probes]))


def _count(correct, total):
    return {'correct': correct, 'total': total, 'rate': correct / total}


def _recall(model, seed, per_lag):
    counts = {}
    latest = stale = pair = 0
    choices = mx.array(list(VALUES))
    for lag, tokens, labels, old in _evaluation_batches(seed, per_lag):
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
                for pivot in pivots:
                    changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % VOCAB])
                    drift = mx.max(mx.abs(model(changed[None, :])[0][:pivot] - expected[:pivot])).item()
                    entry['future_influence'] = max(entry['future_influence'], drift)
                state = model.initial_state()
                logits = []
                for token in tokens:
                    output, state = model.step(token, state)
                    mx.eval(output, state)
                    logits.append(output)
                entry[f'{name}_{label}'] = mx.max(mx.abs(mx.stack(logits) - expected)).item()
        report[arm] = entry
    return report


def _control(model, seed, arm, per_lag):
    counts = _recall(model, seed, per_lag)
    lags = {str(lag) for lag in LAGS}
    require(lags.issubset(counts) and all(_valid_rate(counts[lag], per_lag)
                                        and counts[lag]['rate'] < MAX_CONTROL_RECALL for lag in lags),
            f'untrained recall control reached 45% or has invalid counts for seed {seed}, arm {arm}')
    return counts


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(TokenModel(arm), seed, arm, SETTINGS.per_lag)}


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
    training = random.Random(f'w51:recall-train:{seed}')
    prose_rng = random.Random(f'w51:prose-train:{seed}')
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
           'bank': {'capacity': slots_of(arm), 'used': used},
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
    require(not output.name.startswith(('.w40tmp', '.w45tmp', '.w46tmp', '.w51tmp')),
            'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w51tmp.{nonce}')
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
    try:
        ensure_root(ROOT)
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


def verify_freeze(freeze):
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', 'HEAD').split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
    require(actual == {f'A\t{name}' for name in FREEZE_FILES}, 'freeze must contain exactly the five registered additions')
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
MAX_BYTES = 10 ** 6
MAX_NATS = 1e6


def _numeric(value):
    """A finite int or float. Python compares an arbitrarily large int to a float exactly, so 10**400 fails."""
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _bounded(value, low, high):
    return _numeric(value) and low < value <= high


def _timing(value):
    """A finite wall-clock duration. Subnormal values below the smallest normal float are not timings."""
    return _numeric(value) and sys.float_info.min <= value <= MAX_SECONDS


@functools.lru_cache(maxsize=1)
def registered_counts():
    """Total and backbone parameter counts of every registered arm, from the model definitions."""
    models = [TokenModel(arm) for arm in ARMS]
    return {arm: (parameter_count(model), parameter_count(model, backbone_only=True))
            for arm, model in zip(ARMS, models, strict=True)}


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
    # Half of each lag's probes are revised. A lag's revised hits lie between max(0, hits - R) and min(hits, R),
    # where R is that lag's revised-probe count, so the pooled latest count lies in the summed interval.
    revised = per_lag // 2
    hits = [counts[str(lag)]['correct'] for lag in LAGS]
    require(sum(max(0, value - revised) for value in hits) <= latest <= sum(min(value, revised) for value in hits),
            'revised-probe hits are inconsistent with per-lag hits')
    if control:
        require(all(counts[str(lag)]['rate'] < MAX_CONTROL_RECALL for lag in LAGS),
                'invalid journal untrained control')


def _validate_baseline(baseline):
    require(isinstance(baseline, dict) and baseline.keys() == {'bytes', 'unigram_nll_nats', 'bigram_nll_nats', 'ubits'}
            and type(baseline['bytes']) is int and 0 < baseline['bytes'] <= MAX_BYTES and all(
                _numeric(baseline[key]) and 0 < baseline[key] < MAX_NATS for key in ('unigram_nll_nats', 'bigram_nll_nats')
            ) and all(baseline[key] <= MAX_NLL_PER_BYTE * baseline['bytes'] for key in ('unigram_nll_nats', 'bigram_nll_nats'))
            and _numeric(baseline['ubits'])
            and baseline['ubits'] == baseline['unigram_nll_nats'] / math.log(2),
            'invalid journal prose baselines')


def _state_budget(arm):
    depth, rank = PLAN[arm][:2]
    recurrent = 4 * (DIM + depth * rank ** 2)
    slots, key = slots_of(arm), key_dim_of(arm)
    if arm not in BANK_ARMS:
        return 0, recurrent
    if READER_KINDS[arm] == 'hard_topk':
        # Previous embedding, cached key and value, pending salience, bank keys, values, salience and int32 positions,
        # and the int32 stream position.
        return 4 * (DIM + 2 * key + 1 + slots * (2 * key + 2) + 1), recurrent
    return 4 * (DIM + slots * (2 * key + 1)), recurrent


def _validate_row(row, settings, *, mode, freeze, expected_bytes):
    fields = {'status', 'mode', 'freeze', 'arm', 'seed', 'params', 'backbone_params', 'bank', 'reader',
              'counts', 'untrained', 'prose', 'stream', 'train_seconds', 'wall_seconds', 'last_loss', 'baselines'}
    require(isinstance(row, dict) and row.keys() == fields, 'invalid journal row schema')
    # Range checks precede every product with a byte count, so an enormous integer cannot overflow a float.
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES, 'invalid expected prose byte count')
    require(row['status'] == 'complete' and row['mode'] == mode and row['freeze'] == freeze,
            'invalid journal status, mode or freeze')
    arm = row['arm']
    require(isinstance(arm, str) and arm in ARMS and type(row['seed']) is int, 'invalid journal seed or arm')
    require(all(type(row[name]) is int and row[name] > 0 for name in ('params', 'backbone_params'))
            and row['params'] - row['backbone_params'] == non_backbone_count(arm)
            and (row['params'], row['backbone_params']) == registered_counts()[arm],
            'invalid journal parameter counts')
    capacity = slots_of(arm)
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
            and _numeric(prose['nll_nats']) and 0 <= prose['nll_nats'] < MAX_NATS
            and prose['nll_nats'] <= MAX_NLL_PER_BYTE * expected_bytes,
            'invalid journal prose totals')
    stream = row['stream']
    require(isinstance(stream, dict) and stream.keys() == {
        'tokens', 'seconds', 'attention_peak_bytes', 'recurrent_peak_bytes',
    } and type(stream['tokens']) is int and stream['tokens'] == STREAM_TOKENS
            and _timing(stream['seconds']) and math.isfinite(stream['tokens'] / stream['seconds']),
            'invalid journal streaming counts')
    attention, recurrent = _state_budget(arm)
    require(all(type(stream[key]) is int and stream[key] == expected for key, expected in (
        ('attention_peak_bytes', attention), ('recurrent_peak_bytes', recurrent)
    )), 'invalid journal state byte counts')
    require(_bounded(row['last_loss'], 0, MAX_LOSS)
            and all(_timing(row[key]) for key in ('train_seconds', 'wall_seconds'))
            and row['wall_seconds'] >= row['train_seconds'] + stream['seconds'], 'invalid journal loss or timing')


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None):
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES, 'invalid expected prose byte count')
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
        beyond = [_metric(row, 'beyond_window') for row in group]
        arms[arm]['beyond_window_sd'] = math.sqrt(
            sum((value - arms[arm]['beyond_window']) ** 2 for value in beyond) / (len(beyond) - 1))
        arms[arm]['collapses'] = sum(1 for value in beyond if value < COLLAPSE_RECALL)
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        require(math.isfinite(arms[arm]['stream_tok_s']), 'invalid journal streaming throughput')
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


def _validate_documents(manifest, paths):
    """A per-document manifest has exactly the pinned paths with positive counts and a SHA-256 digest each."""
    require(isinstance(manifest, dict) and manifest.keys() == set(paths) and all(
        isinstance(item, dict) and item.keys() == {'records', 'bytes', 'sha256'}
        and type(item['records']) is int and item['records'] > 0
        and type(item['bytes']) is int and item['bytes'] > 0 and _digest(item['sha256'])
        for item in manifest.values()), 'invalid journal document manifest')
    return sum(item['records'] for item in manifest.values()), sum(item['bytes'] for item in manifest.values())


def _validate_metadata(metadata, baseline):
    """Corpus digests, document manifests and BPE metadata of the locked run."""
    require(_digest(metadata['training_prose_sha256']) and _digest(metadata['scoring_prose_sha256']),
            'invalid journal corpus digests')
    _, _ = _validate_documents(metadata['training_documents'], PROSE_SOURCES['train'])
    records, size = _validate_documents(metadata['scoring_documents'], PROSE_SOURCES['held_out'])
    require(type(metadata['scoring_prose_records']) is int and metadata['scoring_prose_records'] == records
            and type(metadata['overlapping_scoring_records_excluded']) is int
            and metadata['overlapping_scoring_records_excluded'] >= 0
            and baseline['bytes'] == size + records, 'journal corpus counts differ from the document manifest')
    bpe = metadata['bpe']
    require(isinstance(bpe, dict) and bpe.keys() == {
        'vocab', 'merges', 'merges_sha256', 'fit_documents', 'scoring_tokens', 'scoring_bytes',
    } and type(bpe['vocab']) is int and bpe['vocab'] == VOCAB and type(bpe['merges']) is int
            and bpe['merges'] == MERGES and _digest(bpe['merges_sha256'])
            and bpe['fit_documents'] == sorted(PROSE_SOURCES['train'])
            and type(bpe['scoring_tokens']) is int and 0 < bpe['scoring_tokens'] <= bpe['scoring_bytes']
            and type(bpe['scoring_bytes']) is int and bpe['scoring_bytes'] == baseline['bytes'],
            'invalid journal BPE metadata')
    require(_timing(metadata['wall_seconds']), 'invalid journal run wall time')


def _pinned(condition, message):
    if not condition:
        raise JournalError(message)


def verify_freeze_commit(freeze, controls_sha, dev_sha):
    """Check the freeze against Git itself, from any later checkout that contains it."""
    _pinned(_sha(freeze), 'freeze must be a full SHA')
    try:
        _git('cat-file', '-e', f'{freeze}^{{commit}}')
        parents = _git('rev-list', '--parents', '-n', '1', freeze).split()
        _pinned(parents == [freeze, BASE], 'freeze commit must be the direct child of the pinned base')
        actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
        _pinned(actual == {f'A\t{name}' for name in FREEZE_FILES},
                'freeze commit must contain exactly the five registered additions')
        prereg = _git('show', f'{freeze}:{PREREG}')
        _git('merge-base', '--is-ancestor', freeze, 'HEAD')
        _pinned(_git('show', f'HEAD:{PREREG}') == prereg, 'committed preregistration differs from the freeze')
    except JournalError:
        raise
    except ValidationError as exc:
        raise JournalError(f'freeze commit cannot be verified in Git: {exc}') from exc
    _pinned(f'Controls LF SHA-256 `{controls_sha}`' in prereg and f'Dev LF SHA-256 `{dev_sha}`' in prereg,
            'lock evidence digests differ from the freeze preregistration')


def _verify_pinned_corpus(metadata, baseline):
    """The scoring corpus, baselines and BPE equal the registered values, not merely each other."""
    for key, value in (('training_prose_sha256', PINNED_TRAINING_SHA256), ('scoring_prose_sha256', PINNED_SCORING_SHA256)):
        _pinned(metadata[key] == value, f'{key} differs from the pinned corpus')
    for key, pinned in (('training_documents', PINNED_TRAINING_DOCUMENTS), ('scoring_documents', PINNED_SCORING_DOCUMENTS)):
        _pinned(metadata[key] == {path: {'records': count, 'bytes': size, 'sha256': digest}
                                  for path, (count, size, digest) in pinned.items()},
                f'{key} differ from the pinned corpus manifest')
    bpe = metadata['bpe']
    _pinned(metadata['scoring_prose_records'] == PINNED_SCORING_RECORDS
            and metadata['overlapping_scoring_records_excluded'] == PINNED_SCORING_EXCLUDED
            and baseline['bytes'] == PINNED_SCORING_BYTES == bpe['scoring_bytes']
            and bpe['scoring_tokens'] == PINNED_SCORING_TARGETS
            and bpe['scoring_tokens'] + metadata['scoring_prose_records'] == PINNED_SEQUENCE_TOKENS,
            'scoring token or byte counts differ from the pinned corpus')
    _pinned(_json(baseline) == _json(PINNED_BASELINES), 'prose baselines differ from the pinned corpus')
    _pinned(bpe['vocab'] == VOCAB == 1025 and bpe['merges'] == MERGES == 768
            and bpe['merges_sha256'] == PINNED_MERGES_SHA256, 'BPE metadata differs from the pinned tokenizer')
    _pinned(type(metadata['wall_seconds']) in (int, float) and 0 < metadata['wall_seconds'] <= HELDOUT_SECONDS,
            f'run wall time must be positive and at most the registered {HELDOUT_SECONDS} s cap')


def audit_journal(*, evidence=False, verify_published=None):
    """Validate the locked journal. Evidence mode also checks Git, the corpus and the payload, and raises JournalError.

    Evidence mode authenticates the journal and payload against the digests published in the report unless
    verify_published is False, which only synthetic-journal tests of orthogonal defects should pass.
    """
    if not evidence:
        return _audit_journal(False, False)
    try:
        return _audit_journal(True, verify_published is not False)
    except JournalError:
        raise
    except (ValidationError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError,
            ValueError) as exc:
        raise JournalError(str(exc) or type(exc).__name__) from exc


def _verify_published_digests(raw, published_bytes):
    """The journal and payload are the bytes whose digests the committed report publishes."""
    _pinned(hashlib.sha256(raw).hexdigest() == PINNED_JOURNAL_SHA256,
            'journal SHA-256 differs from the published digest')
    _pinned(hashlib.sha256(published_bytes).hexdigest() == PINNED_PAYLOAD_SHA256,
            'payload SHA-256 differs from the published digest')
    try:
        report = _git('show', f'HEAD:{REPORT}')
    except ValidationError as exc:
        raise JournalError(f'committed report cannot be read in Git: {exc}') from exc
    _pinned(f'`{PINNED_JOURNAL_SHA256}`' in report and f'`{PINNED_PAYLOAD_SHA256}`' in report,
            'published digests are missing from the committed report')


def _audit_journal(evidence, verify_published=False):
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
    _validate_metadata(metadata, baseline)
    require(metadata['mode'] == 'held_out' and metadata['freeze'] == freeze
            and metadata['seeds'] == list(HELDOUT_SEEDS) and metadata['workers'] == HELDOUT_WORKERS
            and metadata['settings'] == _loads(_json(asdict(SETTINGS)), 'invalid settings')
            and metadata['controls_sha256'] == pin['controls_sha256']
            and metadata['dev_sha256'] == pin['dev_sha256']
            and _json(metadata['baselines']) == _json(baseline), 'journal metadata differs from pinned run')
    if not evidence:
        return summary
    verify_freeze_commit(freeze, pin['controls_sha256'], pin['dev_sha256'])
    _verify_pinned_corpus(metadata, baseline)
    _lstat_scan(OUTPUT, new=False)
    try:
        published_bytes = OUTPUT.read_bytes()
    except OSError as exc:
        raise JournalError('cannot read the held-out payload') from exc
    if verify_published:
        _verify_published_digests(raw, published_bytes)
    published = _loads(published_bytes, 'cannot read the held-out payload')
    try:
        canonical = isinstance(published, dict) and _json(published) == published_bytes
    except (ValueError, RecursionError, OverflowError) as exc:
        raise JournalError('the held-out payload is not canonical JSON') from exc
    if not canonical:
        raise JournalError('the held-out payload is not canonical JSON')
    refit = Tokenizer(fit_bpe(_paragraphs(_read_prose('train'))))
    require(refit.sha256() == metadata['bpe']['merges_sha256'], 'tokenizer differs from a training-prose refit')
    require(len(refit.merges) == MERGES and VOCAB == 1025, 'refit tokenizer is not the registered 1025-token BPE')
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
    expected = {(mode, seed, arm) for mode, seeds in (('dev', DEV_SEEDS), ('held_out', HELDOUT_SEEDS))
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
    require(payload.get('max_rate') == maximum, 'control maximum differs from counts')
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and 1 <= workers <= HELDOUT_WORKERS,
            f'workers must be between 1 and {HELDOUT_WORKERS}')
    jobs = [(mode, seed, arm) for mode, seeds in (('dev', DEV_SEEDS), ('held_out', HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][str(lag)]['rate'] for row in rows for lag in LAGS)
    payload = {'rows': rows, 'max_rate': maximum}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
    return maximum


def schedule_seconds(by_arm):
    """Greedy two-worker makespan of the held-out cell sequence, from mean per-arm dev wall seconds."""
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    return max(loads)


def dev_gates(rows, summary, baseline):
    """Pre-freeze calibration over all three dev seeds and all six arms (18 trained cells)."""
    require(len(rows) == len(DEV_SEEDS) * len(ARMS)
            and {(row['seed'], row['arm']) for row in rows} == {(seed, arm) for seed in DEV_SEEDS for arm in ARMS},
            'dev calibration requires all six arms on seeds 11, 22 and 33')
    cells = {(row['seed'], row['arm']): row for row in rows}
    beyond = {arm: [_metric(cells[seed, arm], 'beyond_window') for seed in DEV_SEEDS] for arm in ARMS}
    collapse_free = all(value >= COLLAPSE_RECALL for arm in GATED_ARMS for value in beyond[arm])
    mean_pass = all(sum(beyond[arm]) / len(DEV_SEEDS) >= MIN_DEV_RECALL for arm in GATED_ARMS)
    recall_pass = collapse_free and mean_pass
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
        'beyond_window': beyond, 'recall_pass': recall_pass, 'collapse_free': collapse_free, 'mean_pass': mean_pass,
        'prose_gain_bpb': gains, 'bigram_gain_bpb': bigram_gains,
        'prose_pass': all(gain >= MIN_PROSE_GAIN for values in gains.values() for gain in values)
        and all(gain > 0 for values in bigram_gains.values() for gain in values),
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
            and development.get('workers') == HELDOUT_WORKERS,
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS, settings, held_out=False, expected_bytes=baseline['bytes'])
    require(all(row['baselines'] == baseline and row['untrained'] == cells['dev', row['seed'], row['arm']]
                for row in rows), 'development evidence disagrees with baselines or controls')
    gates = dev_gates(rows, summary, baseline)
    require(development.get('summary') == summary and development.get('dev_gates') == gates
            and gates['recall_pass'] and gates['prose_pass'] and gates['control_pass'],
            'development evidence must pass the registered recall, prose and control gates')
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
        result['dev_gates'] = dev_gates(rows, summary, baseline)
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
        ensure_root(ROOT, create=True)
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS,
                'held-out settings must match preregistration')
        require(os.nice(0) == 10, 'held-out mode requires nice -n 10')
        verify_freeze(freeze)
        development, dev_sha = _read_artifact(dev_artifact)
        prereg = _git('show', f'{freeze}:{PREREG}')
        require(f'Controls LF SHA-256 `{control_sha}`' in prereg
                and f'Dev LF SHA-256 `{dev_sha}`' in prereg, 'evidence differs from the freeze pins')
        _verify_dev_evidence(development, cells, control_sha, settings)
        seeds = HELDOUT_SEEDS
    else:
        require(lock is None and freeze is None and dev_artifact is None, 'dev accepts no freeze, lock or dev artifact')
        require(type(settings.updates) is int and settings.updates > 0
                and settings == replace(SETTINGS, updates=settings.updates), 'invalid development settings')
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
    started = time.perf_counter()
    if held_out:
        acquire_lock(pinned_lock, freeze, control_sha, dev_sha)
        corpus, excluded = _heldout_prose(freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    training_records, scoring_records = map(_paragraphs, (train, corpus))
    baseline = _baseline_prose(training_records, scoring_records)
    bpe = _bpe_info(tokenizer, train, scoring_records)
    jobs = [(seed, arm, settings, tokenizer.merges, training_records, scoring_records, cells[mode, seed, arm])
            for seed in seeds for arm in ARMS]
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
    write_json_excl(output, result, temporary=temporary)
    return result


run = run_benchmark
