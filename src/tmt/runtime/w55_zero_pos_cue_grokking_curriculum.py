"""Wave 55 protocol, single-use held-out journal, and report generation."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import errno
from functools import lru_cache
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

from tmt.model.w55_zero_pos_cue_grokking_curriculum import (
    ARMS, BANK_ARMS, CAPACITY, CURRICULUM_ARMS, DIM, GDN_RANK, KEY_DIM, NORMKEY_ARMS, SUPERVISED, SOFT_ARMS,
    INPLACE_ARM, NORMKEY_GATE, QUERY_WEIGHT, READ_SCALE_INIT, READ_SCALE_MAX, READ_SCALE_MIN,
    ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime.checkpoint import preserve_seed
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = 'a727d0f7bd3fee62075cf13c8da885d647fe8e66'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum')
LOCK = ROOT / 'held_out_w55.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md'
PREREG = 'docs/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w55_zero_pos_cue_grokking_curriculum.py', 'src/tmt/runtime/w55_zero_pos_cue_grokking_curriculum.py',
    'scripts/run_w55_zero_pos_cue_grokking_curriculum.py', 'test/runtime/test_w55_zero_pos_cue_grokking_curriculum.py',
    PREREG,
)
HELDOUT_SEEDS = (9993001, 9993012, 9993023, 9993034, 9993045, 9993056, 9993067, 9993078)
DEV_SEEDS = (11, 22, 33)
KNOWN_SEEDS = (*DEV_SEEDS, *HELDOUT_SEEDS)
# Lag bands over the queried key's latest binding: lag = QUERY - (index of its value byte).
BANDS = ('in_window', 'mid', 'far', 'deep')
BAND_BOUNDS = dict(zip(BANDS, (24, 64, 104, 156), strict=True))
BEYOND = BANDS[1:]
MAX_CONTROL_RECALL = 0.45
_PATH_MAX = 4095
HELDOUT_WORKERS = 2
MAX_WALL_SECONDS = 2400
PINNED_JOURNAL_SHA256 = '58ca318613a1fc457e87db42e610cea11de6628560dbc630e004a2c41cfda709'
PINNED_PAYLOAD_SHA256 = 'bc2e41367248ae72220da4568ea973c8d6701f12575b340b32f6273431df3e1f'
PROJECTION_SECONDS = 2150
MAX_UPDATES = 1800
HELDOUT_SECONDS = MAX_WALL_SECONDS
MAX_LAG = 156
QUERY = MAX_LAG + 2
SHORT_LAG = 48
QUERY_MARKER = ord('?')
BINDINGS = 12
NOISE = 12
MAX_JOURNAL_ROWS = len(HELDOUT_SEEDS) * len(ARMS) + 1
MAX_JOURNAL_LINE = 16 * 1024
MAX_JOURNAL_DEPTH = 8
MAX_JOURNAL_BYTES = MAX_JOURNAL_ROWS * MAX_JOURNAL_LINE
MAX_RECORDED_SECONDS = 86400
MAX_BYTES = 10**6
MAX_NATS = 1_000_000
KEYS = b'ABCDEFGH'
BINDING_MARKER = ord(':')
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,'
PURE, HORIZON, CURRICULUM, NORMKEY, NORMKEY_CURRICULUM, INPLACE = ARMS
TREATMENTS = (CURRICULUM, NORMKEY, NORMKEY_CURRICULUM)
REGISTERED_COUNTS = dict(zip(ARMS, (
    (15213, 2572), (15236, 2595), (15236, 2595),
    (15237, 2596), (15237, 2596), (15235, 2594),
), strict=True))
CONTRASTS = (
    (HORIZON, PURE), (CURRICULUM, HORIZON), (NORMKEY, HORIZON), (NORMKEY_CURRICULUM, HORIZON),
    (NORMKEY_CURRICULUM, CURRICULUM), (NORMKEY_CURRICULUM, NORMKEY),
    (CURRICULUM, PURE), (NORMKEY, PURE), (NORMKEY_CURRICULUM, PURE),
    (CURRICULUM, INPLACE), (NORMKEY, INPLACE), (NORMKEY_CURRICULUM, INPLACE),
)
COLLAPSE_RECALL = 0.40
MAX_COLLAPSE_PERCENT = 40
MIN_COLLAPSE_REDUCTION_PERCENT = 40
PROSE_MARGIN = 0.05
PARITY_MARGIN = 0.10
RECALL_TARGETS = (0.60, 0.75)
OVERWRITE_METRICS = ('overwrite_latest', 'overwrite_stale', 'overwrite_pair')
ALPHA = 0.05
RECALL_METRICS = (*BANDS, 'beyond_window')
FAMILIES = {'recall': (*RECALL_METRICS, *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 32
STREAM_BYTES = 256
READER_KINDS = dict(zip(ARMS, ('none', 'soft_ortho', 'soft_ortho', 'soft_cosine', 'soft_cosine', 'inplace'), strict=True))
KEY_BLIND_EPISODES = 4096
KEY_BLIND_FIT_EPISODES = 2048
MAX_KEY_BLIND = 0.30
MAX_CUTOFF_AWARE = 0.35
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
MIN_PROSE_GAIN = 0.50
SMOOTHING = 0.5


@dataclass(frozen=True)
class Settings:
    updates: int = 1100
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 48
    eval_episodes: int = 1024
    learning_rate: float = 0.0035
    warmup_fraction: float = 0.05
    final_learning_rate_fraction: float = 0.1
    curriculum_hold: float = 0.30
    curriculum_end: float = 0.80
    short_lag: int = SHORT_LAG
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False
    recall_weight: float = QUERY_WEIGHT
    max_wall_seconds: int = MAX_WALL_SECONDS


SETTINGS = Settings()


def _read_prose(split, *, freeze=None, audit=False):
    """Read pinned documents after the execution lock, or verify a completed journal."""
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
    filtered = {path: tuple(record for record in records if not _prose_overlap(record, prior))
                for path, records in candidates.items()}
    require(len(filtered) == 2 and all(filtered.values()), 'held-out prose needs two disjoint documents')
    _check_disjoint(filtered, train, dev)
    excluded = len(_paragraphs(candidates)) - len(_paragraphs(filtered))
    return filtered, excluded


def _corpus_manifest(documents):
    return {path: {'records': len(records), 'bytes': sum(len(record.encode('utf-8')) for record in records),
                   'sha256': hashlib.sha256(_corpus_bytes(records)).hexdigest()}
            for path, records in documents.items()}


def _baseline_prose(train, corpus):
    unigram = [0] * 256
    bigram = [[0] * 256 for _ in range(256)]
    for record in train:
        data = record.encode('utf-8') + b'\n'
        for byte in data:
            unigram[byte] += 1
        for context, byte in zip(data, data[1:]):
            bigram[context][byte] += 1
    total = sum(unigram) + 256 * SMOOTHING
    context_totals = [sum(counts) + 256 * SMOOTHING for counts in bigram]
    unigram_nats, bigram_nats = [], []
    for record in corpus:
        data = record.encode('utf-8') + b'\n'
        for context, byte in zip(data, data[1:]):
            unigram_nats.append(math.log(total / (unigram[byte] + SMOOTHING)))
            bigram_nats.append(math.log(context_totals[context] / (bigram[context][byte] + SMOOTHING)))
    unats = math.fsum(unigram_nats)
    return {'bytes': len(unigram_nats), 'unigram_nll_nats': unats, 'ubits': unats / math.log(2),
            'bigram_nll_nats': math.fsum(bigram_nats)}


def _verify_heldout_baseline(baseline):
    require(baseline['bytes'] == 3363 and round(baseline['ubits'] / 3363, 9) == 4.849528671
            and round(baseline['bigram_nll_nats'] / (3363 * math.log(2)), 9) == 4.084264981,
            'held-out corpus differs from the registered byte count or baselines')


def band_of(lag):
    """Name the registered lag band, or None outside lags 1 through 156."""
    for band in BANDS:
        if 0 < lag <= BAND_BOUNDS[band]:
            return band
    return None


def _binding_ends(rng, query=QUERY):
    """Twelve uniform non-overlapping 3-byte windows with value bytes in [2, query - 2]."""
    free = query - 3 - 2 * (BINDINGS - 1)
    return [2 + stride + 2 * index for index, stride in enumerate(sorted(rng.sample(range(free), BINDINGS)))]


def episode(rng, answer, overwrite, *, queried=None, tokens_only=False, lag=MAX_LAG):
    """Generate one exchangeable all-colon episode whose binding lags lie in [2, lag].

    Twelve bindings occupy uniformly sampled non-overlapping windows. A uniform shuffle assigns the eight
    keys plus four revised duplicates to the windows, and the eight latest values hold each value twice.
    No stride, anchor or delimiter reveals which key is queried. The default lag is the registered full
    distribution (query index 158). Only label-free curriculum training uses shorter episodes.
    """
    require(type(lag) is int and SHORT_LAG <= lag <= MAX_LAG, 'episode lag must lie within the registered range')
    query = lag + 2
    tokens = bytearray(rng.choices(FILLER, k=query + 1))
    if queried is None:
        queried = rng.choice(KEYS)
    others = [key for key in KEYS if key != queried]
    revised = [*rng.sample(others, 3), queried] if overwrite else rng.sample(others, 4)
    labels = [*KEYS, *revised]
    rng.shuffle(labels)
    ends = _binding_ends(rng, query)
    remaining = [value for value in range(len(VALUES)) if value != answer]
    pool = [answer, *remaining, *remaining]
    rng.shuffle(pool)
    values = {queried: answer, **{key: pool.pop() for key in others}}
    current = dict(zip(labels, ends, strict=True))
    for position, label in zip(ends, labels, strict=True):
        current[label] = position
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
    occupied = {query - 1, query}
    for position, binding in records.items():
        occupied.update((position - 2, position - 1, position))
        tokens[position - 2:position + 1] = bytes(binding)
    for position in rng.sample([i for i in range(query) if i not in occupied], NOISE):
        tokens[position] = rng.choice(VALUES)
    tokens[query - 1:query + 1] = bytes((QUERY_MARKER, queried))
    if tokens_only:
        return list(tokens)
    supports = sorted(records)
    return list(tokens), supports, supports.index(current[queried]), sorted(latest), stale


def learning_rate(update, settings):
    """Linear warmup then cosine decay to a floor fraction, a function of the update index only."""
    total = settings.updates
    warmup = max(1, round(settings.warmup_fraction * total))
    if update < warmup:
        return settings.learning_rate * (update + 1) / warmup
    floor = settings.final_learning_rate_fraction
    progress = (update - warmup) / max(1, total - warmup)
    return settings.learning_rate * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def curriculum_lag(update, settings):
    """Label-free lag horizon: short episodes first, then a smoothstep expansion to the full distribution."""
    fraction = update / settings.updates
    if fraction < settings.curriculum_hold:
        return settings.short_lag
    ramp = min(1.0, (fraction - settings.curriculum_hold) / (settings.curriculum_end - settings.curriculum_hold))
    return min(MAX_LAG, round(settings.short_lag + (MAX_LAG - settings.short_lag) * ramp * ramp * (3 - 2 * ramp)))


def _balanced_grid(rng, episodes):
    grid = [(key, answer, revised) for key in KEYS for answer in range(len(VALUES)) for revised in (False, True)]
    require(episodes > 0 and episodes % len(grid) == 0, 'evaluation episodes must balance key, answer and revision')
    grid *= episodes // len(grid)
    rng.shuffle(grid)
    return grid


@lru_cache(maxsize=24)
def _evaluation_set(seed, episodes):
    rng = random.Random(f'w55:recall-eval:{seed}')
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
def eval_totals(seed, episodes):
    """Per-band (episodes, revised episodes) for the registered evaluation set."""
    _, _, stale, lags = _evaluation_set(seed, episodes)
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
        logits = model(tokens[batch])[:, -1, choices]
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


def _prose(model, corpus):
    # Reset at each record. Score every byte after its first byte, including newline.
    nats, count = 0.0, 0
    for record in corpus:
        tokens = mx.array([list(record.encode('utf-8') + b'\n')])
        logits = model(tokens[:, :-1])
        nats += float(nn.losses.cross_entropy(logits, tokens[:, 1:], reduction='sum').item())
        count += tokens.size - 1
    return {'nll_nats': nats, 'bytes': count}


def _array_bytes(tree):
    if isinstance(tree, mx.array):
        return tree.nbytes
    if tree is None:
        return 0
    return sum(_array_bytes(item) for item in tree)


def _stream(model, corpus):
    tokens = mx.array(list(_corpus_bytes(corpus)[:STREAM_BYTES]))
    require(tokens.size == STREAM_BYTES, 'prose corpus is too short for the registered stream')
    state = model.initial_state()
    logits, warmup_state = model.step(tokens[0], state)
    mx.eval(logits, warmup_state)
    started = time.perf_counter()
    attention_peak = recurrent_peak = 0
    for position in range(STREAM_BYTES):
        logits, state = model.step(tokens[position], state)
        mx.eval(logits, state)
        attention_peak = max(attention_peak, _array_bytes(state[2]))
        recurrent_peak = max(recurrent_peak, _array_bytes(state[:2]))
    seconds = time.perf_counter() - started
    attention = state[2]
    if model.attention is None:
        used = 0
    elif model.attention._soft:
        used = int(mx.sum(attention[1][:, -1] > 0).item())
    else:
        used = int(mx.sum(mx.isfinite(attention[3][2])).item())
    return {'tokens': STREAM_BYTES, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _control(model, seed, arm, episodes):
    counts = _recall(model, seed, episodes)
    require(all(counts[name]['rate'] < MAX_CONTROL_RECALL for name in RECALL_METRICS),
            f'untrained recall control reached 45% for seed {seed}, arm {arm}')
    _validate_counts(counts, seed, episodes, control=True)
    return counts


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(ByteModel(arm), seed, arm, SETTINGS.eval_episodes)}


def _run_arm(job):
    seed, arm, settings, train, corpus, expected_control = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = ByteModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, arm, settings.eval_episodes)
    require(expected_control is None or control == expected_control,
            'untrained control differs from the pre-training check')
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w55:recall-train:{seed}')
    prose_rng = random.Random(f'w55:prose-train:{seed}')
    prose = [line.encode('utf-8') + b'\n' for line in train]
    supervised = arm in SUPERVISED
    train_started = time.perf_counter()
    curriculum = arm in CURRICULUM_ARMS
    for update in range(settings.updates):
        optimizer.learning_rate = learning_rate(update, settings)
        lag = curriculum_lag(update, settings) if curriculum else MAX_LAG
        grid = [(training.randrange(len(VALUES)), bool(training.getrandbits(1))) for _ in range(settings.recall_batch)]
        recall = [episode(training, target, overwrite, tokens_only=not supervised, lag=lag)
                  for target, overwrite in grid]
        teacher = ()
        if supervised:
            recall, supports, address_targets, latest, _ = zip(*recall, strict=True)
            teacher = tuple(map(mx.array, (supports, address_targets, latest)))
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(list(line[start:start + settings.prose_window + 1]))
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array([target for target, _ in grid]),
                                        mx.array(excerpts), choices, *teacher)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    stream = _stream(model, corpus)
    used = stream.pop('bank_slots_used')
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.eval_episodes), 'prose': _prose(model, corpus),
           'stream': stream, 'train_seconds': train_seconds, 'last_loss': loss.item(),
           'bank': {'capacity': CAPACITY[arm], 'used': used},
           'reader': {'kind': READER_KINDS[arm]}, 'untrained': control}
    row['wall_seconds'] = time.perf_counter() - started
    return row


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
        'latest': [VALUES.index(value) for _, value in latest.values()],
        'stale': [VALUES.index(value) for position, _, value in bound if position not in kept],
        'noise': [VALUES.index(tokens[index]) for index in range(QUERY - 1)
                  if tokens[index] in VALUES and index not in occupied],
    }


ORDINAL_READERS = tuple(('ordinal', j) for j in range(BINDINGS))
LAG_READERS = tuple(('lag', t) for t in range(2, BAND_BOUNDS['deep'] + 1))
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
    for target in range(2, BAND_BOUNDS['deep'] + 1):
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
    rng = random.Random(f'w55:key-blind:{label}')
    rows = []
    for key, answer, revised in _balanced_grid(rng, episodes):
        tokens, supports, address, _, _ = episode(rng, answer, revised, queried=key)
        rows.append((_predictions(_view(tokens)), answer, QUERY - supports[address]))
    return rows


def _reader_hits(rows, keep):
    chosen = [row for row in rows if keep(row[2])]
    hits = [0] * len(FULL_CONTEXT_READERS)
    for predictions, answer, _ in chosen:
        for index, predicted in enumerate(predictions):
            hits[index] += predicted == answer
    return hits, len(chosen)


def key_blind_control(episodes=KEY_BLIND_EPISODES, fit_episodes=KEY_BLIND_FIT_EPISODES):
    """Cap key-blind predictors on fresh episodes, choosing each predictor on a disjoint fit set."""
    fit, test = _key_blind_set('fit', fit_episodes), _key_blind_set('test', episodes)
    everything, beyond = (lambda lag: True), (lambda lag: lag > BAND_BOUNDS['in_window'])
    # The beyond-window reader is chosen on all fit episodes. The cutoff-aware reader also knows that
    # lag > 24 excludes the last bytes, so it fits on beyond-window episodes.
    scopes = {'overall': (everything, everything), 'beyond_window': (everything, beyond),
              'cutoff_aware': (beyond, beyond)}
    result = {'episodes': episodes, 'fit_episodes': fit_episodes}
    for family, readers in (('position_only', POSITION_READERS), ('full_context', FULL_CONTEXT_READERS)):
        outcome = {}
        for scope, (fit_keep, test_keep) in scopes.items():
            fit_hits, _ = _reader_hits(fit, fit_keep)
            test_hits, total = _reader_hits(test, test_keep)
            best = max(range(len(readers)), key=lambda index: (fit_hits[index], -index))
            outcome[scope] = {'reader': _reader_name(readers[best]), 'correct': test_hits[best], 'total': total,
                              'rate': test_hits[best] / total}
        result[family] = outcome
    return result


def _verify_key_blind(record):
    require(isinstance(record, dict) and record.keys() == {'episodes', 'fit_episodes', 'position_only', 'full_context'}
            and type(record['episodes']) is int and record['episodes'] >= KEY_BLIND_EPISODES
            and type(record['fit_episodes']) is int and record['fit_episodes'] > 0,
            'invalid key-blind control evidence')
    for family in ('position_only', 'full_context'):
        outcome = record[family]
        require(isinstance(outcome, dict) and outcome.keys() == {'overall', 'beyond_window', 'cutoff_aware'},
                'invalid key-blind control family')
        for scope, entry in outcome.items():
            require(isinstance(entry, dict) and entry.keys() == {'reader', 'correct', 'total', 'rate'}
                    and isinstance(entry['reader'], str) and type(entry['correct']) is int
                    and type(entry['total']) is int and 0 <= entry['correct'] <= entry['total'] <= record['episodes']
                    and entry['total'] > 0 and entry['rate'] == entry['correct'] / entry['total']
                    and (scope != 'overall' or entry['total'] == record['episodes']),
                    'invalid key-blind control counts')
            limit = MAX_CUTOFF_AWARE if scope == 'cutoff_aware' else MAX_KEY_BLIND
            require(entry['rate'] <= limit, f'key-blind {family} predictor exceeds {limit:.0%} {scope} accuracy')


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
    require(not output.name.startswith(('.w40tmp', '.w45tmp', '.w50tmp', '.w53tmp', '.w55tmp')),
            'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w55tmp.{nonce}')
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
        root.mkdir(mode=0o700, exist_ok=True)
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
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)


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


def decode_json(raw):
    try:
        return json.loads(raw, parse_int=_decode_integer)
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


def _validate_counts(counts, seed, episodes, *, control=False):
    require(type(seed) is int and seed in KNOWN_SEEDS and type(episodes) is int and episodes > 0,
            'invalid journal recall seed or episode count')
    totals = eval_totals(seed, episodes)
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
        require(latest <= pair <= revised - stale and stale <= revised - latest
                and max(0, hits - (n - revised)) <= latest <= min(hits, revised),
                'inconsistent lag band and overwrite counts')
    require(counts['beyond_window']['correct'] == sum(counts[band]['correct'] for band in BEYOND),
            'inconsistent pooled beyond-window counts')
    require(all(counts[name]['correct'] == sum(counts[f'{band}/{name}']['correct'] for band in BANDS)
                for name in OVERWRITE_METRICS), 'inconsistent pooled overwrite counts')
    if control:
        require(all(counts[name]['rate'] < MAX_CONTROL_RECALL for name in RECALL_METRICS),
                'invalid journal untrained control')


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
    if arm == 'pure_gdn':
        return 0, 4 * (DIM + 2 * GDN_RANK ** 2)
    if arm in SOFT_ARMS:
        return 4 * (2 * DIM + CAPACITY[arm] * (2 * KEY_DIM + 1)), 4 * (DIM + GDN_RANK ** 2)
    return 4 * (DIM + 2 + 2 * KEY_DIM + CAPACITY[arm] * (2 * KEY_DIM + 2)), 4 * (DIM + GDN_RANK ** 2)


@lru_cache(maxsize=len(ARMS))
def _model_counts(arm):
    with preserve_seed():
        model = ByteModel(arm)
        counts = parameter_count(model), parameter_count(model, backbone_only=True)
    require(counts == REGISTERED_COUNTS[arm], f'fresh model counts differ from preregistration for {arm}')
    return counts


def _validate_row(row, settings, *, mode, freeze, expected_bytes):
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
    capacity = CAPACITY[arm]
    bank = row['bank']
    require(isinstance(bank, dict) and bank.keys() == {'capacity', 'used'}
            and all(type(value) is int for value in bank.values())
            and bank['capacity'] == capacity
            and (1 <= bank['used'] <= capacity if arm in BANK_ARMS else bank['used'] == capacity),
            'invalid journal bank slot counts')
    require(row['reader'] == {'kind': READER_KINDS[arm]}, 'invalid journal reader kind')
    _validate_counts(row['counts'], row['seed'], settings.eval_episodes)
    _validate_counts(row['untrained'], row['seed'], settings.eval_episodes, control=True)
    _validate_baseline(row['baselines'])
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES
            and row['baselines']['bytes'] == expected_bytes, 'inconsistent baseline bytes')
    prose = row['prose']
    require(isinstance(prose, dict) and prose.keys() == {'bytes', 'nll_nats'}
            and type(prose['bytes']) is int and 0 < prose['bytes'] <= MAX_BYTES and prose['bytes'] == expected_bytes
            and _numeric(prose['nll_nats']) and 0 <= prose['nll_nats'] < MAX_NATS
            and prose['nll_nats'] <= 1000 * expected_bytes,
            'invalid journal prose totals')
    stream = row['stream']
    require(isinstance(stream, dict) and stream.keys() == {
        'tokens', 'seconds', 'attention_peak_bytes', 'recurrent_peak_bytes',
    } and type(stream['tokens']) is int and stream['tokens'] == STREAM_BYTES
            and _numeric(stream['seconds'])
            and sys.float_info.min <= stream['seconds'] <= MAX_RECORDED_SECONDS,
            'invalid journal streaming counts')
    require(math.isfinite(STREAM_BYTES / stream['seconds']), 'invalid journal streaming throughput')
    attention, recurrent = _state_budget(arm)
    require(all(type(stream[key]) is int and stream[key] == expected for key, expected in (
        ('attention_peak_bytes', attention), ('recurrent_peak_bytes', recurrent)
    )), 'invalid journal state byte counts')
    require(_numeric(row['last_loss']) and row['last_loss'] > 0
            and all(_numeric(row[key]) and sys.float_info.min <= row[key] <= MAX_RECORDED_SECONDS
                    for key in ('train_seconds', 'wall_seconds'))
            and row['wall_seconds'] >= row['train_seconds'] + stream['seconds'], 'invalid journal loss or timing')


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None, baseline=None):
    require(type(expected_bytes) is int and 0 < expected_bytes <= MAX_BYTES, 'invalid expected prose byte count')
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    else:
        require(tuple(seeds) == DEV_SEEDS, 'development statistics require the three registered dev seeds')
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
        arms[arm]['collapses'] = sum(_metric(row, 'beyond_window') < COLLAPSE_RECALL for row in group)
    spread = {name: enforce_spread([arm[name] for arm in arms.values()]) for name in ('params', 'backbone_params')}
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
    result = {'arms': arms, 'spread': spread, 'families': tests}
    if held_out:
        _validate_baseline(baseline)
        result['decisions'] = decide(arms, tests, len(seeds), baseline)
    return result


def decide(arms, families, seeds, baseline):
    """Apply every registered gate: recall tiers, collapse counts, prose preservation, Q1 and Q2."""
    recall = {(test['arm'], test['baseline']): test for test in families['recall'] if test['metric'] == 'beyond_window'}
    prose = {(test['arm'], test['baseline']): test for test in families['prose']}
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bigram = baseline['bigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    reference = {}
    for arm in ARMS:
        mean, bpb = arms[arm]['beyond_window'], arms[arm]['prose_bpb']
        reference[arm] = {
            'beyond_window': mean, 'exceeds_key_blind_ceiling': mean > MAX_KEY_BLIND,
            'reaches_60': mean >= RECALL_TARGETS[0], 'reaches_75': mean >= RECALL_TARGETS[1],
            'collapses': arms[arm]['collapses'],
            'joint_pass': mean >= RECALL_TARGETS[0] and unigram - bpb >= MIN_PROSE_GAIN and bpb < bigram,
        }
    treatments = {}
    for arm in TREATMENTS:
        def wins(other):
            test = recall[arm, other]
            return test['mean_diff'] > 0 and test['holm_significant']

        horizon = arms[HORIZON]['collapses']
        gates = {
            'recall_60': arms[arm]['beyond_window'] >= RECALL_TARGETS[0],
            'beats_pure_holm': wins(PURE),
            'beats_horizon_holm': wins(HORIZON),
            'collapse_rate_at_most_40_percent': 100 * arms[arm]['collapses'] <= MAX_COLLAPSE_PERCENT * seeds,
            'collapse_reduction_at_least_40_percent':
                100 * arms[arm]['collapses'] <= (100 - MIN_COLLAPSE_REDUCTION_PERCENT) * horizon,
            'prose_upper_bound_below_margin': prose[arm, PURE]['ci95_high'] < PROSE_MARGIN,
        }
        gates['q1_pass'] = all(gates.values())
        gates['supervised_noninferior'] = recall[arm, INPLACE]['ci95_low'] > -PARITY_MARGIN
        gates['q2_pass'] = gates['q1_pass'] and gates['supervised_noninferior']
        treatments[arm] = gates
    return {'arms': reference, 'treatments': treatments}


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


def _verify_run_manifest(metadata, rows, baseline, freeze):
    wall = metadata['wall_seconds']
    require(_numeric(wall) and sys.float_info.min <= wall <= MAX_WALL_SECONDS
            and wall >= max(row['wall_seconds'] for row in rows)
            and wall >= math.fsum(row['wall_seconds'] for row in rows) / HELDOUT_WORKERS,
            'invalid journal wall_seconds')
    require(all(_digest(metadata[key]) for key in ('training_prose_sha256', 'scoring_prose_sha256')),
            'invalid journal corpus SHAs')
    train, dev = map(_read_prose, ('train', 'dev'))
    corpus, excluded = _heldout_prose(freeze, train, dev, audit=True)
    training, scoring = map(_paragraphs, (train, corpus))
    expected = {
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


def _verify_prereg_pins(freeze, pin):
    prereg = _git('show', f'{freeze}:{PREREG}')
    require(f'Controls LF SHA-256 `{pin["controls_sha256"]}`' in prereg
            and f'Dev LF SHA-256 `{pin["dev_sha256"]}`' in prereg,
            'preregistration at the freeze does not pin the locked evidence digests')


def audit_journal(*, evidence=False, verify_published=True):
    """Verify the locked journal. Any stray fault is reported as a JournalError.

    Evidence audits authenticate the journal and payload bytes against the committed report digests unless a
    caller deliberately verifies a different (synthetic) journal with verify_published=False.
    """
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
    _verify_prereg_pins(freeze, pin)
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
        'controls_sha256', 'dev_sha256', 'training_documents', 'scoring_documents',
    } and rows, 'invalid journal run metadata')
    baseline = rows[0].get('baselines')
    _validate_baseline(baseline)
    _verify_heldout_baseline(baseline)
    require(all(row.get('baselines') == baseline for row in rows), 'inconsistent journal prose baselines')
    summary = summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline['bytes'],
                        freeze=freeze, baseline=baseline)
    require(metadata['mode'] == 'held_out' and metadata['freeze'] == freeze
            and _json(metadata['seeds']) == _json(HELDOUT_SEEDS)
            and type(metadata['workers']) is int and metadata['workers'] == HELDOUT_WORKERS
            and _json(metadata['settings']) == _json(asdict(SETTINGS))
            and metadata['controls_sha256'] == pin['controls_sha256']
            and metadata['dev_sha256'] == pin['dev_sha256']
            and _json(metadata['baselines']) == _json(baseline), 'journal metadata differs from pinned run')
    _verify_run_manifest(metadata, rows, baseline, freeze)
    if not evidence:
        return summary
    if verify_published:
        require(hashlib.sha256(raw).hexdigest() == PINNED_JOURNAL_SHA256,
                'journal SHA-256 differs from the committed report digest')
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
    if verify_published:
        require(hashlib.sha256(published_bytes).hexdigest() == PINNED_PAYLOAD_SHA256,
                'payload SHA-256 differs from the committed report digest')
    ordered = sorted(rows, key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    reconstructed = dict(metadata, rows=ordered, summary=summary, journal_sha256=hashlib.sha256(raw).hexdigest())
    require(_json(reconstructed) == published_bytes, 'held-out payload differs from pinned journal')
    return ordered, published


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
    require(isinstance(payload, dict) and payload.keys() == {'rows', 'max_rate', 'key_blind'},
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
        _validate_counts(row['untrained'], row['seed'], SETTINGS.eval_episodes, control=True)
        cells[key] = row['untrained']
    require(cells.keys() == expected, 'all 18 development untrained cells are required')
    maximum = max(counts[name]['rate'] for counts in cells.values() for name in RECALL_METRICS)
    require(payload.get('max_rate') == maximum, 'control maximum differs from counts')
    _verify_key_blind(payload['key_blind'])
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 55 requires --workers 2 under nice -n 10')
    key_blind = key_blind_control()
    _verify_key_blind(key_blind)
    jobs = [('dev', seed, arm) for seed in DEV_SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][name]['rate'] for row in rows for name in RECALL_METRICS)
    payload = {'rows': rows, 'max_rate': maximum, 'key_blind': key_blind}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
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
            'budget_pass': 0 < seconds <= PROJECTION_SECONDS}


def _open_journal():
    ensure_root(ROOT)
    _lstat_scan(JOURNAL, new=True)
    return _exclusive(JOURNAL)


def _verify_dev_evidence(development, cells, control_sha, settings):
    require(development.get('mode') == 'dev' and development.get('seeds') == list(DEV_SEEDS)
            and _json(development.get('settings')) == _json(asdict(settings))
            and development.get('controls_sha256') == control_sha
            and type(development.get('workers')) is int and development['workers'] == HELDOUT_WORKERS,
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS, settings, held_out=False, expected_bytes=baseline['bytes'], baseline=baseline)
    require(all(row['baselines'] == baseline and row['untrained'] == cells['dev', row['seed'], row['arm']]
                for row in rows), 'development evidence disagrees with baselines or controls')
    gates = dev_gates(rows, summary, baseline)
    require(development.get('summary') == summary and _json(development.get('dev_gates')) == _json(gates),
            'development evidence differs from its recomputed summary and gates')
    require(gates['finite_pass'], 'development evidence must have finite training losses')
    require(gates['budget_pass'], 'development evidence must pass the registered runtime budget')
    return gates


def _build_payload(mode, freeze, workers, seeds, settings, wall_seconds, rows, summary,
                   baseline, journal, train, corpus, scoring_records, excluded, control_sha, dev_sha=None):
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
              'training_documents': _corpus_manifest(train), 'scoring_documents': _corpus_manifest(corpus)}
    if mode == 'dev':
        result['dev_gates'] = dev_gates(rows, summary, baseline)
    else:
        result['dev_sha256'] = dev_sha
    return result


def run_benchmark(mode, workers, raw_output, *, controls, dev_artifact=None,
                  lock=None, freeze=None, settings=SETTINGS):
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
            'Wave 55 requires --workers 2 under nice -n 10')
    evidence, control_sha = _read_artifact(controls)
    cells = _control_cells(evidence)
    dev_sha = None
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        ensure_root(ROOT, create=True)
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS,
                'held-out settings must match preregistration')
        verify_freeze(freeze)
        development, dev_sha = _read_artifact(dev_artifact)
        prereg = _git('show', f'{freeze}:{PREREG}')
        require(f'Controls LF SHA-256 `{control_sha}`' in prereg
                and f'Dev LF SHA-256 `{dev_sha}`' in prereg, 'evidence differs from the freeze pins')
        _verify_dev_evidence(development, cells, control_sha, settings)
        seeds = HELDOUT_SEEDS
    else:
        require(all(value is None for value in (lock, freeze, dev_artifact)),
                'development accepts no freeze, lock or evidence artifacts')
        require(type(settings.updates) is int and 0 < settings.updates <= MAX_UPDATES
                and settings == replace(SETTINGS, updates=settings.updates), 'invalid development settings')
        ensure_root(output.parent)
        seeds = DEV_SEEDS
    counts = [_model_counts(arm) for arm in ARMS]
    for totals in zip(*counts, strict=True):
        enforce_spread(totals)
    train = _read_prose('train')
    dev = _read_prose('dev')
    _check_disjoint(dev, train)
    started = time.perf_counter()
    if held_out:
        acquire_lock(pinned_lock, freeze, control_sha, dev_sha)
        corpus, excluded = _heldout_prose(freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    training_records, scoring_records = map(_paragraphs, (train, corpus))
    baseline = _baseline_prose(training_records, scoring_records)
    if held_out:
        _verify_heldout_baseline(baseline)
    jobs = [(seed, arm, settings, training_records, scoring_records,
             None if held_out else cells[row_mode, seed, arm])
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
                    row.update(mode=row_mode, freeze=freeze, status='complete', baselines=baseline)
                    _validate_row(row, settings, mode=row_mode, freeze=freeze, expected_bytes=baseline['bytes'])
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
                            expected_bytes=baseline['bytes'], freeze=freeze, baseline=baseline)
        wall_seconds = time.perf_counter() - started
        if held_out:
            require(wall_seconds <= MAX_WALL_SECONDS,
                    f'held-out run exceeded the {MAX_WALL_SECONDS} s wall-time cap')
        result = _build_payload(
            mode, freeze, workers, seeds, settings, wall_seconds,
            rows, summary, baseline, journal, train, corpus, scoring_records, excluded, control_sha, dev_sha,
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
