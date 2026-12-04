"""Wave 50 protocol, single-use held-out journal, and report generation."""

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

from tmt.model.w50_allcolon_convergence_slots import (
    ARMS, BANK_ARMS, CAPACITY, DIM, GDN_RANK, KEY_DIM, SLOTS, SUPERVISED, SOFT_ARMS, INPLACE_ARM, WIDE_ARM,
    ORTHO_GATE_OFFSET, QUERY_WEIGHT, SLOT_BALANCE_WEIGHT,
    ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime.checkpoint import preserve_seed
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = '3c28e2cd7ab53fa3931715945b63bc4e272bfb97'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w50-d41-i48-d52-allcolon-convergence-slots')
LOCK = ROOT / 'held_out_w50.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w50-d41-i48-d52-allcolon-convergence-slots.md'
PREREG = 'docs/w50-d41-i48-d52-allcolon-convergence-slots-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w50_allcolon_convergence_slots.py', 'src/tmt/runtime/w50_allcolon_convergence_slots.py',
    'scripts/run_w50_allcolon_convergence_slots.py', 'test/runtime/test_w50_allcolon_convergence_slots.py', PREREG,
)
HELDOUT_SEEDS = (9931001, 9931012, 9931023, 9931034, 9931045, 9931056, 9931067, 9931078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
GATE_LAGS = (48, 80, 128)
MIN_SUP_DEV_RECALL = 0.50
MIN_STABILITY_RECALL = 0.40
MIN_STABILITY_MEAN = 0.65
ALLOW_BIMODAL_STABILITY = False
CALIBRATION_RATES = (0.003, 0.0035)
MAX_CONTROL_RECALL = 0.45
_PATH_MAX = 4095
HELDOUT_WORKERS = 3
HELDOUT_SECONDS = 2400
QUERY = 176
QUERY_MARKER = ord('?')
SUPPORT_STRIDE = 3
MAX_JOURNAL_ROWS = len(HELDOUT_SEEDS) * len(ARMS) + 1
MAX_JOURNAL_LINE = 16 * 1024
MAX_JOURNAL_DEPTH = 8
MAX_JOURNAL_BYTES = MAX_JOURNAL_ROWS * MAX_JOURNAL_LINE
MAX_RECORDED_SECONDS = 86400
TRAIN_JITTER = dict(zip(LAGS, (4, 8, 8, 8), strict=True))
KEYS = b'ABCDEFGH'
BINDING_MARKER = ord(':')
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,'
PURE, GLOBAL, HARD, ORTHO8, ORTHO16, INPLACE = ARMS
REGISTERED_COUNTS = dict(zip(ARMS, (
    (15213, 2572), (15186, 2545), (15235, 2594),
    (15236, 2595), (15236, 2595), (15235, 2594),
), strict=True))
CONTRASTS = (
    (ORTHO8, HARD), (ORTHO16, ORTHO8), (ORTHO16, HARD), (HARD, PURE),
    (ORTHO8, PURE), (ORTHO16, PURE), (GLOBAL, PURE), (ORTHO8, GLOBAL),
    (ORTHO16, GLOBAL), (INPLACE, ORTHO8), (INPLACE, ORTHO16), (INPLACE, HARD),
)
OVERWRITE_METRICS = ('overwrite_latest', 'overwrite_stale', 'overwrite_pair')
ALPHA = 0.05
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': (*RECALL_METRICS, 'beyond_window', *OVERWRITE_METRICS), 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 16
STREAM_BYTES = 256
READER_KINDS = dict(zip(ARMS, ('none', 'global', 'bank', 'soft_ortho', 'soft_ortho', 'inplace'), strict=True))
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
    updates: int = 1125
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 48
    per_lag: int = 128
    learning_rate: float = 0.0035
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False
    recall_weight: float = QUERY_WEIGHT
    soft_gate_offset: float = ORTHO_GATE_OFFSET
    slot_balance_weight: float = SLOT_BALANCE_WEIGHT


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


def episode(rng, lag, answer, overwrite, *, queried=None, tokens_only=False):
    """Generate eight current bindings, four genuine revisions and twelve noise bytes."""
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
    for position in rng.sample([i for i in range(QUERY) if i not in occupied], 12):
        tokens[position] = rng.choice(VALUES)
    tokens[QUERY - 1:QUERY + 1] = bytes((QUERY_MARKER, queried))
    if tokens_only:
        return list(tokens)
    supports = sorted(records)
    return list(tokens), supports, supports.index(anchor), latest, stale


def _evaluation_batches(seed, per_lag):
    rng = random.Random(f'w50:recall-eval:{seed}')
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
    choices = mx.array(list(VALUES))
    for lag, tokens, labels, old in _evaluation_batches(seed, per_lag):
        correct = latest = stale = pair = 0
        for start in range(0, len(tokens), RECALL_EVAL_BATCH):
            batch = slice(start, start + RECALL_EVAL_BATCH)
            logits = model(tokens[batch])[:, -1, choices]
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
        for name, value in zip(OVERWRITE_METRICS, (latest, stale, pair), strict=True):
            counts[f'{lag}/{name}'] = _count(value, per_lag // 2)
    for name in OVERWRITE_METRICS:
        counts[name] = _count(sum(counts[f'{lag}/{name}']['correct'] for lag in LAGS), len(LAGS) * per_lag // 2)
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
    if model.attention is None or not model.attention._bank:
        used = 0
    elif model.attention._soft:
        used = int(mx.sum(attention[1][:, -1] > 0).item())
    else:
        used = int(mx.sum(mx.isfinite(attention[3][2])).item())
    return {'tokens': STREAM_BYTES, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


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
            'untrained': _control(ByteModel(arm), seed, arm, SETTINGS.per_lag)}


def _run_arm(job):
    seed, arm, settings, train, corpus, expected_control = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = ByteModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, arm, settings.per_lag)
    require(expected_control is None or control == expected_control,
            'untrained control differs from the pre-training check')
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w50:recall-train:{seed}')
    prose_rng = random.Random(f'w50:prose-train:{seed}')
    prose = [line.encode('utf-8') + b'\n' for line in train]
    supervised = arm in SUPERVISED
    train_started = time.perf_counter()
    for update in range(settings.updates):
        grid = [(LAGS[(update + i) % len(LAGS)], training.randrange(4), bool(training.getrandbits(1)))
                for i in range(settings.recall_batch)]
        training.shuffle(grid)
        recall = [episode(training, lag + training.randint(-TRAIN_JITTER[lag], TRAIN_JITTER[lag]), target, overwrite,
                          tokens_only=not supervised) for lag, target, overwrite in grid]
        teacher = ()
        if supervised:
            recall, supports, address_targets, latest, _ = zip(*recall, strict=True)
            teacher = tuple(map(mx.array, (supports, address_targets, latest)))
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(list(line[start:start + settings.prose_window + 1]))
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array([target for _, target, _ in grid]),
                                        mx.array(excerpts), choices, *teacher)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    stream = _stream(model, corpus)
    used = stream.pop('bank_slots_used')
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.per_lag), 'prose': _prose(model, corpus),
           'stream': stream, 'train_seconds': train_seconds, 'last_loss': loss.item(),
           'bank': {'capacity': CAPACITY[arm], 'used': used},
           'reader': {'kind': READER_KINDS[arm]}, 'untrained': control}
    row['wall_seconds'] = time.perf_counter() - started
    return row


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
    require(not output.name.startswith(('.w40tmp', '.w45tmp', '.w50tmp')),
            'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w50tmp.{nonce}')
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
    ensure_root(ROOT)
    try:
        _lstat_scan(LOCK, new=False)
        with LOCK.open('rb') as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid(),
                    'execution lock must be owned by the effective user with mode 0600')
            raw = stream.read(MAX_JOURNAL_LINE + 1)
        require(len(raw) <= MAX_JOURNAL_LINE, 'execution lock exceeds byte bounds')
        pin = decode_json(raw)
    except (ValueError, OSError, OverflowError, RecursionError, JournalError) as exc:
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


def verify_freeze(freeze):
    require(_sha(freeze), 'freeze must be a full SHA')
    require(_git('rev-list', '--parents', '-n', '1', 'HEAD').split() == [freeze, BASE],
            'HEAD must be the supplied direct child of the pinned base')
    actual = set(_git('diff', '--name-status', '--no-renames', BASE, freeze).splitlines())
    require(actual == {f'A\t{name}' for name in FREEZE_FILES}, 'freeze must contain exactly the five registered additions')
    require(not _git('status', '--porcelain', '--untracked-files=all'), 'freeze checkout must be clean')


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


def _numeric(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _sha(text):
    return isinstance(text, str) and re.fullmatch('[0-9a-f]{40}', text) is not None


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _validate_counts(counts, per_lag, *, control=False):
    revised = per_lag // 2
    expected = {**dict.fromkeys(map(str, LAGS), per_lag),
                **dict.fromkeys((f'{lag}/{name}' for lag in LAGS for name in OVERWRITE_METRICS), revised),
                **dict.fromkeys(OVERWRITE_METRICS, len(LAGS) * revised)}
    require(isinstance(counts, dict) and counts.keys() == expected.keys()
            and all(_valid_rate(counts[name], total) for name, total in expected.items()),
            'invalid journal recall counts or rate')
    for lag in LAGS:
        latest, stale, pair = (counts[f'{lag}/{name}']['correct'] for name in OVERWRITE_METRICS)
        hits = counts[str(lag)]['correct']
        require(latest <= pair <= revised - stale
                and max(0, hits - revised) <= latest <= min(hits, revised),
                'inconsistent lag and overwrite counts')
    require(all(counts[name]['correct'] == sum(counts[f'{lag}/{name}']['correct'] for lag in LAGS)
                for name in OVERWRITE_METRICS), 'inconsistent pooled overwrite counts')
    if control:
        require(all(counts[str(lag)]['rate'] < MAX_CONTROL_RECALL for lag in LAGS),
                'invalid journal untrained control')


def _validate_baseline(baseline):
    require(isinstance(baseline, dict) and baseline.keys() == {'bytes', 'unigram_nll_nats', 'bigram_nll_nats', 'ubits'}
            and type(baseline['bytes']) is int and 0 < baseline['bytes'] <= 100_000 and all(
                _numeric(baseline[key]) and 0 < baseline[key] < 1_000_000
                and baseline[key] <= 1000 * baseline['bytes']
                for key in ('unigram_nll_nats', 'bigram_nll_nats')
            ) and _numeric(baseline['ubits'])
            and baseline['ubits'] == baseline['unigram_nll_nats'] / math.log(2),
            'invalid journal prose baselines')


def _state_budget(arm):
    if arm == 'pure_gdn':
        return 0, 4 * (DIM + 2 * GDN_RANK ** 2)
    if arm in SOFT_ARMS:
        return 4 * (DIM * (1 + (arm == WIDE_ARM)) + CAPACITY[arm] * (2 * KEY_DIM + 1)), 4 * (DIM + GDN_RANK ** 2)
    if arm in BANK_ARMS:
        return 4 * (DIM + 2 + 2 * KEY_DIM + SLOTS * (2 * KEY_DIM + 2)), 4 * (DIM + GDN_RANK ** 2)
    return 4 * (DIM + 1 + 2 * KEY_DIM * STREAM_BYTES), 12 * DIM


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
            and (1 <= bank['used'] <= capacity if arm == INPLACE_ARM else bank['used'] == capacity),
            'invalid journal bank slot counts')
    require(row['reader'] == {'kind': READER_KINDS[arm]}, 'invalid journal reader kind')
    _validate_counts(row['counts'], settings.per_lag)
    _validate_counts(row['untrained'], settings.per_lag, control=True)
    _validate_baseline(row['baselines'])
    require(row['baselines']['bytes'] == expected_bytes, 'inconsistent baseline bytes')
    prose = row['prose']
    require(isinstance(prose, dict) and prose.keys() == {'bytes', 'nll_nats'}
            and type(prose['bytes']) is int and prose['bytes'] == expected_bytes
            and _numeric(prose['nll_nats']) and 0 <= prose['nll_nats'] < 1_000_000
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


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None):
    require(type(expected_bytes) is int and 0 < expected_bytes <= 100_000, 'invalid expected prose byte count')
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
        arms[arm] = {name: group[0][name] for name in ('params', 'backbone_params')}
        arms[arm].update({name: sum(_metric(row, name) for row in group) / len(group)
                          for name in (*FAMILIES['recall'], 'prose_bpb')})
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        require(math.isfinite(arms[arm]['stream_tok_s']), 'invalid aggregate streaming throughput')
        for field in ('attention_peak_bytes', 'recurrent_peak_bytes'):
            arms[arm][field] = max(row['stream'][field] for row in group)
        arms[arm]['untrained_max'] = max(
            count['correct'] / count['total'] for row in group for lag, count in row['untrained'].items() if lag.isdigit()
        )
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
    return {'arms': arms, 'spread': spread, 'families': tests}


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
    require(_numeric(wall) and sys.float_info.min <= wall <= MAX_RECORDED_SECONDS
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


def audit_journal(*, evidence=False):
    pin = recover_freeze()
    freeze = pin['freeze']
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
    summary = summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline['bytes'], freeze=freeze)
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
    _lstat_scan(OUTPUT, new=False)
    try:
        with OUTPUT.open('rb') as stream:
            published_bytes = stream.read(4 * MAX_JOURNAL_BYTES + 1)
        require(len(published_bytes) <= 4 * MAX_JOURNAL_BYTES, 'held-out payload exceeds byte bounds')
        published = decode_json(published_bytes)
        if not isinstance(published, dict) or _json(published) != published_bytes:
            raise JournalError('the held-out payload is not canonical JSON')
    except (OSError, ValueError, OverflowError, RecursionError, JournalError) as exc:
        raise JournalError('cannot read the held-out payload') from exc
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
    except (OSError, ValueError, OverflowError, RecursionError, JournalError) as exc:
        raise JournalError('invalid evidence artifact') from exc
    return value, hashlib.sha256(data).hexdigest()


def _control_cells(payload):
    expected = {('dev', seed, arm) for seed in DEV_SEEDS for arm in ARMS}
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
    require(cells.keys() == expected, 'all 18 development untrained cells are required')
    maximum = max(counts[str(lag)]['rate'] for counts in cells.values() for lag in LAGS)
    require(payload.get('max_rate') == maximum, 'control maximum differs from counts')
    return cells


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 50 requires --workers 3 under nice -n 10')
    jobs = [('dev', seed, arm) for seed in DEV_SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(row['untrained'][str(lag)]['rate'] for row in rows for lag in LAGS)
    payload = {'rows': rows, 'max_rate': maximum}
    _control_cells(payload)
    write_json_excl(output, payload, temporary=temporary)
    return maximum


def dev_gates(rows, summary, baseline):
    require({row['seed'] for row in rows} == {DEV_SEEDS[0]} and len(rows) == len(ARMS)
            and {row['arm'] for row in rows} == set(ARMS), 'seed 11 calibration requires all six arms')
    recall = {row['arm']: _metric(row, 'beyond_window') for row in rows}
    supervised = recall[INPLACE]
    soft = recall[ORTHO16]
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    by_arm = {row['arm']: row['wall_seconds'] for row in rows}
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    seconds = max(loads)
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    gains = {arm: unigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()}
    bigram = baseline['bigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    bigram_gains = {arm: bigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()}
    return {'trained_recall_pass': supervised >= MIN_SUP_DEV_RECALL,
            'supervised_recall': supervised, 's16_recall': soft,
            'prose_gain_bpb': gains, 'bigram_gain_bpb': bigram_gains,
            'prose_pass': all(gain >= MIN_PROSE_GAIN for gain in gains.values())
            and all(gain > 0 for gain in bigram_gains.values()), 'predicted_held_out_seconds': seconds,
            'budget_pass': 0 < seconds <= HELDOUT_SECONDS}


def _open_journal():
    ensure_root(ROOT)
    _lstat_scan(JOURNAL, new=True)
    return _exclusive(JOURNAL)


def _verify_dev_evidence(development, cells, control_sha, settings):
    require(development.get('mode') == 'dev' and development.get('seeds') == [DEV_SEEDS[0]]
            and _json(development.get('settings')) == _json(asdict(settings))
            and development.get('controls_sha256') == control_sha
            and type(development.get('workers')) is int and development['workers'] == HELDOUT_WORKERS,
            'development evidence must match frozen settings and controls')
    baseline, rows = development.get('baselines'), development.get('rows')
    _validate_baseline(baseline)
    require(isinstance(rows, list), 'development evidence must contain all trained rows')
    summary = summarize(rows, DEV_SEEDS[:1], settings, held_out=False, expected_bytes=baseline['bytes'])
    require(all(row['baselines'] == baseline and row['untrained'] == cells['dev', row['seed'], row['arm']]
                for row in rows), 'development evidence disagrees with baselines or controls')
    gates = dev_gates(rows, summary, baseline)
    # The original artifact retains the original gates. Recompute the revised gates from its counts.
    require(development.get('summary') == summary and gates['trained_recall_pass'] and gates['prose_pass'],
            'development evidence must pass the registered recall and prose gates')
    require(gates['budget_pass'], 'development evidence must pass the registered runtime budget')
    return gates


def _verify_stability_evidence(stability, development, cells, control_sha, settings):
    expected = {'mode', 'settings', 'workers', 'seeds', 'controls_sha256', 'baselines', 'rows'}
    require(stability.keys() == expected and stability['mode'] == 'stability'
            and _json(stability['settings']) == _json(asdict(settings))
            and type(stability['workers']) is int and stability['workers'] == HELDOUT_WORKERS
            and _json(stability['seeds']) == _json(DEV_SEEDS[1:])
            and stability['controls_sha256'] == control_sha
            and stability['baselines'] == development['baselines'], 'invalid S16 stability evidence metadata')
    rows = stability['rows']
    require(isinstance(rows, list) and len(rows) == len(DEV_SEEDS) - 1, 'invalid S16 stability evidence row count')
    rates = {DEV_SEEDS[0]: next(_metric(row, 'beyond_window') for row in development['rows'] if row['arm'] == ORTHO16)}
    for expected_seed, row in zip(DEV_SEEDS[1:], rows, strict=True):
        _validate_row(row, settings, mode='dev', freeze=None, expected_bytes=stability['baselines']['bytes'])
        require(row['seed'] == expected_seed and row['arm'] == ORTHO16
                and row['baselines'] == stability['baselines']
                and row['untrained'] == cells['dev', expected_seed, ORTHO16], 'invalid S16 stability evidence cell')
        rates[expected_seed] = _metric(row, 'beyond_window')
    mean = math.fsum(rates.values()) / len(DEV_SEEDS)
    collapsed = sum(rate < MIN_STABILITY_RECALL for rate in rates.values())
    passes = collapsed == 0 or (ALLOW_BIMODAL_STABILITY and collapsed == 1
                               and sum(rate >= MIN_STABILITY_MEAN for rate in rates.values()) >= 2)
    require(passes and mean >= MIN_STABILITY_MEAN,
            f'S16 stability gate failed: per-seed recall {rates}, mean {mean:.2%}')
    return rates, mean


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


def run_benchmark(mode, workers, raw_output, *, controls, dev_artifact=None, stability_artifact=None,
                  lock=None, freeze=None, settings=SETTINGS):
    require(mode in ('dev', 'stability', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    held_out = mode == 'held_out'
    stability_run = mode == 'stability'
    row_mode = 'held_out' if held_out else 'dev'
    require(output.suffix == '.json', 'output must be a JSON file')
    if held_out:
        require(output == OUTPUT, f'held-out output must be {OUTPUT}')
    else:
        require(not output.is_relative_to(ROOT), f'{ROOT} is reserved for the held-out run')
    require(type(workers) is int and workers == HELDOUT_WORKERS and os.nice(0) == 10,
            'Wave 50 requires --workers 3 under nice -n 10')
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
        stability, stability_sha = _read_artifact(stability_artifact)
        prereg = _git('show', f'{freeze}:{PREREG}')
        require(f'Controls LF SHA-256 `{control_sha}`' in prereg
                and f'Dev LF SHA-256 `{dev_sha}`' in prereg
                and f'Stability LF SHA-256 `{stability_sha}`' in prereg, 'evidence differs from the freeze pins')
        _verify_dev_evidence(development, cells, control_sha, settings)
        _verify_stability_evidence(stability, development, cells, control_sha, settings)
        seeds = HELDOUT_SEEDS
    else:
        require(all(value is None for value in (lock, freeze, dev_artifact, stability_artifact)),
                'development accepts no freeze, lock or evidence artifacts')
        require(type(settings.updates) is int and settings.updates > 0
                and settings.learning_rate in CALIBRATION_RATES
                and settings == replace(SETTINGS, updates=settings.updates, learning_rate=settings.learning_rate),
                'invalid development settings')
        ensure_root(output.parent)
        seeds = DEV_SEEDS[1:] if stability_run else DEV_SEEDS[:1]
        require(not stability_run or settings.updates == SETTINGS.updates,
                'stability update count must match preregistration')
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
    arms = (ORTHO16,) if stability_run else ARMS
    jobs = [(seed, arm, settings, training_records, scoring_records,
             None if held_out else cells[row_mode, seed, arm])
            for seed in seeds for arm in arms]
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
        if stability_run:
            result = {'mode': mode, 'settings': asdict(settings), 'workers': workers, 'seeds': seeds,
                      'controls_sha256': control_sha, 'baselines': baseline, 'rows': rows}
            write_json_excl(output, result, temporary=temporary)
            return result
        summary = summarize(rows, seeds, settings, held_out=held_out,
                            expected_bytes=baseline['bytes'], freeze=freeze)
        result = _build_payload(
            mode, freeze, workers, seeds, settings, time.perf_counter() - started,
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
