"""Wave 43 protocol, single-use held-out journal, and report generation."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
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
import struct
import subprocess
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tmt.model.w43_gdn_kv_prose import (
    ARMS, SLOTS, ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = '431ee975883915220a5d00706916644236229444'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w43-d41-i48-gdn-kv-vs-swa-prose')
LOCK = ROOT / 'held_out_w43.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w43-d41-i48-gdn-kv-vs-swa-prose.md'
PREREG = 'docs/w43-d41-i48-gdn-kv-vs-swa-prose-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w43_gdn_kv_prose.py', 'src/tmt/runtime/w43_gdn_kv_prose.py',
    'scripts/run_w43_gdn_kv_prose.py', 'test/runtime/test_w43_gdn_kv_prose.py', PREREG,
)
HELDOUT_SEEDS = (8437001, 8437012, 8437023, 8437034, 8437045, 8437056, 8437067, 8437078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
GATE_LAGS = (48, 80, 128)
MIN_TRAINED_RECALL = 0.80
MAX_CONTROL_RECALL = 0.45
RATE_TOLERANCE = 1e-9
_PATH_MAX = 4095
HELDOUT_WORKERS = 4
HELDOUT_SECONDS = (900, 1800)
QUERY = 148
QUERY_MARKER = ord('?')
SUPPORT_STRIDE = 3
TRAIN_JITTER = (4, 8, 8, 8)
KEYS = b'JKLM'
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,:;'
ANCHOR = 'tmt0_swa'
CONTRASTS = tuple((arm, ANCHOR) for arm in ARMS if arm != ANCHOR) + (
    ('gdn_salience_kv', 'pure_gdn'),
    ('gdn_salience_kv', 'tmt0_swa_salience_kv'),
    ('tmt0_swa_salience_kv', 'tmt0_global_attn'),
    ('gdn_salience_kv', 'tmt0_global_attn'),
    ('gdn_salience_kv', 'tmt0_linear_attn_salience_kv'),
)
ALPHA = 0.05
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': RECALL_METRICS, 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 16
STREAM_BYTES = 256
READER_KINDS = dict(zip(ARMS, ('none', 'bank', 'swa', 'swa', 'global', 'linear'), strict=True))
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
    'held_out': ('docs/w39-d41-bpe-long-horizon-tying.md',),
}
MIN_PROSE_GAIN = 0.50
SMOOTHING = 0.5

@dataclass(frozen=True)
class Settings:
    updates: int = 1400
    recall_batch: int = 8
    prose_batch: int = 12
    prose_window: int = 48
    per_lag: int = 128
    learning_rate: float = 0.003
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False


SETTINGS = Settings()


def _read_prose(split):
    """Extract full narrative paragraphs and retain their punctuation and case."""
    records = []
    for path in PROSE_SOURCES[split]:
        text = _git('show', f'{BASE}:{path}')
        text = re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*', '', text)
        for paragraph in re.split(r'\n\s*\n', text):
            if not paragraph or not paragraph[0].isalpha():
                continue
            paragraph = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', paragraph)
            paragraph = ' '.join(paragraph.replace('`', '').replace('**', '').split())
            if len(paragraph) >= 64 and paragraph[-1:] in '.!?':
                records.append(paragraph)
    require(bool(records), f'no prose records for {split}')
    return tuple(records)


def _sentences(records):
    return {sentence.casefold() for record in records
            for sentence in re.split(r'(?<=[.!?])\s+', record)}


def _check_disjoint(scoring, *seen):
    require(not _sentences(scoring) & _sentences(record for corpus in seen for record in corpus),
            'scoring prose must be sentence-disjoint from earlier splits')


def _heldout_prose(lock, freeze, train, dev):
    """Open pinned held-out prose only after acquiring the execution lock."""
    require(lock == LOCK and json.loads(lock.read_bytes()) == {
        'freeze': freeze, 'pid': os.getpid(), 'seeds': list(HELDOUT_SEEDS),
    },
            'held-out prose requires the acquired freeze lock')
    candidates = _read_prose('held_out')
    prior = _sentences((*train, *dev))
    corpus = tuple(record for record in candidates if not _sentences((record,)) & prior)
    _check_disjoint(corpus, train, dev)
    require(len(_corpus_bytes(corpus)) >= STREAM_BYTES, 'disjoint held-out prose is too short')
    return corpus, len(candidates) - len(corpus)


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
    return {'bytes': len(unigram_nats), 'unigram_nll_nats': math.fsum(unigram_nats),
            'bigram_nll_nats': math.fsum(bigram_nats)}

def episode(rng, lag, target):
    """Random bijection, independent record order, and a marked key-only query."""
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    assignments = rng.sample(list(VALUES), len(VALUES))
    queried = assignments.index(VALUES[target])
    order = rng.sample(range(len(KEYS)), len(KEYS))
    address_target = order.index(queried)
    support = [QUERY - lag + SUPPORT_STRIDE * (i - address_target) for i in range(len(KEYS))]
    for bind, position in zip(order, support, strict=True):
        key, value = KEYS[bind], assignments[bind]
        tokens[position - 1:position + 1] = bytes((key, value))
    tokens[QUERY - 1] = QUERY_MARKER
    tokens[QUERY] = KEYS[queried]
    return list(tokens), support, address_target


def _evaluation_batches(seed, per_lag):
    rng = random.Random(f'w43:recall-eval:{seed}')
    for lag in LAGS:
        assignments = list(range(4)) * (per_lag // 4)
        rng.shuffle(assignments)
        tokens = [episode(rng, lag, answer)[0] for answer in assignments]
        yield str(lag), mx.array(tokens), mx.array(assignments)


def _recall(model, seed, per_lag):
    counts = {}
    choices = mx.array(list(VALUES))
    for lag, tokens, labels in _evaluation_batches(seed, per_lag):
        correct = 0
        for start in range(0, len(tokens), RECALL_EVAL_BATCH):
            batch = slice(start, start + RECALL_EVAL_BATCH)
            logits = model(tokens[batch])[:, -1, choices]
            correct += int(mx.sum(mx.argmax(logits, axis=-1) == labels[batch]).item())
        counts[lag] = {'correct': correct, 'total': len(tokens), 'rate': correct / len(tokens)}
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
    slots = state[2][3] if state[2] is not None else None
    used = int(mx.sum(mx.isfinite(slots[2])).item()) if slots is not None else 0
    return {'tokens': STREAM_BYTES, 'seconds': seconds, 'attention_peak_bytes': attention_peak,
            'recurrent_peak_bytes': recurrent_peak, 'bank_slots_used': used}


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _control(model, seed, arm, per_lag):
    counts = _recall(model, seed, per_lag)
    require(all(row['rate'] < MAX_CONTROL_RECALL for row in counts.values()),
            f'untrained recall control reached 45% for seed {seed}, arm {arm}')
    return counts


def _run_control(job):
    mode, seed, arm = job
    mx.random.seed(seed)
    return {'mode': mode, 'seed': seed, 'arm': arm,
            'untrained': _control(ByteModel(arm), seed, arm, SETTINGS.per_lag)}


def _run_arm(job):
    seed, arm, settings, train, corpus = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = ByteModel(arm)
    choices = mx.array(list(VALUES))
    control = _control(model, seed, arm, settings.per_lag)
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w43:recall-train:{seed}')
    prose_rng = random.Random(f'w43:prose-train:{seed}')
    prose = [line.encode('utf-8') + b'\n' for line in train]
    train_started = time.perf_counter()
    for update in range(settings.updates):
        grid = [(LAGS[(update + i) % 4], i // 4 % 4) for i in range(settings.recall_batch)]
        # Rotate answers across the two visits to every lag in a batch, balancing over two updates.
        grid = [(lag, (target + 2 * (update % 2)) % 4) for lag, target in grid]
        training.shuffle(grid)
        sampled = (episode(training, lag + training.randint(-TRAIN_JITTER[LAGS.index(lag)],
                                                          TRAIN_JITTER[LAGS.index(lag)]), target)
                   for lag, target in grid)
        recall, supports, address_targets = zip(*sampled, strict=True)
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(list(line[start:start + settings.prose_window + 1]))
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array([target for _, target in grid]),
                                        mx.array(excerpts), choices, mx.array(supports), mx.array(address_targets))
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
           'bank': {'capacity': SLOTS if arm.endswith('_salience_kv') else 0, 'used': used},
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
    require(not output.name.startswith(('.w40tmp', '.w43tmp')), 'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w43tmp.{nonce}')
    _resolved_budget(temporary)
    _lstat_scan(temporary, new=True)
    return output, temporary


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=False)
    _resolved_budget(path)
    return path


def ensure_root(root):
    try:
        root.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and info.st_mode & 0o022 == 0,
            'artifact root must be a non-symlink directory owned by the effective user and not group/world writable')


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


def acquire_lock(path, freeze):
    path = _raw_path(os.fspath(path))
    _resolved_budget(path)
    _lstat_scan(path, new=False)
    fd = _exclusive(path)
    try:
        _write_all(fd, _json({'freeze': freeze, 'pid': os.getpid(), 'seeds': HELDOUT_SEEDS}))
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(path.parent)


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
    if name == 'prose_bpb':
        return row['prose']['nll_nats'] / (row['prose']['bytes'] * math.log(2))
    counts = row['counts'][name.split('@')[1]]
    return counts['correct'] / counts['total']


def _valid_rate(record, total):
    if not isinstance(record, dict):
        return False
    hits, trials, rate = (record.get(name) for name in ('correct', 'total', 'rate'))
    if type(hits) is not int or type(trials) is not int or not 0 <= hits <= trials == total or trials == 0:
        return False
    exact = hits / trials
    float32 = struct.unpack('!f', struct.pack('!f', exact))[0]
    return (type(rate) in (int, float) and 0 <= rate <= 1
            and (abs(rate - exact) <= RATE_TOLERANCE or rate == float32))


def _numeric(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _sha(text):
    return isinstance(text, str) and re.fullmatch('[0-9a-f]{40}', text) is not None


def _validate_row(row, settings, *, mode, freeze, expected_bytes):
    require(isinstance(row, dict), 'journal row must be an object')
    require(row.get('status') == 'complete', 'invalid journal status')
    require(row.get('mode') == mode, 'invalid journal mode')
    require('freeze' in row and row['freeze'] == freeze, 'invalid journal freeze')
    arm = row.get('arm')
    require(isinstance(arm, str) and arm in ARMS and type(row.get('seed')) is int,
            'invalid journal seed or arm')
    require(all(type(row.get(name)) is int and row[name] > 0 for name in ('params', 'backbone_params')),
            'invalid journal parameter counts')
    bank, reader = row.get('bank'), row.get('reader')
    require(isinstance(bank, dict), 'journal bank must be an object')
    require(isinstance(reader, dict), 'journal reader must be an object')
    capacity = SLOTS if arm.endswith('_salience_kv') else 0
    require(type(bank.get('capacity')) is int and bank['capacity'] == capacity
            and type(bank.get('used')) is int and 0 <= bank['used'] <= capacity,
            'invalid journal bank slot counts')
    require(reader.get('kind') == READER_KINDS[arm], 'invalid journal reader kind')
    lags = {str(lag) for lag in LAGS}
    counts, control = row.get('counts'), row.get('untrained')
    require(isinstance(counts, dict) and set(counts) == lags, 'journal lags differ from preregistration')
    require(isinstance(control, dict) and set(control) == lags, 'untrained controls must cover the registered lags')
    require(all(_valid_rate(record, settings.per_lag)
                and record['correct'] / record['total'] < MAX_CONTROL_RECALL
                for record in control.values()), 'invalid journal untrained control')
    require(all(_valid_rate(record, settings.per_lag) for record in counts.values()),
            'invalid journal recall counts or rate')
    prose = row.get('prose')
    require(isinstance(prose, dict) and type(prose.get('bytes')) is int and prose['bytes'] == expected_bytes
            and _numeric(prose.get('nll_nats')) and prose['nll_nats'] >= 0, 'invalid journal prose totals')
    stream = row.get('stream')
    require(isinstance(stream, dict) and type(stream.get('tokens')) is int and stream['tokens'] == STREAM_BYTES
            and _numeric(stream.get('seconds')) and stream['seconds'] > 0, 'invalid journal streaming counts')
    require(all(type(stream.get(name)) is int and stream[name] >= 0
                for name in ('attention_peak_bytes', 'recurrent_peak_bytes')), 'invalid journal state byte counts')


def summarize(rows, seeds, settings, *, held_out, expected_bytes, freeze=None):
    require(type(expected_bytes) is int and expected_bytes > 0, 'invalid expected prose byte count')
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
            require(len({row[name] for row in group}) == 1, f'inconsistent parameter counts for {arm}')
        arms[arm] = {name: group[0][name] for name in ('params', 'backbone_params')}
        arms[arm].update({name: sum(_metric(row, name) for row in group) / len(group)
                          for name in (*RECALL_METRICS, 'prose_bpb')})
        arms[arm]['stream_tok_s'] = sum(row['stream']['tokens'] for row in group) / sum(
            row['stream']['seconds'] for row in group)
        for field in ('attention_peak_bytes', 'recurrent_peak_bytes'):
            arms[arm][field] = max(row['stream'][field] for row in group)
        arms[arm]['untrained_max'] = max(
            count['correct'] / count['total'] for row in group for count in row['untrained'].values()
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
    try:
        rows = [json.loads(line) for line in data.splitlines()]
    except (ValueError, UnicodeError) as exc:
        raise ValidationError('journal must contain valid JSON lines') from exc
    require(bool(rows) and all(isinstance(row, dict) for row in rows), 'journal row must be an object')
    return rows


def audit_journal(raw, freeze):
    path = _raw_path(raw)
    _resolved_budget(path)
    _lstat_scan(path, new=False)
    rows = read_journal(path.read_bytes())
    baseline = rows[0].get('baselines')
    require(isinstance(baseline, dict) and all(
        _numeric(baseline.get(key)) and baseline[key] >= 0 for key in ('unigram_nll_nats', 'bigram_nll_nats')
    ), 'invalid journal prose baselines')
    require(all(row.get('baselines') == baseline for row in rows), 'inconsistent journal prose baselines')
    return summarize(rows, HELDOUT_SEEDS, SETTINGS, held_out=True, expected_bytes=baseline.get('bytes'),
                     freeze=freeze)


def run_controls(workers, raw_output):
    output, temporary = preflight_output(raw_output)
    require(not output.is_relative_to(ROOT) and output.suffix == '.json',
            'controls require a JSON output outside the held-out root')
    require(type(workers) is int and 1 <= workers <= HELDOUT_WORKERS, 'workers must be between 1 and 4')
    jobs = [(mode, seed, arm) for mode, seeds in (('dev', DEV_SEEDS), ('held_out', HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(_run_control, jobs))
    maximum = max(count['rate'] for row in rows for count in row['untrained'].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_excl(output, {'rows': rows, 'max_rate': maximum}, temporary=temporary)
    return maximum


def dev_gates(rows, summary, baseline):
    trained = any(row['seed'] == DEV_SEEDS[0] and all(
        row['counts'][str(lag)]['rate'] >= MIN_TRAINED_RECALL for lag in GATE_LAGS) for row in rows)
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    by_arm = {row['arm']: row['wall_seconds'] for row in rows}
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    seconds = max(loads)
    unigram = baseline['unigram_nll_nats'] / (baseline['bytes'] * math.log(2))
    gains = {arm: unigram - metrics['prose_bpb'] for arm, metrics in summary['arms'].items()}
    return {'trained_recall_pass': trained, 'prose_gain_bpb': gains,
            'prose_pass': all(gain >= MIN_PROSE_GAIN for gain in gains.values()), 'predicted_held_out_seconds': seconds,
            'budget_pass': HELDOUT_SECONDS[0] <= seconds <= HELDOUT_SECONDS[1]}


def run(mode, workers, raw_output, *, lock=None, freeze=None, dev_seed=11, settings=SETTINGS):
    require(mode in ('dev', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    held_out = mode == 'held_out'
    require(output.suffix == '.json', 'output must be a JSON file')
    if held_out:
        require(output == OUTPUT, f'held-out output must be {OUTPUT}')
    else:
        require(not output.is_relative_to(ROOT), f'{ROOT} is reserved for the held-out run')
    require(type(workers) is int and 1 <= workers <= HELDOUT_WORKERS, 'workers must be between 1 and 4')
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        ensure_root(ROOT)
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS and dev_seed == DEV_SEEDS[0],
                'held-out settings must match preregistration')
        require(os.nice(0) == 10, 'held-out mode requires nice -n 10')
        verify_freeze(freeze)
        seeds = HELDOUT_SEEDS
    else:
        require(lock is None and freeze is None and dev_seed in DEV_SEEDS, 'development requires a registered dev seed')
        require(settings.updates > 0 and settings.per_lag > 0 and settings.per_lag % 4 == 0,
                'positive updates and a positive multiple of four episodes per lag are required')
        seeds = (dev_seed,)
    counts = [(parameter_count(model), parameter_count(model, backbone_only=True)) for model in map(ByteModel, ARMS)]
    for totals in zip(*counts, strict=True):
        enforce_spread(totals)
    if not held_out:
        output.parent.mkdir(parents=True, exist_ok=True)
    train = _read_prose('train')
    dev = _read_prose('dev')
    _check_disjoint(dev, train)
    started = time.perf_counter()
    if held_out:
        acquire_lock(pinned_lock, freeze)
        corpus, excluded = _heldout_prose(pinned_lock, freeze, train, dev)
    else:
        corpus, excluded = dev, 0
    baseline = _baseline_prose(train, corpus)
    jobs = [(seed, arm, settings, train, corpus) for seed in seeds for arm in ARMS]
    rows = []
    fd = _exclusive(JOURNAL) if held_out else None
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
    finally:
        if fd is not None:
            os.close(fd)
    journal = JOURNAL.read_bytes() if held_out else None
    if journal is not None:
        reloaded = read_journal(journal)
        require(reloaded == rows, 'journal differs from completed cells')
        rows = reloaded
    rows.sort(key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    summary = summarize(rows, seeds, settings, held_out=held_out,
                        expected_bytes=baseline['bytes'], freeze=freeze)
    result = {'baselines': baseline, 'training_prose_sha256': hashlib.sha256(_corpus_bytes(train)).hexdigest(),
              'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': time.perf_counter() - started,
              'journal_sha256': hashlib.sha256(journal).hexdigest() if journal is not None else None,
              'scoring_prose_sha256': hashlib.sha256(_corpus_bytes(corpus)).hexdigest(),
              'scoring_prose_records': len(corpus), 'overlapping_scoring_records_excluded': excluded,
              'rows': rows, 'summary': summary}
    if not held_out:
        result['dev_gates'] = dev_gates(rows, summary, baseline)
    write_json_excl(output, result, temporary=temporary)
    return result
