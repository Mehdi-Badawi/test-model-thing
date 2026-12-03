"""Wave 41 protocol, single-use held-out journal, and report generation."""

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
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tmt.model.w41_swa_alternatives import ARMS, ByteModel, enforce_spread, parameter_count, training_loss
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = 'a1f64693db246e938c40bcdb194236f4fc7c889d'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives')
LOCK = ROOT / 'held_out_w41.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w41-d41-i48-swa-vs-alternatives.md'
PREREG = 'docs/w41-d41-i48-swa-vs-alternatives-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w41_swa_alternatives.py', 'src/tmt/runtime/w41_swa_alternatives.py',
    'scripts/run_w41_swa_alternatives.py', 'test/runtime/test_w41_swa_alternatives.py', PREREG,
)
HELDOUT_SEEDS = (6418001, 6418012, 6418023, 6418034, 6418045, 6418056, 6418067, 6418078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
QUERY = 135
KEYS = b'JKLM'
VALUES = b'WXYZ'
FILLER = b'abcdefghijklnopqrstuv .,:;'
ANCHOR = 'tmt0_swa'
COMPARATORS = tuple(arm for arm in ARMS if arm != ANCHOR)
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': RECALL_METRICS, 'prose': ('prose_bpb',)}
STREAM_BYTES = 256

# Authored for this experiment. Each transcript is assembled from separate sentences.
PROSE = {
    'train': (
        'The baker turned on the light before opening the shutters.',
        'A small dog waited beneath the bench while the rain passed.',
        'When the train stopped, two passengers stepped onto the platform.',
        'She folded the map and put it in the outside pocket of her bag.',
        'The path followed the river until it reached a wooden bridge.',
        'He carried the empty jars downstairs to make room on the shelf.',
        'By evening the wind had cleared the clouds from the western sky.',
        'They left a note for the driver and walked back to the station.',
        'A lamp burned in the window of the house on the corner.',
        'The gate swung shut behind them with a quiet click.',
        'At noon the market was full of people buying fruit and bread.',
        'She set a blue cup beside the kettle and reached for the tea.',
        'The carpenter swept the floor before bringing in the next board.',
        'After the storm a pale strip of sunlight lay across the field.',
        'He placed the book on the desk and began to read the last page.',
        'A bus pulled away as the shopkeeper put out the morning sign.',
        'They planted onions near the wall where the soil stayed warm.',
        'The last ferry crossed the channel shortly after dark.',
        'Someone had left a red scarf on the back of the chair.',
        'She drew the curtains and listened to footsteps on the stairs.',
        'The village kept its old clock even after the tower was rebuilt.',
        'A narrow lane led between two gardens to the schoolyard.',
        'He found a pencil in the drawer and marked the date on the box.',
        'Water ran down the glass as the gardener closed the greenhouse.',
    ),
    'dev': (
        'Before breakfast the librarian carried a stack of returns to the upper floor.',
        'In the courtyard a blackbird hopped along the rim of the fountain.',
        'The windows were open, and the curtains moved in the afternoon breeze.',
        'A boy pushed his bicycle up the hill and stopped beside the old post office.',
        'The neighbors brought bowls of soup to the table near the apple tree.',
        'After the bell rang, the children gathered their coats and hurried outside.',
        'The keeper put fresh water in the trough and counted the horses again.',
        'At dusk one narrow boat remained tied to the lower landing.',
    ),
    'held_out': (
        'A woman in a green apron unlocked the museum and checked the front steps.',
        'The canal curved around the mill before running out beyond the town.',
        'One by one the tennis players took their bags out of the locker room.',
        'On the verandah two cups stood beside a plate of sliced pears.',
        'The messenger tucked the parcel under his arm and went through the arch.',
        'As the fog lifted, the tallest chimney appeared above the rooftops.',
        'The mechanic turned the handle until the latch slipped into place.',
        'A patch of white clover grew where the pavement met the fence.',
    ),
}


@dataclass(frozen=True)
class Settings:
    updates: int = 1400
    recall_batch: int = 8
    prose_batch: int = 8
    prose_window: int = 32
    per_lag: int = 128
    learning_rate: float = 0.003


SETTINGS = Settings()


def prose_bytes(split):
    return '\n'.join(PROSE[split]).encode('utf-8') + b'\n'


def episode(rng, lag, target):
    """Four adjacent key/value bindings in random order, separated by filler."""
    tokens = bytearray(rng.choices(FILLER, k=QUERY + 1))
    assignments = rng.sample(list(VALUES), len(VALUES))
    queried = assignments.index(VALUES[target])
    support = rng.sample([i for i in (-6, -3, 3, 6) if QUERY - lag + i >= 1], 3)
    other_positions = iter(support)
    for bind, (key, value) in enumerate(zip(KEYS, assignments, strict=True)):
        position = QUERY - lag + (0 if bind == queried else next(other_positions))
        tokens[position - 1:position + 1] = bytes((key, value))
    tokens[QUERY] = KEYS[queried]
    return list(tokens)


def _evaluation_batches(seed, per_lag):
    rng = random.Random(f'w41:recall-eval:{seed}')
    for lag in LAGS:
        assignments = list(range(4)) * (per_lag // 4)
        rng.shuffle(assignments)
        tokens = [episode(rng, lag, answer) for answer in assignments]
        yield str(lag), mx.array(tokens), mx.array(assignments)


def _recall(model, seed, per_lag):
    counts = {}
    choices = mx.array(list(VALUES))
    for lag, tokens, labels in _evaluation_batches(seed, per_lag):
        correct = 0
        for start in range(0, len(tokens), 16):
            logits = model(tokens[start:start + 16])[:, -1, choices]
            correct += int(mx.sum(mx.argmax(logits, axis=-1) == labels[start:start + 16]).item())
        counts[lag] = {'correct': correct, 'total': len(tokens)}
    return counts


def _prose(model, split):
    # Reset at each sentence. Score every byte after its first byte, including newline.
    nats, count = 0.0, 0
    for sentence in PROSE[split]:
        tokens = mx.array([list(sentence.encode('utf-8') + b'\n')])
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


def _stream(model, split):
    tokens = mx.array(list(prose_bytes(split)[:STREAM_BYTES]))
    state = model.initial_state()
    logits, warmup_state = model.step(tokens[0], state)
    mx.eval(logits, warmup_state)
    started = time.perf_counter()
    for position in range(STREAM_BYTES):
        logits, state = model.step(tokens[position], state)
        mx.eval(logits, state)
    seconds = time.perf_counter() - started
    # All measured state shapes stay constant or grow monotonically with position.
    return {'tokens': STREAM_BYTES, 'seconds': seconds, 'attention_peak_bytes': _array_bytes(state[2]),
            'recurrent_peak_bytes': _array_bytes(state[:2])}


def _run_arm(job):
    seed, arm, mode, settings = job
    split = 'held_out' if mode == 'held_out' else 'dev'
    started = time.perf_counter()
    mx.random.seed(seed)
    model = ByteModel(arm)
    choices = mx.array(list(VALUES))
    control = _recall(model, seed, settings.per_lag) if mode == 'dev' else None
    if control is not None:
        require(all(100 * row['correct'] < 45 * row['total'] for row in control.values()),
                f'untrained recall control reached 45% for seed {seed}, arm {arm}')
    optimizer = optim.Adam(learning_rate=settings.learning_rate)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w41:recall-train:{seed}')
    prose_rng = random.Random(f'w41:prose-train:{seed}')
    prose = [line.encode('utf-8') + b'\n' for line in PROSE['train']]
    train_started = time.perf_counter()
    for update in range(settings.updates):
        grid = [(LAGS[(update + i) % 4], i // 4 % 4) for i in range(settings.recall_batch)]
        # Rotate answers across the two visits to every lag in a batch, balancing over two updates.
        grid = [(lag, (target + 2 * (update % 2)) % 4) for lag, target in grid]
        training.shuffle(grid)
        recall = [episode(training, lag, target) for lag, target in grid]
        excerpts = []
        for line in prose_rng.choices(prose, k=settings.prose_batch):
            start = prose_rng.randrange(len(line) - settings.prose_window)
            excerpts.append(list(line[start:start + settings.prose_window + 1]))
        loss, gradients = loss_and_grad(model, mx.array(recall), mx.array([target for _, target in grid]),
                                        mx.array(excerpts), choices)
        optimizer.update(model, gradients)
        mx.eval(loss, model.parameters(), optimizer.state)
        require(math.isfinite(loss.item()), f'nonfinite training loss at update {update + 1}, {seed}/{arm}')
    train_seconds = time.perf_counter() - train_started
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.per_lag), 'prose': _prose(model, split),
           'stream': _stream(model, split), 'train_seconds': train_seconds, 'last_loss': loss.item()}
    if control is not None:
        row['untrained'] = control
    row['wall_seconds'] = time.perf_counter() - started
    return row


def _raw_path(raw):
    require(isinstance(raw, str) and raw and '\x00' not in raw, 'path must be a nonempty raw string')
    require(not any(0xD800 <= ord(char) <= 0xDFFF for char in raw), 'path contains a UTF-16 surrogate')
    require(len(raw.encode('utf-8')) <= 4095, 'raw path exceeds 4095 UTF-8 bytes')
    require(raw.startswith('/') and raw not in ('/', '.'), 'path must be absolute and name a file')
    parts = raw[1:].split('/')
    require(all(part not in ('', '.', '..') for part in parts), 'path must be canonical and name a file')
    require(all(len(part.encode('utf-8')) <= 255 for part in parts), 'path component exceeds 255 UTF-8 bytes')
    return Path(raw)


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
    temporary = _raw_path(str(output.with_name(f'.w41tmp.{nonce}')))
    _lstat_scan(output, new=True)
    require(not output.name.startswith('.w41tmp.'), 'destination name uses the reserved temporary prefix')
    _lstat_scan(temporary, new=True)
    return output, temporary


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=False)
    return path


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
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}:
                raise
    finally:
        os.close(fd)


def _exclusive(path):
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)


def publish(output, temporary, data):
    fd = _exclusive(temporary)
    published = False
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(temporary, output)
        published = True
    finally:
        try:
            temporary.unlink()
        except OSError:
            if published:
                raise
    _sync_directory(output.parent)


def acquire_lock(path, freeze):
    fd = _exclusive(path)
    try:
        _write_all(fd, _json({'freeze': freeze, 'pid': os.getpid(), 'seeds': HELDOUT_SEEDS}))
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(path.parent)


def _git(*args):
    # T3's Windows-linked worktree has a drive-letter gitdir; Linux git cannot resolve it.
    windows_link = (REPO / '.git').is_file() and bool(re.match(
        r'gitdir: [A-Za-z]:', (REPO / '.git').read_text(encoding='utf-8'),
    ))
    git = (shutil.which('git.exe') if windows_link else None) or shutil.which('git')
    require(git is not None, 'git executable unavailable for freeze verification')
    result = subprocess.run([git, *args], cwd=REPO, capture_output=True, text=True)
    require(result.returncode == 0, f'git {args[0]} failed: {result.stderr.strip()}')
    return result.stdout.strip()


def verify_freeze(freeze):
    require(isinstance(freeze, str) and re.fullmatch('[0-9a-f]{40}', freeze) is not None, 'freeze must be a full SHA')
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


def summarize(rows, seeds, settings, *, held_out):
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    cells = {(row['seed'], row['arm']): row for row in rows}
    require(set(cells) == expected and len(rows) == len(expected), 'journal is missing or duplicating seed/arm cells')
    expected_bytes = sum(len(line.encode('utf-8')) for line in PROSE['held_out' if held_out else 'dev'])
    for row in rows:
        require(set(row['counts']) == {str(lag) for lag in LAGS}, 'journal lags differ from preregistration')
        for record in row['counts'].values():
            require(type(record['correct']) is int and type(record['total']) is int
                    and 0 <= record['correct'] <= record['total'] == settings.per_lag,
                    'invalid journal recall counts')
        nll = row['prose']['nll_nats']
        require(row['prose']['bytes'] == expected_bytes and math.isfinite(nll) and nll >= 0, 'invalid journal prose totals')
        stream = row['stream']
        require(type(stream['tokens']) is int and stream['tokens'] == STREAM_BYTES
                and math.isfinite(stream['seconds']) and stream['seconds'] > 0,
                'invalid journal streaming counts')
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
    spread = {name: enforce_spread([arm[name] for arm in arms.values()]) for name in ('params', 'backbone_params')}
    tests = {}
    if held_out:
        for family, metrics in FAMILIES.items():
            tests[family] = holm_bonferroni([
                {'arm': arm, 'metric': metric, **paired_t_summary(
                    [_metric(cells[seed, arm], metric) for seed in seeds],
                    [_metric(cells[seed, ANCHOR], metric) for seed in seeds],
                )} for metric in metrics for arm in COMPARATORS
            ])
    return {'arms': arms, 'spread': spread, 'families': tests}


def run(mode, workers, raw_output, *, lock=None, freeze=None, dev_seed=11, settings=SETTINGS):
    require(mode in ('dev', 'held_out'), 'unknown run mode')
    output, temporary = preflight_output(raw_output)
    require(output.parent == ROOT and output.suffix == '.json', f'output must be a JSON file directly inside {ROOT}')
    held_out = mode == 'held_out'
    require((output == OUTPUT) == held_out, f'{OUTPUT} is reserved for the held-out run')
    require(type(workers) is int and 1 <= workers <= 4, 'workers must be between 1 and 4')
    if held_out:
        pinned_lock = resolve_pinned_lock(lock)
        _lstat_scan(JOURNAL, new=True)
        require(workers == 4 and settings == SETTINGS and dev_seed == 11, 'held-out settings must match preregistration')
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
    ROOT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fd = None
    if held_out:
        acquire_lock(pinned_lock, freeze)
        fd = _exclusive(JOURNAL)
    jobs = [(seed, arm, mode, settings) for seed in seeds for arm in ARMS]
    rows = []
    try:
        if fd is not None:
            _sync_directory(ROOT)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_run_arm, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    row = future.result()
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
        reloaded = [json.loads(line) for line in journal.splitlines()]
        require(reloaded == rows, 'journal differs from completed cells')
        rows = reloaded
    rows.sort(key=lambda row: (row['seed'], ARMS.index(row['arm'])))
    summary = summarize(rows, seeds, settings, held_out=held_out)
    result = {'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': time.perf_counter() - started,
              'journal_sha256': hashlib.sha256(journal).hexdigest() if journal is not None else None,
              'rows': rows, 'summary': summary}
    publish(output, temporary, _json(result))
    return result
