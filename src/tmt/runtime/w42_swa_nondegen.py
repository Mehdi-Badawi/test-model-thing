"""Wave 42 protocol, single-use held-out journal, and report generation."""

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
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tmt.model.w42_swa_nondegen import ARMS, ByteModel, enforce_spread, parameter_count, training_loss
from tmt.runtime.i48_benchmark import holm_bonferroni, paired_t_summary
from tmt.util.validation import ValidationError, require


BASE = 'a1f64693db246e938c40bcdb194236f4fc7c889d'
REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/var/tmp/tmt-w42-d41-i48-why-swa-nondegen-recall')
LOCK = ROOT / 'held_out_w42.lock'
JOURNAL = ROOT / 'held_out.rows.jsonl'
OUTPUT = ROOT / 'held_out.json'
REPORT = 'docs/w42-d41-i48-why-swa-nondegen-recall.md'
PREREG = 'docs/w42-d41-i48-why-swa-nondegen-recall-prereg.md'
FREEZE_FILES = (
    'src/tmt/model/w42_swa_nondegen.py', 'src/tmt/runtime/w42_swa_nondegen.py',
    'scripts/run_w42_swa_nondegen.py', 'test/runtime/test_w42_swa_nondegen.py', PREREG,
)
HELDOUT_SEEDS = (7429001, 7429012, 7429023, 7429034, 7429045, 7429056, 7429067, 7429078)
DEV_SEEDS = (11, 22, 33)
LAGS = (16, 48, 80, 128)
GATE_LAGS = (48, 80)
MIN_TRAINED_RECALL = 0.75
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
)
ALPHA = 0.05
RECALL_METRICS = tuple(f'recall@{lag}' for lag in LAGS)
FAMILIES = {'recall': RECALL_METRICS, 'prose': ('prose_bpb',)}
RECALL_EVAL_BATCH = 16
STREAM_BYTES = 256
HELDOUT_PROSE_SOURCE = f'{BASE}:VISION.md'

# The Wave 41 training and development text, kept separate from the new prose split.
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
}

@dataclass(frozen=True)
class Settings:
    updates: int = 1400
    recall_batch: int = 8
    prose_batch: int = 8
    prose_window: int = 32
    per_lag: int = 128
    learning_rate: float = 0.003
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    bias_correction: bool = False


SETTINGS = Settings()


def _heldout_prose(lock, freeze):
    """Open the pinned prose only after the registered execution acquires its lock."""
    require(lock == LOCK and json.loads(lock.read_bytes())['freeze'] == freeze,
            'held-out prose requires the acquired freeze lock')
    corpus = tuple(' '.join(p.split()) for p in _git('show', HELDOUT_PROSE_SOURCE).split('\n\n')
                   if p and p[0].isalpha() and p[-1] in '.!?')
    seen = ' '.join((' '.join(PROSE['train']), ' '.join(PROSE['dev']))).lower()
    require(corpus and all(sentence.lower() not in seen for paragraph in corpus
                           for sentence in re.split(r'(?<=[.!?])\s+', paragraph)),
            'held-out prose must be disjoint from training and development')
    return corpus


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
    rng = random.Random(f'w42:recall-eval:{seed}')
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
    for position in range(STREAM_BYTES):
        logits, state = model.step(tokens[position], state)
        mx.eval(logits, state)
    seconds = time.perf_counter() - started
    # All measured state shapes stay constant or grow monotonically with position.
    return {'tokens': STREAM_BYTES, 'seconds': seconds, 'attention_peak_bytes': _array_bytes(state[2]),
            'recurrent_peak_bytes': _array_bytes(state[:2])}


def _corpus_bytes(corpus):
    return ('\n'.join(corpus) + '\n').encode('utf-8')


def _run_arm(job):
    seed, arm, mode, settings, corpus = job
    started = time.perf_counter()
    mx.random.seed(seed)
    model = ByteModel(arm)
    choices = mx.array(list(VALUES))
    control = _recall(model, seed, settings.per_lag) if mode == 'dev' else None
    if control is not None:
        require(all(row['rate'] < MAX_CONTROL_RECALL for row in control.values()),
                f'untrained recall control reached 45% for seed {seed}, arm {arm}')
    optimizer = optim.Adam(learning_rate=settings.learning_rate, betas=list(settings.betas),
                           eps=settings.epsilon, bias_correction=settings.bias_correction)
    loss_and_grad = nn.value_and_grad(model, training_loss)
    training = random.Random(f'w42:recall-train:{seed}')
    prose_rng = random.Random(f'w42:prose-train:{seed}')
    prose = [line.encode('utf-8') + b'\n' for line in PROSE['train']]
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
    row = {'seed': seed, 'arm': arm, 'params': parameter_count(model),
           'backbone_params': parameter_count(model, backbone_only=True),
           'counts': _recall(model, seed, settings.per_lag), 'prose': _prose(model, corpus),
           'stream': _stream(model, corpus), 'train_seconds': train_seconds, 'last_loss': loss.item()}
    if control is not None:
        row['untrained'] = control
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
    require(not output.name.startswith(('.w40tmp', '.w42tmp')), 'destination name uses a reserved temporary prefix')
    temporary = output.with_name(f'.w42tmp.{nonce}')
    _resolved_budget(temporary)
    _lstat_scan(temporary, new=True)
    return output, temporary


def resolve_pinned_lock(raw):
    path = _raw_path(raw)
    require(path == LOCK, f'held-out lock must be {LOCK}')
    _lstat_scan(path, new=False)
    _resolved_budget(path)
    return path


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
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)


def publish(output, temporary, data):
    output = _raw_path(os.fspath(output))
    temporary = _raw_path(os.fspath(temporary))
    require(temporary.parent == output.parent and temporary != output, 'staging file must be a distinct sibling')
    _lstat_scan(output, new=True)
    _resolved_budget(output)
    _resolved_budget(temporary)
    fd = _exclusive(temporary)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(temporary, output)
    finally:
        temporary.unlink()
    _sync_directory(output.parent)


def write_json_excl(output, payload, *, temporary=None):
    if temporary is None:
        output, temporary = preflight_output(os.fspath(output))
    publish(output, temporary, _json(payload))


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
    shim = Path('/mnt/c/Program Files/Git/cmd/git.exe')
    windows_link = (REPO / '.git').is_file() and bool(re.match(
        r'gitdir: [A-Za-z]:', (REPO / '.git').read_text(encoding='utf-8'),
    ))
    git = str(shim) if windows_link and shim.is_file() else ('git.exe' if windows_link else 'git')
    require(shutil.which(git) is not None, 'git executable unavailable for freeze verification')
    result = subprocess.run([git, *args], cwd=REPO, capture_output=True, encoding='utf-8')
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


def _valid_rate(record, total):
    hits, trials, rate = (record.get(name) for name in ('correct', 'total', 'rate'))
    if type(hits) is not int or type(trials) is not int or not 0 <= hits <= trials == total:
        return False
    exact = hits / trials
    float32 = struct.unpack('!f', struct.pack('!f', exact))[0]
    return (type(rate) in (int, float) and 0 <= rate <= 1
            and (abs(rate - exact) <= RATE_TOLERANCE or rate == float32))


def summarize(rows, seeds, settings, *, held_out, expected_bytes):
    if held_out:
        require(tuple(seeds) == HELDOUT_SEEDS, 'held-out statistics require the eight registered seeds')
    expected = {(seed, arm) for seed in seeds for arm in ARMS}
    cells = {(row['seed'], row['arm']): row for row in rows}
    require(set(cells) == expected and len(rows) == len(expected), 'journal is missing or duplicating seed/arm cells')
    for row in rows:
        require(set(row['counts']) == {str(lag) for lag in LAGS}, 'journal lags differ from preregistration')
        if not held_out:
            require(set(row['untrained']) == set(row['counts']), 'untrained controls must cover the registered lags')
            require(all(_valid_rate(record, settings.per_lag) and record['rate'] < MAX_CONTROL_RECALL
                        for record in row['untrained'].values()), 'invalid journal untrained control')
        for record in row['counts'].values():
            require(_valid_rate(record, settings.per_lag), 'invalid journal recall counts or rate')
        nll = row['prose']['nll_nats']
        require(type(row['prose']['bytes']) is int and row['prose']['bytes'] == expected_bytes
                and math.isfinite(nll) and nll >= 0, 'invalid journal prose totals')
        stream = row['stream']
        require(type(stream['tokens']) is int and stream['tokens'] == STREAM_BYTES
                and math.isfinite(stream['seconds']) and stream['seconds'] > 0,
                'invalid journal streaming counts')
        require(all(type(stream[name]) is int and stream[name] >= 0
                    for name in ('attention_peak_bytes', 'recurrent_peak_bytes')), 'invalid journal state byte counts')
        require(all(type(row[name]) is int and row[name] > 0 for name in ('params', 'backbone_params')),
                'invalid journal parameter counts')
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
                {'arm': arm, 'baseline': baseline, 'metric': metric, **paired_t_summary(
                    [_metric(cells[seed, arm], metric) for seed in seeds],
                    [_metric(cells[seed, baseline], metric) for seed in seeds],
                    alpha=ALPHA,
                )} for metric in metrics for arm, baseline in CONTRASTS
            ], alpha=ALPHA)
    return {'arms': arms, 'spread': spread, 'families': tests}


def dev_gates(rows):
    trained = any(row['seed'] == DEV_SEEDS[0] and all(
        row['counts'][str(lag)]['rate'] >= MIN_TRAINED_RECALL for lag in GATE_LAGS) for row in rows)
    loads = [0.0] * HELDOUT_WORKERS
    # The held-out schedule repeats the same six-arm sequence for each seed.
    by_arm = {row['arm']: row['wall_seconds'] for row in rows}
    for arm in ARMS * len(HELDOUT_SEEDS):
        index = loads.index(min(loads))
        loads[index] += by_arm[arm]
    seconds = max(loads)
    return {'trained_recall_pass': trained, 'predicted_held_out_seconds': seconds,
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
        _lstat_scan(JOURNAL, new=True)
        require(workers == HELDOUT_WORKERS and settings == SETTINGS and dev_seed == DEV_SEEDS[0],
                'held-out settings must match preregistration')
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
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fd = None
    if held_out:
        acquire_lock(pinned_lock, freeze)
        corpus = _heldout_prose(pinned_lock, freeze)
        fd = _exclusive(JOURNAL)
    else:
        corpus = PROSE['dev']
    jobs = [(seed, arm, mode, settings, corpus) for seed in seeds for arm in ARMS]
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
    summary = summarize(rows, seeds, settings, held_out=held_out,
                        expected_bytes=sum(len(record.encode('utf-8')) for record in corpus))
    result = {'mode': mode, 'freeze': freeze, 'workers': workers, 'seeds': seeds,
              'settings': asdict(settings), 'wall_seconds': time.perf_counter() - started,
              'journal_sha256': hashlib.sha256(journal).hexdigest() if journal is not None else None,
              'scoring_prose_sha256': hashlib.sha256(_corpus_bytes(corpus)).hexdigest(),
              'rows': rows, 'summary': summary}
    if not held_out:
        result['dev_gates'] = dev_gates(rows)
    write_json_excl(output, result, temporary=temporary)
    return result
