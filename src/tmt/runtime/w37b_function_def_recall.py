"""Wave 37b made-up function definition recall, AST validity, and semantic equivalence.

Four parameter-matched arms read the same raw byte episodes. Each episode defines
five made-up functions ``def A(A):return A+3``, optionally redefines some of them,
buries the latest definition of the queried function under distractor text, and
asks the model to continue ``def A(A):return A``. The continuation is greedy and
three bytes long (operator, digit, newline). It is scored by exact recall of the
latest body, by ``ast.parse`` validity, and by a whitelisted AST evaluator on
fixed inputs. Provenance (positions, code marks) is read only after the generated
bytes and the retrieval traces are fixed.

Unlike Wave 37a, the Robin bank stores whole body units, so the terminating
newline is stored and retrieved with the operator and the digit.
"""

import concurrent.futures
import contextlib
import errno
import json
import math
import multiprocessing
import os
import random
import re
import secrets
import stat
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.hybrid import build_stack_model
from tmt.model.w31_unsup_salience_sparse import BLOCK_KIND
from tmt.model.w34_multiscale_kv import MultiScaleReader
from tmt.model.w37b_function_ast import (
    SLOTS, UnitProfile, ast_valid, chain_sets, select_pointer, semantically_equivalent, summary_tree_selection,
    unit_lengths,
)
from tmt.runtime import w30_kv_overload_benchmark as w30
from tmt.runtime import w34_multiscale_layout as w34
from tmt.runtime.i48_benchmark import forward_batched_logits
from tmt.util.validation import ValidationError

w31 = w34.w31
w32 = w34.w32
BASE = 'a1f64693db246e938c40bcdb194236f4fc7c889d'
DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (9371001, 9371012, 9371023, 9371034, 9371045, 9371056, 9371067, 9371078)
RETIRED_SEED_RANGE = (3589001, 3589078)
LOADS = (0.0, 0.4)
CELL_PAIRS = (('unrevised', 0), ('revised', 1))
CELLS = tuple(name for name, _flag in CELL_PAIRS)
LAGS = (48, 72, 96)
_FROZEN_WORKERS = 4
RUN_ROOT = Path('/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall')
CANONICAL_LOCK = '/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall/held_out_w37b.lock'
HELDOUT_LOCK = Path(CANONICAL_LOCK)
FROZEN_FILES = (
    'src/tmt/model/w37b_function_ast.py',
    'src/tmt/runtime/w37b_function_def_recall.py',
    'scripts/run_w37b_function_def_recall.py',
    'test/runtime/test_w37b_function_def_recall.py',
    'docs/w37b-d52-d41-function-def-ast-recall-prereg.md',
)
ARMS = ('base_recurrent', 'context_swa', 'summary_tree_kv', 'internal_robin_kv')
RECURRENT, SWA, SUMMARY, ROBIN = ARMS
BANK_ARMS = (SUMMARY, ROBIN)
PAIRS = ((ROBIN, SUMMARY), (ROBIN, SWA), (ROBIN, RECURRENT), (SUMMARY, SWA), (SUMMARY, RECURRENT), (SWA, RECURRENT))
METRICS = ('recall', 'ast_valid', 'semantic_equiv', 'bpb')
BANK_METRICS = ('bank_hit', 'acc_given_hit')
BASE_DIM = 32
UPDATES = 100
BATCH_MULT = 4
PER_CELL = 32
HP = replace(w32.HP, updates=UPDATES, batch_mult=BATCH_MULT, per_cell=PER_CELL)
BANK = w34.BANK
_FROZEN_HP, _FROZEN_BANK = HP, BANK
TIED_CUTOFF = w34.TIED_CUTOFF
READER_WIDTH = 16
DISTILL_STEPS = 24
SWA_BUDGET = BANK.window + BANK.slots
PARAM_TOLERANCE = 0.02
TRAIN_LOADS = (0.0, 0.15, 0.40)
MIN_SPAN = 40
GENERATED = 3
KEY_COUNT = 5
OPS = '+-*'
DIGITS = w31.ANSWER_CHARS
BODIES = tuple(op + digit for op in OPS for digit in DIGITS)
OP_OFFSET = len('def A(A):return A')
LINE = OP_OFFSET + 3
BOOTSTRAP_RESAMPLES = 4000
UINT32 = 2 ** 32
MICRO = 10 ** 6
MAX_BITS_PER_BYTE = 40  # -log2(1e-12) = 39.87: the per-byte clip in _bits
CODE_SNIPPETS = (
    'def f(x):return x+1', 'def g(n):return n*2', 'def {H}({H}):return {H}-3', 'def {H}({H}):return {H}*4',
    'return a if b else c', 'for i in xs:s+=i', 'x=f(y)*z', 'def {H}(x):return x+y', 'return y-{H}',
    'lambda q:q*q', 'if n>p:n-=k', 'while p:p=p.nx',
)
SYMBOLS = w30.SYMBOLS
_PATH_MAX = 4095
NAME_MAX = 255
STAGING_PREFIX = '.w37btmp.'
STAGING_WIDTH = len(STAGING_PREFIX) + 16
UNSUPPORTED_FSYNC = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


# ---- guards ---------------------------------------------------------------

def verify_seed_split(seeds, mode):
    """Snapshot the seeds first, then require the exact registered cohort for the mode."""
    if mode not in ('dev', 'held_out') or type(seeds) not in (tuple, list):
        raise ValidationError('seeds must be a tuple or list and mode must be dev or held_out')
    snapshot = tuple(seeds)
    if not snapshot or any(type(seed) is not int or not 0 <= seed < UINT32 - 100000 for seed in snapshot):
        raise ValidationError('seeds must be exact in-range integers')
    if len(set(snapshot)) != len(snapshot) or not set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS):
        raise ValidationError('seed cohorts must be unique and disjoint')
    low, high = RETIRED_SEED_RANGE
    if any(low <= seed <= high for seed in snapshot):
        raise ValidationError('retired Wave 37a seeds must never be reused')
    expected = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    if snapshot != expected:
        raise ValidationError(f'{mode} requires exactly {expected}')
    return snapshot


def snapshot_grid(seeds, cell_pairs, loads, lags):
    """Copy every container into an immutable tuple before any length or element check."""
    for container in (seeds, cell_pairs, loads, lags):
        if type(container) not in (tuple, list):
            raise ValidationError('grid containers must be tuple or list')
    seeds = tuple(seeds)
    pairs = []
    for pair in tuple(cell_pairs):
        if type(pair) not in (tuple, list):
            raise ValidationError('cell pairs must be tuple or list')
        pairs.append(tuple(pair))
    cell_pairs, loads, lags = tuple(pairs), tuple(loads), tuple(lags)
    if not seeds or not cell_pairs or not loads or not lags:
        raise ValidationError('grid axes must be nonempty')
    if any(type(seed) is not int or not 0 <= seed < UINT32 - 100000 for seed in seeds):
        raise ValidationError('seeds must be exact in-range integers')
    if any(len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not int for pair in cell_pairs):
        raise ValidationError('each cell pair must be (str, int)')
    if any(type(load) is not float or not 0.0 <= load <= 1.0 or not math.isfinite(load) for load in loads):
        raise ValidationError('loads must be exact finite floats in [0, 1]')
    if any(type(lag) is not int or not 1 <= lag < 2 ** 20 for lag in lags):
        raise ValidationError('lags must be exact positive integers below 2**20')
    if len(set(seeds)) != len(seeds) or len(set(cell_pairs)) != len(cell_pairs):
        raise ValidationError('duplicate grid entries')
    return seeds, cell_pairs, loads, lags


def _same_grid(actual, expected):
    return type(actual) is type(expected) and actual == expected and all(
        type(left) is type(right) for left, right in zip(actual, expected)
    )


def _fail_path(message):
    raise ValidationError(message)


def _strict_bytes(text, name):
    """Encode with no error handler. Every UTF-16 surrogate, lone or escaped, is refused."""
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        _fail_path(f'{name} contains a UTF-16 surrogate')
    try:
        return os.fsencode(text.encode('utf-8', errors='strict').decode('utf-8'))
    except UnicodeError:
        _fail_path(f'{name} is not strict UTF-8')


def _checked_components(text, *, allow_missing_tail):
    """Walk every prefix with ``os.lstat``. Symlinks and non-ENOENT errors are refused."""
    if type(text) is not str or not text or '\0' in text:
        _fail_path('path must be a nonempty string without NUL')
    _strict_bytes(text, 'path')
    if not os.path.isabs(text):
        _fail_path('path must be an absolute string')
    if '..' in text.split('/') or os.path.normpath(text) != text:
        _fail_path('path must be normalized and free of ..')
    parts = text.split('/')[1:]
    prefix = ''
    for index, part in enumerate(parts):
        prefix = f'{prefix}/{part}'
        try:
            info = os.lstat(prefix)
        except FileNotFoundError:
            return False
        except OSError as exc:
            _fail_path(f'cannot inspect path component {prefix}: {errno.errorcode.get(exc.errno, exc.errno)}')
        if stat.S_ISLNK(info.st_mode):
            _fail_path(f'symlink path component {prefix}')
        if index == len(parts) - 1 and not allow_missing_tail:
            return True
    return True


def resolve_pinned_lock(text, canonical=None):
    """Accept only the canonical lock string with no surrogate, symlink or unreadable prefix."""
    canonical = CANONICAL_LOCK if canonical is None else canonical
    if type(text) is not str:
        _fail_path('the lock must be the canonical lock path')
    _strict_bytes(text, 'lock')
    if text != canonical:
        _fail_path('the lock must be the canonical lock path')
    _checked_components(text, allow_missing_tail=True)
    return Path(text)


def _related(left, right):
    return left == right or left.startswith(right.rstrip('/') + '/') or right.startswith(left.rstrip('/') + '/')


def _check_lengths(out):
    """Raw and absolute byte lengths, with room for the fixed-width staging sibling."""
    raw = _strict_bytes(out, 'output')
    absolute = _strict_bytes(os.path.abspath(out), 'output')
    for form in (raw, absolute):
        if len(form) + STAGING_WIDTH > _PATH_MAX:
            _fail_path('output path leaves no room for its staging sibling')
        if any(len(part) > NAME_MAX for part in form.split(b'/')):
            _fail_path('output path component exceeds NAME_MAX')
    if len(os.path.basename(absolute)) + STAGING_WIDTH > NAME_MAX:
        _fail_path('output file name leaves no room for its staging sibling')


def _scan_siblings(out):
    """lstat the worst-case staging name and list the parent for stale staging siblings."""
    parent, leaf = os.path.split(out)
    worst = out + STAGING_PREFIX + 'f' * 16
    try:
        os.lstat(worst)
    except FileNotFoundError:
        pass
    except OSError as exc:
        _fail_path(f'cannot inspect staging sibling: {errno.errorcode.get(exc.errno, exc.errno)}')
    else:
        _fail_path('a staging sibling already exists')
    try:
        names = os.listdir(parent)
    except FileNotFoundError:
        return
    except OSError as exc:
        _fail_path(f'cannot list output directory: {errno.errorcode.get(exc.errno, exc.errno)}')
    if any(name.startswith(leaf + STAGING_PREFIX) for name in names):
        _fail_path('a stale staging sibling already exists')


def reject_unsafe_out_path(out, lock=None, root=None):
    """Refuse any output that could clobber, alias, or sit on the lock. Creates nothing."""
    lock = CANONICAL_LOCK if lock is None else lock
    root = RUN_ROOT if root is None else root
    if type(out) is not str or not out or '\0' in out:
        _fail_path('output must be a nonempty string without NUL')
    _strict_bytes(out, 'output')
    if out in ('/', '.', '..') or os.path.basename(out) in ('', '.', '..'):
        _fail_path('output must name a file')
    _check_lengths(out)
    _checked_components(out, allow_missing_tail=True)
    if os.path.lexists(out):
        _fail_path('output already exists')
    try:
        os.lstat(out)
    except FileNotFoundError:
        pass
    except OSError as exc:
        _fail_path(f'cannot inspect output: {errno.errorcode.get(exc.errno, exc.errno)}')
    else:
        _fail_path('output already exists')
    if _related(out, lock) or _related(os.path.realpath(out), os.path.realpath(lock)):
        _fail_path('output overlaps the held-out lock')
    if os.path.dirname(out) != str(root):
        _fail_path('output must be a direct child of the external run root')
    _scan_siblings(out)
    return Path(out)


def journal_path(out):
    return Path(out).with_suffix('.rows.jsonl')


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _sync_directory(directory):
    """fsync the directory, suppressing only unsupported-operation errnos. EIO and the rest propagate."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError as exc:
        if exc.errno not in UNSUPPORTED_FSYNC:
            raise


def publish_json(out, payload):
    """Atomic, exclusive publication: O_EXCL temp, full write, fsync, link, unlink, directory fsync."""
    out = Path(out)
    data = (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode('utf-8')
    temp = out.parent / f'{out.name}{STAGING_PREFIX}{secrets.token_hex(8)}'
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(temp, out)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
    _sync_directory(out.parent)


def _uint32(value, name):
    if type(value) is not int or not 0 <= value < UINT32:
        raise ValidationError(f'{name} is outside uint32')
    return value


# ---- episodes -------------------------------------------------------------

@dataclass(frozen=True)
class Episode:
    text: bytes
    code: tuple
    query: int
    value: int
    old_value: int
    key: str
    body: str
    old_body: str
    definitions: tuple
    keys: tuple


def _distractor(rng, length, ratio, avoid):
    helpers = [name for name in SYMBOLS if name not in avoid]
    pieces, marks = [], []
    while len(marks) < length:
        use_code = rng.random() < ratio
        piece = rng.choice(CODE_SNIPPETS).replace('{H}', rng.choice(helpers)) if use_code else rng.choice(w31.FILLER_WORDS)
        if pieces:
            piece = ' ' + piece
        piece = piece[:length - len(marks)]
        pieces.append(piece)
        marks.extend([use_code] * len(piece))
    return ''.join(pieces).encode('ascii'), marks


def _line(key, body):
    return f'def {key}({key}):return {key}{body}\n'


def episode(rng, noise, span, cell, ratio, *, answer=None, query_count=1):
    if cell not in CELLS or type(span) is not int or span < LINE:
        raise ValueError('episode requires a registered cell and a span of at least one definition line')
    revised_query = cell == 'revised'
    keys = rng.sample(SYMBOLS, KEY_COUNT)
    query = rng.choice(keys)
    others = [key for key in keys if key != query]
    rng.shuffle(others)
    after_count = rng.randint(0, min(2, (span - LINE) // LINE))
    before = others[:len(others) - after_count]
    after = others[len(others) - after_count:]
    original = {key: rng.choice(BODIES) for key in keys}
    latest = dict(original)
    partners = [rng.choice(before)] if revised_query else rng.sample(before, 2)
    revised = ([query] if revised_query else []) + partners
    for key in revised:
        latest[key] = rng.choice([body for body in BODIES if body != original[key]])
    if answer is not None:
        latest[query] = rng.choice(OPS) + answer
        if revised_query and original[query] == latest[query]:
            original[query] = rng.choice([body for body in BODIES if body != latest[query]])
        elif not revised_query:
            original[query] = latest[query]
    text, marks, definitions = bytearray(), [], []

    def emit(data, provenance=None):
        text.extend(data)
        marks.extend([False] * len(data) if provenance is None else provenance)

    def define(key, body):
        position = len(text) + OP_OFFSET
        definitions.append(position)
        emit(_line(key, body).encode('ascii'))
        return position

    initial = before + ([query] if revised_query else [])
    rng.shuffle(initial)
    for key in initial:
        define(key, original[key])
    old = -1
    positions = {}
    if revised:
        emit(*_distractor(noise, rng.randint(8, 16), ratio, keys))
        emit(b'\n')
        order = [key for key in revised if key != query] + ([query] if revised_query else [])
        for key in order:
            positions[key] = define(key, latest[key])
        if revised_query:
            old = definitions[initial.index(query)]
    if not revised_query:
        positions[query] = define(query, latest[query])
    for key in after:
        define(key, latest[key])
    value = positions[query]
    prompt = f'\ndef {query}({query}):return {query}'.encode('ascii')
    pad = value + span - len(text) - (len(prompt) - 1)
    if pad < 0:
        raise RuntimeError('definition block is longer than the requested span')
    emit(*_distractor(noise, pad, ratio, keys))
    emit(prompt)
    asked = [query]
    extra = [key for key in keys if key != query]
    rng.shuffle(extra)
    asked.extend(extra[:query_count - 1])
    first = len(text) - 1
    if first - value != span:
        raise RuntimeError('query lag drifted from the requested span')
    for index, key in enumerate(asked):
        if index:
            emit(f'\ndef {key}({key}):return {key}'.encode('ascii'))
        emit((latest[key] + '\n').encode('ascii'))
    return Episode(
        bytes(text), tuple(marks), first, value, old, query, latest[query],
        original[query] if old >= 0 else '', tuple(definitions), tuple(keys),
    )


def train_batches(seed, hp):
    rng = random.Random(seed * 100003 + 1)
    noise = random.Random(seed * 100003 + 2)
    top = max(LAGS)
    for step in range(hp.updates):
        progress = min(step / max(hp.updates * 0.4, 1), 1.0)
        maximum = MIN_SPAN + round((top - MIN_SPAN) * progress)
        pool = CELLS[:1] if progress < 0.25 else CELLS
        yield [
            episode(
                rng, noise, rng.randint(MIN_SPAN, maximum), rng.choice(pool),
                TRAIN_LOADS[(step * hp.batch_mult + i) % len(TRAIN_LOADS)], query_count=3,
            ).text
            for i in range(hp.batch_mult)
        ]


def make_probes(seed, load, cell, span, per_cell):
    rng_seed = seed * 100003 + 1000 * CELLS.index(cell) + span + 17 * LOADS.index(load)
    rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
    return [episode(rng, noise, span, cell, load, answer=DIGITS[i % len(DIGITS)]) for i in range(per_cell)]


# ---- models and parameter matching ----------------------------------------

def build_base(seed, hp):
    """The Wave 32 sparse-salience base at the registered smaller width."""
    parent = w30.Hyperparams(updates=hp.updates, lr=hp.lr, base_dim=BASE_DIM)
    config = dict(w30.build_arm_configs(parent, (w30.OVERWRITE_ARM,))[w30.OVERWRITE_ARM])
    config.update(
        block_stack=(*config['block_stack'][:-1], BLOCK_KIND), kv_ow_milli=hp.threshold_milli,
        kv_unsup_cutoff_milli=hp.cutoff_milli, kv_unsup_margin_milli=hp.margin_milli,
    )
    return w31.build_arm_model(config, seed, hp)


def dense_config(kind, dim, hp):
    parent = w30.Hyperparams(updates=hp.updates, lr=hp.lr)
    lower = max(1, int(hp.updates * 0.70))
    lr = (lower, max(lower + 1, hp.updates), hp.lr)
    if kind == RECURRENT:
        return {
            'dim': dim, 'layers': 4, 'spread': 4, 'block': 'tmt0', 'block_stack': ('tmt0',) * 4,
            'loss': 'ceonly', 'temp': 0.75, 'lr': lr,
        }
    return w30.arm_config(w30.DENSE_ARM, dim, replace(parent, swa_window=SWA_BUDGET), lr)


def match_dense(kind, target, hp):
    """Pick the dimension whose actual parameter count is nearest the bank arms."""
    ranked = sorted(range(16, 200), key=lambda dim: abs(w30.estimate_params(dense_config(kind, dim, hp)) - target))
    return min(
        ranked[:4], key=lambda dim: abs(build_stack_model(dense_config(kind, dim, hp), model_seed=0).count() - target),
    )


def dense_update(model, streams):
    tokens = w31.pad_tokens(streams)
    params = model.trainable_parameters()

    def objective(current):
        model.update(current)
        return w31.next_byte_loss(forward_batched_logits(model, tokens[:, :-1]), tokens)

    loss, grad = mx.value_and_grad(objective)(params)
    model.update(params)
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError('non-finite dense training loss')
    model.optimizer.apply(model, w31._clip_grads(grad, 2.0))
    return value


def parameter_spread(params):
    return (max(params.values()) - min(params.values())) / min(params.values())


# ---- training -------------------------------------------------------------

def _distill(module, trace_of, rarity, batches):
    step = nn.value_and_grad(module, lambda *args: module.distillation_loss(*args, rarity))
    optimizer = optim.Adam(learning_rate=0.01)
    loss = mx.array(0.0)
    for raw in batches[-DISTILL_STEPS:]:
        tokens = w31.pad_tokens(raw)
        inputs = tokens[:, :-1]
        positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
        trace = trace_of(raw, inputs)
        mx.eval(trace)
        loss, grad = step(tokens, positions, trace['index'], trace['valid'])
        optimizer.update(module, grad)
        mx.eval(module.parameters(), optimizer.state, loss)
    return float(loss.item())


def train(seed, hp, bank):
    _uint32(seed + 40000, 'derived seed')
    batches = list(train_batches(seed, hp))
    streams = [stream for batch in batches for stream in batch]
    writer = UnitProfile(streams)
    base = build_base(seed, hp)
    vocab = base.encoder.embed.weight.shape[0]
    rarity = w34._rarity(writer, vocab)
    robin_bank = replace(bank, cutoff=TIED_CUTOFF)
    mx.random.seed(seed + 30000)
    robin = MultiScaleReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 40000)
    summary = MultiScaleReader(vocab, READER_WIDTH)
    losses = dict(
        robin_representation=w34._fit_multi_representation(robin, rarity, batches),
        summary_representation=w34._fit_multi_representation(summary, rarity, batches),
    )
    robin.key.freeze()
    summary.key.freeze()
    losses['robin_distillation'] = _distill(
        robin, lambda raw, inputs: w34.bank_trace(w34.MULTI, writer, robin, robin_bank, raw, inputs, rarity),
        rarity, batches,
    )

    def summary_trace(_raw, inputs):
        index, valid = summary_tree_selection(inputs, rarity, bank.window)
        return dict(index=index, valid=valid)

    losses['summary_distillation'] = _distill(summary, summary_trace, rarity, batches)
    for step, raw in enumerate(batches):
        base_loss = w32.train_update(base, raw, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)
    losses['base'] = base_loss
    reader_count = w34._count_params(robin)
    if reader_count != w34._count_params(summary):
        raise RuntimeError('bank readers are not parameter-matched')
    target = base.count() + reader_count
    dense, dims = {}, {}
    for kind in (RECURRENT, SWA):
        dims[kind] = match_dense(kind, target, hp)
        dense[kind] = build_stack_model(dense_config(kind, dims[kind], hp), model_seed=seed)
        for raw in batches:
            losses[kind] = dense_update(dense[kind], raw)
    params = {RECURRENT: dense[RECURRENT].count(), SWA: dense[SWA].count(), SUMMARY: target, ROBIN: target}
    spread = parameter_spread(params)
    if spread > PARAM_TOLERANCE:
        raise ValueError(f'parameter spread {spread:.4f} exceeds {PARAM_TOLERANCE}')
    finite = [
        mx.all(mx.isfinite(param))
        for module in (base, robin, summary, dense[RECURRENT], dense[SWA])
        for _, param in tree_flatten(module.parameters())
    ]
    if not all(math.isfinite(value) for value in losses.values()) or not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite training result for seed {seed}')
    models = dict(
        base=base, readers={ROBIN: robin, SUMMARY: summary}, writer=writer, rarity=rarity, bank=bank,
        robin_bank=robin_bank, dense=dense, admitted=writer.admitted_table(),
    )
    info = dict(
        params=dict(params, base=base.count(), reader=reader_count, spread=spread),
        dense_dims=dims, admitted_types=writer.admitted_types, cutoff=writer.cutoff, gap=writer.gap,
    )
    return models, losses, info


# ---- evaluation -----------------------------------------------------------

def _next_byte(scores):
    """Greedy byte among 1..255. Byte 0 is padding and 256 is the stop id."""
    return (mx.argmax(scores[..., 1:256], axis=-1) + 1).tolist()


def _bits(probabilities, gold):
    """Per-probe negative log2 likelihood of the gold bytes under the full distribution."""
    picked = mx.take_along_axis(probabilities, gold[..., None], axis=-1)[..., 0]
    return (-mx.log(mx.maximum(picked, 1e-12)).sum(axis=-1) / math.log(2.0)).tolist()


def _gold_positions(episodes):
    query = mx.array([ep.query for ep in episodes])
    return query[:, None] + mx.arange(GENERATED), query


def _gold_bytes(episodes, positions):
    tokens = w31.pad_tokens([ep.text for ep in episodes])
    rows = mx.arange(len(episodes))[:, None]
    return tokens, tokens[rows, positions + 1]


def _prefix_text(ep):
    return ep.text[ep.query - OP_OFFSET + 1:ep.query + 1].decode('ascii')


def _score_line(ep, generated):
    tail = bytes(generated).decode('latin-1')
    line = _prefix_text(ep) + tail.split('\n', 1)[0]
    gold = _prefix_text(ep) + ep.body
    body = ep.body.encode('ascii')
    return dict(
        exact=int(bytes(generated[:len(body)]) == body),
        ast=int(ast_valid(line)),
        semantic=int(semantically_equivalent(line, gold)),
        obsolete=int(bool(ep.old_body) and bytes(generated[:len(body)]) == ep.old_body.encode('ascii')),
        terminated=int(len(generated) > len(body) and generated[len(body)] == 10),
    )


def _generate(step_probabilities, episodes):
    generated = [[] for _ in episodes]
    for step in range(GENERATED):
        prefixes = [ep.text[:ep.query + 1] + bytes(chosen) for ep, chosen in zip(episodes, generated)]
        padded = w31.pad_tokens(prefixes)
        last = mx.array([[len(prefix) - 1] for prefix in prefixes])
        for chosen, byte in zip(generated, _next_byte(step_probabilities(step, padded, last))):
            chosen.append(byte)
    return generated


def _dense_probe(model, episodes, positions):
    tokens, gold = _gold_bytes(episodes, positions)
    rows = mx.arange(len(episodes))[:, None]
    probabilities = mx.softmax(forward_batched_logits(model, tokens)[rows, positions], axis=-1)
    bits = _bits(probabilities, gold)

    def step_probabilities(_step, padded, last):
        return forward_batched_logits(model, padded)[mx.arange(padded.shape[0])[:, None], last][:, 0]

    return _generate(step_probabilities, episodes), bits, None


def robin_reads(models, tokens, positions, trace):
    """Slot sets for the three reads of a Robin body unit.

    The first read sees the bank at the query. The reader's attention there picks
    one body unit, and the next reads follow that unit to its stop byte. All
    inputs lie at or before the first query once the window mask is applied.
    """
    reader, rarity, window = models['readers'][ROBIN], models['rarity'], models['bank'].window
    rows = mx.arange(tokens.shape[0])[:, None]
    first_slots, first_live = trace['index'][rows, positions[:, :1]], trace['valid'][rows, positions[:, :1]]
    pointer, found = select_pointer(reader, tokens, positions[:, :1], first_slots, first_live, rarity, window)
    pointer, found = pointer[:, 0], found[:, 0]
    lengths = unit_lengths(tokens, pointer, models['admitted'])
    chain, alive = chain_sets(pointer, found, lengths, positions.shape[1], first_slots.shape[-1])
    slots = mx.concatenate([first_slots, chain[:, 1:]], axis=1)
    live = mx.concatenate([first_live, alive[:, 1:]], axis=1)
    return slots, live, pointer, found


def _bank_probe(models, arm, episodes, positions):
    base, reader, rarity = models['base'], models['readers'][arm], models['rarity']
    window = models['bank'].window
    tokens, gold = _gold_bytes(episodes, positions)
    rows = mx.arange(len(episodes))[:, None]
    if arm == ROBIN:
        trace = w34.bank_trace(
            w34.MULTI, models['writer'], reader, models['robin_bank'], [ep.text for ep in episodes], tokens, rarity,
        )
        slots, live, pointer, found = robin_reads(models, tokens, positions, trace)
    else:
        index, valid = summary_tree_selection(tokens, rarity, window)
        slots, live = index[rows, positions], valid[rows, positions]
    baseline, _info = w31.forward(base, tokens, positions)
    bits = _bits(reader(baseline, tokens, positions, slots, live, rarity, window=window), gold)

    def step_probabilities(step, padded, last):
        if arm == ROBIN:
            step_slots, step_live = slots[:, step:step + 1], live[:, step:step + 1]
        else:
            index, valid = summary_tree_selection(padded, rarity, window)
            step_slots, step_live = index[rows, last], valid[rows, last]
        step_base, _info = w31.forward(base, padded, last)
        return reader(step_base, padded, last, step_slots, step_live, rarity, window=window)[:, 0]

    generated = _generate(step_probabilities, episodes)
    slot_list, live_list = slots.tolist(), live.tolist()
    pointer_list = pointer.tolist() if arm == ROBIN else None
    found_list = found.tolist() if arm == ROBIN else None
    code_slots = valid_slots = hits = 0
    per_probe_hit, pointer_ok = [], 0
    for index_, (ep, found_slots, alive) in enumerate(zip(episodes, slot_list, live_list)):
        first = {slot for slot, ok in zip(found_slots[0], alive[0]) if ok}
        if arm == ROBIN:
            hit = ep.value in first
            pointer_ok += bool(found_list[index_] and pointer_list[index_] == ep.value)
        else:
            hit = all(ep.value + offset in first for offset in range(GENERATED))
            pointer_ok += hit
        per_probe_hit.append(hit)
        hits += hit
        valid_slots += sum(alive[0])
        code_slots += sum(1 for slot, ok in zip(found_slots[0], alive[0]) if ok and ep.code[slot])
    bank_info = dict(
        hits=hits, valid_slots=valid_slots, code_slots=code_slots, pointer_ok=pointer_ok, per_probe_hit=per_probe_hit,
    )
    return generated, bits, bank_info


def probe_cell(models, episodes):
    """Return per-arm integer counts. Provenance is read after the generated bytes exist."""
    positions, _query = _gold_positions(episodes)
    results = {}
    for arm in ARMS:
        if arm in BANK_ARMS:
            generated, bits, bank = _bank_probe(models, arm, episodes, positions)
        else:
            generated, bits, bank = _dense_probe(models['dense'][arm], episodes, positions)
        scored = [_score_line(ep, chosen) for ep, chosen in zip(episodes, generated)]
        result = dict(
            n=len(episodes), exact=sum(item['exact'] for item in scored), ast=sum(item['ast'] for item in scored),
            semantic=sum(item['semantic'] for item in scored), obsolete=sum(item['obsolete'] for item in scored),
            terminated=sum(item['terminated'] for item in scored), ubits=int(round(float(sum(bits)) * MICRO)),
            generated=[bytes(chosen).decode('latin-1') for chosen in generated[:4]],
        )
        if bank is not None:
            hit_correct = sum(item['exact'] for item, hit in zip(scored, bank['per_probe_hit']) if hit)
            result['bank'] = dict(
                hits=bank['hits'], hit_correct=hit_correct, valid_slots=bank['valid_slots'],
                code_slots=bank['code_slots'], pointer_ok=bank['pointer_ok'],
            )
        results[arm] = result
    return results


def _worker_lock_check(freeze):
    lock = json.loads(HELDOUT_LOCK.read_bytes())
    if (lock['pid'] != os.getppid() or lock['freeze'] != freeze
            or not _same_grid(tuple(lock['seeds']), HELDOUT_SEEDS) or lock['lock'] != CANONICAL_LOCK):
        raise ValueError('held-out worker requires the owning runner and its canonical lock')


def run_job(seed, hp, bank, freeze=None):
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if seed not in DEV_SEEDS:
        if seed not in HELDOUT_SEEDS or freeze is None:
            raise ValueError('seed is outside the active development or held-out grid')
        _worker_lock_check(freeze)
    start = time.monotonic()
    models, losses, info = train(seed, hp, bank)
    train_sec = time.monotonic() - start
    cells = {}
    for load in LOADS:
        cells[str(load)] = by_cell = {}
        for cell in CELLS:
            by_cell[cell] = {
                str(span): probe_cell(models, make_probes(seed, load, cell, span, hp.per_cell)) for span in LAGS
            }
    return dict(
        seed=seed, losses=losses, cells=cells, train_sec=train_sec, seconds=time.monotonic() - start,
        params=info['params'], dense_dims=info['dense_dims'], admitted_types=info['admitted_types'],
        cutoff=info['cutoff'], gap=info['gap'],
    )


# ---- statistics (every rate is derived from integer counts) ----------------

def _spans(row, load, cell):
    return row['cells'][str(load)][cell].values()


def _fraction_mean(values):
    return sum(values, Fraction(0)) / len(values)


def _span_fraction(span, metric):
    n = span['n']
    if metric == 'bpb':
        return Fraction(span['ubits'], n * GENERATED * MICRO)
    key = dict(recall='exact', ast_valid='ast', semantic_equiv='semantic', obsolete_rate='obsolete',
               terminated_rate='terminated')[metric]
    return Fraction(span[key], n)


def seed_fraction(row, load, cell, arm, metric):
    """Exact seed-level rate as a Fraction, or None when the conditional is undefined."""
    if metric == 'code_write_rate':
        if arm not in BANK_ARMS:
            return None
        pooled = [span[arm]['bank'] for cell_name in CELLS for span in _spans(row, load, cell_name)]
        slots = sum(item['valid_slots'] for item in pooled)
        return Fraction(sum(item['code_slots'] for item in pooled), slots) if slots else None
    spans = [span[arm] for span in _spans(row, load, cell)]
    if metric == 'bank_hit':
        return _fraction_mean([Fraction(span['bank']['hits'], span['n']) for span in spans]) if arm in BANK_ARMS else None
    if metric == 'acc_given_hit':
        if arm not in BANK_ARMS:
            return None
        hits = sum(span['bank']['hits'] for span in spans)
        return Fraction(sum(span['bank']['hit_correct'] for span in spans), hits) if hits else None
    return _fraction_mean([_span_fraction(span, metric) for span in spans])


def seed_metric(row, load, cell, arm, metric):
    value = seed_fraction(row, load, cell, arm, metric)
    return None if value is None else float(value)


def pooled_fraction(rows, load, cell, arm, metric):
    """Ratio of counts summed over every seed and lag. Disclosed beside, never used as, a test statistic."""
    if metric == 'code_write_rate':
        if arm not in BANK_ARMS:
            return None
        banks = [span[arm]['bank'] for row in rows for cell_name in CELLS for span in _spans(row, load, cell_name)]
        slots = sum(item['valid_slots'] for item in banks)
        return Fraction(sum(item['code_slots'] for item in banks), slots) if slots else None
    spans = [span[arm] for row in rows for span in _spans(row, load, cell)]
    probes = sum(span['n'] for span in spans)
    if metric in ('bank_hit', 'acc_given_hit'):
        if arm not in BANK_ARMS:
            return None
        hits = sum(span['bank']['hits'] for span in spans)
        if metric == 'bank_hit':
            return Fraction(hits, probes)
        return Fraction(sum(span['bank']['hit_correct'] for span in spans), hits) if hits else None
    if metric == 'bpb':
        return Fraction(sum(span['ubits'] for span in spans), probes * GENERATED * MICRO)
    key = dict(recall='exact', ast_valid='ast', semantic_equiv='semantic', obsolete_rate='obsolete',
               terminated_rate='terminated')[metric]
    return Fraction(sum(span[key] for span in spans), probes)


def bootstrap_ci(diffs, label):
    """Deterministic percentile bootstrap of the paired differences."""
    rng = random.Random(int.from_bytes(sha256(label.encode('utf-8')).digest()[:8], 'big'))
    count = len(diffs)
    means = sorted(statistics.fmean(rng.choices(diffs, k=count)) for _ in range(BOOTSTRAP_RESAMPLES))
    return means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def _comparison(rows, metric, load, cell, arm_a, arm_b):
    values = [[seed_metric(row, load, cell, arm, metric) for row in rows] for arm in (arm_a, arm_b)]
    usable = sum(left is not None and right is not None for left, right in zip(*values))
    label = f'{metric}|{load}|{cell}|{arm_a}|{arm_b}'
    pooled = [pooled_fraction(rows, load, cell, arm, metric) for arm in (arm_a, arm_b)]
    if usable == len(rows) and None not in pooled:
        summary = dict(w31.paired_contrast(values[0], values[1], arm_a, arm_b, load), cell=cell, metric=metric)
        low, high = bootstrap_ci(summary['per_seed_diffs'], label)
        pooled_diff = float(pooled[0] - pooled[1])
        return dict(
            summary, boot_ci95_low=low, boot_ci95_high=high, pooled_a=float(pooled[0]), pooled_b=float(pooled[1]),
            pooled_diff=pooled_diff,
            pooled_sign_agrees=bool((pooled_diff > 0) - (pooled_diff < 0) == (summary['mean_diff'] > 0) - (summary['mean_diff'] < 0)),
        )
    return dict(
        arm_a=arm_a, arm_b=arm_b, ratio=load, cell=cell, metric=metric, n=usable, mean_diff=None,
        ci95_low=None, ci95_high=None, boot_ci95_low=None, boot_ci95_high=None, p_raw=None, p_holm=None,
        pooled_a=None, pooled_b=None, pooled_diff=None, pooled_sign_agrees=None,
    )


def paired_results(rows):
    families = {}
    for metric in METRICS:
        families[metric] = [
            _comparison(rows, metric, load, cell, arm_a, arm_b)
            for load in LOADS for cell in CELLS for arm_a, arm_b in PAIRS
        ]
    for metric in BANK_METRICS:
        families[metric] = [_comparison(rows, metric, load, cell, ROBIN, SUMMARY) for load in LOADS for cell in CELLS]
    families['code_write_rate'] = [
        _comparison(rows, 'code_write_rate', load, 'pooled', ROBIN, SUMMARY) for load in LOADS[1:]
    ]
    for family in families.values():
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
    return families


def pooled_disclosure(rows):
    """Seed-mean rates are the Holm statistics. Pooled count ratios are reported beside them."""
    disclosed = []
    for load in LOADS:
        for cell in CELLS:
            for arm in ARMS:
                spans = [span[arm] for row in rows for span in _spans(row, load, cell)]
                probes = sum(span['n'] for span in spans)
                entry = dict(
                    load=load, cell=cell, arm=arm, probes=probes,
                    pooled_recall=float(pooled_fraction(rows, load, cell, arm, 'recall')),
                    pooled_ast_valid=float(pooled_fraction(rows, load, cell, arm, 'ast_valid')),
                    pooled_semantic_equiv=float(pooled_fraction(rows, load, cell, arm, 'semantic_equiv')),
                    pooled_obsolete=float(pooled_fraction(rows, load, cell, arm, 'obsolete_rate')),
                    pooled_terminated=float(pooled_fraction(rows, load, cell, arm, 'terminated_rate')),
                    pooled_bpb=float(pooled_fraction(rows, load, cell, arm, 'bpb')),
                    counts=dict(
                        exact=sum(span['exact'] for span in spans), ast=sum(span['ast'] for span in spans),
                        semantic=sum(span['semantic'] for span in spans),
                        terminated=sum(span['terminated'] for span in spans),
                    ),
                )
                for metric in METRICS:
                    entry[f'seed_mean_{metric}'] = float(_fraction_mean([
                        seed_fraction(row, load, cell, arm, metric) for row in rows
                    ]))
                if arm in BANK_ARMS:
                    hits = sum(span['bank']['hits'] for span in spans)
                    entry.update(
                        hits=hits, pooled_bank_hit=hits / probes,
                        pooled_acc_given_hit=sum(span['bank']['hit_correct'] for span in spans) / hits if hits else None,
                        pointer_ok=sum(span['bank']['pointer_ok'] for span in spans),
                    )
                disclosed.append(entry)
        for arm in BANK_ARMS:
            banks = [span[arm]['bank'] for row in rows for cell in CELLS for span in _spans(row, load, cell)]
            slots = sum(item['valid_slots'] for item in banks)
            disclosed.append(dict(
                load=load, cell='pooled', arm=arm, metric='code_write_rate', valid_slots=slots,
                code_slots=sum(item['code_slots'] for item in banks),
                pooled_rate=sum(item['code_slots'] for item in banks) / slots if slots else None,
            ))
    return disclosed


def decision_summary(contrasts):
    def pick(metric, load, cell, arm_a, arm_b):
        return next(
            item for item in contrasts[metric]
            if item['ratio'] == load and item['cell'] == cell and item['arm_a'] == arm_a and item['arm_b'] == arm_b
        )

    rows = []
    for arm_b in (SUMMARY, SWA, RECURRENT):
        for load in LOADS:
            for cell in CELLS:
                for metric in METRICS:
                    item = pick(metric, load, cell, ROBIN, arm_b)
                    better = item['mean_diff'] is not None and (
                        item['mean_diff'] < 0 if metric == 'bpb' else item['mean_diff'] > 0
                    )
                    rows.append(dict(
                        baseline=arm_b, load=load, cell=cell, metric=metric, mean_diff=item['mean_diff'],
                        ci95_low=item['ci95_low'], ci95_high=item['ci95_high'],
                        boot_ci95_low=item['boot_ci95_low'], boot_ci95_high=item['boot_ci95_high'],
                        p_raw=item['p_raw'], p_holm=item['p_holm'], pooled_diff=item['pooled_diff'],
                        robin_better=bool(better and item['p_holm'] is not None and item['p_holm'] < 0.05),
                    ))
    return dict(robin_minus_baseline=rows)


# ---- freeze, lock, journal ------------------------------------------------

def frozen_identity(commit):
    root = w31.ROOT
    pointer = root / '.git'
    git_bin = 'git'
    if pointer.is_file() and pointer.read_text(encoding='utf-8').removeprefix('gitdir: ')[1:3] == ':/':
        git_bin = 'git.exe'

    def git(*args):
        return subprocess.check_output((git_bin, *args), cwd=root)

    if commit != git('rev-parse', 'HEAD').decode().strip() or BASE != git('rev-parse', 'HEAD^').decode().strip():
        raise ValueError('held-out execution requires the direct freeze commit on the requested base')
    additions = {f'A\t{name}' for name in FROZEN_FILES}
    if set(git('diff', '--no-renames', '--name-status', BASE, commit).decode().splitlines()) != additions:
        raise ValueError('freeze must contain only the registered additions')
    if git('status', '--porcelain', '--untracked-files=all').strip():
        raise ValueError('checkout has uncommitted changes')
    digests = {}
    for name in FROZEN_FILES:
        blob = git('show', f'{commit}:{name}')
        checkout = (root / name).read_bytes().replace(b'\r\n', b'\n')
        if b'\r' in blob or checkout != blob or not blob.endswith(b'\n'):
            raise ValueError(f'checkout and committed LF bytes differ for {name}')
        digests[name] = sha256(blob).hexdigest()
    return dict(commit=commit, lf_sha256=digests)


def acquire_lock(identity, lock=None):
    """Create the single-attempt lock under O_EXCL. A second attempt raises FileExistsError."""
    lock = CANONICAL_LOCK if lock is None else lock
    with w31.exclusive_file(Path(lock)) as handle:
        w31.write_json(handle, dict(
            lock=lock, freeze=identity, seeds=HELDOUT_SEEDS, pid=os.getpid(),
            started_unix=time.time(), host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
        ))


class JournalError(ValidationError, ValueError):
    """An impossible journal or payload record; a ValueError too, so older callers keep working."""


def verify_artifact_root(root):
    """Require a real directory owned by this user that neither group nor world can write."""
    try:
        info = os.lstat(root)
    except OSError as exc:
        raise ValidationError(f'cannot inspect the artifact root: {errno.errorcode.get(exc.errno, exc.errno)}') from exc
    if not stat.S_ISDIR(info.st_mode):
        raise ValidationError('the artifact root must be a real directory, not a symlink or file')
    if info.st_uid != os.geteuid():
        raise ValidationError('the artifact root must be owned by the running user')
    if info.st_mode & 0o022:
        raise ValidationError('the artifact root must not be group or world writable')


def ensure_artifact_root(root):
    """Create a missing root with mode 0700, then verify it as for any existing root."""
    root = Path(root)
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise ValidationError(f'cannot create the artifact root: {errno.errorcode.get(exc.errno, exc.errno)}') from exc
    verify_artifact_root(root)


def load_journal(path):
    try:
        text = Path(path).read_text(encoding='utf-8')
        rows = [json.loads(line) for line in text.splitlines() if line]
        rows.sort(key=lambda row: row['seed'])
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise JournalError(f'unreadable journal: {exc}') from exc
    return rows


def rows_match_journal(memory, disk):
    memory = sorted(memory, key=lambda row: row['seed'])
    disk = sorted(disk, key=lambda row: row['seed'])
    if [row['seed'] for row in disk] != [row['seed'] for row in memory]:
        raise ValueError('journal rows disagree with the completed seed order')
    return memory, disk


def _same_settings(actual, expected):
    return type(actual) is type(expected) and actual == expected and all(
        type(value) is type(reference) for value, reference in zip(asdict(actual).values(), asdict(expected).values())
    )


def _require_held_out_grid(hp, bank, workers):
    if not _same_settings(hp, _FROZEN_HP) or not _same_settings(bank, _FROZEN_BANK):
        raise ValueError('held-out mode requires the full training and probe grid')
    snapshot_grid(HELDOUT_SEEDS, CELL_PAIRS, LOADS, LAGS)
    if (not _same_grid(HELDOUT_SEEDS, (9371001, 9371012, 9371023, 9371034, 9371045, 9371056, 9371067, 9371078))
            or not _same_grid(LAGS, (48, 72, 96)) or not _same_grid(LOADS, (0.0, 0.4))
            or not _same_grid(CELLS, ('unrevised', 'revised'))):
        raise ValueError('held-out mode requires the registered cell, load and lag grid')
    if type(workers) is not int or workers != _FROZEN_WORKERS:
        raise ValueError('held-out mode requires four workers')


BANK_FIELDS = ('hits', 'hit_correct', 'valid_slots', 'code_slots', 'pointer_ok')


def _require_complete_rows(rows, seeds, per_cell):
    if type(rows) is not list or not rows or any(not isinstance(row, dict) for row in rows):
        raise JournalError('journal rows are missing or malformed')
    if not _same_grid(tuple(row.get('seed') for row in rows), tuple(seeds)):
        raise JournalError('incomplete grid or invalid seed identities')
    params = rows[0].get('params')
    if not isinstance(params, dict) or any(
        type(row.get('params')) is not dict or row['params'] != params
        or any(type(row['params'][key]) is not type(params[key]) for key in params) for row in rows
    ):
        raise JournalError('parameter counts differ across seeds')
    if params.keys() != {*ARMS, 'base', 'reader', 'spread'}:
        raise JournalError('parameter record is incomplete or has unregistered keys')
    if any(type(params[key]) is not int or params[key] < 1 for key in (*ARMS, 'base', 'reader')):
        raise JournalError('parameter counts must be positive integers')
    try:
        counts_finite = all(math.isfinite(float(params[key])) for key in (*ARMS, 'base', 'reader'))
        spread = parameter_spread({arm: params[arm] for arm in ARMS}) if counts_finite else None
    except OverflowError as exc:
        raise JournalError('parameter counts are not finite') from exc
    if not counts_finite:
        raise JournalError('parameter counts are not finite')
    if not isinstance(params['spread'], float) or not 0 <= params['spread'] <= PARAM_TOLERANCE:
        raise JournalError('parameter spread is outside tolerance')
    if params['spread'] != spread:
        raise JournalError('parameter spread disagrees with the arm counts')

    def require_keys(mapping, keys, location):
        if not isinstance(mapping, dict) or mapping.keys() != set(keys):
            raise JournalError(f'incomplete grid at {location}')

    axes = (tuple(map(str, LOADS)), CELLS, tuple(map(str, LAGS)), ARMS)

    def check(node, depth, location):
        if depth < len(axes):
            require_keys(node, axes[depth], location)
            for key, child in node.items():
                check(child, depth + 1, (*location, key))
        else:
            count = node.get('n') if isinstance(node, dict) else None
            if type(count) is not int or count != per_cell:
                raise JournalError(f'incomplete probe count at {location}')
            for field in ('exact', 'ast', 'semantic', 'obsolete', 'terminated'):
                if type(node.get(field)) is not int or not 0 <= node[field] <= count:
                    raise JournalError(f'invalid {field} count at {location}')
            if type(node.get('ubits')) is not int or node['ubits'] < 0:
                raise JournalError(f'invalid ubits at {location}')
            if node['ubits'] > count * GENERATED * MAX_BITS_PER_BYTE * MICRO:
                raise JournalError(f'ubits exceed the clipped likelihood bound at {location}')
            # `exact` reads only the first len(body) bytes while ast and semantic read the whole line, so
            # exact may exceed semantic. A probe that is exact and terminated is the gold line itself.
            if (not node['semantic'] <= node['ast'] <= count
                    or node['exact'] + node['terminated'] - count > node['semantic']):
                raise JournalError(f'inconsistent scorer counts at {location}')
            if node['exact'] + node['obsolete'] > count or (location[2] == 'unrevised' and node['obsolete']):
                raise JournalError(f'inconsistent obsolete count at {location}')
            if ('bank' in node) != (location[-1] in BANK_ARMS):
                raise JournalError(f'bank record mismatch at {location}')
            if 'bank' in node:
                bank = node['bank']
                if not isinstance(bank, dict) or bank.keys() != set(BANK_FIELDS):
                    raise JournalError(f'bank record is not a complete mapping at {location}')
                for field in ('hits', 'hit_correct', 'pointer_ok'):
                    if type(bank.get(field)) is not int or not 0 <= bank[field] <= count:
                        raise JournalError(f'invalid bank {field} at {location}')
                for field in ('valid_slots', 'code_slots'):
                    if type(bank.get(field)) is not int or bank[field] < 0:
                        raise JournalError(f'invalid bank {field} at {location}')
                if bank['valid_slots'] > _FROZEN_BANK.slots * count:
                    raise JournalError(f'bank valid_slots exceed capacity at {location}')
                if bank['hit_correct'] > bank['hits'] or bank['code_slots'] > bank['valid_slots']:
                    raise JournalError(f'inconsistent bank counts at {location}')
                if bank['hit_correct'] > node['exact'] or node['exact'] - bank['hit_correct'] > count - bank['hits']:
                    raise JournalError(f'inconsistent bank counts at {location}')

    for row in rows:
        check(row.get('cells'), 0, (row['seed'],))


_HEX40, _HEX64 = re.compile(r'[0-9a-f]{40}'), re.compile(r'[0-9a-f]{64}')


def _require_freeze(freeze):
    digests = freeze.get('lf_sha256') if isinstance(freeze, dict) else None
    if (not isinstance(freeze, dict) or freeze.keys() != {'commit', 'lf_sha256'} or type(freeze['commit']) is not str
            or not _HEX40.fullmatch(freeze['commit']) or not isinstance(digests, dict)
            or digests.keys() != set(FROZEN_FILES)
            or any(type(value) is not str or not _HEX64.fullmatch(value) for value in digests.values())):
        raise JournalError('the held-out lock holds no complete freeze identity')


def _build_payload(rows, mode, seeds, hp, bank, workers, *, niceness=None, freeze=None, wall_sec=None):
    _require_complete_rows(rows, seeds, hp.per_cell)
    if mode == 'held_out':
        _require_freeze(freeze)
    if mode == 'dev' and freeze is not None:
        raise JournalError('a development payload carries no freeze identity')
    contrasts = paired_results(rows)
    return dict(
        status='complete', mode=mode, seeds=list(seeds), arms=ARMS, loads=LOADS, cells=CELLS, lags=LAGS,
        metrics=METRICS, hp=asdict(hp), bank=asdict(bank), workers=workers, niceness=niceness, freeze=freeze,
        rows=rows, wall_sec=wall_sec, contrasts=contrasts, disclosure=pooled_disclosure(rows),
        decisions=decision_summary(contrasts), params=rows[0]['params'],
        statistic=(
            'Holm uses paired within-seed rates (exact fractions of integer counts) and bits per byte, with seven '
            'degrees of freedom. An unavailable conditional contrast stays in its family through a placeholder '
            'p_raw of 1.0. pooled_* is the ratio of summed counts, a sensitivity column that is not the test '
            'statistic. boot_ci95_* is a percentile bootstrap of the eight paired seed differences.'
        ),
    )


def recover_freeze(lock):
    """The freeze identity the run recorded in its single-use lock; nothing else holds it."""
    try:
        record = json.loads(Path(lock).read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError) as exc:
        raise JournalError(f'unreadable held-out lock: {exc}') from exc
    freeze = record.get('freeze') if isinstance(record, dict) else None
    _require_freeze(freeze)
    if record.get('seeds') != list(HELDOUT_SEEDS):
        raise JournalError('the held-out lock names other seeds')
    return freeze


def rebuild_from_journal(journal, freeze):
    _require_held_out_grid(HP, BANK, _FROZEN_WORKERS)
    return _build_payload(load_journal(journal), 'held_out', HELDOUT_SEEDS, HP, BANK, _FROZEN_WORKERS, freeze=freeze)


def publish_from_journal(journal, out, lock=None, root=None):
    lock = CANONICAL_LOCK if lock is None else lock
    root = RUN_ROOT if root is None else Path(root)
    reject_unsafe_out_path(str(out), lock, root)
    if os.path.lexists(root):
        verify_artifact_root(root)
    payload = rebuild_from_journal(journal, recover_freeze(lock))
    publish_json(Path(out), json.loads(json.dumps(payload, allow_nan=False)))
    return payload


def run_benchmark(mode, workers, *, hp=HP, bank=BANK, freeze=None, dev_name='dev', lock=None, out=None, root=None):
    lock = CANONICAL_LOCK if lock is None else lock
    root = RUN_ROOT if root is None else Path(root)
    if mode not in ('dev', 'held_out') or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('use dev or held_out with one to four workers')
    if mode == 'held_out':
        resolve_pinned_lock(lock)
        _require_held_out_grid(hp, bank, workers)
        if type(freeze) is not str or not freeze or dev_name != 'dev' or out != str(root / 'held_out.json'):
            raise ValueError('held-out mode requires the frozen grid, commit and canonical output')
    if os.nice(0) < 10:
        raise ValueError('use dev or held_out with one to four workers and nice -n 10')
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('execution requires Host R WSL1 Ubuntu')
    if hp.updates < 1 or hp.per_cell < 4 or hp.per_cell % 4:
        raise ValueError('positive updates and a positive multiple of four probes per span are required')
    if mode == 'held_out':
        name, seeds = 'held_out', verify_seed_split(HELDOUT_SEEDS, 'held_out')
    else:
        if freeze or not dev_name.startswith('dev') or not dev_name.replace('-', '').isalnum():
            raise ValueError('development output name must begin with dev and use alphanumerics or hyphens')
        name, seeds = dev_name, verify_seed_split(DEV_SEEDS, 'dev')
    out = out or str(root / f'{name}.json')
    reject_unsafe_out_path(out, lock, root)
    journal = journal_path(out)
    reject_unsafe_out_path(str(journal), lock, root)
    identity = frozen_identity(freeze) if mode == 'held_out' else None
    ensure_artifact_root(root)
    if root.resolve() != root:
        raise ValueError('run root must resolve to its canonical path')
    if mode == 'held_out':
        acquire_lock(identity, lock)

    start = time.monotonic()
    rows = []
    with w31.exclusive_file(journal) as raw, concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
    ) as pool:
        futures = [pool.submit(run_job, seed, hp, bank, identity) for seed in seeds]
        for completed in concurrent.futures.as_completed(futures):
            row = completed.result()
            w31.write_row(raw, row)
            rows.append(row)
            robin = seed_metric(row, 0.4, 'revised', ROBIN, 'recall')
            print(f"{row['seed']} {row['seconds']:.1f}s | robin revised load 0.4 recall {robin:.3f}", flush=True)
    rows, disk = rows_match_journal(rows, load_journal(journal))
    _require_complete_rows(rows, seeds, hp.per_cell)
    payload = _build_payload(
        disk, mode, seeds, hp, bank, workers, niceness=os.nice(0), freeze=identity,
        wall_sec=time.monotonic() - start,
    )
    if payload['contrasts'] != paired_results(rows):
        raise ValueError('journal recomputation disagrees with the in-memory contrasts')
    publish_json(Path(out), json.loads(json.dumps(payload, allow_nan=False)))
    return payload
