"""Wave 35 paired multi-scale layout benchmark.

Three arms share one base and the same episodes. The carried arm and the
context arm are the frozen Wave 32b and Wave 33 readers. The multi-scale arm
adds no writer parameters. Provenance is read only after traces and predictive
distributions are fixed.
"""

import concurrent.futures
import errno
import json
import math
import multiprocessing
import os
import random
import secrets
import stat
import statistics
import struct
import subprocess
import time
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from tmt.model.w31_unsup_salience_sparse import sparse_selection
from tmt.util.validation import ValidationError
from tmt.model.w32b_retention_neural import NeuralReader, TransitionUtility
from tmt.model.w33_generalized_kv import ContextReader, ContextSurprise
from tmt.model.w35_multiscale_kv import BranchProfile, MultiScaleReader, ending_windows, overlap_scores, teacher_index
from tmt.runtime import w33_layout_generalization as w33

w31 = w33.w31
w32 = w33.w32
BASE = '87e984bcb43b5740117ff0507807babd89656ea6'
DEV_SEEDS = (11, 22, 33)
_FROZEN_SEEDS = (521001, 521012, 521023, 521034, 521045, 521056, 521067, 521078)
HELDOUT_SEEDS = _FROZEN_SEEDS
_FROZEN_CELLS = ('K8', 'K16', 'revised', 'unrevised')
_FROZEN_WORKERS = 4
RUN_ROOT = Path('/var/tmp/tmt-w35-d52-multiscale-fix')
CANONICAL_LOCK = '/var/tmp/tmt-w35-d52-multiscale-fix/held_out_w35_d52_multiscale_fix.lock'
HELDOUT_LOCK = Path(CANONICAL_LOCK)
FROZEN_FILES = (
    'src/tmt/model/w35_multiscale_kv.py',
    'src/tmt/runtime/w35_multiscale_layout.py',
    'scripts/run_w35_d52_multiscale_fix.py',
    'test/runtime/test_w35_multiscale_layout.py',
    'docs/w35-d52-multiscale-teacher-overlap-fix-prereg.md',
)
ARMS = ('w32b_carried', 'w33_context_kv', 'w35_multiscale_kv')
CARRIED, CONTEXT, MULTI = ARMS
BASELINES = (CARRIED, CONTEXT)
REGIMES = w33.REGIMES
METRICS = ('recall', 'unrestricted_recall', 'acc_given_hit', 'bank_hit')
BANK_METRIC_KEYS = (
    'n', 'hits', 'misses', 'bank_hit', 'code_offers', 'code_writes',
    'code_displaced_defs', 'definition_offers', 'definition_writes',
)
READER_METRIC_KEYS = (
    'n', 'correct', 'hit_correct', 'miss_correct', 'recall', 'unrestricted_recall',
    'acc_given_hit', 'acc_given_miss',
)
PRIMARY_CELLS = ('K16', 'revised')
_FROZEN_HP = HP = w32.HP
_FROZEN_BANK = BANK = w33.BANK
TIED_CUTOFF = 0.5
READER_WIDTH = w33.READER_WIDTH
REPRESENTATION_STRIDE = w33.REPRESENTATION_STRIDE
DISTILL_STEPS = w33.DISTILL_STEPS
make_episode = w33.make_episode


class W35ValidationError(ValidationError, ValueError):
    """Validation failure that the CLI maps to exit 2 and older callers still catch as ValueError."""


def _as_tuple(values, label):
    """Accept only an exact list or tuple, then keep an immutable snapshot."""
    if not (type(values) is tuple or type(values) is list):
        raise ValueError(f'{label} must be a tuple or list')
    return tuple(values)


_PATH_ERRORS = {
    errno.ELOOP: 'symlink cycle',
    errno.ENOTDIR: 'a non-directory component',
    errno.ENAMETOOLONG: 'a component or path that is too long',
}


def _prefix_states(raw, label):
    """lstat every raw prefix component through the leaf. Nothing stops early on ENOENT.

    Returns one entry per component: True when it exists as a real entry and
    False when it is absent. A symlink at any level, dangling or not, is rejected.
    """
    if not isinstance(raw, Path):
        raise W35ValidationError(f'{label} must be a path')
    if any(part == '..' for part in raw.parts):
        raise W35ValidationError(f'{label} contains a parent segment')
    states = []
    cursor = Path(raw.anchor) if raw.anchor else Path()
    parts = raw.parts[1:] if raw.anchor else raw.parts
    for part in parts:
        cursor = cursor / part
        try:
            info = os.lstat(cursor)
        except FileNotFoundError:
            states.append(False)
            continue
        except OSError as exc:
            reason = _PATH_ERRORS.get(exc.errno)
            if reason is None:
                raise W35ValidationError(f'{label} cannot be inspected: {exc}') from exc
            raise W35ValidationError(f'{label} contains {reason}') from exc
        if stat.S_ISLNK(info.st_mode):
            raise W35ValidationError(f'{label} contains a symlink')
        states.append(True)
        if len(states) < len(parts) and not stat.S_ISDIR(info.st_mode):
            raise W35ValidationError(f'{label} contains a non-directory component')
    return states


PATH_MAX_BYTES = 4095
NAME_MAX_BYTES = 255
STAGING_NAME = '.w35-0000000000000000.tmp'


def _require_encodable(path, label):
    """Reject every UTF-16 surrogate, including U+DC80..U+DCFF that surrogateescape would map to bytes."""
    try:
        str(path).encode('utf-8', errors='strict')
        os.fsencode(path)
    except UnicodeError as exc:
        raise W35ValidationError(f'{label} is not encodable as a filesystem path') from exc


def _check_path_budget(path, label, probe=True):
    """Reject a destination whose fixed-width staging sibling could not be created."""
    path = Path(path)
    _require_encodable(path, label)
    if not path.name:
        raise W35ValidationError(f'{label} must name a file, not a root or current directory')
    sibling = path.with_name(STAGING_NAME)
    for candidate in (path, sibling):
        if len(os.fsencode(candidate)) > PATH_MAX_BYTES:
            raise W35ValidationError(f'{label} contains a component or path that is too long')
        if any(len(os.fsencode(part)) > NAME_MAX_BYTES for part in candidate.parts):
            raise W35ValidationError(f'{label} contains a component or path that is too long')
    if not probe:
        return
    try:
        os.lstat(sibling)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            raise W35ValidationError(f'{label} contains a component or path that is too long') from exc
        if exc.errno not in (errno.ENOTDIR, errno.ELOOP):
            raise W35ValidationError(f'{label} cannot be inspected: {exc}') from exc


def preflight_new_path(text, label='output'):
    """Return a Path for a destination that must not exist yet, or raise W35ValidationError."""
    if type(text) is not str and not isinstance(text, os.PathLike):
        raise W35ValidationError(f'{label} must be a path')
    try:
        raw = Path(text)
        _check_path_budget(raw, label)
        try:
            resolved = raw.resolve(strict=False)
        except (RuntimeError, OSError):
            resolved = None  # symlink cycles and the like are reported by the prefix walk below
        states = _prefix_states(raw, label)
        if resolved is not None:
            _check_path_budget(resolved, label, probe=False)
    except UnicodeError as exc:
        raise W35ValidationError(f'{label} is not encodable as a filesystem path') from exc
    except (RuntimeError, OSError) as exc:
        raise W35ValidationError(f'{label} cannot be resolved: {exc}') from exc
    if states and states[-1]:
        raise W35ValidationError(f'File exists: {raw}')
    return raw


def check_lock_text(text):
    """Run strict UTF-8 and path-budget validation on a lock path before any canonical comparison."""
    if type(text) is str:
        _check_path_budget(Path(text), 'lock path', probe=False)


def resolve_pinned_lock(text):
    """Return the canonical lock path, or reject aliases, parent segments, and symlink cycles."""
    if type(text) is not str:
        raise W35ValidationError('held-out mode requires the canonical lock path')
    try:
        raw = Path(text)
    except UnicodeError as exc:
        raise W35ValidationError('lock path is not encodable as a filesystem path') from exc
    check_lock_text(text)
    if any(part == '..' for part in raw.parts):
        raise W35ValidationError('lock path contains a parent segment')
    if text != CANONICAL_LOCK:
        raise W35ValidationError('held-out mode requires the canonical lock path')
    if not raw.is_absolute():
        raise W35ValidationError('lock path must be absolute')
    _prefix_states(raw, 'lock path')
    try:
        resolved = raw.resolve(strict=False)
    except RuntimeError as exc:
        raise ValueError('lock path contains a symlink cycle') from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError('lock path contains a symlink cycle') from exc
        raise
    if resolved != raw:
        raise ValueError('lock path is not canonical')
    return raw


def lock_is_canonical(text):
    try:
        return resolve_pinned_lock(text) == Path(CANONICAL_LOCK)
    except (RuntimeError, OSError, ValueError):
        return False


def _path_forms(path):
    path = Path(path)
    try:
        resolved = path.resolve(strict=False)
    except (RuntimeError, OSError):
        resolved = path
    return path, resolved


def _covers(left, right):
    if left == right:
        return True
    try:
        left.relative_to(right)
    except ValueError:
        return False
    return True


def conflicts_with_lock(out, lock):
    """True when out is the lock, a descendant of it, or an ancestor of it."""
    outs, locks = _path_forms(out), _path_forms(lock)
    return any(_covers(left, right) or _covers(right, left) for left in outs for right in locks)


def _reject_nonfinite(value):
    if type(value) is float and not math.isfinite(value):
        raise W35ValidationError('non-finite JSON value')
    if isinstance(value, dict):
        for item in value.values():
            _reject_nonfinite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_nonfinite(item)


def _vector(values, vocab):
    copied = [0.0] * vocab
    copied[:len(values)] = list(values)
    return mx.array(copied)


def _rarity(writer, vocab):
    return _vector(writer.rarity, vocab)


def _witness(writer, vocab):
    return _vector(writer.witness, vocab)


def _count_params(module):
    return sum(param.size for _, param in tree_flatten(module.parameters()))


def bank_trace(arm, writer, reader, bank, streams, tokens, rarity=None):
    scores = writer.offers(streams, tokens.shape[1])
    if arm == CARRIED:
        previous = mx.concatenate([mx.zeros_like(tokens[:, :1]), tokens[:, :-1]], axis=1)
        addresses = mx.stop_gradient(reader.keys()[previous])
    else:
        addresses = mx.stop_gradient(reader.addresses(tokens, rarity))
    index, valid = sparse_selection(scores, addresses, bank)
    return dict(score=scores, index=index, valid=valid)


def _fit_reader(reader, loss_of, batches, learning_rate, steps):
    optimizer = optim.Adam(learning_rate=learning_rate)
    loss = mx.array(0.0)
    for streams in steps(batches):
        tokens = w31.pad_tokens(streams)
        loss, grad = loss_of(tokens)
        optimizer.update(reader, grad)
        mx.eval(reader.parameters(), optimizer.state, loss)
    return float(loss.item())


def _fit_multi_representation(reader, rarity, batches):
    return _fit_reader(
        reader,
        lambda tokens: nn.value_and_grad(reader, lambda ids: reader.representation_loss(ids, rarity))(tokens),
        batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
    )


def train(seed, hp, bank):
    batches = list(w31.train_batches(seed, hp))
    streams = [stream for batch in batches for stream in batch]
    carried_writer = TransitionUtility(streams)
    context_writer = ContextSurprise(streams)
    context_writer.fit_cutoff(streams, bank.window, hp.target_rate)
    multi_writer = BranchProfile(streams)
    context_bank = replace(bank, cutoff=context_writer.cutoff)
    multi_bank = replace(bank, cutoff=TIED_CUTOFF)
    base = w32.build_model(seed, hp)
    vocab = base.encoder.embed.weight.shape[0]
    mx.random.seed(seed + 10000)
    carried = NeuralReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 20000)
    context = ContextReader(vocab, READER_WIDTH)
    mx.random.seed(seed + 30000)
    multi = MultiScaleReader(vocab, READER_WIDTH)
    context_rarity = _rarity(context_writer, vocab)
    multi_rarity = _rarity(multi_writer, vocab)
    multi_witness = _witness(multi_writer, vocab)
    readers = {CARRIED: carried, CONTEXT: context, MULTI: multi}
    rarities = {CONTEXT: context_rarity, MULTI: multi_rarity}

    losses = {
        'carried_representation': _fit_reader(
            carried,
            lambda tokens: nn.value_and_grad(carried, lambda ids: carried.representation_loss(ids))(tokens),
            batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
        ),
        'context_representation': _fit_reader(
            context,
            lambda tokens: nn.value_and_grad(context, lambda ids: context.representation_loss(ids, context_rarity))(tokens),
            batches, 0.03, lambda rows: rows[::REPRESENTATION_STRIDE],
        ),
        'multi_representation': _fit_multi_representation(multi, multi_rarity, batches),
    }
    carried.key.freeze()
    context.key.freeze()
    multi.key.freeze()

    def distill(module, arm, writer, used_bank, objective):
        step = nn.value_and_grad(module, objective)
        optimizer = optim.Adam(learning_rate=0.01)
        loss = mx.array(0.0)
        for raw in batches[-DISTILL_STEPS:]:
            tokens = w31.pad_tokens(raw)
            inputs = tokens[:, :-1]
            positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
            trace = bank_trace(arm, writer, module, used_bank, raw, inputs, rarities.get(arm))
            mx.eval(trace)
            loss, grad = step(tokens, positions, trace['index'], trace['valid'])
            optimizer.update(module, grad)
            mx.eval(module.parameters(), optimizer.state, loss)
        return float(loss.item())

    losses['carried_distillation'] = distill(
        carried, CARRIED, carried_writer, bank, lambda *args: carried.distillation_loss(*args),
    )
    losses['context_distillation'] = distill(
        context, CONTEXT, context_writer, context_bank,
        lambda *args: context.distillation_loss(*args, context_rarity),
    )
    losses['multi_distillation'] = distill(
        multi, MULTI, multi_writer, multi_bank,
        lambda *args: multi.distillation_loss(*args, multi_rarity, multi_witness),
    )
    for step, raw in enumerate(batches):
        base_loss = w32.train_update(base, raw, hp, relaxed=step < hp.updates // 5 or step % 4 == 0)
    losses['w32'] = base_loss
    additional = _count_params(multi)
    carried_count = _count_params(carried)
    context_count = _count_params(context)
    if not additional == carried_count == context_count:
        raise RuntimeError('multi-scale reader is not parameter-matched to the baselines')
    finite = [
        mx.all(mx.isfinite(param))
        for module in (base, carried, context, multi)
        for _, param in tree_flatten(module.parameters())
    ]
    if not all(math.isfinite(value) for value in losses.values()) or not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite training result for seed {seed}')
    writers = {CARRIED: carried_writer, CONTEXT: context_writer, MULTI: multi_writer}
    banks = {CARRIED: bank, CONTEXT: context_bank, MULTI: multi_bank}
    params = dict(base=base.count(), additional=additional, carried_reader=carried_count, context_reader=context_count)
    return base, readers, writers, banks, rarities, losses, params


def predict(base, readers, writers, banks, rarities, prefixes):
    if not prefixes or any(type(prefix) is not bytes or not prefix or 0 in prefix for prefix in prefixes):
        raise TypeError('prediction requires raw non-NUL byte streams')
    tokens = w31.pad_tokens(prefixes)
    query = mx.array([len(prefix) - 1 for prefix in prefixes])
    positions = query[:, None]
    baseline, _info = w31.forward(base, tokens, positions)
    traces, outputs = {}, {}
    rows = mx.arange(tokens.shape[0])[:, None]
    witness = _witness(writers[MULTI], int(rarities[MULTI].shape[0]))
    for arm in ARMS:
        rarity = rarities.get(arm)
        trace = bank_trace(arm, writers[arm], readers[arm], banks[arm], prefixes, tokens, rarity)
        slot = trace['index'][rows, positions]
        live = trace['valid'][rows, positions]
        if arm == CARRIED:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live)
        elif arm == MULTI:
            outputs[arm] = readers[arm](
                baseline, tokens, positions, slot, live, rarity, window=banks[arm].window, witness=witness,
            )
        else:
            outputs[arm] = readers[arm](baseline, tokens, positions, slot, live, rarity)
        traces[arm] = trace
    return outputs, traces, query


def probe_cell(base, readers, writers, banks, rarities, episodes):
    outputs, traces, query = predict(base, readers, writers, banks, rarities, [ep.text[:-1] for ep in episodes])
    return {
        arm: w33.score_arm(outputs[arm][:, 0], traces[arm], query, episodes, banks[arm].window)
        for arm in ARMS
    }


def _probe_episodes(seed, regime, ratio, cell, span, per_cell):
    rng_seed = seed * 100003 + 1000 * w31.CELLS.index(cell) + span + 17 * REGIMES.index(regime)
    rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
    return [make_episode(rng, noise, span, cell, ratio, w31.ANSWER_CHARS[i % 4], regime) for i in range(per_cell)]


def dev_teacher_diagnostic(seed):
    """Count older-than-newest teacher choices at the final queries of a dev seed."""
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('teacher diagnostic accepts only development seeds')
    batches = list(w31.train_batches(seed, HP))
    writer = BranchProfile(stream for batch in batches for stream in batch)
    vocab = w32.build_model(seed, HP).encoder.embed.weight.shape[0]
    mx.random.seed(seed + 30000)
    reader = MultiScaleReader(vocab, READER_WIDTH)
    rarity = _rarity(writer, vocab)
    gate = rarity * _witness(writer, vocab)
    _fit_multi_representation(reader, rarity, batches)
    bank = replace(BANK, cutoff=TIED_CUTOFF)
    result = {}
    for regime in REGIMES:
        for ratio in w31.RATIOS:
            counts = dict(
                probes=0, bag_matches=0, bag_older=0, bag_mismatch=0,
                identity_matches=0, identity_older=0, identity_mismatch=0,
            )
            for cell in w31.CELLS:
                for span in w31.SPANS:
                    episodes = _probe_episodes(seed, regime, ratio, cell, span, HP.per_cell)
                    prefixes = [ep.text[:-1] for ep in episodes]
                    tokens = w31.pad_tokens(prefixes)
                    positions = mx.array([len(prefix) - 1 for prefix in prefixes])[:, None]
                    rows = mx.arange(len(prefixes))[:, None]
                    trace = bank_trace(MULTI, writer, reader, bank, prefixes, tokens, rarity)
                    slots = trace['index'][rows, positions]
                    valid = trace['valid'][rows, positions]
                    predecessors = mx.maximum(slots.astype(mx.int64) - 1, 0)
                    windows = ending_windows(tokens)
                    q_windows, s_windows = windows[rows, positions], windows[rows[..., None], predecessors]
                    q_byte, s_byte = tokens[rows, positions], tokens[rows[..., None], predecessors]
                    live = valid & (slots.astype(mx.int64) > 0)
                    bag_matches = live & (overlap_scores(q_windows, s_windows, gate) > 0)
                    exact = live & (s_byte == q_byte[..., None])
                    identity_matches = mx.where(mx.any(exact, axis=-1, keepdims=True), exact, bag_matches)
                    counts['probes'] += len(prefixes)
                    for name, matches in (('bag', bag_matches), ('identity', identity_matches)):
                        latest = mx.max(mx.where(matches, slots.astype(mx.int64), 0), axis=-1)
                        choice = teacher_index(
                            q_windows, s_windows, q_byte, s_byte, slots, valid, gate, identity=name == 'identity',
                        )
                        padded = mx.concatenate([slots, mx.zeros_like(slots[..., :1])], axis=-1)
                        selected = mx.take_along_axis(padded, choice[..., None], axis=-1)[..., 0]
                        counts[f'{name}_matches'] += int((latest > 0).sum().item())
                        counts[f'{name}_older'] += int(((selected > 0) & (selected < latest)).sum().item())
                        # Exact inequality against the reference also counts a null choice when a
                        # match exists and a non-null choice when none does.
                        counts[f'{name}_mismatch'] += int((selected != latest).sum().item())
            result[regime, ratio] = counts
    return result


def dev_distillation_audit(seed, logits_fn=None):
    """Count teacher versus attention-argmax disagreements on a dev seed's distillation batches.

    Uses the same last ``DISTILL_STEPS`` batches, tied bank, and positions as calibration. Only
    development seeds are accepted. ``logits_fn(reader, inputs, positions, slots, valid, rarity,
    identity, witness)`` replaces the reader's attention to audit an older implementation.
    """
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('distillation audit accepts only development seeds')
    batches = list(w31.train_batches(seed, HP))
    writer = BranchProfile(stream for batch in batches for stream in batch)
    vocab = w32.build_model(seed, HP).encoder.embed.weight.shape[0]
    mx.random.seed(seed + 30000)
    reader = MultiScaleReader(vocab, READER_WIDTH)
    rarity = _rarity(writer, vocab)
    witness = _witness(writer, vocab)
    _fit_multi_representation(reader, rarity, batches)
    bank = replace(BANK, cutoff=TIED_CUTOFF)
    if logits_fn is None:
        def logits_fn(module, inputs, positions, slots, valid, rate, identity, gate):
            return module.attention_logits(inputs, positions, slots, valid, rate, identity=identity, witness=gate)
    counts = dict(
        positions=0, selected=0, bag_mismatch=0, identity_mismatch=0,
        first_batch_positions=0, first_batch_selected=0, first_batch_mismatch=0,
    )
    for index, raw in enumerate(batches[-DISTILL_STEPS:]):
        tokens = w31.pad_tokens(raw)
        inputs, successors = tokens[:, :-1], tokens[:, 1:]
        positions = mx.broadcast_to(mx.arange(inputs.shape[1]), inputs.shape)
        trace = bank_trace(MULTI, writer, reader, bank, raw, inputs, rarity)
        slots, valid = trace['index'], trace['valid']
        bag, identity = reader.teachers(inputs, positions, slots, valid, rarity, witness)
        real = successors != 0
        counts['positions'] += int(real.sum().item())
        counts['selected'] += int((real & (identity < slots.shape[-1])).sum().item())
        if index == 0:
            counts['first_batch_positions'] = int(real.sum().item())
            counts['first_batch_selected'] = int((real & (identity < slots.shape[-1])).sum().item())
        for name, teacher, flag in (('bag', bag, False), ('identity', identity, True)):
            logits = logits_fn(reader, inputs, positions, slots, valid, rarity, flag, witness)
            miss = int((real & (mx.argmax(logits, axis=-1) != teacher)).sum().item())
            counts[f'{name}_mismatch'] += miss
            if index == 0:
                counts['first_batch_mismatch'] += miss
    return counts


def dev_final_query_audit(seed, logits_fn=None):
    """Teacher versus attention-argmax disagreements at the final queries of a dev seed's probes.

    Slots are masked as ``MultiScaleReader.__call__`` masks them (inside the causal window, at or
    after the query, or marked invalid are replaced by the null placeholder). Only development
    seeds are accepted. ``logits_fn`` replaces the attention, as in ``dev_distillation_audit``.
    """
    if type(seed) is not int or seed not in DEV_SEEDS:
        raise ValueError('final-query audit accepts only development seeds')
    batches = list(w31.train_batches(seed, HP))
    writer = BranchProfile(stream for batch in batches for stream in batch)
    vocab = w32.build_model(seed, HP).encoder.embed.weight.shape[0]
    mx.random.seed(seed + 30000)
    reader = MultiScaleReader(vocab, READER_WIDTH)
    rarity = _rarity(writer, vocab)
    witness = _witness(writer, vocab)
    _fit_multi_representation(reader, rarity, batches)
    bank = replace(BANK, cutoff=TIED_CUTOFF)
    if logits_fn is None:
        def logits_fn(module, inputs, positions, slots, valid, rate, identity, gate):
            return module.attention_logits(inputs, positions, slots, valid, rate, identity=identity, witness=gate)
    counts = dict(probes=0, selected=0, mismatch=0)
    for regime in REGIMES:
        for ratio in w31.RATIOS:
            for cell in w31.CELLS:
                for span in w31.SPANS:
                    episodes = _probe_episodes(seed, regime, ratio, cell, span, HP.per_cell)
                    prefixes = [ep.text[:-1] for ep in episodes]
                    tokens = w31.pad_tokens(prefixes)
                    positions = mx.array([len(prefix) - 1 for prefix in prefixes])[:, None]
                    rows = mx.arange(len(prefixes))[:, None]
                    trace = bank_trace(MULTI, writer, reader, bank, prefixes, tokens, rarity)
                    slots = trace['index'][rows, positions].astype(mx.int64)
                    valid = trace['valid'][rows, positions]
                    live = valid & (slots > 0) & (slots <= positions[..., None] - bank.window) & (
                        slots < tokens.shape[1]
                    )
                    safe = mx.where(live, slots, mx.zeros((), dtype=mx.int64))
                    _bag, teacher = reader.teachers(tokens, positions, safe, live, rarity, witness)
                    logits = logits_fn(reader, tokens, positions, safe, live, rarity, True, witness)
                    counts['probes'] += len(prefixes)
                    counts['selected'] += int((teacher < safe.shape[-1]).sum().item())
                    counts['mismatch'] += int((mx.argmax(logits, axis=-1) != teacher).sum().item())
    return counts


def _default_cell_pairs():
    regimes = _as_tuple(REGIMES, 'regimes')
    ratios = _as_tuple(w31.RATIOS, 'ratios')
    cells = _as_tuple(w31.CELLS, 'cells')
    spans = _as_tuple(w31.SPANS, 'spans')
    return tuple(
        (regime, ratio, cell, span)
        for regime in regimes for ratio in ratios for cell in cells for span in spans
    )


def run_job(seed, hp, bank, freeze=None, seeds=None, cell_pairs=None, lock_path=None):
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if seeds is None:
        seeds = DEV_SEEDS if seed in DEV_SEEDS else HELDOUT_SEEDS
    seeds = _as_tuple(seeds, 'seeds')
    if cell_pairs is None:
        cell_pairs = _default_cell_pairs()
    else:
        cell_pairs = _as_tuple(cell_pairs, 'cell_pairs')
    if seed not in seeds:
        raise ValueError('seed is outside the active development or held-out grid')
    if seed not in DEV_SEEDS:
        if freeze is None:
            raise ValueError('seed is outside the active development or held-out grid')
        lock_file = HELDOUT_LOCK if lock_path is None else Path(lock_path)
        lock = json.loads(lock_file.read_bytes())
        if (lock['pid'] != os.getppid() or lock['freeze'] != freeze
                or not _same_grid(tuple(lock['seeds']), seeds)):
            raise ValueError('held-out worker requires the owning runner and its canonical lock')
        if lock['lock'] != CANONICAL_LOCK:
            raise ValueError('held-out worker requires the canonical lock path')
    start = time.monotonic()
    base, readers, writers, banks, rarities, losses, params = train(seed, hp, bank)
    train_sec = time.monotonic() - start
    cells = {}
    for regime, ratio, cell, span in cell_pairs:
        by_ratio = cells.setdefault(regime, {})
        by_cell = by_ratio.setdefault(str(ratio), {})
        by_span = by_cell.setdefault(cell, {})
        episodes = _probe_episodes(seed, regime, ratio, cell, span, hp.per_cell)
        by_span[str(span)] = probe_cell(base, readers, writers, banks, rarities, episodes)
    return dict(
        seed=seed, losses=losses, cells=cells, train_sec=train_sec, seconds=time.monotonic() - start,
        params=params,
        cutoff=dict(
            context=writers[CONTEXT].cutoff, multi=writers[MULTI].cutoff, multi_bank=TIED_CUTOFF,
            multi_gap=writers[MULTI].gap, multi_admitted_types=writers[MULTI].admitted_types,
            multi_witness_types=writers[MULTI].witness_types,
        ),
        carried_contexts=len(writers[CARRIED].scores),
    )


def _spans(row, regime, ratio, cell):
    return row['cells'][regime][str(ratio)][cell].values()


def _count_rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _quantized_rate(reader):
    n = reader['n']
    return reader['unrestricted_recall'] if n == 0 else _count_rate(round(reader['unrestricted_recall'] * n), n)


def seed_metric(row, regime, ratio, cell, arm, metric):
    if metric == 'code_write_rate':
        banks = [span[arm]['bank'] for cell_name in w31.CELLS for span in _spans(row, regime, ratio, cell_name)]
        offers = sum(item['code_offers'] for item in banks)
        return sum(item['code_writes'] for item in banks) / offers if offers else None
    spans = _spans(row, regime, ratio, cell)
    if metric == 'bank_hit':
        # Derived from the validated integer counts, never from the cached float rate.
        return statistics.mean(_count_rate(span[arm]['bank']['hits'], span[arm]['bank']['n']) for span in spans)
    if metric == 'recall':
        return statistics.mean(
            _count_rate(span[arm]['reader']['correct'], span[arm]['reader']['n']) for span in spans
        )
    if metric == 'acc_given_hit':
        # Preregistered: the within-seed mean of equal-sized span cells. A span with no hit is undefined
        # and is left out, so a seed is undefined only when no span has a hit.
        rates = [
            span[arm]['reader']['hit_correct'] / span[arm]['bank']['hits']
            for span in spans if span[arm]['bank']['hits']
        ]
        return statistics.mean(rates) if rates else None
    if metric == 'acc_given_hit_pooled':
        # Hit-weighted pooling over the seed's spans. This is the pre-remediation statistic, kept for audit.
        hits = sum(span[arm]['bank']['hits'] for span in spans)
        return sum(span[arm]['reader']['hit_correct'] for span in spans) / hits if hits else None
    if metric == 'unrestricted_recall':
        # Derived from the integer episode count k = round(rate * n) that _check_scores validated, so a
        # sub-tolerance float perturbation of the cached rate cannot move any contrast or disclosure.
        return statistics.mean(_quantized_rate(span[arm]['reader']) for span in spans)
    return statistics.mean(span[arm]['reader'][metric] for span in spans)


def _comparison(rows, metric, regime, ratio, cell, baseline):
    values = [[seed_metric(row, regime, ratio, cell, arm, metric) for row in rows] for arm in (MULTI, baseline)]
    usable = sum(left is not None and right is not None for left, right in zip(*values))
    if usable == len(rows):
        return dict(
            w31.paired_contrast(values[0], values[1], MULTI, baseline, ratio),
            regime=regime, cell=cell, metric=metric,
        )
    return dict(
        arm_a=MULTI, arm_b=baseline, ratio=ratio, regime=regime, cell=cell, metric=metric, n=usable,
        mean_diff=None, ci95_low=None, ci95_high=None, p_raw=None, p_holm=None,
    )


def paired_results(rows):
    results = {}
    for metric in METRICS:
        family = [
            _comparison(rows, metric, regime, ratio, cell, baseline)
            for regime in REGIMES for ratio in w31.RATIOS for cell in w31.CELLS for baseline in BASELINES
        ]
        results[metric] = family
    results['code_write_rate'] = [
        _comparison(rows, 'code_write_rate', regime, ratio, 'pooled', baseline)
        for regime in REGIMES for ratio in w31.RATIOS[1:] for baseline in BASELINES
    ]
    for family in results.values():
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
    return results


def conditional_reconciliation(rows):
    """Holm for recall given a hit under both aggregations, plus every decision that differs.

    ``equal_span`` is the preregistered within-seed mean of per-span rates. ``hit_weighted`` pools
    hit_correct over hits inside a seed. Both use the same 72-test family and the same Holm routine.
    """
    families = {}
    for name, metric in (('equal_span', 'acc_given_hit'), ('hit_weighted', 'acc_given_hit_pooled')):
        family = [
            _comparison(rows, metric, regime, ratio, cell, baseline)
            for regime in REGIMES for ratio in w31.RATIOS for cell in w31.CELLS for baseline in BASELINES
        ]
        w31.holm_p_values([
            entry if entry['p_raw'] is not None else
            dict(p_raw=1.0, se_diff=0.0, mean_diff=0.0, df=len(rows) - 1)
            for entry in family
        ])
        families[name] = family
    changes = []
    for left, right in zip(families['equal_span'], families['hit_weighted']):
        def rejects(item):
            return item['p_holm'] is not None and item['p_holm'] < 0.05
        if rejects(left) != rejects(right) or (left['mean_diff'] is None) != (right['mean_diff'] is None):
            changes.append(dict(
                regime=left['regime'], ratio=left['ratio'], cell=left['cell'], baseline=left['arm_b'],
                equal_span_rejects=rejects(left), hit_weighted_rejects=rejects(right),
            ))
    return dict(families=families, decision_changes=changes)


def pooled_disclosure(rows):
    """Seed-mean rates are the Holm statistics. Pooled ratios are reported beside them."""
    disclosed = []
    for regime in REGIMES:
        for ratio in w31.RATIOS:
            for cell in w31.CELLS:
                for arm in ARMS:
                    spans = [span[arm] for row in rows for span in _spans(row, regime, ratio, cell)]
                    probes = sum(span['reader']['n'] for span in spans)
                    hits = sum(span['bank']['hits'] for span in spans)
                    correct = sum(span['reader']['correct'] for span in spans)
                    hit_correct = sum(span['reader']['hit_correct'] for span in spans)
                    given = [
                        seed_metric(row, regime, ratio, cell, arm, 'acc_given_hit') for row in rows
                    ]
                    pooled_given = [
                        seed_metric(row, regime, ratio, cell, arm, 'acc_given_hit_pooled') for row in rows
                    ]
                    disclosed.append(dict(
                        regime=regime, ratio=ratio, cell=cell, arm=arm, probes=probes, hits=hits,
                        seed_mean_recall=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'recall') for row in rows
                        ),
                        pooled_recall=correct / probes if probes else None,
                        seed_mean_bank_hit=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'bank_hit') for row in rows
                        ),
                        pooled_bank_hit=hits / probes if probes else None,
                        seed_mean_acc_given_hit=statistics.mean(value for value in given if value is not None)
                        if any(value is not None for value in given) else None,
                        seed_mean_acc_given_hit_pooled=statistics.mean(
                            value for value in pooled_given if value is not None
                        ) if any(value is not None for value in pooled_given) else None,
                        pooled_acc_given_hit=hit_correct / hits if hits else None,
                        unrestricted_recall=statistics.mean(
                            seed_metric(row, regime, ratio, cell, arm, 'unrestricted_recall') for row in rows
                        ),
                    ))
            for arm in ARMS:
                offers = writes = 0
                rates = []
                for row in rows:
                    rate = seed_metric(row, regime, ratio, 'pooled', arm, 'code_write_rate')
                    banks = [
                        span[arm]['bank'] for cell in w31.CELLS for span in _spans(row, regime, ratio, cell)
                    ]
                    offers += sum(item['code_offers'] for item in banks)
                    writes += sum(item['code_writes'] for item in banks)
                    if rate is not None:
                        rates.append(rate)
                disclosed.append(dict(
                    regime=regime, ratio=ratio, cell='pooled', arm=arm, metric='code_write_rate',
                    offers=offers, writes=writes,
                    seed_mean_rate=statistics.mean(rates) if rates else None,
                    pooled_rate=writes / offers if offers else None,
                ))
    return disclosed


def decision_summary(contrasts, disclosure):
    def pooled(regime, ratio, cell, arm, name):
        return next(
            item[name] for item in disclosure
            if item['regime'] == regime and item['ratio'] == ratio and item['cell'] == cell and item['arm'] == arm
            and name in item
        )

    def contrast(metric, regime, cell, baseline, ratio=0.40):
        return next(
            item for item in contrasts[metric]
            if item['regime'] == regime and item['cell'] == cell and item['arm_b'] == baseline and item['ratio'] == ratio
        )

    adjacent = dict(
        carried_k16_retention=pooled(REGIMES[0], 0.40, 'K16', CARRIED, 'pooled_bank_hit'),
        carried_code_rate=pooled(REGIMES[0], 0.40, 'pooled', CARRIED, 'pooled_rate'),
    )
    adjacent['retention_target_met'] = adjacent['carried_k16_retention'] >= 0.80
    adjacent['code_target_met'] = (
        adjacent['carried_code_rate'] is not None and adjacent['carried_code_rate'] <= 0.01
    )
    multi_targets = []
    for regime in REGIMES:
        retention = pooled(regime, 0.40, 'K16', MULTI, 'pooled_bank_hit')
        code = pooled(regime, 0.40, 'pooled', MULTI, 'pooled_rate')
        multi_targets.append(dict(
            regime=regime, k16_retention=retention, code_rate=code,
            retention_target_met=retention >= 0.80,
            code_target_met=code is not None and code <= 0.01,
        ))
    comparisons = []
    for baseline in BASELINES:
        for regime in REGIMES:
            for cell in PRIMARY_CELLS:
                for metric in ('bank_hit', 'recall', 'acc_given_hit'):
                    item = contrast(metric, regime, cell, baseline)
                    comparisons.append(dict(
                        baseline=baseline, regime=regime, cell=cell, metric=metric,
                        mean_diff=item['mean_diff'], ci95_low=item['ci95_low'], ci95_high=item['ci95_high'],
                        p_raw=item['p_raw'], p_holm=item['p_holm'],
                        improved=bool(
                            item['mean_diff'] is not None and item['mean_diff'] > 0
                            and item['p_holm'] is not None and item['p_holm'] < 0.05
                        ),
                    ))
    return dict(adjacent_carried=adjacent, multi_targets=multi_targets, multi_minus_baseline=comparisons)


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


def acquire_lock(identity, pinned=None, seeds=None):
    pinned = HELDOUT_LOCK if pinned is None else Path(pinned)
    seeds = _as_tuple(HELDOUT_SEEDS if seeds is None else seeds, 'seeds')
    write_json_excl(pinned, dict(
        lock=CANONICAL_LOCK, freeze=identity, seeds=seeds, pid=os.getpid(),
        started_unix=time.time(), host=os.uname().nodename, distro=os.environ.get('WSL_DISTRO_NAME'),
    ))


def load_journal(path):
    """Reload a worker journal and order it by seed, not by completion."""
    def refuse(token):
        raise W35ValidationError(f'journal contains the non-finite constant {token}')

    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), start=1):
        if not line:
            continue
        try:
            row = json.loads(line, parse_constant=refuse)
        except json.JSONDecodeError as exc:
            raise W35ValidationError(f'journal line {number} is not valid JSON: {exc}') from exc
        if type(row) is not dict:
            raise W35ValidationError(f'journal line {number} is not a JSON object')
        if type(row.get('seed')) is not int:
            raise W35ValidationError(f'journal line {number} has no integer seed')
        rows.append(row)
    rows.sort(key=lambda row: row['seed'])
    return rows


def rows_match_journal(memory, disk):
    memory = sorted(memory, key=lambda row: row['seed'])
    disk = sorted(disk, key=lambda row: row['seed'])
    if [row['seed'] for row in disk] != [row['seed'] for row in memory]:
        raise ValueError('journal rows disagree with the completed seed order')
    return memory, disk


def _same_grid(actual, expected):
    return type(actual) is type(expected) and actual == expected and all(
        type(value) is type(reference) for value, reference in zip(actual, expected)
    )


def _same_settings(actual, expected):
    return type(actual) is type(expected) and actual == expected and all(
        type(value) is type(reference) for value, reference in zip(asdict(actual).values(), asdict(expected).values())
    )


def _require_held_out_grid(hp, bank, workers, seeds):
    if not _same_settings(hp, _FROZEN_HP) or not _same_settings(bank, _FROZEN_BANK):
        raise ValueError('held-out mode requires the full training and probe grid')
    if not _same_grid(seeds, _FROZEN_SEEDS):
        raise ValueError('held-out mode requires the full eight-seed grid')
    if (not _same_grid(w31.CELLS, _FROZEN_CELLS) or not _same_grid(w31.SPANS, (48, 80, 128))
            or not _same_grid(w31.RATIOS, (0.0, 0.15, 0.40)) or not _same_grid(REGIMES, (
                'adjacent', 'nonadjacent_multibyte', 'nonadjacent_lexical_overlap',
            ))):
        raise ValueError('held-out mode requires the registered regime, load, cell and span grid')
    if type(workers) is not int or workers != _FROZEN_WORKERS:
        raise ValueError('held-out mode requires four workers')


ROW_KEYS = frozenset(('seed', 'losses', 'cells', 'train_sec', 'seconds', 'params', 'cutoff', 'carried_contexts'))
OPTIONAL_BANK_KEYS = frozenset(('old_hit',))
OPTIONAL_READER_KEYS = frozenset(('obsolete',))
RATE_TOLERANCE = 1e-9


def _is_count(value):
    return type(value) is int and value >= 0


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _rate_matches(cached, numerator, denominator):
    if denominator == 0:
        return cached is None
    return _is_number(cached) and abs(cached - numerator / denominator) <= RATE_TOLERANCE


def _is_count_rate(value, n):
    """True when value is k/n within 1e-9, or an exact float32 within 1 binary32 ulp of float32(k/n) for non-dyadic n."""
    k = round(value * n)
    if not 0 <= k <= n:
        return False
    exact = k / n
    if abs(value - exact) <= RATE_TOLERANCE:
        return True
    # Past the 1e-9 gate only a non-dyadic n with 0 < k < n can hold a float32 mx.mean result. Dyadic n
    # (such as 64) is exact in float32, so it gets no slack; neither do k == 0, k == n or a negative value.
    if (n & (n - 1)) == 0 or k == 0 or k == n or value < 0.0:
        return False
    try:
        is_float32 = struct.unpack('!f', struct.pack('!f', value))[0] == value
        value_bits = struct.unpack('!I', struct.pack('!f', value))[0]
        exact_bits = struct.unpack('!I', struct.pack('!f', exact))[0]
    except OverflowError:
        return False
    return is_float32 and abs(value_bits - exact_bits) <= 1


def _check_scores(bank, reader, location):
    """Reject impossible counts and cached rates that disagree with the counts."""
    for key in ('n', 'hits', 'misses', 'code_offers', 'code_writes', 'code_displaced_defs',
                'definition_offers', 'definition_writes'):
        if not _is_count(bank[key]):
            raise W35ValidationError(f'bank count {key} is not a non-negative integer at {location}')
    for key in ('n', 'correct', 'hit_correct', 'miss_correct'):
        if not _is_count(reader[key]):
            raise W35ValidationError(f'reader count {key} is not a non-negative integer at {location}')
    n, hits, misses = bank['n'], bank['hits'], bank['misses']
    if hits > n or misses != n - hits:
        raise W35ValidationError(f'hits and misses are not a partition of n at {location}')
    if reader['n'] != n:
        raise W35ValidationError(f'reader and bank disagree on n at {location}')
    hit_correct, miss_correct = reader['hit_correct'], reader['miss_correct']
    if hit_correct > hits or miss_correct > misses or reader['correct'] != hit_correct + miss_correct:
        raise W35ValidationError(f'correct counts are out of range at {location}')
    if bank['code_writes'] > bank['code_offers'] or bank['definition_writes'] > bank['definition_offers']:
        raise W35ValidationError(f'writes exceed offers at {location}')
    if not _rate_matches(bank['bank_hit'], hits, n):
        raise W35ValidationError(f'bank_hit disagrees with hits/n at {location}')
    if not _rate_matches(reader['recall'], reader['correct'], n):
        raise W35ValidationError(f'recall disagrees with correct/n at {location}')
    if not _rate_matches(reader['acc_given_hit'], hit_correct, hits):
        raise W35ValidationError(f'acc_given_hit disagrees with hit_correct/hits at {location}')
    if not _rate_matches(reader['acc_given_miss'], miss_correct, misses):
        raise W35ValidationError(f'acc_given_miss disagrees with miss_correct/misses at {location}')
    if not _is_number(reader['unrestricted_recall']) or not 0.0 <= reader['unrestricted_recall'] <= 1.0:
        raise W35ValidationError(f'unrestricted_recall is not a rate at {location}')
    if n and not _is_count_rate(reader['unrestricted_recall'], n):
        raise W35ValidationError(f'unrestricted_recall is not k/n for an integer k at {location}')
    if n and round(reader['unrestricted_recall'] * n) > reader['correct']:
        # Both metrics score the same logits and the four choices include the correct token, so the
        # unrestricted hits can never outnumber the four-choice hits.
        raise W35ValidationError(f'unrestricted_recall exceeds four-choice correct count at {location}')
    for key in OPTIONAL_BANK_KEYS & bank.keys():
        if not _is_number(bank[key]) or not 0.0 <= bank[key] <= 1.0:
            raise W35ValidationError(f'{key} is not a rate at {location}')
    for key in OPTIONAL_READER_KEYS & reader.keys():
        if not _is_number(reader[key]) or not 0.0 <= reader[key] <= 1.0:
            raise W35ValidationError(f'{key} is not a rate at {location}')


def _require_complete_rows(rows, seeds, per_cell, cell_pairs):
    if any(type(row) is not dict for row in rows):
        raise W35ValidationError('journal rows must be JSON objects')
    if not _same_grid(tuple(row.get('seed') for row in rows), seeds):
        raise ValueError('incomplete grid or invalid seed identities')
    for row in rows:
        if row.keys() != ROW_KEYS:
            missing, extra = sorted(ROW_KEYS - row.keys()), sorted(row.keys() - ROW_KEYS)
            raise W35ValidationError(f'row {row["seed"]} keys differ: missing {missing}, extra {extra}')
    params = rows[0].get('params')
    if not isinstance(params, dict) or any(row.get('params') != params for row in rows):
        raise ValueError('parameter counts differ across seeds')
    regimes = tuple(dict.fromkeys(pair[0] for pair in cell_pairs))
    ratios = tuple(dict.fromkeys(str(pair[1]) for pair in cell_pairs))
    cells = tuple(dict.fromkeys(pair[2] for pair in cell_pairs))
    spans = tuple(dict.fromkeys(str(pair[3]) for pair in cell_pairs))

    def require_keys(mapping, keys, location):
        if not isinstance(mapping, dict) or mapping.keys() != set(keys):
            raise ValueError(f'incomplete grid at {location}')

    dimensions = (regimes, ratios, cells, spans, ARMS)
    metric_keys = {'bank': BANK_METRIC_KEYS, 'reader': READER_METRIC_KEYS}

    def check_grid(node, axes, location):
        if axes:
            require_keys(node, axes[0], location)
            for key, child in node.items():
                check_grid(child, axes[1:], (*location, key))
        else:
            require_keys(node, ('bank', 'reader'), location)
            optional = dict(bank=OPTIONAL_BANK_KEYS, reader=OPTIONAL_READER_KEYS)
            for kind, scores in node.items():
                if not isinstance(scores, dict) or not set(metric_keys[kind]) <= set(scores):
                    raise W35ValidationError(f'missing metric keys at {location}, {kind}')
                unknown = set(scores) - set(metric_keys[kind]) - optional[kind]
                if unknown:
                    raise W35ValidationError(f'unexpected metric keys {sorted(unknown)} at {location}, {kind}')
                count = scores.get('n')
                if type(count) is not int or count != per_cell:
                    raise W35ValidationError(f'incomplete probe count at {location}, {kind}')
            _check_scores(node['bank'], node['reader'], location)

    for row in rows:
        check_grid(row.get('cells'), dimensions, (row['seed'],))
        for name in ('losses', 'params', 'cutoff'):
            if not isinstance(row[name], dict):
                raise W35ValidationError(f'row {row["seed"]} field {name} must be an object')
        for name in ('train_sec', 'seconds'):
            if not _is_number(row[name]):
                raise W35ValidationError(f'row {row["seed"]} field {name} must be a finite number')
        if not _is_count(row['carried_contexts']):
            raise W35ValidationError(f'row {row["seed"]} carried_contexts must be a non-negative integer')


def _build_payload(rows, mode, seeds, hp, bank, workers, cell_pairs, *, niceness=None, freeze=None, wall_sec=None):
    _require_complete_rows(rows, seeds, hp.per_cell, cell_pairs)
    contrasts = paired_results(rows)
    disclosure = pooled_disclosure(rows)
    return dict(
        status='complete', mode=mode, seeds=list(seeds), arms=ARMS, regimes=REGIMES, metrics=METRICS,
        hp=asdict(hp), carried_bank=asdict(bank), tied_cutoff=TIED_CUTOFF, workers=workers,
        niceness=niceness, freeze=freeze, rows=rows, wall_sec=wall_sec,
        contrasts=contrasts, disclosure=disclosure, decisions=decision_summary(contrasts, disclosure),
        statistic=(
            'Holm uses paired within-seed rates of w35_multiscale_kv minus each baseline. '
            'An unavailable conditional contrast stays in the family through a placeholder '
            'p_raw of 1.0 and therefore ranks last. Recall given a hit is the within-seed mean of '
            'per-span rates (acc_given_hit); acc_given_hit_pooled is the hit-weighted ratio kept for '
            'audit. disclosure.pooled_* is the count ratio and is not the test statistic.'
        ),
    )


def _guard_publish_path(out, lock=CANONICAL_LOCK):
    if conflicts_with_lock(out, lock):
        raise W35ValidationError(f'output collides with the held-out lock: {out}')


def rebuild_from_journal(journal, cell_pairs=None):
    """Recompute the held-out payload using the journal and the registered grid."""
    seeds = _as_tuple(HELDOUT_SEEDS, 'seeds')
    _require_held_out_grid(HP, BANK, _FROZEN_WORKERS, seeds)
    if cell_pairs is None:
        cell_pairs = _default_cell_pairs()
    else:
        cell_pairs = _as_tuple(cell_pairs, 'cell_pairs')
    return _build_payload(load_journal(Path(journal)), 'held_out', seeds, HP, BANK, _FROZEN_WORKERS, cell_pairs)


def write_json_excl(path, payload):
    """Write complete JSON to a short sibling staging file, then link it into place.

    ``os.link`` never replaces an existing entry, so the first writer wins and a reader never sees a
    partial file. The staging name has a fixed length, so a long destination name cannot overflow it.
    Raises FileExistsError when ``path`` already exists, even as a dangling symlink.
    """
    _reject_nonfinite(payload)
    text = json.dumps(payload, indent=2, allow_nan=False) + '\n'
    path = Path(path)
    if not path.name:
        raise W35ValidationError('output must name a file, not a root or current directory')
    staging = path.with_name(f'.w35-{secrets.token_hex(8)}.tmp')
    fd = os.open(staging, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(staging, path)
    finally:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass
    return path


def publish_payload(out, payload):
    """Publish a payload without NaN or Inf and never overwrite an existing destination."""
    out = preflight_new_path(out, 'output')
    try:
        return write_json_excl(out, payload)
    except FileExistsError as exc:
        raise W35ValidationError(f'File exists: {out}') from exc


def publish_from_journal(journal, out):
    _check_path_budget(out, 'output', probe=False)  # leafless or unencodable paths get their own diagnostic
    _guard_publish_path(out)
    try:
        payload = rebuild_from_journal(journal)
    except ValidationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError,
            statistics.StatisticsError) as exc:
        raise W35ValidationError(f'journal is not a valid held-out journal: {type(exc).__name__}: {exc}') from exc
    publish_payload(out, payload)
    return payload


def write_row(handle, row):
    _reject_nonfinite(row)
    w31.write_row(handle, row)


def _snapshot_grid(mode):
    seeds = _as_tuple(HELDOUT_SEEDS if mode == 'held_out' else DEV_SEEDS, 'seeds')
    cell_pairs = _default_cell_pairs()
    return seeds, cell_pairs


def run_benchmark(mode, workers, *, hp=HP, bank=BANK, freeze=None, dev_name='dev', lock=CANONICAL_LOCK):
    if mode not in ('dev', 'held_out') or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('use dev or held_out with one to four workers')
    pinned = None
    if mode == 'held_out' and not lock_is_canonical(lock):
        raise SystemExit(2)
    seeds, cell_pairs = _snapshot_grid(mode)
    if mode == 'held_out':
        pinned = resolve_pinned_lock(lock)
        _require_held_out_grid(hp, bank, workers, seeds)
        if type(freeze) is not str or not freeze or dev_name != 'dev':
            raise ValueError('held-out mode requires the frozen grid and commit')
    if os.nice(0) < 10:
        raise ValueError('use dev or held_out with one to four workers and nice -n 10')
    host = os.uname()
    if (host.nodename.upper() != 'DESKTOP-RQ4U46R' or not host.release.endswith('-Microsoft')
            or os.environ.get('WSL_DISTRO_NAME') != 'Ubuntu'):
        raise ValueError('execution requires Host R WSL1 Ubuntu')
    if hp.updates < 1 or hp.per_cell < 4 or hp.per_cell % 4:
        raise ValueError('positive updates and a positive multiple of four probes per span are required')
    if not 0 < bank.cutoff <= 1:
        raise ValueError('carried admission cutoff must be in (0, 1]')
    if mode == 'held_out':
        name = 'held_out'
    else:
        if freeze or not dev_name.startswith('dev') or not dev_name.replace('-', '').isalnum():
            raise ValueError('development output name must begin with dev and use alphanumerics or hyphens')
        name = dev_name
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if RUN_ROOT.resolve() != RUN_ROOT:
        raise ValueError('run root must resolve to its canonical path')
    out = RUN_ROOT / f'{name}.json'
    journal = RUN_ROOT / f'{name}.rows.jsonl'
    if mode == 'held_out':
        for path in (out, journal):
            if conflicts_with_lock(path, pinned):
                raise SystemExit(2)
    for path in (out, journal):
        try:
            preflight_new_path(path, 'output or journal')
        except W35ValidationError as exc:
            if 'File exists' in str(exc):
                raise FileExistsError('output or journal already exists') from exc
            raise
    identity = frozen_identity(freeze) if mode == 'held_out' else None
    if mode == 'held_out':
        acquire_lock(identity, pinned, seeds)

    start = time.monotonic()
    rows = []
    with w31.exclusive_file(journal) as raw, concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
    ) as pool:
        futures = [
            pool.submit(
                run_job, seed, hp, bank, identity, seeds, cell_pairs,
                None if pinned is None else str(pinned),
            )
            for seed in seeds
        ]
        for completed in concurrent.futures.as_completed(futures):
            row = completed.result()
            write_row(raw, row)
            rows.append(row)
            retained = seed_metric(row, REGIMES[1], 0.40, 'K16', MULTI, 'bank_hit')
            carried = seed_metric(row, REGIMES[0], 0.40, 'K16', MULTI, 'bank_hit')
            print(
                f"{row['seed']} {row['seconds']:.1f}s | multi K16 retention adjacent {carried:.3f}"
                f" multi-byte {retained:.3f}",
                flush=True,
            )
    rows, disk = rows_match_journal(rows, load_journal(journal))
    _require_complete_rows(rows, seeds, hp.per_cell, cell_pairs)
    payload = _build_payload(
        disk, mode, seeds, hp, bank, workers, cell_pairs, niceness=os.nice(0), freeze=identity,
        wall_sec=time.monotonic() - start,
    )
    if payload['contrasts'] != paired_results(rows):
        raise ValueError('journal recomputation disagrees with the in-memory contrasts')
    publish_payload(out, payload)
    return payload
