"""Wave 39 held-out runner: path guards, BPE tying checkpoints, publication."""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import random
import stat
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import tmt.util.validation as validation
from tmt.model.w39_bpe_long_horizon import (
    ARMS,
    BATCH,
    CHECKPOINTS,
    DEV_SEEDS,
    EVAL_DOCS,
    GRAD_CLIP,
    HELDOUT_SEEDS,
    PROMPTS,
    ROLLOUT_NEW,
    SEQ_LEN,
    arm_config,
    eval_documents,
    iter_train_sentences,
    learn_bpe_merges,
    verify_seed_cohorts,
)

ARTIFACT_ROOT = '/var/tmp/tmt-w39-d41-bpe-long-horizon-tying'
RATIO_TOLERANCE = 1e-9
TEMP_PREFIX = '.w39.'
_TEMP_RANDOM_BYTES = 8
_PATH_MAX = 4095
ROW_FIELDS: tuple[str, ...] = (
    'seed', 'arm', 'checkpoint', 'bpb', 'distinct1', 'distinct2', 'distinct3',
    'rep4', 'balance', 'syntax', 'train_tok_s', 'eval_tok_s', 'param_count',
    'embed_params', 'head_params', 'block_params', 'embed_share', 'block_share',
    'embedding_side_share', 'train_loss',
)
_OPEN = {ord('('), ord('['), ord('{')}
_CLOSE = {ord(')'): ord('('), ord(']'): ord('['), ord('}'): ord('{')}


def snapshot_ints(value: object) -> tuple[int, ...]:
    """Identity-check a list or tuple, then validate a snapshot of its elements."""

    if type(value) is tuple or type(value) is list:
        snapshot = tuple(value)
    else:
        raise validation.ValidationError('seed container must be a plain list or tuple')
    checked: list[int] = []
    for item in snapshot:
        if type(item) is not int:
            raise validation.ValidationError('seed must be a plain int')
        checked.append(item)
    return tuple(checked)


def plain_path(value: object) -> Path:
    if type(value) is str or type(value) is type(Path()):
        return Path(value)
    raise validation.ValidationError('path must be a plain str or Path')


def _check_path_length(text: str) -> None:
    try:
        size = len(text.encode('utf-8', errors = 'strict'))
    except UnicodeEncodeError as exc:
        raise validation.ValidationError('surrogate in path') from exc
    validation.require(size <= _PATH_MAX, f'ENAMETOOLONG: path exceeds {_PATH_MAX} bytes')


def _components(text: str) -> tuple[bool, tuple[str, ...]]:
    """Split a raw POSIX path without normalizing away any components."""

    if '\x00' in text:
        raise validation.ValidationError('NUL in path')
    if '\\' in text:
        raise validation.ValidationError('backslash in path')
    if text.startswith('//'):
        raise validation.ValidationError('empty path component')
    _check_path_length(text)
    absolute = text.startswith('/')
    if not absolute:
        _check_path_length(os.path.join(os.getcwd(), text))
    parts = tuple(text[1 if absolute else 0:].split('/'))
    validation.require(parts[-1] not in ('', '.'), 'empty basename')
    validation.require(all(len(part.encode('utf-8')) <= 255 for part in parts), 'component exceeds 255 bytes')
    return absolute, parts


def _prefix_text(absolute: bool, parts: Sequence[str]) -> str:
    body = '/'.join(parts)
    return f'/{body}' if absolute else body


def _errno_name(err: int) -> str:
    try:
        return errno.errorcode[err]
    except KeyError:
        return f'OSError:{err}'


def walk_path(value: object, *, sibling_temp: bool = False) -> tuple[bool, tuple[str, ...]]:
    """lstat every prefix through the leaf. ENOENT does not stop the walk."""

    original = value if type(value) is str else str(plain_path(value))
    plain_path(value)
    absolute, parts = _components(original)
    if sibling_temp:
        temp_name = TEMP_PREFIX + '0' * (2 * _TEMP_RANDOM_BYTES)
        temp_path = _prefix_text(absolute, (*parts[:-1], temp_name))
        _check_path_length(os.path.join(os.getcwd(), temp_path) if not absolute else temp_path)
    problems: list[str] = []
    for index, part in enumerate(parts, start = 1):
        if part == '':
            problems.append('empty path component')
        elif part == '..':
            problems.append("'..' component")
        prefix = _prefix_text(absolute, parts[:index])
        try:
            info = os.lstat(prefix)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue
            problems.append(_errno_name(exc.errno if exc.errno is not None else -1))
            continue
        if stat.S_ISLNK(info.st_mode):
            problems.append('symlink component')
            continue
        leaf = index == len(parts)
        if leaf:
            problems.append('path exists')
        elif not stat.S_ISDIR(info.st_mode):
            problems.append('ENOTDIR')
    if problems:
        raise validation.ValidationError('; '.join(dict.fromkeys(problems)))
    return absolute, parts


def _under_root(parts: tuple[str, ...]) -> None:
    _, root_parts = _components(ARTIFACT_ROOT if type(ARTIFACT_ROOT) is str else str(plain_path(ARTIFACT_ROOT)))
    if parts[:len(root_parts)] != root_parts or len(parts) <= len(root_parts):
        raise validation.ValidationError('path escapes artifact root')


def reject_unsafe_out_path(value: object) -> tuple[str, ...]:
    absolute, parts = walk_path(value, sibling_temp = True)
    validation.require(absolute, 'output path must be absolute')
    _under_root(parts)
    return parts


def resolve_pinned_lock(value: object) -> tuple[str, ...]:
    absolute, parts = walk_path(value)
    validation.require(absolute, 'lock path must be absolute')
    _under_root(parts)
    return parts


def assert_lock_disjoint(out: object, lock: object) -> None:
    out_parts = reject_unsafe_out_path(out)
    lock_parts = resolve_pinned_lock(lock)
    if out_parts == lock_parts or out_parts[:len(lock_parts)] == lock_parts or lock_parts[:len(out_parts)] == out_parts:
        raise validation.ValidationError('lock overlaps output')


def _artifact_dir() -> Path:
    absolute, parts = _components(ARTIFACT_ROOT if type(ARTIFACT_ROOT) is str else str(plain_path(ARTIFACT_ROOT)))
    validation.require(absolute, 'artifact root must be absolute')
    validation.require(all(part not in ('', '.', '..') for part in parts), 'invalid artifact root component')
    # Walk the root itself. A missing leaf directory is creatable; anything else is not.
    problems: list[str] = []
    existed = True
    for index in range(1, len(parts) + 1):
        prefix = _prefix_text(True, parts[:index])
        try:
            info = os.lstat(prefix)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                existed = False
                continue
            problems.append(_errno_name(exc.errno if exc.errno is not None else -1))
            continue
        if not existed:
            problems.append('path exists')
        if stat.S_ISLNK(info.st_mode):
            problems.append('symlink component')
        elif not stat.S_ISDIR(info.st_mode):
            problems.append('ENOTDIR')
        elif index == len(parts):
            if info.st_uid != os.geteuid():
                problems.append('artifact root must be owned by the effective user')
            if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                problems.append('artifact root must not be group- or world-writable')
    if problems:
        raise validation.ValidationError('; '.join(dict.fromkeys(problems)))
    if not existed:
        os.mkdir(prefix, mode = 0o700)
    return Path(prefix)


def acquire_lock(lock: object) -> None:
    resolve_pinned_lock(lock)
    path = plain_path(lock)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(path, flags, 0o644)
    except OSError as exc:
        raise validation.ValidationError(f'exclusive lock failed ({_errno_name(exc.errno or -1)})') from exc
    try:
        os.write(fd, b'w39-held-out\n')
    finally:
        os.close(fd)


def publish_exclusive(dest: object, document: dict[str, Any]) -> None:
    reject_unsafe_out_path(dest)
    path = plain_path(dest)
    try:
        payload = (json.dumps(document, allow_nan = False, indent = 2, sort_keys = True) + '\n').encode('utf-8')
    except ValueError as exc:
        raise validation.ValidationError('non-finite JSON value') from exc
    name = TEMP_PREFIX + os.urandom(_TEMP_RANDOM_BYTES).hex()
    temp = path.parent / name
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    created_temp = True
    try:
        try:
            remaining = memoryview(payload)
            while remaining:
                written = os.write(fd, remaining)
                if written == 0:
                    raise OSError(errno.EIO, 'zero-byte write to publication temp file')
                remaining = remaining[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(temp, path)
        except OSError as exc:
            raise validation.ValidationError(f'exclusive publication failed ({_errno_name(exc.errno or -1)})') from exc
        os.unlink(temp)
        created_temp = False
    finally:
        if created_temp:
            os.unlink(temp)

    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EROFS, errno.EBADF):
            raise
    finally:
        os.close(dir_fd)


def distinct_n(tokens: Sequence[int], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]
    return len(set(grams)) / float(len(grams))


def repetition4(tokens: Sequence[int]) -> float:
    if len(tokens) < 4:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    total = 0
    for index in range(len(tokens) - 3):
        gram = tuple(tokens[index:index + 4])
        total += 1
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return repeats / float(total)


def delimiter_balance(text: bytes) -> float:
    stack: list[int] = []
    errors = 0
    opens = 0
    for byte in text:
        if byte in _OPEN:
            stack.append(byte)
            opens += 1
        elif byte in _CLOSE:
            if stack and stack[-1] == _CLOSE[byte]:
                stack.pop()
            else:
                errors += 1
    errors += len(stack)
    return 1.0 - errors / float(max(1, opens + errors))


def syntactic_validity(text: bytes) -> float:
    import re
    pattern = re.compile(
        rb'(?:Ada|Ben|Cy|Dee) \(?(?:saw|held|moved|kept) the '
        rb'(?:box|lamp|key|map)\)? in the (?:lab|hall|dock|yard)\.'
    )
    return 1.0 if pattern.search(text) else 0.0


def coherence(tokens: Sequence[int], decoded: bytes) -> dict[str, float]:
    return {
        'distinct1': distinct_n(tokens, 1),
        'distinct2': distinct_n(tokens, 2),
        'distinct3': distinct_n(tokens, 3),
        'rep4': repetition4(tokens),
        'balance': delimiter_balance(decoded),
        'syntax': syntactic_validity(decoded),
    }


def _finite(value: float, label: str) -> float:
    number = float(value)
    validation.require(math.isfinite(number), f'{label} is non-finite')
    return number


def _paired(arm_values: Sequence[float], base_values: Sequence[float]) -> dict[str, Any]:
    from tmt.runtime.i48_benchmark import paired_t_summary

    summary = paired_t_summary(arm_values, base_values)
    summary['t_stat'] = summary['t_stat'] if isinstance(summary['t_stat'], str) else _finite(summary['t_stat'], 't_stat')
    for key in ('mean_diff', 'sd_diff', 'se_diff', 'ci95_low', 'ci95_high', 'p_raw'):
        summary[key] = _finite(summary[key], key)
    return summary


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from tmt.runtime.i48_benchmark import holm_bonferroni

    validation.require(type(rows) is list or type(rows) is tuple, 'rows must be a plain list or tuple')
    snapshot = tuple(rows)
    by: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in snapshot:
        validation.require(type(row) is dict, 'row must be a dict')
        key = (str(row['arm']), int(row['seed']), int(row['checkpoint']))
        validation.require(key not in by, f'duplicate row {key}')
        by[key] = row

    seeds = tuple(sorted({key[1] for key in by}))
    checkpoints = tuple(sorted({key[2] for key in by}))
    validation.require(checkpoints == CHECKPOINTS, f'checkpoints {checkpoints} != {CHECKPOINTS}')
    early, mid, late = CHECKPOINTS[0], CHECKPOINTS[len(CHECKPOINTS) // 2], CHECKPOINTS[-1]
    families: dict[str, list[dict[str, Any]]] = {name: [] for name in ('bpb', 'distinct1', 'distinct2', 'distinct3', 'rep4', 'balance', 'syntax')}
    slope_family: list[dict[str, Any]] = []
    arms: dict[str, Any] = {}

    def metric_of(arm: str, seed: int, step: int, name: str) -> float:
        try:
            row = by[(arm, seed, step)]
        except KeyError as exc:
            raise validation.ValidationError(f'missing row {(arm, seed, step)}') from exc
        return _finite(row[name], name)

    for arm in ARMS:
        per_step: dict[str, Any] = {}
        for step in CHECKPOINTS:
            per_step[str(step)] = {
                'bpb_mean': sum(metric_of(arm, seed, step, 'bpb') for seed in seeds) / len(seeds),
            }
        entry: dict[str, Any] = {'per_checkpoint_bpb_mean': per_step}
        if arm != 'untied':
            deltas: dict[str, Any] = {}
            early_diffs = [metric_of(arm, seed, early, 'bpb') - metric_of('untied', seed, early, 'bpb') for seed in seeds]
            late_diffs = [metric_of(arm, seed, late, 'bpb') - metric_of('untied', seed, late, 'bpb') for seed in seeds]
            mid_diffs = [metric_of(arm, seed, mid, 'bpb') - metric_of('untied', seed, mid, 'bpb') for seed in seeds]
            slopes = [late - start for late, start in zip(late_diffs, early_diffs)]
            cross = [start > 0.0 and end <= 0.0 for start, end in zip(early_diffs, late_diffs)]
            deltas['early'] = sum(early_diffs) / len(seeds)
            deltas['mid'] = sum(mid_diffs) / len(seeds)
            deltas['late'] = sum(late_diffs) / len(seeds)
            deltas['slope'] = sum(slopes) / len(seeds)
            deltas['crossover_fraction'] = sum(1.0 for flag in cross if flag) / len(seeds)
            entry['delta_vs_untied'] = deltas
            slope_test = _paired(late_diffs, early_diffs)
            slope_test['comparison'] = f'{arm} slope'
            slope_test['arm'] = arm
            slope_family.append(slope_test)
            for name in families:
                for step in CHECKPOINTS:
                    arm_vals = [metric_of(arm, seed, step, name) for seed in seeds]
                    base_vals = [metric_of('untied', seed, step, name) for seed in seeds]
                    test = _paired(arm_vals, base_vals)
                    test['comparison'] = f'{arm} - untied @ {step}'
                    test['arm'] = arm
                    test['checkpoint'] = step
                    test['metric'] = name
                    families[name].append(test)
        arms[arm] = entry

    holm = {name: holm_bonferroni(family) for name, family in families.items()}
    holm['slope'] = holm_bonferroni(slope_family)
    for family in holm.values():
        for row in family:
            row['p_holm'] = _finite(row['p_holm'], 'p_holm')
            row['holm_ci_low'] = _finite(row['holm_ci_low'], 'holm_ci_low')
            row['holm_ci_high'] = _finite(row['holm_ci_high'], 'holm_ci_high')
    param_rows = {}
    for arm in ARMS:
        sample = by[(arm, seeds[0], CHECKPOINTS[0])]
        param_rows[arm] = {
            'param_count': int(sample['param_count']),
            'embed_params': int(sample['embed_params']),
            'head_params': int(sample['head_params']),
            'block_params': int(sample['block_params']),
            'embed_share': _finite(sample['embed_share'], 'embed_share'),
            'block_share': _finite(sample['block_share'], 'block_share'),
            'embedding_side_share': _finite(sample['embedding_side_share'], 'embedding_side_share'),
        }
    return {
        'seeds': list(seeds),
        'df': len(seeds) - 1,
        'checkpoints': list(CHECKPOINTS),
        'early': early,
        'mid': mid,
        'late': late,
        'arms': arms,
        'params': param_rows,
        'holm': holm,
    }


def _numbers(tree: Any, prefix: str = '') -> dict[str, float]:
    found: dict[str, float] = {}
    if type(tree) is dict:
        for key in sorted(tree):
            child = f'{prefix}.{key}' if prefix else str(key)
            found.update(_numbers(tree[key], child))
    elif type(tree) is list:
        for index, item in enumerate(tree):
            found.update(_numbers(item, f'{prefix}[{index}]'))
    elif type(tree) is float or type(tree) is int:
        found[prefix] = float(tree)
    return found


def assert_ratios(claimed: dict[str, Any], recomputed: dict[str, Any]) -> None:
    left = _numbers(claimed)
    right = _numbers(recomputed)
    validation.require(set(left) == set(right), 'summary schema mismatch')
    for key, value in left.items():
        if abs(value - right[key]) > RATIO_TOLERANCE:
            raise validation.ValidationError(f'ratio mismatch at {key}')


def _row_schema(row: object) -> dict[str, Any]:
    validation.require(type(row) is dict, 'row must be a dict')
    for field in ROW_FIELDS:
        validation.require(field in row, f'missing row field {field}')
    validation.require(type(row['seed']) is int, 'seed must be a plain int')
    validation.require(type(row['arm']) is str and row['arm'] in ARMS, 'unknown arm')
    validation.require(type(row['checkpoint']) is int and row['checkpoint'] in CHECKPOINTS, 'unknown checkpoint')
    for field in ROW_FIELDS:
        if field in ('seed', 'arm', 'checkpoint', 'param_count', 'embed_params', 'head_params', 'block_params'):
            continue
        validation.require(type(row[field]) is float or type(row[field]) is int, f'{field} must be numeric')
        _finite(float(row[field]), field)
    return row


def validate_journal(document: object) -> dict[str, Any]:
    validation.require(type(document) is dict, 'journal must be an object')
    for key in ('cohort', 'rows', 'summary'):
        validation.require(key in document, f'missing journal field {key}')
    cohort = document['cohort']
    validation.require(type(cohort) is str and cohort in ('dev', 'held_out'), 'unknown cohort')
    rows = document['rows']
    validation.require(type(rows) is list, 'rows must be a list')
    checked = [_row_schema(row) for row in rows]
    expected = HELDOUT_SEEDS if cohort == 'held_out' else DEV_SEEDS
    got = tuple(sorted({int(row['seed']) for row in checked}))
    validation.require(got == tuple(sorted(expected)), 'journal seeds do not match the cohort')
    recomputed = summarize_rows(checked)
    if cohort == 'held_out':
        validation.require(recomputed['df'] == 7, 'held-out df must be 7')
    assert_ratios(document['summary'], recomputed)
    return document


def _next_batch(tokenizer: Any, docs: Any) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]]:
    batch = []
    while len(batch) < BATCH:
        pieces = bytearray()
        ids: list[int] = []
        while len(ids) < SEQ_LEN + 1:
            pieces.extend(next(docs))
            ids = tokenizer.encode(bytes(pieces))
        ids = ids[:SEQ_LEN + 1]
        inputs = tuple(ids[:-1])
        targets = tuple(ids[1:])
        batch.append((inputs, targets, tuple(1.0 for _ in inputs)))
    return batch


def score_bpb(model: Any, docs: Sequence[bytes]) -> tuple[float, int, float]:
    import mlx.core as mx
    from tmt.runtime.i48_benchmark import forward_batched_logits

    encoded = [model.tokenizer.encode(doc) for doc in docs]
    encoded = [ids for ids in encoded if len(ids) >= 2]
    validation.require(bool(encoded), 'eval documents are empty')
    width = max(len(ids) - 1 for ids in encoded)
    inputs = []
    targets = []
    mask = []
    byte_count = 0
    for ids in encoded:
        room = width - (len(ids) - 1)
        inputs.append(ids[:-1] + [0] * room)
        targets.append(ids[1:] + [0] * room)
        flags = [1.0] * (len(ids) - 1) + [0.0] * room
        mask.append(flags)
        for token in ids[1:]:
            byte_count += len(model.tokenizer.decode(token))
    in_arr = mx.array(inputs, dtype = mx.int32)
    tgt = mx.array(targets, dtype = mx.int32)
    weight = mx.array(mask)
    token_count = int(sum(sum(flags) for flags in mask))
    started = time.perf_counter()
    logits = forward_batched_logits(model, in_arr)
    lse = mx.logsumexp(logits, axis = -1)
    bsz, width = int(in_arr.shape[0]), int(in_arr.shape[1])
    picked = logits[mx.arange(bsz)[:, None], mx.arange(width)[None, :], tgt]
    nll = mx.sum((lse - picked) * weight)
    mx.eval(nll)
    elapsed = max(time.perf_counter() - started, 1e-9)
    bpb = float(nll.item()) / (math.log(2.0) * byte_count)
    return _finite(bpb, 'bpb'), token_count, elapsed


def greedy_rollout(model: Any, prompt: bytes) -> tuple[list[int], bytes]:
    import mlx.core as mx

    ids = model.tokenizer.encode(prompt)
    validation.require(bool(ids), 'empty rollout prompt')
    model.reset()
    logits = None
    for token in ids:
        _, (logits, _) = model.step(mx.array(token), frozen = True)
    generated: list[int] = []
    assert logits is not None
    for _ in range(ROLLOUT_NEW):
        nxt = int(mx.argmax(logits).item())
        if nxt == 256 or nxt < 0 or nxt >= model.aux['vocab']:
            break
        generated.append(nxt)
        _, (logits, _) = model.step(mx.array(nxt), frozen = True)
    model.evaluate()
    text = bytearray()
    for token in generated:
        text.extend(model.tokenizer.decode(token))
    return generated, bytes(text)


def _labels(flat: Sequence[tuple[Any, Any]]) -> list[tuple[str, Any]]:
    labeled = []
    for key, value in flat:
        label = key if type(key) is str else '.'.join(str(part) for part in key)
        labeled.append((label, value))
    return labeled


def audit_embedding_grad(arm: str, seed: int, merges: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """One forward-backward. The tied embedding contributes a single gradient matrix."""

    import mlx.core as mx
    import mlx.utils as util
    from tmt.model.hybrid import build_stack_model
    from tmt.runtime.i48_benchmark import forward_batched_logits

    config = arm_config(arm)
    model = build_stack_model(config, model_seed = seed, merges = list(merges))
    batch = _next_batch(model.tokenizer, iter_train_sentences(seed))
    from tmt.runtime.i48_benchmark import _pad_batch
    in_ids, tgt, weights, _ = _pad_batch(batch)
    bsz, width = int(in_ids.shape[0]), int(in_ids.shape[1])
    params = model.trainable_parameters()

    def loss_fn(current: Any) -> Any:
        model.update(current)
        logits = forward_batched_logits(model, in_ids)
        lse = mx.logsumexp(logits, axis = -1)
        picked = logits[mx.arange(bsz)[:, None], mx.arange(width)[None, :], tgt]
        return mx.sum((lse - picked) * weights) / mx.sum(weights)

    _, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    flat = _labels(util.tree_flatten(grads))
    vocab, dim = model.aux['vocab'], config['dim']
    embed = [value for label, value in flat if label.endswith('encoder.embed.weight')]
    validation.require(len(embed) == 1, f'{arm} produced {len(embed)} embedding gradients')
    full = [value for _, value in flat if tuple(value.shape) == (vocab, dim)]
    return {
        'arm': arm,
        'embed_shape': tuple(embed[0].shape),
        'full_matrices': len(full),
        'param_count': model.count(),
    }


def measure_arm(spec_arm: str, seed: int, merges: Sequence[tuple[int, int]], steps: int | None = None) -> list[dict[str, Any]]:
    import gc
    import mlx.core as mx
    import mlx.utils as util
    from tmt.model.hybrid import build_stack_model, estimate_stack_params
    from tmt.runtime.i48_benchmark import bptt_batch_update

    budget = CHECKPOINTS[-1] if steps is None else steps
    config = arm_config(spec_arm)
    model = build_stack_model(config, model_seed = seed, merges = list(merges))
    counted = model.count()
    estimated = estimate_stack_params(config, vocab = model.aux['vocab'])
    validation.require(counted == estimated, f'{spec_arm} count {counted} != estimate {estimated}')
    flat = util.tree_flatten(model.trainable_parameters())
    embed_hits = [value for key, value in flat if key[-3:] == ('encoder', 'embed', 'weight') or key[-2:] == ('embed', 'weight')]
    # tree_flatten keys are dotted strings or tuples depending on MLX version.
    shapes = []
    embed_arrays = 0
    for key, value in flat:
        label = key if type(key) is str else '.'.join(str(part) for part in key)
        shapes.append((label, tuple(value.shape)))
        if label.endswith('encoder.embed.weight'):
            embed_arrays += 1
            validation.require(tuple(value.shape) == (model.aux['vocab'], config['dim']), 'embed shape drifted')
    validation.require(embed_arrays == 1, f'{spec_arm} embedding weight counted {embed_arrays} times')
    breakdown = model.param_breakdown()
    validation.require(breakdown['total'] == counted, 'param breakdown double-counted the total')
    validation.require(breakdown['embed'] == model.aux['vocab'] * config['dim'], 'embed param count drifted')
    docs = eval_documents(seed, EVAL_DOCS)
    train_docs = iter_train_sentences(seed)
    rows: list[dict[str, Any]] = []
    tokens = 0
    started = time.perf_counter()
    last_loss = 0.0
    targets = set(CHECKPOINTS) if steps is None else {budget}
    for update in range(1, budget + 1):
        batch = _next_batch(model.tokenizer, train_docs)
        last_loss, used = bptt_batch_update(model, batch, grad_clip = GRAD_CLIP)
        tokens += used
        if update not in targets and update != budget:
            continue
        if steps is not None and update != budget:
            continue
        train_elapsed = max(time.perf_counter() - started, 1e-9)
        snapshot = model.snapshot()
        try:
            bpb, scored_tokens, eval_elapsed = score_bpb(model, docs)
            pieces = []
            for prompt in PROMPTS:
                generated, text = greedy_rollout(model, prompt)
                pieces.append(coherence(generated, text))
                model.restore(snapshot)
                model.evaluate()
        finally:
            model.restore(snapshot)
            model.evaluate()
        averaged = {
            name: sum(item[name] for item in pieces) / len(pieces)
            for name in ('distinct1', 'distinct2', 'distinct3', 'rep4', 'balance', 'syntax')
        }
        block = breakdown['trunk']
        head = breakdown['head']
        embed = breakdown['embed']
        rows.append({
            'seed': seed,
            'arm': spec_arm,
            'checkpoint': update if steps is None else update,
            'bpb': bpb,
            'train_tok_s': tokens / train_elapsed,
            'eval_tok_s': scored_tokens / max(eval_elapsed, 1e-9),
            'param_count': counted,
            'embed_params': embed,
            'head_params': head,
            'block_params': block,
            'embed_share': embed / float(counted),
            'block_share': block / float(counted),
            'embedding_side_share': (embed + head) / float(counted),
            'train_loss': _finite(last_loss, 'train_loss'),
            **averaged,
        })
        del snapshot
    del model
    gc.collect()
    mx.clear_cache()
    return rows


def _seed_worker(payload: tuple[int, tuple[tuple[int, int], ...]]) -> list[dict[str, Any]]:
    seed, merges = payload
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_rows = measure_arm(arm, seed, merges)
        rows.extend(arm_rows)
        last = arm_rows[-1]
        print(
            f"[seed={seed} {arm}] bpb0={arm_rows[0]['bpb']:.4f} bpbN={last['bpb']:.4f} "
            f"block_share={last['block_share']:.3f} tok/s={last['train_tok_s']:.1f}",
            flush = True,
        )
    return rows


def _canonicalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    encoded = json.dumps({'rows': rows}, allow_nan = False, sort_keys = True)
    loaded = json.loads(encoded)
    validation.require(type(loaded['rows']) is list, 'canonical rows must be a list')
    return loaded['rows']


def build_document(cohort: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    canonical = _canonicalize_rows(rows)
    summary = summarize_rows(canonical)
    document = {'cohort': cohort, 'rows': canonical, 'summary': summary}
    validate_journal(json.loads(json.dumps(document, allow_nan = False, sort_keys = True)))
    return document


def run_cohort(cohort: str, workers: int) -> dict[str, Any]:
    import concurrent.futures
    import multiprocessing

    verify_seed_cohorts()
    seeds = snapshot_ints(HELDOUT_SEEDS if cohort == 'held_out' else DEV_SEEDS)
    if cohort == 'held_out':
        validation.require(seeds == HELDOUT_SEEDS, 'held-out seed order drifted')
        validation.require(set(seeds).isdisjoint(DEV_SEEDS), 'held-out cohort includes a dev seed')
    else:
        validation.require(set(seeds).isdisjoint(HELDOUT_SEEDS), 'dev cohort includes a held-out seed')
    validation.require(1 <= workers <= 4, 'workers must be in 1..4')
    merges = learn_bpe_merges()
    jobs = [(seed, merges) for seed in seeds]
    rows: list[dict[str, Any]] = []
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            rows.extend(_seed_worker(job))
    else:
        context = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers = workers, mp_context = context) as pool:
            for seed_rows in pool.map(_seed_worker, jobs):
                rows.extend(seed_rows)
    return build_document(cohort, rows)


def _fail(message: str) -> int:
    print(message, file = sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = 'Wave 39 D#41 BPE long-horizon tying')
    parser.add_argument('--mode', choices = ('dev', 'held-out', 'probe'))
    parser.add_argument('--out')
    parser.add_argument('--pinned-lock')
    parser.add_argument('--publish-from-journal')
    parser.add_argument('--workers', type = int)
    parser.add_argument('--steps', type = int, default = 40)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.publish_from_journal is not None:
            if args.out is None:
                raise validation.ValidationError('publish requires --out')
            reject_unsafe_out_path(args.out)
            _components(args.publish_from_journal)
            source = plain_path(args.publish_from_journal)
            document = json.loads(source.read_text(encoding = 'utf-8'))
            validate_journal(document)
            _artifact_dir()
            publish_exclusive(args.out, document)
            return 0
        if args.mode == 'probe':
            merges = learn_bpe_merges()
            rows = measure_arm('untied', DEV_SEEDS[0], merges, steps = args.steps)
            tied = measure_arm('tied_full', DEV_SEEDS[0], merges, steps = args.steps)
            print(json.dumps({'untied': rows[-1], 'tied_full': tied[-1]}, sort_keys = True))
            return 0
        if args.mode is None or args.out is None:
            raise validation.ValidationError('mode and --out are required')
        cohort = 'held_out' if args.mode == 'held-out' else 'dev'
        workers = args.workers if args.workers is not None else (4 if cohort == 'held_out' else 3)
        validation.require(1 <= workers <= 4, 'workers must be in 1..4')
        reject_unsafe_out_path(args.out)
        if cohort == 'held_out':
            if args.pinned_lock is None:
                raise validation.ValidationError('held-out requires --pinned-lock')
            assert_lock_disjoint(args.out, args.pinned_lock)
            _artifact_dir()
            acquire_lock(args.pinned_lock)
        else:
            _artifact_dir()
        document = run_cohort(cohort, workers)
        publish_exclusive(args.out, document)
        return 0
    except validation.ValidationError as exc:
        return _fail(str(exc))
    except json.JSONDecodeError as exc:
        return _fail(f'journal schema invalid: {exc}')
    except OSError as exc:
        return _fail(_errno_name(exc.errno or -1))


if __name__ == '__main__':
    raise SystemExit(main())
