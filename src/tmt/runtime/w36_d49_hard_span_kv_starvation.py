"""Wave 36 hard-span recall, selective Titans ablation, and OOD BPB."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import stat
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

from tmt.model.blocks import TMT0Block
from tmt.model.model import Model
from tmt.model.modern_blocks import GDNCMSBlock, GDNSMTBlock, LEVELS, smt_step
from tmt.model.salience_kv import LOCAL_WINDOW, MAX_SLOTS, MODE_SALIENCE, batched_forward
from tmt.ops.forward import _unit_batched
from tmt.ops.generic import generic_trace_scan_gdn, generic_trace_scan_tmt0
from tmt.runtime import span_starvation as wave25
from tmt.runtime.checkpoint import preserve_seed, seed as seed_all, write_atomic_text
from tmt.runtime.i48_benchmark import generate_prose_doc
from tmt.util.validation import ValidationError, require


DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (735001, 735012, 735023, 735034, 735045, 735056, 735067, 735078)
ARMS = ('tmt0', 'gdn@0.5', 'gdn@1.0', 'gdn@0.5+cms', 'gdn@0.5+smt', 'gdn@0.5+salience_kv')
SALIENCE = ARMS[-1]
TITANS = 'gdn@0.5+smt'
PROTOCOL = replace(wave25.PROTOCOL, max_spread = 0.02)
LOCK_PATH = Path('/var/tmp/tmt-w36-d49-kv-starvation/held_out_w36_d49_kv_starvation.lock')
FROZEN_FILES = (
    'docs/w36-d49-hard-span-kv-starvation-prereg.md',
    'src/tmt/runtime/w36_d49_hard_span_kv_starvation.py',
    'scripts/run_w36_d49_hard_span_kv_starvation.py',
    'test/runtime/test_w36_d49_hard_span_kv_starvation.py',
)
CONTRASTS = (
    ('gdn@1.0', 'tmt0'),
    ('gdn@1.0', 'gdn@0.5'),
    ('gdn@0.5+cms', 'gdn@0.5'),
    (TITANS, 'gdn@0.5'),
    (TITANS, 'gdn@0.5+cms'),
    (SALIENCE, 'gdn@0.5'),
    (SALIENCE, TITANS),
)
PRIMARY_METRICS = ('live', 'titans_gap', 'all_state_gap')


def resolve_pinned_lock(raw: str | os.PathLike[str]) -> Path:
    """Validate the supplied spelling without following symlinks in any prefix."""
    try:
        path = Path(raw)
        require('..' not in path.parts, 'lock path may not contain ..')
        if not path.is_absolute():
            path = Path.cwd() / path
        for prefix in (*reversed(path.parents), path):
            try:
                info = os.lstat(prefix)
            except FileNotFoundError:
                continue
            require(not stat.S_ISLNK(info.st_mode), f'lock path contains symlink: {prefix}')
        require(path.resolve() == LOCK_PATH, f'lock path must be {LOCK_PATH}')
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValidationError(f'cannot validate lock path: {error}') from error
    return LOCK_PATH


def reject_out_path_overlapping_lock(out: str | os.PathLike[str], lock: Path) -> Path:
    """Compare both lexical and symlink-resolved paths, even for missing leaves."""
    def reject(path: Path) -> None:
        require(
            not (path == lock or path in lock.parents or lock in path.parents),
            f'output path overlaps held-out lock: {path}',
        )

    try:
        reject(Path(os.path.abspath(out)))
        if hasattr(os.path, 'ALLOW_MISSING'):
            resolved = Path(os.path.realpath(out, strict = os.path.ALLOW_MISSING))
        else:
            resolved = Path(out).resolve()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValidationError(f'cannot validate output path: {error}') from error
    reject(resolved)
    return resolved


def snapshot_schedule(mode, seeds, cell_pairs):
    require(type(seeds) in (tuple, list), 'seeds must be a plain tuple or list')
    frozen_seeds = tuple(seeds)
    require(mode in ('dev', 'held_out'), 'mode must be dev or held_out')
    require(frozen_seeds and all(type(seed) is int for seed in frozen_seeds), 'seeds must be nonempty integers')
    require(len(set(frozen_seeds)) == len(frozen_seeds), 'duplicate seeds are forbidden')
    if mode == 'held_out':
        require(frozen_seeds == HELDOUT_SEEDS, 'held-out seeds must equal the ordered frozen cohort')
    else:
        require(set(frozen_seeds) <= set(DEV_SEEDS), 'dev seeds must come from the frozen dev cohort')

    require(type(cell_pairs) in (tuple, list), 'cell_pairs must be a plain tuple or list')
    require(cell_pairs, 'cell_pairs must be nonempty')
    pairs = []
    for pair in tuple(cell_pairs):
        require(type(pair) in (tuple, list), 'each cell pair must be a plain tuple or list')
        frozen_pair = tuple(pair)
        require(len(frozen_pair) == 2, 'each cell pair must contain an arm and seed')
        arm, seed = frozen_pair
        require(type(arm) is str and arm in ARMS, 'unknown cell arm')
        require(type(seed) is int and seed in frozen_seeds, 'cell seed must be in the mode cohort')
        pairs.append(frozen_pair)
    frozen_pairs = tuple(pairs)
    require(len(set(frozen_pairs)) == len(frozen_pairs), 'duplicate cell pairs are forbidden')
    if mode == 'held_out':
        require(
            frozen_pairs == schedule(frozen_seeds),
            'held-out cells must equal the complete ordered frozen schedule',
        )
    return frozen_seeds, frozen_pairs


def schedule(seeds: tuple[int, ...]) -> tuple[tuple[str, int], ...]:
    return tuple((arm, seed) for seed in seeds for arm in ARMS)


def _acquire_lock(canonical_lock: Path, payload: dict) -> None:
    try:
        canonical_lock.parent.mkdir(parents = True, exist_ok = True)
        resolve_pinned_lock(canonical_lock)
        fd = os.open(canonical_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise ValidationError(f'single-attempt held-out lock already exists: {canonical_lock}') from error
    except OSError as error:
        raise ValidationError(f'cannot create held-out lock: {error}') from error
    with os.fdopen(fd, 'w', encoding = 'utf-8') as file:
        file.write(json.dumps(payload, allow_nan = False, sort_keys = True) + '\n')
        file.flush()
        os.fsync(file.fileno())


def _require_new_output(out: Path) -> None:
    require(not os.path.lexists(out), f'output already exists: {out}')


def write_result(out: Path, result: dict) -> None:
    content = json.dumps(result, allow_nan = False, sort_keys = True, indent = 2) + '\n'
    _require_new_output(out)
    out.parent.mkdir(parents = True, exist_ok = True)
    write_atomic_text(out, content)


def frozen_digests(root: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for name in FROZEN_FILES
    }


def model_config(arm: str, dim: int) -> dict:
    variant = wave25.VARIANTS['gdn@0.5' if arm == SALIENCE else arm]
    config = wave25.model_config(variant, dim, PROTOCOL)
    if arm == SALIENCE:
        config.update(
            layers = 2, block_stack = ('gdn', 'salience_kv'), swa_heads = 2,
            swa_head_dim = 8, swa_window = LOCAL_WINDOW, kv_slots = MAX_SLOTS,
            kv_mode = MODE_SALIENCE,
        )
    return config


def build_model(arm: str, dim: int, seed: int) -> Model:
    with preserve_seed():
        seed_all(seed)
        return Model(model_config(arm, dim))


def match_models() -> dict[str, tuple[int, int]]:
    def count(arm, dim):
        return build_model(arm, dim, DEV_SEEDS[0]).count()

    target = count('gdn@1.0', PROTOCOL.anchor_dim)
    matched = {}
    for arm in ARMS:
        low, high = 8, 128
        while low < high:
            mid = (low + high) // 2
            if count(arm, mid) < target:
                low = mid + 1
            else:
                high = mid
        candidates = [(dim, count(arm, dim)) for dim in sorted({max(8, low - 1), low})]
        matched[arm] = min(candidates, key = lambda entry: abs(entry[1] - target))
    spread = wave25.parameter_spread(matched)
    require(spread <= PROTOCOL.max_spread, f'parameter spread exceeds 2.0%: {matched}')
    return matched


def _cms_read(block: GDNCMSBlock, hidden: mx.array) -> mx.array:
    decay = mx.sigmoid(block.cms_decay_logit)
    beta = mx.sigmoid(block.cms_beta(hidden))
    dim = hidden.shape[-1]
    prior = mx.zeros_like(hidden)
    reads = {}
    for index in reversed(range(len(LEVELS))):
        name = LEVELS[index]
        retention = decay[index:index + 1]
        writes = (1.0 - retention) * (beta[..., index:index + 1] * (hidden - mx.stop_gradient(prior)))
        states = generic_trace_scan_tmt0(writes, mx.broadcast_to(retention, (dim,)))
        prior = prior + mx.concatenate((mx.zeros_like(states[:, :1]), states[:, :-1]), axis = 1)
        reads[name] = getattr(block, f'cms_down_{name}')(block.silu(getattr(block, f'cms_up_{name}')(states)))
    return reads['fast'] + reads['medium'] + reads['slow']


_batched_smt = mx.vmap(smt_step, in_axes = (0, 0, 0, 0, 0, 0, None, None))


def _titans_reads(block: GDNSMTBlock, hidden: mx.array, reset_last: bool) -> mx.array:
    if reset_last:
        hidden = hidden[:, -1:]
    keys = _unit_batched(block.smt_k(hidden))
    queries = _unit_batched(block.smt_q(hidden))
    values = block.smt_v(hidden)
    gates = block.smt_gate(hidden)
    limit = mx.array(block._smt_limit, dtype = hidden.dtype)
    memory = momentum = mx.zeros((hidden.shape[0], *block.titans_M.shape), dtype = hidden.dtype)
    reads = []
    for index in range(hidden.shape[1]):
        memory, momentum, read, _ = _batched_smt(
            memory, momentum, keys[:, index], queries[:, index], values[:, index],
            gates[:, index], block.smt_scale, limit,
        )
        reads.append(read)
    return block.smt_out(mx.stack(reads, axis = 1))


def forward(model: Model, tokens: mx.array, *, query_only = False, reset_titans = False):
    """Batched Wave 25 recurrence with an optional Wave 29 KV block after GDN."""
    require(not reset_titans or query_only, 'reset_titans requires query-only readout')
    enc = model.encoder.embed(tokens)
    first = model.blocks[0]
    if isinstance(first, TMT0Block):
        states = generic_trace_scan_tmt0(enc, mx.sigmoid(first.decay))
        if query_only:
            enc, states = enc[:, -1:], states[:, -1:]
        local = first.silu(first.weights(first.norm(states)))
        return model.decoder.decode(enc + local), local, mx.zeros_like(local)

    batch, length, _ = enc.shape
    heads, rank, _ = first.memory.shape
    hidden = first.norm(enc)
    shape = (batch, length, heads, rank)
    reads = generic_trace_scan_gdn(
        first.v_proj(hidden).reshape(shape), mx.sigmoid(first.decay_logit),
        key = _unit_batched(first.k_proj(hidden).reshape(shape)),
        query = _unit_batched(first.q_proj(hidden).reshape(shape)),
        beta = mx.sigmoid(first.beta_proj(hidden)),
    )
    last_only = query_only and len(model.blocks) == 1
    if last_only:
        reads, enc = reads[:, -1:], enc[:, -1:]
    local = first._mix * first.out_proj(reads)
    titans = mx.zeros_like(local)
    prediction = enc + local
    if isinstance(first, GDNSMTBlock):
        titans = _titans_reads(first, hidden, reset_titans)
        if last_only:
            titans = titans[:, -1:]
        prediction = prediction + titans
    elif isinstance(first, GDNCMSBlock):
        cms = _cms_read(first, hidden)
        prediction = prediction + (cms[:, -1:] if last_only else cms)
    prediction = prediction + first.silu(first.ffn(first.ffn_norm(prediction)))
    if len(model.blocks) == 2:
        prediction = batched_forward(model.blocks[1], prediction)
    if query_only:
        prediction, local, titans = (value[:, -1:] for value in (prediction, local, titans))
    return model.decoder.decode(prediction), local, titans


def evaluate(model: Model, arm: str, seed: int) -> dict:
    def recall(logits, expected):
        return float(mx.mean(mx.argmax(logits[:, -1], axis = -1) == expected).item())

    spans = {}
    for span in PROTOCOL.task.spans:
        rng = random.Random(f'{seed}:eval:{span}')
        tokens, answers, stale = wave25.make_batch(rng, PROTOCOL.task, [span] * PROTOCOL.eval_episodes)
        logits, local, titans = forward(model, tokens, query_only = True)
        live = recall(logits, answers)
        reset_all = recall(forward(model, tokens[:, -1:], query_only = True)[0], answers)
        reset_titans = live
        if arm == TITANS:
            reset_titans = recall(forward(model, tokens, query_only = True, reset_titans = True)[0], answers)
        spans[str(span)] = {
            'live': live, 'reset_titans': reset_titans, 'titans_gap': live - reset_titans,
            'reset_all': reset_all, 'all_state_gap': live - reset_all,
            'stale_rate': recall(logits, stale),
            'local_norm': mx.mean(mx.linalg.norm(local, axis = -1)).item(),
            'titans_norm': mx.mean(mx.linalg.norm(titans, axis = -1)).item(),
        }
    return spans


def ood_bpb(model: Model, seed: int, split: str) -> dict:
    rng = random.Random(f'{seed}:w36:{split}')
    nll = 0.0
    targets = 0
    for _ in range(8):
        document = generate_prose_doc(rng, split, sentences = 6)
        tokens = mx.array(list(document), dtype = mx.int32)
        logits, _, _ = forward(model, tokens[None, :-1])
        nll += mx.sum(nn.losses.cross_entropy(logits[0], tokens[1:])).item()
        targets += len(document) - 1
    return {'bpb': nll / (math.log(2.0) * targets), 'scored_bytes': targets}


def run_cell(arm: str, seed: int, model_spec: tuple[int, int]) -> dict:
    dim, expected_params = model_spec
    model = build_model(arm, dim, seed)
    require(model.count() == expected_params, f'parameter count drift: {arm}')
    hp = PROTOCOL
    optimizer = opt.AdamW(learning_rate = wave25.learning_rate(hp), weight_decay = 0.01)

    def objective(tokens, answers):
        logits = forward(model, tokens, query_only = True)[0][:, -1]
        return mx.mean(nn.losses.cross_entropy(logits, answers))

    value_and_grad = nn.value_and_grad(model, objective)
    rng = random.Random(f'{seed}:train')
    for index in range(hp.steps):
        spans = [rng.choice(hp.task.spans) for _ in range(hp.batch)]
        tokens, answers, _ = wave25.make_batch(rng, hp.task, spans)
        loss, grads = value_and_grad(tokens, answers)
        grads, grad_norm = opt.clip_grad_norm(grads, hp.clip)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss, grad_norm)
        require(math.isfinite(loss.item()) and math.isfinite(grad_norm.item()), f'non-finite update at step {index + 1}')
        if (index + 1) % 100 == 0:
            print(f'{arm} seed {seed} step {index + 1}/{hp.steps}, loss {loss.item():.3f}', flush = True)

    return {
        'arm': arm, 'seed': seed, 'dim': dim, 'params': expected_params,
        'train_tokens': hp.steps * hp.batch * hp.task.length,
        'spans': evaluate(model, arm, seed),
        'prose': ood_bpb(model, seed, 'eval'),
        'ood': ood_bpb(model, seed, 'shift'),
    }


def _run_schedule(seeds, cell_pairs, workers, model_specs) -> list[dict]:
    require(all(seed in seeds for _, seed in cell_pairs), 'scheduled seed is outside the snapshot')
    jobs = [(arm, seed, model_specs[arm]) for arm, seed in cell_pairs]
    if workers == 1:
        return [run_cell(*job) for job in jobs]
    with ProcessPoolExecutor(max_workers = workers, mp_context = multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(run_cell, *job) for job in jobs]
        return [future.result() for future in futures]


def summarize(rows: list[dict], seeds: tuple[int, ...]) -> dict:
    start = {arm: {} for arm in ARMS}
    for row in rows:
        start[row['arm']][row['seed']] = {
            **{f'live_{span}': data['live'] for span, data in row['spans'].items()},
            **{
                metric: sum(data[metric] for data in row['spans'].values()) / len(row['spans'])
                for metric in next(iter(row['spans'].values()))
            },
            'prose_bpb': row['prose']['bpb'], 'ood_bpb': row['ood']['bpb'],
        }
    descriptives = {
        arm: {
            metric: dict(zip(('mean', 'sd'), wave25.mean_sd([metrics[metric] for metrics in data.values()])))
            for metric in next(iter(data.values()))
        }
        for arm, data in start.items() if data
    }
    tests = {}
    if all(set(data) == set(seeds) for data in start.values()) and len(seeds) >= 2:
        for metric in PRIMARY_METRICS:
            if metric == 'titans_gap':
                diffs = {f'{TITANS} live vs reset': [start[TITANS][seed][metric] for seed in seeds]}
            else:
                diffs = {
                    f'{a} vs {b}': [start[a][seed][metric] - start[b][seed][metric] for seed in seeds]
                    for a, b in CONTRASTS
                }
            family = wave25.holm(diffs)
            for name, result in family.items():
                result['df'] = len(seeds) - 1
                result['diffs'] = diffs[name]
                # Strict JSON has no infinity. A constant nonzero difference has zero SE.
                if not math.isfinite(result['t']):
                    result['t'] = '+inf' if result['t'] > 0 else '-inf'
            tests[metric] = family
    return {'arms': descriptives, 'paired': tests}


def run(
    mode: str, seeds, cell_pairs, out_path, lock_path = LOCK_PATH, *,
    workers: int = 4, freeze_sha: str | None = None,
) -> dict:
    frozen_seeds, frozen_pairs = snapshot_schedule(mode, seeds, cell_pairs)
    canonical_lock = resolve_pinned_lock(lock_path)
    out = reject_out_path_overlapping_lock(out_path, canonical_lock)
    _require_new_output(Path(os.path.abspath(out_path)))
    _require_new_output(out)
    require(type(workers) is int and 1 <= workers <= 4, 'workers must be an integer from 1 to 4')
    if mode == 'held_out':
        require(workers == 4, 'held-out mode requires four workers')
        require(type(freeze_sha) is str and re.fullmatch(r'[0-9a-f]{40}', freeze_sha), 'held-out mode requires a freeze SHA')

    specs = match_models()
    payload = {
        'mode': mode, 'seeds': frozen_seeds, 'cells': frozen_pairs,
        'workers': workers, 'freeze_sha': freeze_sha, 'protocol': asdict(PROTOCOL),
        'models': specs, 'parameter_spread': wave25.parameter_spread(specs),
    }
    if mode == 'held_out':
        payload['frozen_sha256_lf'] = frozen_digests(Path(__file__).resolve().parents[3])
        _acquire_lock(canonical_lock, {**payload, 'pid': os.getpid(), 'output': str(out)})

    rows = _run_schedule(frozen_seeds, frozen_pairs, workers, specs)
    result = {**payload, 'rows': rows, 'summary': summarize(rows, frozen_seeds)}
    reject_out_path_overlapping_lock(out, canonical_lock)
    write_result(out, result)
    return result
