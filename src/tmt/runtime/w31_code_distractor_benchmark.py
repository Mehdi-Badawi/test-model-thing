"""Wave 31 synthetic function-definition recall on Host R."""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import math
import multiprocessing
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import log_sigmoid, salience_selection
from tmt.model.salience_kv_v2 import OverwriteKVSWABlock, overwrite_selection
from tmt.model.w31_salience_sparse import (
    SparseOverwriteKVSWABlock,
    address_margin_loss,
    sparse_selection,
    write_budget_loss,
)
from tmt.runtime import w30_kv_overload_benchmark as w30
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    FILLER_WORDS,
    _clip_grads,
    holm_bonferroni,
    paired_t_summary,
)

DEV_SEEDS = (11, 22, 33)
HELDOUT_SEEDS = (28601, 28612, 28623, 28634, 28645, 28656, 28667, 28678)
RATIOS = (0.0, 0.15, 0.40)
SPANS = (48, 80, 128)
CELLS = ('K8', 'K16', 'revised', 'unrevised')
ARMS = ('dense_swa', 'salience_kv', 'salience_kv_overwrite', 'salience_kv_sparse_overwrite')
METRICS = ('K8', 'K16', 'revised', 'obsolete', 'unrevised')
PARENT_ARMS = dict(zip(ARMS, (w30.DENSE_ARM, w30.SALIENCE_ARM, w30.OVERWRITE_ARM, w30.OVERWRITE_ARM)))
HELDOUT_LOCK = Path('/var/tmp/tmt-w31-d52-code-distractors-21b79393.lock')


@dataclass(frozen=True)
class Hyperparams:
    updates: int = 1200
    batch_mult: int = 6
    lr: float = 0.008
    per_cell: int = 64
    gate_weight: float = 0.25
    address_weight: float = 0.25


@dataclass(frozen=True)
class Episode:
    text: bytes
    code: tuple[bool, ...]
    definitions: tuple[tuple[int, int], ...]
    queries: tuple[int, ...]
    answers: tuple[int, ...]
    value: int
    old_value: int = -1
    obsolete: int = -1


def distractor(rng, length, ratio):
    """Use Wave 30's per-piece code probability and retain byte provenance."""
    pieces, marks = [], []
    while len(marks) < length:
        use_code = rng.random() < ratio
        source = w30.CODE_SNIPPETS if use_code else FILLER_WORDS
        piece = rng.choice(source)
        if pieces:
            piece = ' ' + piece
        piece = piece[:length - len(marks)]
        pieces.append(piece)
        marks.extend([use_code] * len(piece))
    return ''.join(pieces).encode('ascii'), marks


def episode(rng, noise, span, cell, ratio, *, answer=None, query_count=1):
    """Encode each `def A():return 1\n` as `~A1\n`, retaining its key and value."""
    k = {'K4': 4, 'K16': 16}.get(cell, 8)
    keys = rng.sample(w30.SYMBOLS, k)
    revised = rng.sample(keys, 4) if cell in ('revised', 'unrevised') else []
    query_pool = revised if cell == 'revised' else [key for key in keys if key not in revised]
    query = rng.choice(query_pool)
    original = {key: rng.choice(ANSWER_CHARS) for key in keys}
    latest = {**original, **{
        key: rng.choice([value for value in ANSWER_CHARS if value != original[key]]) for key in revised
    }}
    if answer is not None:
        latest[query] = answer
        if query not in revised:
            original[query] = answer
        elif original[query] == answer:
            original[query] = rng.choice([value for value in ANSWER_CHARS if value != answer])
    gap = rng.randint(8, min(24, span - 19)) if revised else 0
    before_query = revised if cell == 'revised' else keys
    after_max = (span - 3 - (gap + 4 * len(revised) if cell == 'unrevised' else 0)) // 4
    after = rng.randint(0, min(len(before_query) - 1, after_max))
    others = [key for key in before_query if key != query]
    rng.shuffle(others)
    ordered = others[:len(others) - after] + [query] + others[len(others) - after:]
    initial = rng.sample(keys, k) if cell == 'revised' else ordered
    redefs = ordered if cell == 'revised' else revised

    text = bytearray()
    marks, definitions, positions = [], [], {}

    def emit(data, provenance=None):
        text.extend(data)
        marks.extend([False] * len(data) if provenance is None else provenance)

    def define(key, value):
        pos = len(text) + 2
        definitions.append((pos, ord(key)))
        positions[key] = pos
        emit(f'~{key}{value}\n'.encode('ascii'))

    for key in initial:
        define(key, original[key])
    old = positions[query] if cell == 'revised' else -1
    emit(*distractor(noise, gap, ratio))
    for key in redefs:
        define(key, latest[key])
    value = positions[query]
    padding = value + span - len(text) - 1
    emit(*distractor(noise, padding, ratio))
    queries, answers = [], []
    rest = [key for key in keys if key != query]
    rng.shuffle(rest)
    for key in [query, *rest[:query_count - 1]]:
        emit(f'?{key}'.encode('ascii'))
        queries.append(len(text) - 1)
        answers.append(ANSWER_CHARS.index(latest[key]))
    obsolete = ANSWER_CHARS.index(original[query]) if old >= 0 else -1
    return Episode(bytes(text), tuple(marks), tuple(definitions), tuple(queries), tuple(answers), value, old, obsolete)


def arm_configs(hp):
    parent_hp = w30.Hyperparams(updates=hp.updates, lr=hp.lr)
    configs = w30.build_arm_configs(parent_hp, tuple(dict.fromkeys(PARENT_ARMS.values())))
    result = {arm: dict(configs[parent]) for arm, parent in PARENT_ARMS.items()}
    sparse = result[ARMS[-1]]
    sparse['block_stack'] = (*sparse['block_stack'][:-1], 'salience_kv_sparse_ow')
    return result


def causal_states(enc, decay):
    """Inclusive prefix scan of s[t] = enc[t] + decay * s[t-1]."""
    states = enc
    offset = 1
    while offset < enc.shape[1]:
        tail = states[:, offset:] + decay * states[:, :-offset]
        states = mx.concatenate((states[:, :offset], tail), axis=1)
        decay = decay * decay
        offset *= 2
    return states


def bank_state(block, score, previous):
    stopped = mx.stop_gradient(score)
    if isinstance(block, OverwriteKVSWABlock):
        address = mx.stop_gradient(block.address(previous))
        if isinstance(block, SparseOverwriteKVSWABlock):
            return sparse_selection(stopped, address, block.window, block.slots, block.threshold)
        return overwrite_selection(stopped, address, block.window, block.slots, block.threshold)[:2]
    return salience_selection(stopped, block.window, block.slots)


def forward(model, tokens, queries, *, capture=False):
    """Compute logits only at requested positions of the final causal SWA layer."""
    enc = model.encoder.embed(tokens)
    x = enc
    for trunk in model.blocks[:-1]:
        states = causal_states(enc, mx.sigmoid(trunk.decay))
        x = x + trunk.silu(trunk.weights(trunk.norm(states)))

    block = model.blocks[-1]
    batch, length, _ = x.shape
    heads, width = block.num_heads, block.head_dim
    rows = mx.arange(batch)[:, None]
    normed = block.norm(x)
    previous = mx.concatenate([mx.zeros_like(normed[:, :1]), normed[:, :-1]], axis=1)
    q = block.q_proj(normed[rows, queries]).reshape(batch, -1, 1, heads, width)
    k = (block.k_proj(normed) + block.k_prev_proj(previous)).reshape(batch, length, heads, width)
    v = block.v_proj(normed).reshape(batch, length, heads, width)

    dense = not hasattr(block, 'slots')
    window = block.window_size if dense else block.window
    lags = mx.arange(window)
    local = queries[..., None] - lags
    local_valid = local >= 0
    bias = block.rel_bias[:, ::-1] if dense else block.rel_bias
    extra = mx.transpose(bias)
    index = mx.maximum(local, 0)
    valid = local_valid
    info = {}
    if not dense:
        score = block.salience(normed, previous)
        bank, filled = bank_state(block, score, previous)
        selected, selected_valid = bank[rows, queries], filled[rows, queries]
        gate = score[rows[:, :, None], selected]
        bank_bias = block.mem_bias + log_sigmoid(gate)[..., None]
        extra = mx.concatenate((mx.broadcast_to(extra, (*queries.shape, window, heads)), bank_bias), axis=2)
        index = mx.concatenate((index, selected), axis=-1)
        valid = mx.concatenate((valid, selected_valid), axis=-1)
        if capture:
            info = {'score': score, 'index': bank, 'valid': filled}
        if isinstance(block, SparseOverwriteKVSWABlock):
            info.update(score=score, address=block.address(previous))

    keys, values = k[rows[:, :, None], index], v[rows[:, :, None], index]
    weights = mx.softmax(mx.where(valid[..., None], (q * keys).sum(-1) * width**-0.5 + extra, -1e9), axis=2)
    context = (weights[..., None] * values).sum(2).reshape(batch, -1, heads * width)
    pred = x[rows, queries] + block.out_proj(context)
    return model.decoder.decode(pred + block.silu(block.ffn(block.ffn_norm(pred)))), info


def episode_arrays(episodes, *, labels=False):
    size = max(len(ep.text) for ep in episodes)
    tokens = mx.array([list(ep.text) + [0] * (size - len(ep.text)) for ep in episodes])
    queries = mx.array([ep.queries for ep in episodes])
    answers = mx.array([ep.answers for ep in episodes])
    if not labels:
        return tokens, queries, answers
    width = max(len(ep.definitions) for ep in episodes)
    positions, symbols, masks = [], [], []
    for ep in episodes:
        pos, key = zip(*ep.definitions)
        pad = width - len(pos)
        positions.append((*pos, *([0] * pad)))
        symbols.append((*key, *([-1] * pad)))
        keep = set(pos)
        masks.append([i in keep for i in range(size)])
    return tokens, queries, answers, mx.array(positions), mx.array(symbols), mx.array(masks)


def train_update(model, episodes, hp):
    sparse = isinstance(model.blocks[-1], SparseOverwriteKVSWABlock)
    data = episode_arrays(episodes, labels=sparse)
    tokens, queries, answers = data[:3]
    actual = mx.array(ANSWER_TOKENS)[answers]
    params = model.trainable_parameters()

    def loss_fn(current):
        model.update(current)
        logits, info = forward(model, tokens, queries)
        picked = mx.take_along_axis(logits, actual[..., None], axis=-1)[..., 0]
        loss = mx.mean(mx.logsumexp(logits, axis=-1) - picked)
        if sparse:
            pos, symbols, is_def = data[3:]
            addr = info['address'][mx.arange(len(episodes))[:, None], pos]
            loss = loss + hp.gate_weight * write_budget_loss(info['score'], is_def, tokens != 0)
            loss = loss + hp.address_weight * address_margin_loss(addr, symbols)
        return loss

    loss, grad = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError('non-finite training loss')
    model.optimizer.apply(model, _clip_grads(grad, 2.0))
    return value


def train_batches(seed, hp):
    rng = random.Random(seed * 100003 + 1)
    noise = random.Random(seed * 100003 + 2)
    for step in range(hp.updates):
        progress = min(step / max(hp.updates * 0.4, 1), 1.0)
        maximum = 32 + round(96 * progress)
        if progress < 0.25:
            pool = ('K4', 'K8')
        elif progress < 0.5:
            pool = ('K8', 'revised')
        else:
            pool = CELLS
        yield [
            episode(rng, noise, rng.randint(32, maximum), rng.choice(pool),
                    RATIOS[(step * hp.batch_mult + i) % len(RATIOS)], query_count=4)
            for i in range(hp.batch_mult)
        ]


def probe_cell(model, episodes):
    tokens, queries, answers = episode_arrays(episodes)
    logits, info = forward(model, tokens, queries, capture=True)
    pred = mx.argmax(logits[..., mx.array(ANSWER_TOKENS)], axis=-1)[:, 0]
    out = {'recall': float(mx.mean(pred == answers[:, 0]).item())}
    if episodes[0].obsolete >= 0:
        out['obsolete'] = float(mx.mean(pred == mx.array([ep.obsolete for ep in episodes])).item())
    if 'index' in info:
        rows = mx.arange(len(episodes))
        index, valid, score = info['index'], info['valid'], info['score']
        code = mx.array([list(ep.code) + [False] * (tokens.shape[1] - len(ep.code)) for ep in episodes])
        query = queries[:, 0]
        at, filled = index[rows, query], valid[rows, query]
        value = mx.array([ep.value for ep in episodes])
        hit = mx.any(filled & (at == value[:, None]), axis=-1)
        out['bank_hit'] = float(mx.mean(hit).item())
        if episodes[0].old_value >= 0:
            old = mx.array([ep.old_value for ep in episodes])
            old_hit = mx.any(filled & (at == old[:, None]), axis=-1)
            out['old_hit'] = float(mx.mean(old_hit).item())
            out['latest_without_old'] = float(mx.mean(hit & ~old_hit).item())
        out['bank_code'] = int((filled & code[rows[:, None], at]).sum().item())
        out['bank_slots_used'] = int(filled.sum().item())

        window = model.blocks[-1].window
        offers = mx.arange(tokens.shape[1] - window)
        eligible = offers[None, :] + window <= query[:, None]
        code_offers = eligible & code[:, :offers.size]
        definition_positions = [{pos for pos, _ in ep.definitions} for ep in episodes]
        definitions = mx.array([[i in positions for i in range(tokens.shape[1])] for positions in definition_positions])
        writes = mx.any(valid[:, window:] & (index[:, window:] == offers[None, :, None]), axis=-1)
        before, after = index[:, window - 1:-1], index[:, window:]
        stayed = mx.any((before[..., None] == after[:, :, None, :]) & valid[:, window:, None, :], axis=-1)
        lost_value = valid[:, window - 1:-1] & definitions[rows[:, None, None], before] & ~stayed
        out['code_offers'] = int(code_offers.sum().item())
        out['code_writes'] = int((writes & code_offers).sum().item())
        out['code_displaced_defs'] = int((lost_value & code_offers[..., None]).sum().item())
        out['code_gate_positive'] = int(((score[:, :offers.size] >= 0) & code_offers).sum().item())
        out['code_gate_mass'] = float(mx.where(code_offers, mx.sigmoid(score[:, :offers.size]), 0.0).sum().item())
        out['writes'] = int((writes & eligible).sum().item())
        out['offers'] = int(eligible.sum().item())
        definition_offers = definitions[:, :offers.size] & eligible
        out['definition_offers'] = int(definition_offers.sum().item())
        out['definition_writes'] = int((writes & definition_offers).sum().item())
    return out


def run_job(job):
    seed, arm, config, hp = job
    start = time.monotonic()
    model = build_stack_model(config, model_seed=seed)
    count = model.count()
    token_count = 0
    for batch in train_batches(seed, hp):
        loss = train_update(model, batch, hp)
        token_count += sum(len(item.text) for item in batch)
    finite = [mx.all(mx.isfinite(value)) for _, value in tree_flatten(model.trainable_parameters())]
    if not mx.all(mx.stack(finite)).item():
        raise FloatingPointError(f'non-finite trained parameters for {arm} seed {seed}')
    training_sec = time.monotonic() - start
    cells = {}
    for ratio in RATIOS:
        by_cell = {}
        for cell_id, cell in enumerate(CELLS):
            by_span = {}
            for span in SPANS:
                rng_seed = seed * 100003 + 1000 * cell_id + span
                rng, noise = random.Random(rng_seed), random.Random(rng_seed + 10000)
                probes = [
                    episode(rng, noise, span, cell, ratio, answer=ANSWER_CHARS[i % 4])
                    for i in range(hp.per_cell)
                ]
                by_span[str(span)] = probe_cell(model, probes)
            by_cell[cell] = by_span
        cells[str(ratio)] = by_cell
    return dict(seed=seed, arm=arm, params=count, train_tokens=token_count, loss=loss,
                train_sec=training_sec, seconds=time.monotonic() - start, cells=cells)


def metrics(row, ratio):
    cells = row['cells'][str(ratio)]
    results = {name: statistics.mean(x['recall'] for x in spans.values()) for name, spans in cells.items()}
    results['obsolete'] = statistics.mean(x['obsolete'] for x in cells['revised'].values())
    return results


def paired_contrast(av, bv, a, b, ratio):
    summary = paired_t_summary(av, bv)
    summary['greater'] = summary.pop('wins')
    summary['less'] = summary.pop('losses')
    return dict(summary, arm_a=a, arm_b=b, ratio=ratio)


def contrasts(rows, seeds, arms):
    by_job = {(row['arm'], row['seed']): row for row in rows}
    pairs = tuple(itertools.combinations((arm for arm in ARMS if arm in arms), 2))
    result = {}
    for metric in METRICS:
        family = []
        for ratio in RATIOS:
            for b, a in pairs:
                av = [metrics(by_job[a, seed], ratio)[metric] for seed in seeds]
                bv = [metrics(by_job[b, seed], ratio)[metric] for seed in seeds]
                family.append(paired_contrast(av, bv, a, b, ratio))
        result[metric] = holm_bonferroni(family)
    return result


def load_contrasts(rows, seeds, arms):
    """Compare each bank baseline's response to code load with the sparse bank."""
    sparse = ARMS[-1]
    if sparse not in arms:
        return {}
    by_job = {(row['arm'], row['seed']): row for row in rows}
    result = {}
    for metric in METRICS:
        family = []
        for ratio in RATIOS[1:]:
            for baseline in (arm for arm in ARMS[1:-1] if arm in arms):
                def effects(arm):
                    return [metrics(by_job[arm, seed], ratio)[metric] -
                            metrics(by_job[arm, seed], 0.0)[metric] for seed in seeds]

                family.append(paired_contrast(effects(sparse), effects(baseline), sparse, baseline, ratio))
        result[metric] = holm_bonferroni(family)
    return result


def acquire_heldout_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_output(path) as handle:
        json.dump({'pid': os.getpid(), 'seeds': HELDOUT_SEEDS, 'started_unix': time.time()}, handle)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def exclusive_output(path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    return os.fdopen(fd, 'w', encoding='utf-8', newline='\n')


def save_output(handle, payload):
    handle.seek(0)
    json.dump(payload, handle, indent=2, allow_nan=False)
    handle.write('\n')
    handle.truncate()
    handle.flush()


def run_benchmark(mode, out, workers, *, hp=Hyperparams(), seeds=None, arms=ARMS):
    if mode not in ('dev', 'held_out'):
        raise ValueError(f'unknown mode {mode}')
    allowed = DEV_SEEDS if mode == 'dev' else HELDOUT_SEEDS
    seeds = allowed if seeds is None else tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(allowed):
        raise ValueError(f'{mode} seeds must be unique and drawn from {allowed}')
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError(f'arms must be unique and drawn from {ARMS}')
    if not 1 <= workers <= 4:
        raise ValueError('workers must be between 1 and 4')
    if min(hp.updates, hp.batch_mult, hp.per_cell) < 1 or hp.per_cell % 4:
        raise ValueError('positive updates, batch size and per-cell count required, with per-cell divisible by four')
    if mode == 'held_out' and (seeds != HELDOUT_SEEDS or arms != ARMS or hp != Hyperparams() or workers != 4):
        raise ValueError('held-out execution requires the exact frozen configuration and four workers')

    out = Path(out)
    if mode == 'held_out' and out.resolve() == HELDOUT_LOCK.resolve():
        raise ValueError('held-out output and lock must have distinct paths')
    out.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_output(out) as handle:
        if mode == 'held_out':
            try:
                acquire_heldout_lock(HELDOUT_LOCK)
            except FileExistsError:
                out.unlink()
                raise
        start = time.monotonic()
        configs = arm_configs(hp)
        # Schedule sequential bank replays first so they do not leave a long idle tail.
        jobs = [
            (seed, arm, configs[arm], hp)
            for group in (ARMS[2:], ARMS[:2])
            for seed in seeds
            for arm in group
            if arm in arms
        ]
        rows = []
        payload = dict(mode=mode, seeds=seeds, arms=arms, workers=workers, hp=asdict(hp),
                       niceness=os.nice(0), status='running', rows=rows)
        save_output(handle, payload)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
        ) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                rows.append(row)
                save_output(handle, payload)
                print(
                    f"{row['seed']} {row['arm']} {row['seconds']:.1f}s "
                    f"train={row['train_sec']:.1f}s "
                    + ' '.join(f'{r}: {metrics(row, r)}' for r in RATIOS),
                    flush=True,
                )
        counts = {row['params'] for row in rows}
        spread = (max(counts) - min(counts)) / min(counts)
        if spread > 0.02:
            raise ValueError(f'actual parameter spread exceeds 2%: {spread}')
        for seed in seeds:
            if len({row['train_tokens'] for row in rows if row['seed'] == seed}) != 1:
                raise ValueError(f'training token budgets differ for seed {seed}')
        payload.update(status='complete', wall_sec=time.monotonic() - start, param_spread=spread,
                       rows=sorted(rows, key=lambda row: (row['seed'], arms.index(row['arm']))),
                       contrasts=contrasts(rows, seeds, arms) if len(seeds) >= 2 else {},
                       load_contrasts=load_contrasts(rows, seeds, arms) if len(seeds) >= 2 else {})
        save_output(handle, payload)
    return payload
