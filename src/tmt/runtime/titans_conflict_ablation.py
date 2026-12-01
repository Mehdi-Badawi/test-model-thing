"""Eight-night, paired factorial ablation of Titans conflict detection and erasure."""

from dataclasses import dataclass
from math import log
import random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_map

from tmt.model.blocks import _titans_bound, _titans_read
from tmt.runtime import consolidation, episodic, three_tier_benchmark as bench
from tmt.runtime import titans_multisession as multisession
from tmt.runtime.titans_episodic_benchmark import batch, episodes
from tmt.runtime.titans_pretraining import pretrain
from tmt.util.validation import require


DEV = (11, 22, 33)
HELD_OUT = (44, 55, 66, 77, 88)
NIGHTS = 8
ARMS = {
    'scoped_kl': (False, False),
    'mask_only': (False, True),
    'erase_and_mask': (True, True),
    'erase_only': (True, False),
}
MASK_MASS = 0.10
TRACE_FIELDS = ('M', 'S')
THRESHOLDS = (0.0, 0.10, 0.25, 0.50, 1.0)
BETAS = (0.25, 0.5, 1.0)


def _read_logits(model, fields, key):
    read = _titans_read(fields['M'], key)
    return read @ model.decoder.decode.weight.T


def diagnose_teacher(model, seed: int) -> dict:
    """Compare quiet, noisy, memory-only and no-memory predictions at fixed weights."""
    result = {}
    values = mx.array(bench.VALUES)
    for span in (0, bench.DISTRACTORS):
        records = batch(list(episodes(seed + 70_000, 'development', 512, span)))
        initial = episodic.initial_state(model, records.context.shape[0])
        _, state = episodic.rollout(model, records.context, initial)
        read = episodic.query_arms(model, records.query, state)
        block = model.blocks[0]
        entity = model.encoder(records.query[:, -1])
        key = block._unit(block.key(entity))
        logits = read['live'][:, values]
        probabilities = mx.softmax(logits, axis = -1)
        log_probs = logits - mx.logsumexp(logits, axis = -1, keepdims = True)
        result[str(span)] = {
            'live': bench._metrics(read['live'], records.targets)['accuracy'],
            'without_support': bench._metrics(episodic.query_arms(
                model, records.query, initial,
            )['live'], records.targets)['accuracy'],
            'key_read': bench._metrics(_read_logits(model, state[0], key), records.targets)['accuracy'],
            'entropy': -mx.mean(mx.sum(probabilities * log_probs, axis = -1)).item(),
            'memory_norm': mx.mean(mx.linalg.norm(state[0]['M'], axis = (-2, -1))).item(),
        }
    return result


def sessions(seed: int) -> tuple[bench.Session, ...]:
    """Align repeat types by last-seen night and old value, with shuffled support positions."""
    rng = random.Random(seed + 90_000)
    pool = [key for split in ('development', 'test') for key in bench.SPLITS[split][0]]
    rng.shuffle(pool)
    first = bench.session(rng, pool[:bench.FACTS_PER_NIGHT])
    stream = [first]
    latest = {key: (0, value) for key, value in first.facts}
    cursor = bench.FACTS_PER_NIGHT
    for night in range(1, NIGHTS):
        shift = rng.randrange(1, len(bench.VALUES))
        facts = []
        for index, value in enumerate(bench.VALUES):
            by_night = {}
            for key, (previous, old) in latest.items():
                if old == value:
                    by_night.setdefault(previous, []).append(key)
            eligible = [keys for keys in by_night.values() if len(keys) >= 2]
            unchanged, revised = rng.sample(rng.choice(eligible), 2)
            new_value = bench.VALUES[(index + shift) % len(bench.VALUES)]
            facts.extend((
                (unchanged, value), (revised, new_value), (pool[cursor], value), (pool[cursor + 1], value),
            ))
            cursor += 2
        # The repeat permutation balances the night's values, but the first pass
        # assigns by old value. Repartition so each context has each value once.
        groups = [[] for _ in first.groups]
        for value in bench.VALUES:
            choices = [fact for fact in facts if fact[1] == value]
            rng.shuffle(choices)
            for group, fact in zip(groups, choices, strict = True):
                group.append(fact)
        for group in groups:
            rng.shuffle(group)
        current = bench.Session(tuple(map(tuple, groups)))
        stream.append(current)
        latest.update({key: (night, value) for key, value in current.facts})
    return tuple(stream)


@dataclass(frozen = True)
class PriorReads:
    """Recalled vectors and model predictions from a frozen pre-arrival bank."""

    traces: mx.array  # Entity row, (memory read, momentum read), width.
    available: mx.array
    predicted: mx.array
    margin: mx.array

    def conflicts(self, threshold: float) -> mx.array:
        return self.available & (self.margin > threshold)


def prior_reads(model, bank: dict[int, mx.array], keys: mx.array, observed: mx.array) -> PriorReads:
    """Use entity IDs for routing only. Compare the M prediction with the observed stream token."""
    ids = keys.tolist()
    zero = mx.zeros((len(TRACE_FIELDS), model.config['dim']))
    traces = mx.stack([bank.get(key, zero) for key in ids])
    available = mx.array([key in bank for key in ids])
    values = mx.array(bench.VALUES)
    scores = (traces[:, 0] @ model.decoder.decode.weight.T)[:, values]
    best = mx.argmax(scores, axis = -1)
    margin = mx.max(scores, axis = -1) - mx.sum(mx.where(values == observed[:, None], scores, 0), axis = -1)
    return PriorReads(traces, available, values[best], margin)


def _entity_keys(model, ids):
    block = model.blocks[0]
    return block._unit(block.key(model.encoder(ids)))


def _update_bank(model, bank, keys, contexts, context_rows) -> None:
    # One reference rollout per context, no prior state or intervention. Store
    # only key-addressed read vectors, averaged over the eight presentations.
    _, state = episodic.rollout(model, contexts, episodic.initial_state(model, contexts.shape[0]))
    query_keys = mx.tile(_entity_keys(model, keys), (bench.PRESENTATIONS, 1))
    reads = mx.stack([
        _titans_read(state[0][name][context_rows], query_keys) for name in TRACE_FIELDS
    ], axis = 1)
    reads = mx.mean(reads.reshape(bench.PRESENTATIONS, keys.size, len(TRACE_FIELDS), -1), axis = 0)
    mx.eval(reads)
    bank.update(zip(keys.tolist(), reads, strict = True))


def _initial_wake(model, keys, prior: PriorReads, conflict: mx.array, beta: float, rows: int):
    """Bind prior reads to current keys, then subtract rank-one memory and momentum traces."""
    dimension = model.config['dim']
    group_size = len(bench.VALUES)
    keys = _entity_keys(model, keys).reshape(-1, group_size, dimension)
    dual = mx.linalg.inv(keys @ keys.swapaxes(-1, -2) + 1e-3 * mx.eye(group_size)) @ keys
    state = episodic.initial_state(model, rows)
    for index, name in enumerate(TRACE_FIELDS):
        values = prior.traces[:, index].reshape(-1, group_size, dimension).swapaxes(-1, -2)
        matrix = values @ dual
        if beta:
            erase = beta * conflict.reshape(-1, 1, group_size)
            matrix = matrix - ((matrix @ keys.swapaxes(-1, -2)) * erase) @ dual
        limit = dimension ** 0.5 if name == 'M' else 1.0
        state[0][name] = mx.tile(_titans_bound(matrix, limit), (bench.PRESENTATIONS, 1, 1))
    return state


def _mask(logits: mx.array, prior: PriorReads, conflict: mx.array) -> mx.array:
    # Drop predicted obsolete probability mass only on flagged rows. KL's
    # softmax renormalizes it without changing sample count or update budget.
    old_value = prior.predicted[:, None] == mx.arange(logits.shape[-1])
    return mx.where(conflict[:, None] & old_value, logits + log(MASK_MASS), logits)


@dataclass(frozen = True)
class Arrival:
    contexts: mx.array
    queries: list[mx.array]
    context_rows: mx.array
    keys: mx.array
    observed: mx.array
    prior: PriorReads
    revised: tuple[int, ...]
    unchanged: tuple[int, ...]
    novel: tuple[int, ...]
    old_values: tuple[int, ...]


def arrivals(reference, stream, seed: int):
    bank = {}
    history = {}
    for night, records in enumerate(stream, 1):
        keys, observed = map(mx.array, zip(*records.facts, strict = True))
        wrappers = bench.training_wrappers(seed + 100_000 + night)
        contexts, queries, context_rows, _ = multisession._wake_inputs(
            records, wrappers, seed + 130_000 + night * bench.PRESENTATIONS,
        )
        prior = prior_reads(reference, bank, keys, observed)
        revised, unchanged, novel, old_values = [], [], [], []
        # The history is used only to score outputs, after predicting conflict.
        for index, (key, value) in enumerate(records.facts):
            if key not in history:
                novel.append(index)
            elif history[key] == value:
                unchanged.append(index)
            else:
                revised.append(index)
                old_values.append(history[key])
        _update_bank(reference, bank, keys, contexts, context_rows)
        history.update(records.facts)
        yield Arrival(contexts, queries, context_rows, keys, observed, prior,
                      tuple(revised), tuple(unchanged), tuple(novel), tuple(old_values))


def detections(arrival: Arrival, threshold: float | None) -> dict:
    predictions = (arrival.prior.available if threshold is None
                   else arrival.prior.conflicts(threshold)).tolist()
    tp = sum(predictions[index] for index in arrival.revised)
    fp = sum(predictions[index] for index in arrival.unchanged)
    return {
        'tp': tp, 'fp': fp, 'fn': len(arrival.revised) - tp, 'tn': len(arrival.unchanged) - fp,
        'novel_fp': sum(predictions[index] for index in arrival.novel), 'novel': len(arrival.novel),
    }


def detection_summary(rows) -> dict:
    rows = tuple(rows)
    totals = {name: sum(row[name] for row in rows) for name in ('tp', 'fp', 'fn', 'tn', 'novel_fp', 'novel')}
    tp, fp, fn = (totals[name] for name in ('tp', 'fp', 'fn'))
    return {
        **totals, 'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _wake(model, data: Arrival, conflict, beta: float, memory_teacher: bool):
    initial = _initial_wake(model, data.keys, data.prior, conflict, beta, data.contexts.shape[0])
    _, state = episodic.rollout(model, data.contexts, initial)
    incoming = tree_map(lambda field: field[data.context_rows], state)
    outputs, end = episodic.rollout(model, mx.concatenate(data.queries), incoming)
    episodic.validate_state(model, end)
    logits = model.decoder.decode(outputs[:, -1])
    raw = logits.reshape(bench.PRESENTATIONS, data.keys.size, -1)
    if memory_teacher:
        # Read the association with the write key before any query token can
        # modify it. Preserve the original total probability of the value set.
        values = mx.array(bench.VALUES)
        keys = mx.tile(_entity_keys(model, data.keys), (bench.PRESENTATIONS, 1))
        read = _read_logits(model, incoming[0], keys)[:, values]
        log_mass = mx.logsumexp(logits[:, values], axis = -1, keepdims = True)
        logits = mx.array(logits)
        logits[:, values] = read - mx.logsumexp(read, axis = -1, keepdims = True) + log_mass
    scores = mx.stop_gradient(logits).reshape(raw.shape)
    require(mx.all(mx.isfinite(scores)).item(), 'non-finite Wake logits')
    return scores, raw


def _wake_metrics(scores, data: Arrival) -> dict:
    result = {'current': bench._metrics(scores.flatten(0, 1), mx.tile(data.observed, len(scores)))}
    for name in ('novel', 'unchanged', 'revised'):
        indices = getattr(data, name)
        if indices:
            rows = mx.array(indices)
            result[name] = bench._metrics(scores[:, rows].flatten(0, 1), mx.tile(data.observed[rows], len(scores)))
    return result


def _night(source, seen, data: Arrival, threshold: float, beta: float, masked: bool, steps: int, memory_teacher: bool):
    model = bench._new_model(source, steps)
    probe = multisession.Probe.build(seen)
    before = consolidation.morning(model, probe.batch.query)
    conflict = data.prior.conflicts(threshold)
    wake, raw = _wake(model, data, conflict, beta, memory_teacher)
    batches = tuple(consolidation.ReplayBatch(query, _mask(logits, data.prior, conflict) if masked else logits)
                    for query, logits in zip(data.queries, wake, strict = True))
    bench._fit(model, steps, batches, batches, trainable_tokens = tuple(data.keys.tolist()))
    after = consolidation.morning(model, probe.batch.query)
    drift = probe.drift(before, after, probe.prior)
    require(drift in (None, 0.0), 'scoped Sleep changed untouched prior logits')
    current = probe.sessions[f'S{len(seen)}']
    result = {
        'wake': _wake_metrics(wake, data), 'raw_wake': _wake_metrics(raw, data), 'current': probe.metrics(after, current),
        'latest': probe.metrics(after, probe.latest), 'updates': steps, 'untouched_drift': drift,
    }
    if probe.prior:
        result['untouched'] = probe.metrics(after, probe.prior)
    for name in ('novel', 'unchanged', 'revised'):
        indices = tuple(current.start + index for index in getattr(data, name))
        if indices:
            result[name] = probe.metrics(after, indices)
            result[f'{name}_before'] = probe.metrics(before, indices)
    if data.revised:
        indices = probe.indices(current.start + index for index in data.revised)
        old = mx.repeat(mx.array(data.old_values), len(bench.MORNING_WRAPPERS))
        result['obsolete_before'] = bench._metrics(before[indices], old)
        result['obsolete'] = bench._metrics(after[indices], old)
    return model, result


def run_seed(source, seed: int, stream, data, threshold: float, betas, *, steps: int, memory_teacher: bool, progress) -> dict:
    results = {}
    for name, (active, masked) in ARMS.items():
        for beta in betas if active else (0.0,):
            model = source
            rows = []
            arm = f'{name}/{beta:g}' if active and len(betas) > 1 else name
            for night, arrival in enumerate(data, 1):
                model, row = _night(model, stream[:night], arrival, threshold, beta, masked, steps, memory_teacher)
                rows.append(row)
                progress(f'seed {seed} {arm} N{night} complete')
            results[arm] = rows
    return results


def prepare(seed: int, weight: float, *, progress):
    start = perf_counter()
    model, training = pretrain(seed, 'clip', bench.DEFAULT_PRETRAIN_STEPS, bench.DEFAULT_PRETRAIN_BATCH,
                               memory_read_weight = weight)
    diagnostics = diagnose_teacher(model, seed)
    stream = sessions(seed)
    reference = bench._new_model(model, bench.DEFAULT_SLEEP_STEPS)
    data = tuple(arrivals(reference, stream, seed))
    progress(f'seed {seed} pretraining/read diagnostics ({weight:g}) complete in {perf_counter() - start:.1f}s')
    return model, training, diagnostics, stream, data
