"""Compare step-matched and shift-epoch-matched continual revision trajectories."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import batched, product
import math
import random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, cl_suite as suite, scaled_archs as scaled
from tmt.runtime.consolidation import ConsolidationConfig, kl_divergence, log_probs
from tmt.util import validation


SEEDS = (99, 110, 121, 132, 143)
HORIZONS = (4, 8)
VIEWS = ('16 steps', '1 shift epoch', '2 shift epochs')
ONLINE, REPLAY, UNIFORM_KL, LWF = suite.ONLINE, suite.REPLAY, 'Uniform KL', suite.LWF
ROLLING, HYBRID = 'Selective Rolling LwF', '10%-Buffer Streaming Hybrid'
METHODS = (ONLINE, REPLAY, UNIFORM_KL, LWF, ROLLING, HYBRID)
ARCHITECTURES = (*scaled.BLOCKS, suite.TBPTT, suite.ADAPTER)
STREAM_DOCS = 64
FULL_BUFFER_DOCS = 64
HYBRID_BUFFER_DOCS = FULL_BUFFER_DOCS // 10
HYBRID_REPLAY_LANES = (3, 3, 3, 3, 4)
HYBRID_WAKE_WEIGHT = 0.5
HYBRID_ANCHOR_WEIGHT = 4.0
HYBRID_TEMPERATURE = 0.5
PROBE = 'Rave code-> {}'
BATCH, WIDTH = suite.BATCH, suite.WIDTH
DOC_BYTES = scaled.WIDTH
WINDOWS_PER_DOC = DOC_BYTES // WIDTH
TARGETS_PER_UPDATE = BATCH * WIDTH


@dataclass(frozen=True)
class Budget:
    updates: int
    shift_docs: int

    @property
    def replay_docs(self):
        return self.updates // WINDOWS_PER_DOC * BATCH - self.shift_docs

    def report(self):
        return {
            'opt_updates': self.updates, 'opt_tokens': self.updates * TARGETS_PER_UPDATE,
            'shift_documents': self.shift_docs, 'replay_documents': self.replay_docs,
            'shift_targets': self.shift_docs * DOC_BYTES, 'replay_targets': self.replay_docs * DOC_BYTES,
            'shift_epochs': self.shift_docs / STREAM_DOCS,
        }


def replay_lanes(method):
    if method in (REPLAY, UNIFORM_KL):
        return (BATCH // 2,)
    if method == HYBRID:
        return HYBRID_REPLAY_LANES
    return (0,)


def budget(method, view):
    lanes = replay_lanes(method)
    if view == VIEWS[0]:
        batches = suite.SHIFT_UPDATES // WINDOWS_PER_DOC
        shift = sum(BATCH - lanes[index % len(lanes)] for index in range(batches))
    else:
        shift = STREAM_DOCS * VIEWS.index(view)
        batches, remainder = divmod(shift, len(lanes) * BATCH - sum(lanes))
        if remainder:
            raise RuntimeError('shift epoch does not fit a whole schedule cycle')
        batches *= len(lanes)
    return Budget(batches * WINDOWS_PER_DOC, shift)


@dataclass(frozen=True)
class Night:
    new: tuple[cl.Fact, ...]
    updated: tuple[cl.Fact, ...]
    latest: tuple[cl.Fact, ...]
    shift: tuple[bytes, ...]


def corpus(seed, nights):
    rng = random.Random(seed)
    names = [''.join(pair) for pair in product('ABCDEFGHIJKLMNOP', repeat=2)]
    rng.shuffle(names)

    def cohort(index):
        codes = list(scaled.CHOICES * 4)
        rng.shuffle(codes)
        return tuple(cl.Fact(name, code, code)
                     for name, code in zip(names[index:index + 16], codes, strict=True))

    def documents(facts):
        docs = []
        for label in ('Save', 'Read'):
            shuffled = list(facts)
            rng.shuffle(shuffled)
            docs.extend(f'{label} code-> {fact.name}{fact.target}.'.encode('ascii') for fact in shuffled)
        return tuple(docs)

    stable, mutable = cohort(0), cohort(16)
    prior = documents(stable + mutable)
    cohorts = [stable, mutable]
    sequence = []
    for index in range(nights):
        # Odd nights revisit the mutable warmup cohort. Even nights revise the previous night's new cohort.
        revised_index = 1 if index % 2 == 0 else len(cohorts) - 1
        updated = tuple(cl.Fact(fact.name, scaled.CHOICES[(scaled.CHOICES.index(fact.target) + 1) % 4],
                                fact.target) for fact in cohorts[revised_index])
        new = cohort(32 + index * 16)
        cohorts[revised_index] = updated
        cohorts.append(new)
        sequence.append(Night(new, updated, sum(cohorts, ()), documents(new + updated)))
    docs = prior + tuple(doc for night in sequence for doc in night.shift)
    prompts = tuple(PROBE.format(fact.name).encode('ascii') for fact in sequence[-1].latest)
    if any(len(doc) != DOC_BYTES for doc in docs) or any(doc.startswith(prompts) for doc in docs):
        raise RuntimeError('invalid document width or training/probe overlap')
    return prior, tuple(sequence)


def schedule(prior, shift, method, target):
    return document_schedule(prior, shift, replay_lanes(method), target)


def document_schedule(prior, shift, lanes, target):
    """Keep whole documents in their lanes and check the count of every shift document."""
    if len(shift) != STREAM_DOCS:
        raise RuntimeError('invalid shift size')
    shift_seen = replay_seen = 0
    ids = []
    for index in range(target.updates // WINDOWS_PER_DOC):
        replay = lanes[index % len(lanes)]
        incoming = BATCH - replay
        ids.append(tuple(i % len(prior) for i in range(replay_seen, replay_seen + replay))
                   + tuple(len(prior) + i % STREAM_DOCS for i in range(shift_seen, shift_seen + incoming)))
        shift_seen += incoming
        replay_seen += replay
    counts = Counter(i - len(prior) for batch in ids for i in batch if i >= len(prior))
    if (target.shift_docs, target.replay_docs) != (shift_seen, replay_seen) or any(
        counts[index] != (shift_seen + STREAM_DOCS - 1 - index) // STREAM_DOCS for index in range(STREAM_DOCS)
    ):
        raise RuntimeError('night exposure did not match the per-document schedule')
    return tuple(suite.windows(prior + shift, ids, prior_count=len(prior)))


class Reservoir:
    """Sample arrivals once in stream order, independent of optimizer exposure."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.random = random.Random(seed)
        self.seen = 0
        self.entries = []

    def extend(self, entries):
        for entry in entries:
            self.seen += 1
            if len(self.entries) < self.capacity:
                self.entries.append(entry)
            else:
                index = self.random.randrange(self.seen)
                if index < self.capacity:
                    self.entries[index] = entry


def wake_logits(model, documents, adapter):
    """Capture one FP16 arrival and teacher row per document target."""
    memory = model.consolidation
    memory.memory = type(memory.memory)(memory.config.capacity, memory.config.seed)
    memory.clear_fast()
    start = suite.step(model)
    arrivals = memory.wake_documents(model, documents, logit_adapter=adapter)
    episodes = memory.memory.episodes
    if arrivals != len(documents) * DOC_BYTES or len(episodes) != arrivals or suite.step(model) != start:
        raise RuntimeError('wake arrival or optimizer accounting mismatch')
    rows = tuple(batched(episodes, DOC_BYTES))
    for doc, row in zip(documents, rows, strict=True):
        if tuple(episode.target for episode in row) != (*doc[1:], suite.STOP):
            raise RuntimeError('wake targets did not match the source document')
    logits = tuple(mx.stack([mx.stack([getattr(ep, key) for ep in row]) for row in rows])
                   for key in ('arrival', 'teacher'))
    mx.eval(*logits)
    memory.clear_fast()
    memory.memory = type(memory.memory)(memory.config.capacity, memory.config.seed)
    return logits


def language_teacher(config, weights):
    model = Model(config)
    model.update(weights)
    return model


def objective_for(method, teachers, anchors):
    if not teachers and anchors is None:
        return None

    def objective(window):
        teacher_rows = []
        for teacher, residual in teachers:
            features, logits = teacher.rollout_window(window.current, reset=window.reset, fast=False)
            if residual is not None:
                logits = residual(features, logits)
            teacher_rows.append(log_probs(logits / HYBRID_TEMPERATURE if method == HYBRID else logits))
        stored = () if anchors is None else tuple(
            log_probs(array[mx.array(window.document_ids), window.offset:window.offset + WIDTH]) for array in anchors
        )

        def loss(output):
            if method in (LWF, ROLLING):
                return suite.lwf_loss(output, teacher_rows[0], mx.array(window.target),
                                      suite.MASK_GAMMA if method == ROLLING else 0.0)
            student = log_probs(output)
            if method == UNIFORM_KL:
                arrival, teacher = stored
                return {'teacher_kl': kl_divergence(student, teacher), 'anchor_kl': kl_divergence(student, arrival)}
            softened = log_probs(output / HYBRID_TEMPERATURE)
            anchor_kl = sum(kl_divergence(softened, row) for row in teacher_rows) / len(teacher_rows)
            return {'teacher_kl': HYBRID_WAKE_WEIGHT * kl_divergence(student, stored[0]),
                    'anchor_kl': HYBRID_ANCHOR_WEIGHT * HYBRID_TEMPERATURE ** 2 * anchor_kl}

        return loss

    return objective


def probe(model, names, adapter=None, *, capture_base=False):
    choices = mx.array(list(scaled.CHOICES.encode('ascii')))
    outputs, detached = [], []
    for group in batched(names, BATCH):
        inputs = [list(PROBE.format(name).encode('ascii')) for name in group]
        features, logits = model.rollout_window(inputs, reset=True, fast=False)
        if capture_base:
            detached.append(logits)
        if adapter is not None:
            logits = adapter(features, logits)
        outputs.extend(logits[:, -1, choices].tolist())
    if not all(math.isfinite(value) for row in outputs for value in row):
        raise RuntimeError('non-finite held-out probe')
    return dict(zip(names, outputs, strict=True)), detached


def score(night, before, after):
    def preferred(fact):
        row = after[fact.name]
        return scaled.CHOICES[max(range(len(row)), key=row.__getitem__)]

    def recall(facts):
        return 100 * sum(preferred(fact) == fact.target for fact in facts) / len(facts)

    def margin(fact, outputs):
        row = outputs[fact.name]
        return row[scaled.CHOICES.index(fact.target)] - row[scaled.CHOICES.index(fact.alternative)]

    seen_old = [fact for fact in night.updated if margin(fact, before) < 0]
    reversed_count = sum(margin(fact, after) > 0 for fact in seen_old)
    current = {fact.name for fact in night.new + night.updated}
    retained = tuple(fact for fact in night.latest if fact.name not in current)
    return {
        'latest_recall_pct': recall(night.latest), 'retained_recall_pct': recall(retained),
        'new_recall_pct': recall(night.new), 'updated_recall_pct': recall(night.updated),
        'obsolete_recall_pct': 100 * sum(preferred(fact) == fact.alternative for fact in night.updated) / len(night.updated),
        'obsolete_preferred_before': len(seen_old), 'obsolete_reversed': reversed_count,
        'obsolete_reversal_pct': 100 * reversed_count / len(seen_old) if seen_old else None,
    }


def trajectory(config, state, seed, architecture, method, origin, prior, sequence, target, before, reference):
    uses_wake = method in (UNIFORM_KL, HYBRID)
    options = {**config, 'consolidation': asdict(ConsolidationConfig(
        capacity=(FULL_BUFFER_DOCS + STREAM_DOCS) * DOC_BYTES, seed=seed,
    ))} if uses_wake else config
    model = Model(options)
    cl.restore_training(model, *state)
    adapter = None
    if architecture == suite.ADAPTER:
        adapter = cl.DecoderAdapter(model, suite.modular.RANK, seed)
        model.optimizer.opt.state = {'step': model.optimizer.opt.state['step']}
    rolling = language_teacher(config, state[0]) if method in (ROLLING, HYBRID) else None
    rolling_adapter = cl.DecoderAdapter(rolling, suite.modular.RANK, seed) if rolling is not None and adapter is not None else None
    buffer = Reservoir(HYBRID_BUFFER_DOCS if method == HYBRID else FULL_BUFFER_DOCS, seed)
    if method in (REPLAY, UNIFORM_KL):
        buffer.extend(prior)
    elif method == HYBRID:
        origin_logits = wake_logits(model, prior, adapter)[1]
        buffer.extend(zip(prior, origin_logits, strict=True))
        # Store separate MLX arrays for retained documents, without views into a full wake tensor.
        buffer.entries = [(doc, logits + mx.array(0, dtype=logits.dtype)) for doc, logits in buffer.entries]
        mx.eval([logits for _, logits in buffer.entries])
        del origin_logits

    for number, night in enumerate(sequence, start=1):
        start = perf_counter()
        docs = tuple(buffer.entries)
        teachers, anchors = (), None
        wake_prior = len(prior) * DOC_BYTES if method == HYBRID and number == 1 else 0
        wake_shift = 0
        buffer_bytes = sum(map(len, docs)) if method in (REPLAY, UNIFORM_KL) else 0
        if method == UNIFORM_KL:
            past = wake_logits(model, docs, adapter)
            current = wake_logits(model, night.shift, adapter)
            anchors = tuple(mx.concatenate((old, new)) for old, new in zip(past, current, strict=True))
            wake_prior, wake_shift = len(docs) * DOC_BYTES, STREAM_DOCS * DOC_BYTES
        elif method == HYBRID:
            docs, historical = map(tuple, zip(*docs, strict=True))
            current = wake_logits(model, night.shift, adapter)[1]
            anchors = (mx.concatenate((mx.stack(historical), current)),)
            wake_shift = STREAM_DOCS * DOC_BYTES
            buffer_bytes = sum(map(len, docs)) + sum(row.nbytes for row in historical)
            teachers = ((origin, None),) if number == 1 else ((origin, None), (rolling, rolling_adapter))
        elif method == LWF:
            teachers = ((origin, None),)
        elif method == ROLLING:
            teachers = ((rolling, rolling_adapter),)
        if rolling is not None:
            rolling.update(tree_unflatten(tree_flatten(model.trainable_parameters())))
        if rolling_adapter is not None:
            rolling_adapter.update(adapter.parameters())

        windows = schedule(docs, night.shift, method, target)
        training = suite.train(model, windows, target.updates, expected_replay_tokens=target.replay_docs * DOC_BYTES,
                               adapter=adapter, objective=objective_for(method, teachers, anchors))
        if method in (REPLAY, UNIFORM_KL):
            buffer.extend(night.shift)
        elif method == HYBRID:
            buffer.extend((doc, row + mx.array(0, dtype=row.dtype)) for doc, row in zip(night.shift, current, strict=True))
            mx.eval([row for _, row in buffer.entries])
        elapsed = perf_counter() - start

        parameters = model.count()
        parameter_bytes = suite.tensor_bytes(model.trainable_parameters())
        optimized = parameters
        optimizer_bytes = suite.tensor_bytes(model.optimizer.opt.state)
        if adapter is not None:
            optimized = sum(array.size for _, array in tree_flatten(adapter.parameters()))
            parameters += optimized
            parameter_bytes += suite.tensor_bytes(adapter.parameters())
            optimizer_bytes += suite.tensor_bytes(adapter.optimizer_state)
        # Count the logical teacher payload. A frozen adapter base shared by two teachers is counted once.
        anchor_bytes = sum(suite.tensor_bytes(teacher.trainable_parameters()) for teacher, _ in teachers)
        if adapter is not None and len(teachers) == 2:
            anchor_bytes -= suite.tensor_bytes(model.trainable_parameters())
        anchor_bytes += sum(suite.tensor_bytes(residual.parameters()) for _, residual in teachers if residual is not None)
        wake_anchor_bytes = sum(array.nbytes for array in anchors or ())
        row = {
            'night': number, 'training': {
                **target.report(), **training, 'wake_prior_targets': wake_prior, 'wake_shift_targets': wake_shift,
                'parameters': parameters, 'optimized_parameters': optimized, 'parameter_bytes': parameter_bytes,
                'optimizer_bytes': optimizer_bytes, 'recurrent_bytes': suite.tensor_bytes(model.snapshot()),
                'buffer_bytes': buffer_bytes, 'anchor_bytes': anchor_bytes, 'wake_anchor_bytes': wake_anchor_bytes,
                'fast_decoder_bytes': model.aux['vocab'] * model.config['dim'] * mx.float32.size if uses_wake else 0,
                'wall_seconds': elapsed,
            },
        }
        names = tuple(fact.name for fact in night.latest)
        after, raw = probe(model, names, adapter, capture_base=adapter is not None)
        row['scores'] = score(night, before, after)
        if adapter is not None:
            deltas = [mx.max(mx.abs(actual - base)).item()
                      for actual, base in zip(raw, reference[:len(raw)], strict=True)]
            frozen = all(mx.array_equal(left, right).item()
                         for (_, left), (_, right) in zip(tree_flatten(model.trainable_parameters()),
                                                          tree_flatten(state[0]), strict=True))
            if any(delta != 0.0 for delta in deltas) or not frozen or suite.step(model) != state[1]['step'].item():
                raise RuntimeError('adapter detachment failed to restore the exact warmup logits')
            row['adapter_detach_max_abs_logit_delta'] = max(deltas)
        before = after
        yield row


def experiments(seed, architecture, config, prior, sequence, progress):
    checkpoint.seed(seed)
    base = Model({key: value for key, value in config.items() if key != 'tbptt_window'})
    warmup = tuple(suite.windows(prior, batched(range(len(prior)), BATCH)))
    suite.train(base, warmup, suite.WARMUP_UPDATES)
    state = base.trainable_parameters(), base.optimizer.opt.state
    need_reference = architecture == suite.ADAPTER
    facts = sequence[-1].latest if need_reference else sequence[0].updated
    before, reference = probe(base, tuple(fact.name for fact in facts), capture_base=need_reference)
    for method in METHODS:
        paths = {}
        for view in VIEWS:
            paths.setdefault(budget(method, view), []).append(view)
        for target, views in paths.items():
            start = perf_counter()
            nights = list(trajectory(config, state, seed, architecture, method, base, prior, sequence,
                                     target, before, reference))
            if progress is not None:
                progress(f'{seed} {architecture} / {method} / {", ".join(views)}: {perf_counter() - start:.2f} s')
            yield {'seed': seed, 'architecture': architecture, 'method': method, 'views': views, 'nights': nights}


def summarize(rows, horizons):
    groups = {}
    for row in rows:
        for view, horizon in product(row['views'], horizons):
            groups.setdefault((view, horizon, row['architecture'], row['method']), []).append(row['nights'][horizon - 1])
    return [
        {'view': view, 'night': horizon, 'architecture': architecture, 'method': method,
         'scores': scaled.aggregate([row['scores'] for row in group], group[0]['scores']),
         'training': scaled.aggregate([row['training'] for row in group], group[0]['training']),
         **({'adapter_detach_max_abs_logit_delta': max(row['adapter_detach_max_abs_logit_delta'] for row in group)}
            if architecture == suite.ADAPTER else {})}
        for (view, horizon, architecture, method), group in groups.items()
    ]


def protocol():
    configs = {name: {**scaled.model_config(name, scaled.LAYERS), 'seq_len': WIDTH} for name in scaled.BLOCKS}
    configs[suite.TBPTT] = {**configs['tmt0'], 'tbptt_window': WIDTH}
    configs[suite.ADAPTER] = configs['tmt0']
    return {
        'models': configs, 'methods': METHODS, 'views': VIEWS, 'horizons': HORIZONS,
        'batch_size': BATCH, 'seq_len': WIDTH, 'document_bytes': DOC_BYTES,
        'shift_documents_per_night': STREAM_DOCS, 'warmup_updates': suite.WARMUP_UPDATES,
        'warmup_opt_tokens': suite.WARMUP_UPDATES * TARGETS_PER_UPDATE,
        'full_buffer_documents': FULL_BUFFER_DOCS, 'hybrid_buffer_documents': HYBRID_BUFFER_DOCS,
        'hybrid_replay_lanes': HYBRID_REPLAY_LANES, 'hybrid_wake_weight': HYBRID_WAKE_WEIGHT,
        'hybrid_anchor_weight': HYBRID_ANCHOR_WEIGHT, 'hybrid_temperature': HYBRID_TEMPERATURE,
        'adapter_rank': suite.modular.RANK, 'lwf_weight': suite.LWF_WEIGHT, 'selective_mask_gamma': suite.MASK_GAMMA,
        'budgets': {view: {method: budget(method, view).report() for method in METHODS} for view in VIEWS},
    }


def run(seeds=SEEDS, nights=HORIZONS[-1], *, progress=None):
    seeds = benchmark.validate_seeds(None, seeds)
    validation.require(type(nights) is int and nights in HORIZONS, 'nights must be 4 or 8')
    config = protocol()
    start = perf_counter()
    rows = []
    with checkpoint.preserve_seed():
        for seed in seeds:
            prior, sequence = corpus(seed, nights)
            for architecture, options in config['models'].items():
                rows.extend(experiments(seed, architecture, options, prior, sequence, progress))
    counts = [night['training']['parameters'] for row in rows for night in row['nights']]
    gap = max(counts) / min(counts) - 1
    if gap > 0.05:
        raise RuntimeError('parameter gap exceeds 5%')
    horizons = tuple(horizon for horizon in HORIZONS if horizon <= nights)
    return {
        'schema_version': 1, 'benchmark': 'cl-suite-v3', 'seeds': seeds, 'horizons': horizons,
        'protocol': {**config, 'max_min_parameter_gap_pct': 100 * gap},
        'verification': {'optimizer_budgets_checked': True, 'shift_document_counts_checked': True,
                         'training_probe_overlap': 0, 'adapter_detach_max_abs_logit_delta': 0.0},
        'runs': rows, 'summary': summarize(rows, horizons), 'wall_seconds': perf_counter() - start,
    }


def markdown(report):
    def stat(value):
        if value['mean'] is None:
            return 'n/a (n=0)'
        sd = '' if value['std'] is None else f" ± {value['std']:.2f}"
        return f"{value['mean']:.2f}{sd} (n={value['n']})"

    def table(rows):
        return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)

    metrics = ('latest_recall_pct', 'retained_recall_pct', 'new_recall_pct', 'updated_recall_pct',
               'obsolete_recall_pct', 'obsolete_reversal_pct')
    columns = ('Architecture', 'Method', 'Latest %', 'Retained %', 'New %', 'Updated %', 'Obsolete %',
               'Reversed %', 'Parameter B', 'Buffer B', 'Anchor B', 'Wake anchor B', 'Updates', 'Shift epochs', 'Detach Δ')
    seeds = ', '.join(map(str, report['seeds']))
    sections = [f'# Multi-night continual revision (seeds {seeds})']
    lookup = {(row['night'], row['view'], row['architecture'], row['method']): row for row in report['summary']}
    for horizon, view in product(report['horizons'], VIEWS):
        rows = [columns, ('---',) * len(columns)]
        for architecture, method in product(report['protocol']['models'], METHODS):
            entry = lookup[horizon, view, architecture, method]
            training = entry['training']
            rows.append((architecture, method, *(stat(entry['scores'][key]) for key in metrics),
                         *(int(training[key]['mean']) for key in ('parameter_bytes', 'buffer_bytes', 'anchor_bytes',
                                                                   'wake_anchor_bytes', 'opt_updates')),
                         f"{training['shift_epochs']['mean']:g}", entry.get('adapter_detach_max_abs_logit_delta', '—')))
        sections.append(f'## {horizon}N · {view}\n\n' + table(rows))
    return '\n\n'.join(sections) + '\n'
