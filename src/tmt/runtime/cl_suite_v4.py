"""Compare seven continual-learning methods under matched multi-night budgets."""

from array import array
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import batched, product
import json
import math
import random
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.blocks import Window
from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, cl_suite as suite, cl_suite_v3 as v3
from tmt.runtime import scaled_archs as scaled
from tmt.runtime.consolidation import ConsolidationConfig, log_probs
from tmt.util import validation


SEEDS = (495, 506, 517, 528, 539)
ARCHITECTURES = ('tmt0', 'tmt1', 'gdn', 'cms')
HORIZONS = v3.HORIZONS
VIEWS = ('16 updates/night', *v3.VIEWS[1:])
ONLINE, REPLAY = suite.ONLINE, suite.REPLAY
SLEEP, EWC, ADAPTER = 'Full Sleep Uniform KL', 'Decoupled EWC', 'Modular Adapter'
ROLLING, SALIENCE = v3.ROLLING, 'Token-ID-Agnostic Salience Micro-Replay'
METHODS = (ONLINE, REPLAY, SLEEP, EWC, ADAPTER, ROLLING, SALIENCE)
ROLLING_SCHEDULE = 'replay12-strong'
ROLLING_WEIGHT = 2.0
ROLLING_GAMMA = suite.MASK_GAMMA
ROLLING_ORIGIN_SHARE = 0.10
ROLLING_REPLAY_SLOTS = 12
ROLLING_REFERENCE_SLOTS = 64
EWC_STRENGTH = 50_000
MICRO_DOCUMENTS = v3.HYBRID_BUFFER_DOCS
SALIENCE_PRIORITY_FRACTION = 0.90
SALIENCE_REPLAY_WEIGHT = 4.0
REPLAY_LANES = {
    ONLINE: (0,), REPLAY: (8,), SLEEP: (8,), EWC: (0,), ADAPTER: (0,),
    ROLLING: (3, 3, 3, 3, 4), SALIENCE: (3, 3, 3, 3, 4),
}
BENCHMARK = 'cl-suite-v4'
SCHEMA = 1
MEMORY_FIELDS = ('parameter_bytes', 'optimizer_bytes', 'recurrent_bytes', 'buffer_bytes', 'buffer_state_bytes',
                 'anchor_bytes', 'fast_decoder_bytes')


def budget(method, view):
    lanes = replay_lanes(method, view)
    if view == VIEWS[0]:
        batches = suite.SHIFT_UPDATES // v3.WINDOWS_PER_DOC
        shift = batches * suite.BATCH - sum(lanes[index % len(lanes)] for index in range(batches))
    else:
        shift = v3.STREAM_DOCS * VIEWS.index(view)
        cycles, remainder = divmod(shift, len(lanes) * suite.BATCH - sum(lanes))
        if remainder:
            raise RuntimeError('shift epoch does not fit a whole schedule cycle')
        batches = cycles * len(lanes)
    return v3.Budget(batches * v3.WINDOWS_PER_DOC, shift)


def replay_lanes(method, view):
    if method == ROLLING and view == VIEWS[0]:
        lanes = suite.BATCH * ROLLING_REPLAY_SLOTS // ROLLING_REFERENCE_SLOTS
        return (lanes,)
    return REPLAY_LANES[method]


def paths(method):
    by_budget = {}
    for view in VIEWS:
        by_budget.setdefault(budget(method, view), []).append(view)
    return by_budget


def protocol():
    return {
        'models': {name: {**scaled.model_config(name, scaled.LAYERS), 'seq_len': suite.WIDTH}
                   for name in ARCHITECTURES},
        'methods': list(METHODS), 'views': list(VIEWS),
        'batch_size': suite.BATCH, 'seq_len': suite.WIDTH, 'document_bytes': v3.DOC_BYTES,
        'shift_documents_per_night': v3.STREAM_DOCS, 'warmup_updates': suite.WARMUP_UPDATES,
        'warmup_opt_tokens': suite.WARMUP_UPDATES * v3.TARGETS_PER_UPDATE,
        'full_buffer_documents': v3.FULL_BUFFER_DOCS, 'micro_buffer_documents': MICRO_DOCUMENTS,
        'replay_lanes': {method: list(REPLAY_LANES[method]) for method in METHODS},
        'rolling': {'schedule': ROLLING_SCHEDULE, 'kl_weight': ROLLING_WEIGHT, 'mask_gamma': ROLLING_GAMMA,
                    'origin_share_after_first_night': ROLLING_ORIGIN_SHARE,
                    'reference_replay_slots': ROLLING_REPLAY_SLOTS, 'reference_slots': ROLLING_REFERENCE_SLOTS,
                    'update_matched_replay_lanes': list(replay_lanes(ROLLING, VIEWS[0])),
                    'replay': 'warmup-prefilled bounded historical target-rarity replay'},
        'salience': {'score': 'leave-one-document-out pooled contextual support above marginal prevalence',
                     'priority_fraction': SALIENCE_PRIORITY_FRACTION, 'replay_ce_weight': SALIENCE_REPLAY_WEIGHT},
        'ewc': {'strength': EWC_STRENGTH, 'fisher': 'mean squared per-document CE gradients at warmup'},
        'adapter_rank': suite.modular.RANK,
        'sleep_kl_weights': {'teacher': 1.0, 'arrival': 1.0},
        'budgets': {view: {method: budget(method, view).report() for method in METHODS} for view in VIEWS},
    }


def context_rows(document):
    return tuple((tuple(document[:index]), target)
                 for index, target in enumerate((*document[1:], suite.STOP), start=1))


def contextual_salience(documents):
    """Compute pooled contextual association for each observed next-token event."""
    contexts, targets, pairs = Counter(), Counter(), Counter()
    for document in documents:
        contexts.update({token for context, _ in document for token in context})
        targets.update({target for _, target in document})
        pairs.update({(token, target) for context, target in document for token in context if token != target})
    denominator = max(1, len(documents) - 1)
    return [
        [
            max(0.0, max(((pairs[token, target] - 1) / (contexts[token] + 3)
                          for token in context if token != target), default=0.0)
                - (targets[target] - 1) / denominator)
            for context, target in document
        ]
        for document in documents
    ]


class SalienceBuffer:
    """Keep the highest-scoring arrival documents with seeded tie breaks."""

    def __init__(self, seed):
        self.seed = seed
        self.seen = 0
        self.entries = []

    def extend(self, documents):
        rng = random.Random((self.seed << 32) + self.seen)
        self.seen += len(documents)
        scores = [max(scores) for scores in contextual_salience(tuple(map(context_rows, documents)))]
        self.entries.extend((score, rng.getrandbits(64), document)
                            for document, score in zip(documents, scores, strict=True))
        priority_count = int(SALIENCE_PRIORITY_FRACTION * MICRO_DOCUMENTS)
        ranked = sorted(self.entries, key=lambda entry: entry[:2], reverse=True)
        priority = [entry for entry in ranked if entry[0] > 0][:priority_count]
        priority_keys = {entry[1] for entry in priority}
        background = sorted((entry for entry in ranked if entry[1] not in priority_keys),
                            key=lambda entry: entry[1], reverse=True)
        self.entries = priority + background[:MICRO_DOCUMENTS - len(priority)]

    @property
    def documents(self):
        return tuple(document for _, _, document in self.entries)

    @property
    def nbytes(self):
        # The float64 score and uint64 priority key are retained with each document.
        return sum(len(document) + 8 + 8 for _, _, document in self.entries)


class RarityBuffer:
    """Carry whole documents selected by the least frequent observed target."""

    def __init__(self, seed, vocab):
        self.seed = seed
        self.seen = 0
        self.frequency = array('I', [0]) * vocab
        self.documents = ()

    def extend(self, arrivals):
        rng = random.Random((self.seed << 32) + self.seen)
        self.seen += len(arrivals)
        arrival_rows = {}
        for document in arrivals:
            for context, target in context_rows(document):
                self.frequency[target] += 1
                arrival_rows.setdefault(context, set()).add(target)

        def rank(document):
            return min(self.frequency[target] for _, target in context_rows(document))

        def has_current_revision(document):
            # Match trailing context as well, so shared prefixes with different continuations
            # don't replace unrelated old documents.
            for index, (context, target) in enumerate(context_rows(document)):
                observed = arrival_rows.get(context, ())
                if len(observed) == 1 and target not in observed and suite.STOP not in observed:
                    revised = bytes((*context, *observed)) + document[index + 2:]
                    if revised in arrival_set:
                        return True
            return False

        arrival_set = set(arrivals)
        candidates = tuple(doc for doc in self.documents if not has_current_revision(doc)) + arrivals
        candidates = list(dict.fromkeys(candidates))
        rng.shuffle(candidates)
        self.documents = tuple(sorted(candidates, key=rank)[:MICRO_DOCUMENTS])

    @property
    def nbytes(self):
        return self.frequency.itemsize * len(self.frequency) + sum(map(len, self.documents))


class DecoupledEWC:
    """Hold the warmup reference and its empirical diagonal Fisher."""

    def __init__(self, model, prior):
        self.reference = model.trainable_parameters()
        snapshot = model.snapshot()
        fisher = tree_map(mx.zeros_like, self.reference)
        model.reset(batch_size=1)
        probes = [block.probe() for block in model.blocks]
        valid = mx.ones((1, v3.DOC_BYTES), dtype=mx.bool_)

        def nll(params, current, targets, window):
            model.update(params)
            features, _, _ = model._forward_window(model.encoder(current), probes, window)
            logits, _ = model.decoder(features)
            return -mx.mean(mx.take_along_axis(log_probs(logits), targets[..., None], axis=-1))

        value_and_grad = mx.value_and_grad(nll)
        try:
            for doc in prior:
                current = (tuple(doc),)
                window = Window(current, (False,), mx.ones((1, 1), dtype=mx.bool_),
                                mx.array([len(doc)]), valid)
                loss, grads = value_and_grad(self.reference, mx.array(current),
                                             mx.array([(*doc[1:], suite.STOP)]), window)
                fisher = tree_map(lambda total, grad: total + mx.square(grad), fisher, grads)
                mx.eval(loss, fisher)
                if not math.isfinite(loss.item()):
                    raise RuntimeError('non-finite Fisher loss')
        finally:
            model.update(self.reference)
            model.restore(snapshot)
        self.fisher = tree_map(lambda total: total / len(prior), fisher)
        if not all(mx.all(mx.isfinite(value)).item() for _, value in tree_flatten(self.fisher)):
            raise RuntimeError('non-finite Fisher estimate')

    @property
    def nbytes(self):
        return suite.tensor_bytes((self.reference, self.fisher))

    def pull(self, model):
        lr = model.optimizer.opt.learning_rate

        def interpolate(parameter, reference, fisher):
            weight = mx.minimum(lr * EWC_STRENGTH * fisher, 1.0)
            return (parameter * (1.0 - weight) + reference * weight).astype(parameter.dtype)

        model.update(tree_map(interpolate, model.trainable_parameters(), self.reference, self.fisher))
        model.optimizer.evaluate(model)


def rolling_objective(teachers):
    def objective(window):
        anchors = []
        for share, teacher in teachers:
            _, logits = teacher.rollout_window(window.current, reset=window.reset, fast=False)
            anchors.append((share * ROLLING_WEIGHT, log_probs(logits)))
        targets = mx.array(window.target)

        def loss(output):
            return {'anchor_kl': sum(suite.lwf_loss(output, anchor, targets, ROLLING_GAMMA,
                                                   weight=weight)['anchor_kl'] for weight, anchor in anchors)}

        return loss

    return objective


def salience_objective(prior_count):
    def objective(window):
        targets = mx.array(window.target)
        weight = mx.array([SALIENCE_REPLAY_WEIGHT - 1 if index < prior_count else 0.0
                           for index in window.document_ids])[:, None]

        def loss(output):
            nll = -mx.take_along_axis(log_probs(output), targets[..., None], axis=-1)[..., 0]
            return {'replay_ce': weight * nll}

        return loss

    return objective


def assert_adapter_detached(model, state, raw, reference):
    deltas = [mx.max(mx.abs(actual - base)).item()
              for actual, base in zip(raw, reference[:len(raw)], strict=True)]
    frozen = all(mx.array_equal(left, right).item()
                 for (_, left), (_, right) in zip(tree_flatten(model.trainable_parameters()),
                                                  tree_flatten(state[0]), strict=True))
    if not deltas or any(delta != 0.0 for delta in deltas) or not frozen or suite.step(model) != state[1]['step'].item():
        raise RuntimeError('adapter detachment failed to restore the exact warmup logits')
    return max(deltas)


def trajectory(config, state, seed, method, prior, sequence, target, lanes, before, reference, ewc=None):
    options = config
    if method == SLEEP:
        options = {**config, 'consolidation': asdict(ConsolidationConfig(
            capacity=v3.FULL_BUFFER_DOCS * v3.DOC_BYTES, seed=seed,
        ))}
    model = Model(options)
    cl.restore_training(model, *state)
    adapter = rolling = origin = reservoir = micro = rarity = None
    if method == ADAPTER:
        adapter = cl.DecoderAdapter(model, suite.modular.RANK, seed)
        model.optimizer.opt.state = {'step': model.optimizer.opt.state['step']}
    if method == ROLLING:
        rolling = v3.language_teacher(config, state[0])
        origin = v3.language_teacher(config, state[0])
        rarity = RarityBuffer(seed, model.aux['vocab'])
        rarity.extend(prior)
    if method in (REPLAY, SLEEP):
        reservoir = v3.Reservoir(v3.FULL_BUFFER_DOCS, seed)
        reservoir.extend(prior)
    if method == SALIENCE:
        micro = SalienceBuffer(seed)
        micro.extend(prior)

    for number, night in enumerate(sequence, start=1):
        start = perf_counter()
        docs = tuple(reservoir.entries) if reservoir is not None else ()
        if micro is not None:
            docs = micro.documents
        elif rarity is not None:
            docs = rarity.documents
        objective = None
        wake_prior = wake_shift = wake_bytes = teacher_recurrent_bytes = 0
        if method == SLEEP:
            past = v3.wake_logits(model, docs, None)
            current = v3.wake_logits(model, night.shift, None)
            anchors = tuple(mx.concatenate((old, new)) for old, new in zip(past, current, strict=True))
            mx.eval(anchors)
            del past, current
            wake_prior, wake_shift = len(docs) * v3.DOC_BYTES, len(night.shift) * v3.DOC_BYTES
            wake_bytes = sum(array.nbytes for array in anchors)
            objective = v3.objective_for(v3.UNIFORM_KL, (), anchors)
            del anchors
        if rolling is not None:
            rolling.update(model.trainable_parameters())
            teachers = ((1.0, rolling),) if number == 1 else ((ROLLING_ORIGIN_SHARE, origin),
                                                               (1 - ROLLING_ORIGIN_SHARE, rolling))
            objective = rolling_objective(teachers)
        if micro is not None:
            objective = salience_objective(len(docs))
        windows = v3.document_schedule(docs, night.shift, lanes, target)
        training = suite.train(
            model, windows, target.updates, expected_replay_tokens=target.replay_docs * v3.DOC_BYTES,
            adapter=adapter, objective=objective, after_update=None if ewc is None else lambda: ewc.pull(model),
        )
        del objective, windows, docs
        if reservoir is not None:
            reservoir.extend(night.shift)
        if micro is not None:
            micro.extend(night.shift)
        if rarity is not None:
            rarity.extend(night.shift)

        parameter_bytes = suite.tensor_bytes(model.trainable_parameters())
        optimizer_bytes = suite.tensor_bytes(model.optimizer.opt.state)
        parameters = optimized = model.count()
        if adapter is not None:
            optimized = sum(value.size for _, value in tree_flatten(adapter.parameters()))
            parameters += optimized
            parameter_bytes += suite.tensor_bytes(adapter.parameters())
            optimizer_bytes += suite.tensor_bytes(adapter.optimizer_state)
        anchor_bytes = 0 if ewc is None else ewc.nbytes
        if rolling is not None:
            for teacher in (origin, rolling):
                teacher_recurrent_bytes += suite.tensor_bytes(teacher.snapshot())
                teacher.reset()
                anchor_bytes += suite.tensor_bytes(teacher.optimizer.opt.state) + suite.tensor_bytes(teacher.snapshot())
            # The first rolling teacher shares the exact origin weights.
            anchor_bytes += suite.tensor_bytes(origin.trainable_parameters()) * min(number, 2)
        buffer_bytes = sum(map(len, reservoir.entries)) if reservoir is not None else 0
        buffer_state_bytes = 0
        if reservoir is not None:
            # MT19937 words and index, plus the reservoir's arrival count.
            buffer_state_bytes = 4 * (len(reservoir.random.getstate()[1]) + 1)
        if micro is not None:
            buffer_bytes = micro.nbytes
            buffer_state_bytes = 8
        if rarity is not None:
            buffer_bytes = rarity.nbytes
            buffer_state_bytes = 8
        memory = {
            'parameter_bytes': parameter_bytes, 'optimizer_bytes': optimizer_bytes,
            'recurrent_bytes': suite.tensor_bytes(model.snapshot()), 'buffer_bytes': buffer_bytes,
            'buffer_state_bytes': buffer_state_bytes,
            'anchor_bytes': anchor_bytes,
            'fast_decoder_bytes': model.aux['vocab'] * model.config['dim'] * mx.float32.size if method == SLEEP else 0,
        }
        retained = sum(memory.values())
        row = {
            'night': number, 'training': {
                **target.report(), **training, **memory, 'parameters': parameters, 'optimized_parameters': optimized,
                'retained_bytes': retained,
                'retained_aux_bytes': buffer_bytes + buffer_state_bytes + anchor_bytes + memory['fast_decoder_bytes'],
                'wake_prior_targets': wake_prior, 'wake_shift_targets': wake_shift,
                'wake_anchor_bytes': wake_bytes, 'teacher_working_recurrent_bytes': teacher_recurrent_bytes,
                'salience_scored_targets': (len(night.shift) + (len(prior) if number == 1 else 0))
                * v3.DOC_BYTES if micro is not None else 0,
            },
            'timing': {'wall_seconds': perf_counter() - start},
        }
        names = tuple(fact.name for fact in night.latest)
        after, raw = v3.probe(model, names, adapter, capture_base=adapter is not None)
        row['scores'] = v3.score(night, before, after)
        if adapter is not None:
            row['adapter_detach_max_abs_logit_delta'] = assert_adapter_detached(model, state, raw, reference)
        before = after
        yield row


def experiments(seed, architecture, config, prior, sequence, progress):
    checkpoint.seed(seed)
    base = Model(config)
    warmup = tuple(suite.windows(prior, batched(range(len(prior)), suite.BATCH)))
    suite.train(base, warmup, suite.WARMUP_UPDATES)
    state = base.trainable_parameters(), base.optimizer.opt.state
    names = tuple(fact.name for fact in sequence[-1].latest)
    before, reference = v3.probe(base, names, capture_base=True)
    ewc = DecoupledEWC(base, prior)
    for method in METHODS:
        for target, views in paths(method).items():
            start = perf_counter()
            lanes = replay_lanes(method, views[0])
            nights = list(trajectory(config, state, seed, method, prior, sequence, target, lanes, before, reference,
                                     ewc=ewc if method == EWC else None))
            if progress is not None:
                progress(f'{seed} {architecture} / {method} / {", ".join(views)}: {perf_counter() - start:.2f} s')
            yield {'seed': seed, 'architecture': architecture, 'method': method, 'views': views, 'nights': nights}


def run(seeds, nights, *, freeze=None, progress=None):
    seeds = benchmark.validate_seeds(None, seeds)
    validation.require(type(nights) is int and nights in HORIZONS, 'nights must be 4 or 8')
    if set(seeds).intersection(SEEDS):
        validation.require(set(seeds) <= set(SEEDS) and nights == HORIZONS[-1],
                           'held-out shards require only held-out seeds and eight nights')
        validation.require(isinstance(freeze, str) and len(freeze) == 40
                           and all(ch in '0123456789abcdef' for ch in freeze),
                           'held-out shards require a full lowercase --freeze SHA')
    else:
        validation.require(freeze is None, '--freeze is reserved for held-out seeds')
    config = protocol()
    horizons = [horizon for horizon in HORIZONS if horizon <= nights]
    start = perf_counter()
    rows = []
    with mx.stream(mx.cpu), checkpoint.preserve_seed():
        for seed in seeds:
            prior, sequence = v3.corpus(seed, nights)
            for architecture, options in config['models'].items():
                rows.extend(experiments(seed, architecture, options, prior, sequence, progress))
    return report(config, horizons, seeds, rows, freeze, perf_counter() - start)


def digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(canonical.encode('utf-8')).hexdigest()


def report(config, horizons, seeds, rows, freeze, wall_seconds):
    architecture_order = {name: index for index, name in enumerate(ARCHITECTURES)}
    method_order = {name: index for index, name in enumerate(METHODS)}
    view_order = {name: index for index, name in enumerate(VIEWS)}
    rows = sorted(rows, key=lambda row: (row['seed'], architecture_order[row['architecture']],
                                          method_order[row['method']], view_order[row['views'][0]]))
    counts = [night['training']['parameters'] for row in rows for night in row['nights']]
    validation.require(counts and min(counts) > 0, 'parameter counts must be positive')
    gap = 100 * (max(counts) / min(counts) - 1)
    if gap > 5:
        raise RuntimeError('parameter gap exceeds 5%')
    scientific_rows = [
        {**row, 'nights': [{key: value for key, value in night.items() if key != 'timing'} for night in row['nights']]}
        for row in rows
    ]
    summary = summarize(scientific_rows, horizons)
    content = {
        'schema_version': SCHEMA, 'benchmark': BENCHMARK, 'protocol': config,
        'seeds': sorted(seeds), 'horizons': horizons, 'freeze_commit': freeze, 'max_min_parameter_gap_pct': gap,
        'runs': scientific_rows, 'summary': summary,
    }
    return {
        **content, 'runs': rows, 'summary_sha256': digest(summary), 'content_sha256': digest(content),
        'timing': {'shard_wall_seconds_sum': wall_seconds},
    }


def summarize(rows, horizons):
    groups = {}
    for row in rows:
        for view, horizon in product(row['views'], horizons):
            key = (view, horizon, row['architecture'], row['method'])
            groups.setdefault(key, []).append(row['nights'][horizon - 1])
    result = []
    for (view, horizon, architecture, method), group in groups.items():
        summary = {
            'view': view, 'night': horizon, 'architecture': architecture, 'method': method,
            'scores': scaled.aggregate([row['scores'] for row in group], group[0]['scores']),
            'training': scaled.aggregate([row['training'] for row in group], group[0]['training']),
        }
        if method == ADAPTER:
            summary['adapter_detach_max_abs_logit_delta'] = max(
                row['adapter_detach_max_abs_logit_delta'] for row in group
            )
        result.append(summary)
    return result


def validate_shard(shard):
    validation.require(shard['schema_version'] == SCHEMA and shard['benchmark'] == BENCHMARK,
                       'expected a cl-suite-v4 shard')
    seeds = benchmark.validate_seeds(None, shard['seeds'])
    horizons = shard['horizons']
    validation.require(horizons in ([HORIZONS[0]], list(HORIZONS)), 'invalid shard horizons')
    expected = {(seed, architecture, method, tuple(views)) for seed, architecture, method in
                product(seeds, ARCHITECTURES, METHODS) for views in paths(method).values()}
    for row in shard['runs']:
        key = row['seed'], row['architecture'], row['method'], tuple(row['views'])
        validation.require(key in expected, 'unexpected or duplicate trajectory in shard')
        expected.remove(key)
        nights = row['nights']
        validation.require([night['night'] for night in nights] == list(range(1, horizons[-1] + 1)),
                           'invalid night sequence in shard')
        if row['method'] == ADAPTER:
            validation.require(all(night['adapter_detach_max_abs_logit_delta'] == 0.0 for night in nights),
                               'nonzero adapter detach delta in shard')
    validation.require(not expected, 'missing trajectories in shard')
    seconds = shard['timing']['shard_wall_seconds_sum']
    validation.require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
                       'invalid shard wall time')
    return seeds


def merge(inputs):
    """Build a report from complete, disjoint seed shards and their raw bytes."""
    config = freeze = horizons = None
    seen, rows, sources = set(), [], []
    for path in inputs:
        raw = path.read_bytes()
        try:
            shard = json.loads(raw)
            seeds = validate_shard(shard)
            if config is None:
                config, horizons, freeze = shard['protocol'], shard['horizons'], shard['freeze_commit']
            validation.require(shard['protocol'] == config, 'shard protocol mismatch')
            validation.require(shard['horizons'] == horizons, 'shard horizon mismatch')
            validation.require(shard['freeze_commit'] == freeze, 'shard freeze mismatch')
            validation.require(seen.isdisjoint(seeds), 'duplicate seeds across shards')
            seen.update(seeds)
            rows.extend(shard['runs'])
            sources.append((sorted(seeds), sha256(raw).hexdigest(), shard['timing']['shard_wall_seconds_sum']))
        except (KeyError, TypeError, ValueError) as error:
            validation.require(False, f'invalid shard structure: {error}')
    validation.require(config == json.loads(json.dumps(protocol())), 'no shards or unknown v4 protocol')
    if freeze is not None or seen.intersection(SEEDS):
        validation.require(isinstance(freeze, str) and len(freeze) == 40
                           and all(ch in '0123456789abcdef' for ch in freeze)
                           and seen == set(SEEDS) and horizons == list(HORIZONS),
                           'frozen merge requires all five held-out seeds and both horizons')
    sources.sort()
    merged = report(protocol(), horizons, seen, rows, freeze, math.fsum(value for _, _, value in sources))
    merged['source_shards'] = [{'seeds': seeds, 'sha256': hash_value} for seeds, hash_value, _ in sources]
    return merged


def markdown(result):
    lines = ['# Multi-night continual learning v4', '',
             'Seeds ' + ', '.join(map(str, result['seeds'])), '',
             f"Summary SHA-256 `{result['summary_sha256']}`"]
    columns = ('Architecture', 'Method', 'Latest %', 'Retained %', 'Updated %',
               'Retained bytes', 'Auxiliary bytes', 'Updates', 'Shift epochs')
    lookup = {(row['view'], row['night'], row['architecture'], row['method']): row for row in result['summary']}
    for night, view in product(result['horizons'], VIEWS):
        lines.extend(('', f'## Night {night} · {view}', '', '| ' + ' | '.join(columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(columns)) + ' |'))
        for architecture, method in product(ARCHITECTURES, METHODS):
            row = lookup[view, night, architecture, method]
            scores, training = row['scores'], row['training']
            cells = [
                architecture, method,
                *(f"{scores[key]['mean']:.2f}" for key in ('latest_recall_pct', 'retained_recall_pct', 'updated_recall_pct')),
                *(f"{training[key]['mean']:g}" for key in
                  ('retained_bytes', 'retained_aux_bytes', 'opt_updates', 'shift_epochs')),
            ]
            lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'
