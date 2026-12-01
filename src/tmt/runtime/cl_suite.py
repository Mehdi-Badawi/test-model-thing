"""Matched continual-learning comparisons on synthetic byte streams."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import batched, cycle, islice
import json
import math
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from tmt.model.model import Model
from tmt.runtime import benchmark, checkpoint, cl_benchmark as cl, modular_matrix as modular, scaled_archs as scaled
from tmt.runtime.consolidation import ConsolidationConfig, kl_divergence, log_probs
from tmt.util import validation


SEEDS = modular.SEEDS
BATCH, WIDTH = scaled.BATCH, modular.K
WARMUP_UPDATES, SHIFT_UPDATES = scaled.WARMUP_UPDATES, scaled.SHIFT_UPDATES
ONLINE = 'Online'
REPLAY = '1:1 CE Replay'
SLEEP = 'Wake-to-Sleep Uniform KL'
LWF = 'Plain LwF'
SELECTIVE = 'Selective Conflict-Masked LwF'
TBPTT, ADAPTER = modular.TBPTT, modular.ADAPTER
METHODS = (ONLINE, REPLAY, SLEEP, LWF, SELECTIVE)
LWF_WEIGHT = 1.0
MASK_GAMMA = 2.0
STOP = 256


@dataclass(frozen=True)
class Window:
    current: tuple[tuple[int, ...], ...]
    target: tuple[tuple[int, ...], ...]
    reset: bool
    document_ids: tuple[int, ...]
    offset: int
    replay_tokens: int


def windows(documents, batches, *, prior_count=0):
    """Split complete documents into consecutive windows with identical lane order."""
    for ids in batches:
        lanes = tuple(documents[index] for index in ids)
        targets = tuple(tuple(doc[1:]) + (STOP,) for doc in lanes)
        for start in range(0, scaled.WIDTH, WIDTH):
            end = start + WIDTH
            yield Window(
                tuple(tuple(doc[start:end]) for doc in lanes),
                tuple(row[start:end] for row in targets),
                start == 0, ids, start, WIDTH * sum(index < prior_count for index in ids),
            )


def schedules(prior, shift):
    """Both replay methods traverse the same balanced, seed-ordered documents."""
    n = len(prior)
    prior_ids, shift_ids = range(n), range(n, n + len(shift))
    documents = prior + shift
    if (n != len(shift) or not n or n % BATCH
            or any(len(doc) != scaled.WIDTH for doc in documents)):
        raise RuntimeError('expected equal streams of full document batches')
    balanced = (old + new for old, new in zip(batched(prior_ids, BATCH // 2),
                                              batched(shift_ids, BATCH // 2), strict=True))
    return {
        'warmup': tuple(windows(documents, batched(prior_ids, BATCH))),
        'online': tuple(windows(documents, batched(shift_ids, BATCH))),
        'replay': tuple(windows(documents, balanced, prior_count=n)),
    }


def score_split(corpus):
    prompts = {scaled.PROBE_FORMAT.format(fact.name).encode('ascii')
               for part in cl.PARTITIONS for fact in getattr(corpus, part)}
    overlap = sum(any(doc.startswith(prompt) for doc in corpus.base + corpus.shift) for prompt in prompts)
    if overlap:
        raise RuntimeError('held-out prompts overlap training documents')
    return {'heldout_prompts': len(prompts), 'training_prompt_overlap': overlap}


def evaluate(model, corpus, adapter=None):
    scores, margins = scaled.evaluate(model, corpus, adapter)
    if not all(map(math.isfinite, (*scores.values(), *margins))):
        raise RuntimeError('non-finite held-out score or margin')
    return scores, margins


def lwf_loss(logits, teacher, labels, gamma, *, weight=LWF_WEIGHT):
    """Weight KL by detached opposition to CE on the observed next byte."""
    student = log_probs(logits)
    kl = kl_divergence(student, teacher)
    if gamma:
        def target_probability(logp):
            return mx.exp(mx.take_along_axis(logp, labels[..., None], axis=-1)[..., 0])

        p_student, p_teacher = target_probability(student), target_probability(teacher)
        opposition = mx.maximum(0.0, p_student - p_teacher) / mx.maximum(1e-6, 1.0 - p_student)
        kl *= mx.stop_gradient(mx.exp(-gamma * opposition))
    return {'anchor_kl': weight * kl}


def step(model):
    return model.optimizer.opt.state['step'].item()


def train(model, schedule, updates, *, replay=False, expected_replay_tokens=None, adapter=None, objective=None,
          after_update=None):
    start_step = step(model) if adapter is None else adapter.optimizer_step
    completed = tokens = replay_tokens = 0
    for window in islice(cycle(schedule), updates):
        if (len(window.current) != BATCH or len(window.target) != BATCH
                or any(len(row) != WIDTH for row in (*window.current, *window.target))):
            raise RuntimeError('optimizer window did not match the required batch shape')
        loss = None if objective is None else objective(window)
        if adapter is None:
            model.train_window(window.current, window.target, reset=(window.reset,) * BATCH,
                               logit_loss=loss, check_finite=True)
        else:
            adapter.train_window(model, window.current, window.target, reset=window.reset, logit_loss=loss)
        if after_update is not None:
            after_update()
        completed += 1
        tokens += sum(map(len, window.target))
        replay_tokens += window.replay_tokens
    end_step = step(model) if adapter is None else adapter.optimizer_step
    budget = modular.optimizer_budget(completed, tokens, end_step - start_step, updates, updates * BATCH * WIDTH)
    if expected_replay_tokens is None:
        expected_replay_tokens = tokens // 2 if replay else 0
    if replay_tokens != expected_replay_tokens:
        raise RuntimeError('optimizer replay balance was not met')
    return {**budget, 'step_start': start_step, 'step_end': end_step,
            'replay_tokens': replay_tokens, 'stream_tokens': tokens - replay_tokens}


def tensor_bytes(tree):
    return sum(value.nbytes for _, value in tree_flatten(tree))


def wake(model, prior, shift):
    memory = model.consolidation
    start_step = step(model)
    prior_tokens = memory.wake_documents(model, prior)
    memory.clear_fast()
    shift_tokens = memory.wake_documents(model, shift)
    arrival_count = prior_tokens + shift_tokens
    episodes = memory.memory.episodes
    if (prior_tokens != sum(map(len, prior)) or shift_tokens != sum(map(len, shift))
            or len(episodes) != arrival_count or step(model) != start_step):
        raise RuntimeError('wake arrival or optimizer accounting mismatch')
    return tuple(batched(episodes, scaled.WIDTH)), prior_tokens, shift_tokens


def adaptation(config, state, method, seed, prior, shift, schedule, updates):
    if method == SLEEP:
        config = {**config, 'consolidation': asdict(ConsolidationConfig(
            capacity=sum(map(len, prior + shift)), sleep_steps=updates, seed=seed,
        ))}
    model = Model(config)
    cl.restore_training(model, *state)
    adapter = teacher = objective = None
    wake_prior = wake_shift = auxiliary_bytes = 0
    start = perf_counter()
    if method == ADAPTER:
        adapter = cl.DecoderAdapter(model, modular.RANK, seed)
        # Keep the base step for the freeze check. The adapter owns the only active optimizer.
        model.optimizer.opt.state = {'step': model.optimizer.opt.state['step']}
    elif method in (LWF, SELECTIVE):
        teacher = Model(config)
        teacher.update(state[0])

        def objective(window):
            _, logits = teacher.rollout_window(window.current, reset=window.reset, fast=False)
            labels = mx.array(window.target)
            anchors = log_probs(logits)
            gamma = MASK_GAMMA if method == SELECTIVE else 0.0
            return lambda output: lwf_loss(output, anchors, labels, gamma)

    elif method == SLEEP:
        episodes, wake_prior, wake_shift = wake(model, prior, shift)
        memory = model.consolidation

        def objective(window):
            rows = [episodes[index][window.offset:window.offset + WIDTH] for index in window.document_ids]
            if any(tuple(ep.target for ep in row) != target for row, target in zip(rows, window.target, strict=True)):
                raise RuntimeError('sleep teacher and optimizer targets are misaligned')
            arrival = mx.stack([mx.stack([ep.arrival for ep in row]) for row in rows])
            teacher_logits = mx.stack([mx.stack([ep.teacher for ep in row]) for row in rows])
            return lambda output: memory.distill_logits(output, teacher_logits, arrival)

    training = train(model, schedule, updates, replay=method in (REPLAY, SLEEP),
                     adapter=adapter, objective=objective)
    if method == SLEEP:
        model.consolidation.clear_fast()
    elapsed = perf_counter() - start

    if method == REPLAY:
        auxiliary_bytes = sum(map(len, prior))
    elif method == SLEEP:
        auxiliary_bytes = tensor_bytes(model.consolidation.checkpoint_tensors())
    elif teacher is not None:
        auxiliary_bytes = tensor_bytes(teacher.trainable_parameters()) + tensor_bytes(teacher.snapshot())
    parameters = model.count()
    # Module.parameters() also contains frozen recurrent fields counted by snapshot().
    parameter_bytes = tensor_bytes(model.trainable_parameters())
    optimizer_bytes = tensor_bytes(model.optimizer.opt.state)
    optimized_parameters = parameters
    if adapter is not None:
        optimized_parameters = sum(value.size for _, value in tree_flatten(adapter.parameters()))
        parameters += optimized_parameters
        parameter_bytes += tensor_bytes(adapter.parameters())
        optimizer_bytes += tensor_bytes(adapter.optimizer_state)
    memory = {
        'parameter_bytes': parameter_bytes, 'optimizer_bytes': optimizer_bytes,
        'recurrent_bytes': tensor_bytes(model.snapshot()), 'auxiliary_bytes': auxiliary_bytes,
    }
    return model, adapter, {
        **training, 'wake_tokens': wake_prior + wake_shift, 'wake_prior_tokens': wake_prior,
        'wake_shift_tokens': wake_shift, 'wall_seconds': elapsed,
        'parameters': parameters, 'optimized_parameters': optimized_parameters,
        'memory_bytes': sum(memory.values()), 'memory': memory,
    }


def trial(seed, architecture, corpus, schedule, config, warmup_updates, shift_updates):
    checkpoint.seed(seed)
    base = Model(config)
    start = perf_counter()
    warmup = train(base, schedule['warmup'], warmup_updates)
    warmup['wall_seconds'] = perf_counter() - start
    state = base.trainable_parameters(), tree_map(lambda value: value, base.optimizer.opt.state)
    before = evaluate(base, corpus)

    methods = (*METHODS, TBPTT, ADAPTER) if architecture == 'tmt0' else METHODS
    for method in methods:
        options = {**config, 'tbptt_window': WIDTH} if method == TBPTT else config
        adaptation_schedule = schedule['replay' if method in (REPLAY, SLEEP) else 'online']
        model, adapter, training = adaptation(
            options, state, method, seed, corpus.base, corpus.shift, adaptation_schedule, shift_updates,
        )
        after = evaluate(model, corpus, adapter)
        row = {'seed': seed, 'architecture': architecture, 'method': method, 'warmup': warmup,
               'before': before[0], **cl.arm_result(training, *before, *after)}
        if adapter is not None:
            detached = evaluate(model, corpus)
            frozen = all(mx.array_equal(left, right).item()
                         for (_, left), (_, right) in zip(tree_flatten(model.trainable_parameters()),
                                                          tree_flatten(state[0]), strict=True))
            if not frozen or step(model) != warmup_updates or detached != before:
                raise RuntimeError('adapter detachment did not restore the warmup reference')
            row['detached'] = {'after': detached[0], 'matches_warmup': True}
        yield row


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['architecture'], row['method']), []).append(row)
    return [
        {'architecture': architecture, 'method': method,
         'scores': scaled.aggregate([row['after'] for row in group], group[0]['after']),
         'deltas': scaled.aggregate(group, ('forgetting_delta', 'acquisition_delta', 'obsolete_reversal_rate')),
         'training': scaled.aggregate([row['training'] for row in group],
                                      ('parameters', 'optimized_parameters', 'memory_bytes', 'wall_seconds',
                                       'opt_updates', 'opt_tokens', 'replay_tokens', 'wake_tokens'))}
        for (architecture, method), group in groups.items()
    ]


def run(seeds=SEEDS, warmup_updates=WARMUP_UPDATES, shift_updates=SHIFT_UPDATES, *, progress=None):
    seeds = benchmark.validate_seeds(None, seeds)
    for label, value in (('warmup', warmup_updates), ('shift', shift_updates)):
        validation.require(type(value) is int and value > 0 and value % (scaled.WIDTH // WIDTH) == 0,
                           f'{label} updates must be a positive even integer')
    configs = {name: {**scaled.model_config(name, scaled.LAYERS), 'seq_len': WIDTH} for name in scaled.BLOCKS}
    start = perf_counter()
    rows, splits = [], []
    with checkpoint.preserve_seed():
        for seed in seeds:
            corpus = scaled.make_corpus(seed)
            splits.append({'seed': seed, **score_split(corpus)})
            schedule = schedules(corpus.base, corpus.shift)
            for architecture, config in configs.items():
                begin = perf_counter()
                rows.extend(trial(seed, architecture, corpus, schedule, config, warmup_updates, shift_updates))
                if progress is not None:
                    progress(f'{seed} {architecture}, {perf_counter() - begin:.2f} s')
    counts = [row['training']['parameters'] for row in rows]
    gap = max(counts) / min(counts) - 1
    if gap > 0.05:
        raise RuntimeError('parameter gap exceeds 5%')
    return {
        'schema_version': 1, 'benchmark': 'cl-suite', 'seeds': seeds,
        'protocol': {
            'models': configs, 'batch_size': BATCH, 'seq_len': WIDTH, 'document_bytes': scaled.WIDTH,
            'warmup_updates': warmup_updates, 'shift_updates': shift_updates,
            'warmup_opt_tokens': warmup_updates * BATCH * WIDTH, 'shift_opt_tokens': shift_updates * BATCH * WIDTH,
            'methods': METHODS, 'tbptt_window': WIDTH, 'adapter_rank': modular.RANK,
            'lwf_weight': LWF_WEIGHT, 'selective_mask_gamma': MASK_GAMMA,
            'max_min_parameter_gap_pct': 100 * gap,
        },
        'verification': {'optimizer_budgets_matched': True, 'evaluation_splits': splits},
        'runs': rows, 'summary': summarize(rows), 'wall_seconds': perf_counter() - start,
    }


def json_report(report):
    return json.dumps(report, indent=2, allow_nan=False) + '\n'


def markdown(report):
    def fmt(stat, digits=2, scale=1):
        if stat['mean'] is None:
            return 'n/a (n=0)'
        value = f"{stat['mean'] * scale:,.{digits}f}"
        if stat['std'] is not None:
            value += f" ± {stat['std'] * scale:,.{digits}f}"
        if stat['std'] is None or stat['n'] != len(report['seeds']):
            value += f" (n={stat['n']})"
        return value

    headers = ('Architecture', 'Method', 'Unchanged %', 'New %', 'Updated %', 'Reversed %',
               'Unchanged BPB Δ', 'Parameters', 'Memory bytes', 'Wall s', 'Opt updates', 'Opt tokens')
    table = [headers, ('---',) * len(headers)]
    for row in report['summary']:
        scores, deltas, training = row['scores'], row['deltas'], row['training']
        table.append((
            row['architecture'], row['method'],
            *(fmt(scores[f'{part}_recall_pct'], 1) for part in cl.PARTITIONS),
            fmt(deltas['obsolete_reversal_rate'], 1, 100), fmt(deltas['forgetting_delta'], 3),
            fmt(training['parameters'], 0), fmt(training['memory_bytes'], 0), fmt(training['wall_seconds']),
            fmt(training['opt_updates'], 0), fmt(training['opt_tokens'], 0),
        ))
    seeds = ', '.join(map(str, report['seeds']))
    return (f'## CL suite (seeds {seeds}, mean ± sample SD)\n\n'
            + '\n'.join('| ' + ' | '.join(row) + ' |' for row in table) + '\n')
