from __future__ import annotations

import json
import math
import random

import mlx.core as mx
import pytest

from tmt.runtime import checkpoint
from tmt.runtime.consolidation import (
    ConsolidationConfig, Episode, EpisodicMemory, FormatControl, recency_replay_schedule, replay_schedule,
)
from tmt.runtime.runtime import TrainingRun
from tmt.util.validation import ValidationError


@pytest.fixture
def memory_model(model_init):
    def create(*, loss='ceonly', **options):
        return model_init({
            'loss': loss, 'lr': (1000, 2000, 0.025),
            'consolidation': {'capacity': 4, 'context_length': 3, 'sleep_steps': 6, **options},
        })
    return create


def logits(model, context, *, fast=False):
    snapshot = model.snapshot()
    try:
        model.reset()
        for token in context:
            _, (scores, _) = model.step(mx.array(token), frozen=True, fast=fast)
        mx.eval(scores)
        return scores
    finally:
        model.restore(snapshot)


def learn(model, context, target):
    model.reset()
    for token in context[:-1]:
        model.step(mx.array(token), frozen=True, fast=False)
    model.train_step((context[-1], target, target == 256))


def remember(model, examples):
    for context, target in examples:
        model.consolidation.wake_step(model, (context[-1], target, target == 256), context[:-1])


def memory_state(model):
    return {name: value.tolist() for name, value in model.consolidation.checkpoint_tensors().items()}


def test_wake_updates_only_fast_weights(memory_model, model_snapshot):
    model = memory_model(context_length=2)
    memory = model.consolidation
    model.step(mx.array(9), frozen=True)
    state = model_snapshot(model)
    context, target = (3, 4), 8
    before = logits(model, context)

    loss, (arrival, _) = memory.wake_step(model, (4, target, False), (1, 2, 3))
    episode, = memory.memory.episodes
    assert episode.context == context
    assert episode.target == target
    assert episode.arrival.dtype == episode.teacher.dtype == mx.float16
    assert mx.allclose(arrival, before).item()
    assert mx.allclose(episode.arrival.astype(mx.float32), before, atol=0.001).item()
    assert mx.allclose(episode.teacher.astype(mx.float32), logits(model, context, fast=True), atol=0.001).item()
    assert mx.softmax(logits(model, context, fast=True))[target].item() > mx.softmax(before)[target].item()
    assert math.isfinite(loss.item())
    assert model_snapshot(model) == state


def test_reservoir_cap_and_determinism(memory_model):
    examples = [((token,), token + 1) for token in range(20)]
    first, second = memory_model(seed=11), memory_model(seed=11)
    for example in examples:
        for model in (first, second):
            remember(model, [example])
            assert len(model.consolidation.memory.episodes) <= 4
    assert first.consolidation.memory.seen == 20
    assert memory_state(first) == memory_state(second)
    assert len(set(row[1] for row in memory_state(first)['tokens'])) == 4
    assert any(row[1] > 4 for row in memory_state(first)['tokens'])


def test_stratified_reservoir_rebalances_without_cross_session_replacement():
    reservoir = EpisodicMemory[tuple[int, int]](10, 11, session_stratified=True)
    for session, counts in enumerate(((2,), (2, 5), (2, 3, 3), (2, 3, 2, 2)), 1):
        previous = set(reservoir.episodes)
        arrivals = 2 if session == 1 else 20
        for index in range(arrivals):
            reservoir.add((session, index), session=session)
        assert tuple(sum(s == i for s, _ in reservoir.episodes) for i in range(1, session + 1)) == counts
        assert {entry for entry in reservoir.episodes if entry[0] < session} <= previous
        assert reservoir.seen == 2 + (session - 1) * 20


def test_recency_replay_shuffles_within_each_bucket_before_repeating():
    sessions = ((0, 1), (2, 3, 4, 5), (6, 7))
    assert list(recency_replay_schedule((), 9, 4, 11)) == []
    with pytest.raises(ValidationError, match='nonempty session buckets'):
        list(recency_replay_schedule((sessions[0], ()), 9, 4, 11))
    assert list(recency_replay_schedule(sessions[:1], 9, 4, 11)) == list(replay_schedule(sessions[0], 9, 11))
    order = list(recency_replay_schedule(sessions, 9, 4, 11))
    assert order == list(recency_replay_schedule(sessions, 9, 4, 11))
    assert order != list(recency_replay_schedule(sessions, 9, 4, 22))
    first, second, current = ([item for item in order if item in bucket] for bucket in sessions)
    assert len(first) == 3 and set(first) == set(sessions[0])
    assert len(second) == len(set(second)) == 2
    assert len(current) == 4 and sorted(current) == [6, 6, 7, 7]


def test_origin_logits_freeze_after_first_sleep_and_survive_checkpoint(memory_model, tmp_path):
    model = memory_model(origin_anchored=True, session_stratified=True)
    saved = {}
    for session in range(1, 5):
        memory = model.consolidation
        remember(model, [((session, token), token + 1) for token in range(10, 14)])
        if session == 2:
            path = tmp_path / 'pending-origin.safetensors'
            checkpoint.save(path, model, model.config, None)
            before = memory_state(model)
            model, _ = checkpoint.load(path)
            assert memory_state(model) == before
            memory = model.consolidation

        current = [episode for episode in memory.memory.episodes if episode.context[0] == session]
        assert all(episode.origin is None for episode in current)
        for episode in current:
            saved[episode.context] = (episode.arrival.tolist(), episode.teacher.tolist())

        memory.sleep(model)
        for episode in memory.memory.episodes:
            assert episode.origin is not None
            wake = episode.arrival.tolist(), episode.teacher.tolist()
            if episode.context[0] == session:
                assert wake == saved[episode.context]
                expected = logits(model, episode.context).astype(mx.float16)
                assert mx.array_equal(episode.origin, expected).item()
                saved[episode.context] = (*wake, episode.origin.tolist())
            assert (*wake, episode.origin.tolist()) == saved[episode.context]


def test_sleep_distills_into_slow_weights_and_clears_fast(memory_model, model_snapshot):
    model = memory_model()
    model.step(mx.array(11), frozen=True)
    context, target = (40, 41), 42
    memory = model.consolidation
    remember(model, [(context, target)] * 4)
    before = logits(model, context)
    state = model_snapshot(model)
    report = memory.sleep(model)
    after = logits(model, context)

    assert report.steps == model.optimizer.opt.state['step'].item() == 6
    assert report.teacher_kl > 0 and report.anchor_kl > 0
    assert after[target].item() > before[target].item()
    assert mx.allclose(logits(model, context, fast=True), after).item()
    assert {name: value for name, value in model_snapshot(model).items() if name.startswith('runtime.')} == {
        name: value for name, value in state.items() if name.startswith('runtime.')
    }


@pytest.mark.parametrize('temperature', [0.5, 1.0, 2.0])
def test_surprise_gate_weights_the_arrival_kl(memory_model, temperature):
    default = memory_model(teacher_weight=0.5, anchor_weight=0.25).consolidation
    uniform = memory_model(anchor_mode='uniform', teacher_weight=0.5, anchor_weight=0.25).consolidation
    gated = memory_model(
        anchor_mode='surprise_gated', anchor_temperature=temperature, teacher_weight=0.5, anchor_weight=0.25
    ).consolidation
    arrival = mx.array([0.0, -4.0], dtype=mx.float16)
    teacher = mx.array([0.0, 2.0], dtype=mx.float16)
    student = mx.array([1.0, 2.0])
    prior_probs = mx.softmax(arrival.astype(mx.float32)).tolist()
    student_probs = mx.softmax(student).tolist()
    legacy_anchor = 0.25 * sum(p * math.log(p / q) for p, q in zip(prior_probs, student_probs))
    for target, p in enumerate(prior_probs):
        episode = Episode((0,), target, arrival, teacher)
        legacy = {name: value.item() for name, value in default._distill(student, episode).items()}
        explicit = {name: value.item() for name, value in uniform._distill(student, episode).items()}
        actual = gated._distill(student, episode)
        assert legacy == explicit
        assert explicit['anchor_kl'] == pytest.approx(legacy_anchor)
        assert actual['teacher_kl'].item() == explicit['teacher_kl']
        assert actual['anchor_kl'].item() == pytest.approx(explicit['anchor_kl'] * p ** (1 / temperature))


def test_origin_targets_drive_both_kl_terms_with_original_arrival_gate(memory_model):
    memory = memory_model(
        origin_anchored=True, anchor_mode='surprise_gated', teacher_weight=0.5, anchor_weight=0.25,
    ).consolidation
    arrival = mx.array([0.0, -4.0], dtype=mx.float16)
    origin = mx.array([1.0, 2.0], dtype=mx.float16)
    student = mx.array([3.0, 4.0])
    episode = Episode((0,), 1, arrival, arrival, origin)
    terms = memory._distill(student, episode)
    assert terms['teacher_kl'].item() == pytest.approx(0.0, abs=1e-6)
    assert terms['anchor_kl'].item() == pytest.approx(0.0, abs=1e-6)

    shifted_terms = memory._distill(arrival, episode)
    teacher_kl = shifted_terms['teacher_kl'].item() / memory.config.teacher_weight
    assert teacher_kl > 0
    gate = mx.softmax(arrival.astype(mx.float32))[episode.target].item()
    assert shifted_terms['anchor_kl'].item() == pytest.approx(teacher_kl * gate * memory.config.anchor_weight)


def test_dual_anchor_targets_the_previous_slow_model_and_keeps_the_wake_teacher(memory_model, monkeypatch):
    model = memory_model(session_stratified=True, origin_anchored=True, recency_current_steps=2, dual_anchor=True)
    memory = model.consolidation
    # A context can occur in multiple sessions. Only the most recent prior episode gets the new anchor.
    context = (2, 3)
    for target in (4, 5):
        remember(model, [(context, target)])
        memory.sleep(model)
    previous = logits(model, context).astype(mx.float16)
    remember(model, [(context, 6)])
    route = {}
    distill = memory._distill

    def inspect(student, episode, previous_anchor):
        route[episode.target] = previous_anchor
        return distill(student, episode, previous_anchor)

    monkeypatch.setattr(memory, '_distill', inspect)
    memory.sleep(model)
    assert route.keys() == {4, 5, 6}
    assert route[4] is route[6] is None
    assert mx.array_equal(route[5], previous).item()

    recent = memory.memory.episodes_by_session[-2][0]
    terms = distill(previous.astype(mx.float32), recent, previous)
    wake_terms = distill(previous.astype(mx.float32), Episode(context, 5, recent.arrival, recent.teacher))
    assert terms['anchor_kl'].item() == pytest.approx(0.0, abs=1e-6)
    assert terms['teacher_kl'].item() == wake_terms['teacher_kl'].item() > 0


@pytest.mark.parametrize('options', [
    {'anchor_mode': 'unknown'},
    {'anchor_temperature': 0.0},
    {'anchor_temperature': math.inf},
])
def test_invalid_anchor_config(options):
    with pytest.raises(ValidationError, match='anchor'):
        ConsolidationConfig(**options)


@pytest.mark.parametrize('options, error', [
    ({'recency_current_steps': 32}, 'recency_current_steps'),
    ({'session_stratified': True, 'recency_current_steps': 64}, 'recency_current_steps'),
    ({'session_stratified': True, 'recency_current_steps': True}, 'recency_current_steps'),
    ({'session_stratified': True, 'recency_current_steps': 32, 'dual_anchor': True}, 'dual_anchor'),
    ({'session_stratified': True, 'origin_anchored': True, 'dual_anchor': True}, 'dual_anchor'),
])
def test_invalid_recency_config(options, error):
    with pytest.raises(ValidationError, match=error):
        ConsolidationConfig(**options)


def test_failed_sleep_restores_wake_and_optimizer_state(memory_model, model_snapshot, monkeypatch):
    model = memory_model()
    learn(model, (2, 3), 4)
    remember(model, [((2, 3), 4)])
    state, wake = model_snapshot(model), memory_state(model)
    train_step = model.train_step
    updates = 0

    def fail_after_update(*args, **kwargs):
        nonlocal updates
        result = train_step(*args, **kwargs)
        updates += 1
        if updates == 3: raise RuntimeError('interrupted replay')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(model, 'train_step', fail_after_update)
        with pytest.raises(RuntimeError, match='interrupted replay'):
            model.consolidation.sleep(model)
    assert model_snapshot(model) == state
    assert memory_state(model) == wake
    assert model.consolidation.sleep(model).steps == 6


def test_interrupted_origin_capture_rolls_back_sleep(memory_model, model_snapshot, monkeypatch):
    model = memory_model(origin_anchored=True, session_stratified=True)
    remember(model, [((2, 3), 4), ((2, 4), 5)])
    memory = model.consolidation
    before, wake = model_snapshot(model), memory_state(model)
    capture = memory._capture_origin

    def interrupt(model, episode):
        if episode.target == 5: raise KeyboardInterrupt
        return capture(model, episode)

    with monkeypatch.context() as patch:
        patch.setattr(memory, '_capture_origin', interrupt)
        with pytest.raises(KeyboardInterrupt):
            memory.sleep(model)
    assert model_snapshot(model) == before
    assert memory_state(model) == wake
    memory.sleep(model)
    assert all(episode.origin is not None for episode in memory.memory.episodes)


@pytest.mark.parametrize('options', [{}, {'anchor_mode': 'surprise_gated', 'anchor_temperature': 0.5}])
def test_checkpoint_round_trip_resumes_reservoir(tmp_path, memory_model, model_init, model_snapshot, options):
    path = tmp_path / 'model.safetensors'
    plain = model_init()
    checkpoint.save(path, plain, plain.config, None)
    assert checkpoint.load(path)[0].consolidation is None
    assert not any(name.startswith('c.') for name in mx.load(path))

    model = memory_model(seed=22, **options)
    for batch in ([], [((token, 7), token + 1) for token in range(9)]):
        if batch: remember(model, batch)
        checkpoint.save(path, model, model.config, None)
        loaded, config = checkpoint.load(path)
        assert config == model.config
        assert memory_state(loaded) == memory_state(model)
        assert model_snapshot(loaded) == model_snapshot(model)
        assert mx.array_equal(logits(loaded, (2, 7), fast=True), logits(model, (2, 7), fast=True)).item()

    more = [((token, 7), token + 1) for token in range(9, 18)]
    for candidate in (model, loaded): remember(candidate, more)
    assert memory_state(loaded) == memory_state(model)
    assert loaded.consolidation.sleep(loaded) == model.consolidation.sleep(model)
    assert model_snapshot(loaded) == model_snapshot(model)


@pytest.mark.parametrize('anchor_mode', ['uniform', 'surprise_gated'])
def test_format_control_replays_only_prior_clauses(memory_model, model_snapshot, monkeypatch, anchor_mode):
    model = memory_model(anchor_mode=anchor_mode)
    memory = model.consolidation
    with pytest.raises(ValidationError, match='prior-stream'):
        memory.format_control()
    prior = [((1, token), token + 1) for token in (2, 3, 4, 5)]
    reference = memory_model(anchor_mode=anchor_mode)
    remember(reference, prior)
    reference_memory = reference.consolidation
    expected = reference_memory.sleep(reference, control=reference_memory.format_control())

    remember(model, prior)
    control = memory.format_control()
    assert isinstance(control, FormatControl)
    remember(model, [((1, token), token + 1) for token in range(10, 40)])
    assert any(ep.target >= 11 for ep in memory.memory.episodes)

    calls = []
    train_step = model.train_step

    def observe(inputs, *args, **kwargs):
        calls.append(inputs[:2])
        assert kwargs['logit_loss'] is not None
        return train_step(inputs, *args, **kwargs)

    monkeypatch.setattr(model, 'train_step', observe)
    report = memory.sleep(model, control=control)
    assert report.steps == len(calls) == memory.config.sleep_steps
    assert set(calls) == {(context[-1], target) for context, target in prior}
    assert mx.all(memory.checkpoint_tensors()['fast'] == 0).item()
    assert report == expected
    assert model_snapshot(model) == model_snapshot(reference)


def test_training_run_sleeps_and_resumes(tmp_path, memory_model):
    model = memory_model(loss='tmt0', sleep_steps=2)
    data = tmp_path / 'train.txt'
    data.write_bytes(b'abcd')
    path = tmp_path / 'model.safetensors'
    kwargs = dict(
        path=path, data=str(data), eval_data=str(data), config=model.config, merges=None,
        seed=11, updates=3, intervals=(1, 1, 1, 1), sampling=('a', 11, 1),
    )
    first = TrainingRun(**kwargs)
    first.run()
    assert first.completed == first.model.consolidation.memory.seen == 3
    assert first.opt_step == 2
    assert len(list(first.sample_dir.glob('*.bin'))) == 3
    saved, _ = checkpoint.load(path)
    assert mx.all(saved.consolidation.checkpoint_tensors()['fast'] == 0).item()

    resumed = TrainingRun(**kwargs, resume=True)
    resumed.run()
    assert resumed.model.consolidation.memory.seen == 6
    assert resumed.opt_step == 4
    reports = (resumed.manifest_dir / 'sleep.jsonl').read_text().splitlines()
    assert [json.loads(row)['steps'] for row in reports] == [2, 2]


def clauses(subjects):
    return [(key, ord('0') + i % 2) for i, key in enumerate(subjects)]


def stream(facts, epochs, seed, scope=b''):
    rng = random.Random(seed)
    examples = []
    for epoch in range(epochs):
        delimiter = b':='[epoch % 2]
        batch = []
        for key, answer in facts:
            prompt = (*scope, delimiter, key)
            batch.extend([(prompt, answer), ((*prompt, answer), ord('.'))])
        rng.shuffle(batch)
        examples.extend(batch)
    return examples


def fact_accuracy(model, facts, scope=b''):
    # Score content using a held-out prompt wrapper and a fixed two-label choice.
    outcomes = []
    for key, answer in facts:
        for delimiter in b':=':
            scores = logits(model, (ord('['), *scope, delimiter, key))
            outcomes.append(scores[answer].item() > scores[ord('0') + ord('1') - answer].item())
    return sum(outcomes) / len(outcomes)


def format_probability(model, facts, scope=b''):
    return sum(
        mx.softmax(logits(model, (*scope, ord(':'), key, answer)))[ord('.')].item() for key, answer in facts
    ) / len(facts)


@pytest.mark.parametrize('seed', [11, 22, 33])
@pytest.mark.parametrize('regime', ['original', 'scoped_overlap'])
def test_sequential_forgetting_comparison(seed, regime, model_init, model_snapshot, tmp_path):
    prior, novel = clauses(b'abcdefgh'), clauses(b'ijklmnop')
    prior_scope = novel_scope = b''
    if regime == 'scoped_overlap':
        # Both labels can be right for a reused subject because the prompts name the scope.
        prior_scope, novel_scope = b'A', b'B'
        novel[:4] = [(key, ord('0') + ord('1') - answer) for key, answer in prior[:4]]
    arrivals = stream(novel, 4, seed, novel_scope)
    budget = 64
    assert len(arrivals) == budget

    def prepare(anchor_mode):
        model = model_init({
            'dim': 12, 'spread': 8, 'loss': 'ceonly', 'lr': (1000, 2000, 0.02),
            'consolidation': {
                'capacity': budget, 'context_length': 4, 'sleep_steps': budget, 'seed': seed,
                'fast_lr': 4.0, 'teacher_weight': 0.5, 'anchor_weight': 0.25,
                'anchor_mode': anchor_mode, 'anchor_temperature': 1.0,
            },
        }, model_seed=seed)
        for context, target in stream(prior, 10, seed, prior_scope): learn(model, context, target)
        remember(model, stream(prior, 4, seed, prior_scope))
        model.consolidation.clear_fast()
        path = tmp_path / f'{anchor_mode}.safetensors'
        checkpoint.save(path, model, model.config, None)
        return path

    path = prepare('uniform')
    uniform, _ = checkpoint.load(path)
    gated, _ = checkpoint.load(prepare('surprise_gated'))
    assert model_snapshot(uniform) == model_snapshot(gated)
    prior_updates = uniform.optimizer.opt.state['step'].item()
    initial = fact_accuracy(uniform, prior, prior_scope)
    for model in (uniform, gated): remember(model, arrivals)
    assert memory_state(uniform) == memory_state(gated)
    replay = replay_schedule(uniform.consolidation.memory.episodes, budget, seed)

    consolidation_arms = {'consolidation_uniform': uniform, 'consolidation_surprise_gated': gated}
    results = {}
    for arm in ('online', 'replay', *consolidation_arms, 'FormatControl'):
        if arm in consolidation_arms:
            model = consolidation_arms[arm]
        else:
            model, _ = checkpoint.load(path)
        if arm == 'online':
            for context, target in arrivals: learn(model, context, target)
        elif arm == 'replay':
            # The CE comparator gets the identical contexts, targets, and replay order.
            for episode in replay: learn(model, episode.context, episode.target)
        else:
            memory = model.consolidation
            control = memory.format_control() if arm == 'FormatControl' else None
            if control is not None: remember(model, arrivals)
            assert memory.sleep(model, control=control).steps == budget
        assert model.optimizer.opt.state['step'].item() == prior_updates + budget
        results[arm] = (
            fact_accuracy(model, prior, prior_scope),
            fact_accuracy(model, novel, novel_scope),
            (format_probability(model, prior, prior_scope) + format_probability(model, novel, novel_scope)) / 2,
        )

    assert initial >= 0.75
    assert all(0.0 <= value <= 1.0 for result in results.values() for value in result)
    print(f'{regime}, seed {seed}, prior accuracy before stream B {initial:.1%}, {budget} slow updates per arm')
    for arm, (old, new, surface) in results.items():
        print(f'{arm:27} {old:6.1%} {new:6.1%} {surface:6.1%} prior change {(old - initial) * 100:+.1f} pp')
    if regime == 'scoped_overlap':
        assert initial - results['online'][0] > 0.20
