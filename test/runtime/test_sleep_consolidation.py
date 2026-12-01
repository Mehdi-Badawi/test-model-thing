from __future__ import annotations

import json
import math
import random

import mlx.core as mx
import pytest

from tmt.runtime import checkpoint
from tmt.runtime.consolidation import FormatControl, replay_schedule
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


def test_checkpoint_round_trip_resumes_reservoir(tmp_path, memory_model, model_init, model_snapshot):
    path = tmp_path / 'model.safetensors'
    plain = model_init()
    checkpoint.save(path, plain, plain.config, None)
    assert checkpoint.load(path)[0].consolidation is None
    assert not any(name.startswith('c.') for name in mx.load(path))

    model = memory_model(seed=22)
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


def test_format_control_replays_only_prior_clauses(memory_model, monkeypatch):
    model = memory_model()
    memory = model.consolidation
    with pytest.raises(ValidationError, match='prior-stream'):
        memory.format_control()
    prior = [((1, token), token + 1) for token in (2, 3, 4, 5)]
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


def stream(facts, epochs, seed):
    rng = random.Random(seed)
    examples = []
    for epoch in range(epochs):
        delimiter = b':='[epoch % 2]
        batch = []
        for key, answer in facts:
            batch.extend([((delimiter, key), answer), ((delimiter, key, answer), ord('.'))])
        rng.shuffle(batch)
        examples.extend(batch)
    return examples


def fact_accuracy(model, facts):
    # Score content using a held-out prompt wrapper and a fixed two-label choice.
    outcomes = []
    for key, answer in facts:
        for delimiter in b':=':
            scores = logits(model, (ord('['), delimiter, key))
            outcomes.append(scores[answer].item() > scores[ord('0') + ord('1') - answer].item())
    return sum(outcomes) / len(outcomes)


def format_probability(model, facts):
    return sum(
        mx.softmax(logits(model, (ord(':'), key, answer)))[ord('.')].item() for key, answer in facts
    ) / len(facts)


@pytest.mark.parametrize('seed', [11, 22, 33])
def test_sequential_forgetting_comparison(seed, model_init, tmp_path):
    prior, novel = clauses(b'abcdefgh'), clauses(b'ijklmnop')
    arrivals = stream(novel, 4, seed)
    budget = len(arrivals)
    model = model_init({
        'dim': 12, 'spread': 8, 'loss': 'ceonly', 'lr': (1000, 2000, 0.02),
        'consolidation': {
            'capacity': budget, 'context_length': 4, 'sleep_steps': budget, 'seed': seed,
            'fast_lr': 4.0, 'teacher_weight': 0.5, 'anchor_weight': 0.25,
        },
    }, model_seed=seed)
    for context, target in stream(prior, 10, seed): learn(model, context, target)
    prior_updates = model.optimizer.opt.state['step'].item()
    remember(model, stream(prior, 4, seed))
    model.consolidation.clear_fast()
    initial = fact_accuracy(model, prior)
    path = tmp_path / 'prior.safetensors'
    checkpoint.save(path, model, model.config, None)

    consolidation, _ = checkpoint.load(path)
    remember(consolidation, arrivals)
    replay = replay_schedule(consolidation.consolidation.memory.episodes, budget, seed)

    results = {}
    for arm in ('online', 'replay', 'consolidation', 'FormatControl'):
        if arm == 'consolidation':
            model = consolidation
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
            fact_accuracy(model, prior), fact_accuracy(model, novel), format_probability(model, prior + novel)
        )

    assert initial >= 0.75
    assert all(0.0 <= value <= 1.0 for result in results.values() for value in result)
    print(f'Seed {seed}, prior factual accuracy before stream B {initial:.1%}, {budget} slow updates per arm')
    for arm, (old, new, surface) in results.items():
        print(f'{arm:14} {old:6.1%} {new:6.1%} {surface:6.1%} prior change {(old - initial) * 100:+.1f} pp')
