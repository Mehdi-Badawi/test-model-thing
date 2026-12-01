from __future__ import annotations

import math
from dataclasses import replace

import mlx.core as mx
import pytest

from tmt.runtime import checkpoint
from tmt.runtime import three_tier_benchmark as benchmark
from tmt.runtime.consolidation import ConsolidationConfig, Episode
from tmt.util.validation import ValidationError


@pytest.fixture
def gated_model(model_init):
    def create(*, decoder_bias=1.0, layers=1, **options):
        model = model_init({
            'dim': 8, 'layers': layers, 'loss': 'ceonly', 'lr': (1000, 2000, 0.025),
            'consolidation': {
                'capacity': 2, 'context_length': 4, 'fast_lr': 16.0, 'wake_threshold': 1.0,
                'sleep_steps': 16, 'anchor_mode': 'surprise_gated', **options,
            },
        })
        decoder = model.decoder.decode
        decoder.weight = mx.zeros_like(decoder.weight)
        decoder.bias = mx.zeros_like(decoder.bias).at[ord('#')].add(decoder_bias)
        return model
    return create


def memory_state(model):
    return {name: tensor.tolist() for name, tensor in model.consolidation.checkpoint_tensors().items()}


def query(model, context):
    snapshot = model.snapshot()
    model.reset()
    try:
        for token in context:
            _, (logits, _) = model.step(mx.array(token), frozen=True)
        mx.eval(logits)
        return logits
    finally:
        model.restore(snapshot)


def wake(model, current, target, prefix=()):
    metrics = {}
    _, (arrival, _) = model.consolidation.wake_step(model, (current, target, False), prefix, metrics)
    return arrival, metrics


def test_gated_wake_freezes_slow_weights_and_filters_predictable_chatter(gated_model, model_snapshot):
    model = gated_model(decoder_bias=9.0)
    memory_before = memory_state(model)
    snapshot = model_snapshot(model)
    _, chatter = wake(model, 1, ord('#'))
    assert chatter['wake_ce'] < 1.0
    assert chatter['wake_write'] == 0
    assert memory_state(model) == memory_before
    assert model_snapshot(model)['runtime.0.states'] != snapshot['runtime.0.states']
    expected = query(model, (1, 2))

    arrival, fact = wake(model, 2, 42, (1,))
    assert mx.array_equal(arrival, expected).item()
    assert fact['wake_ce'] > 1.0
    assert fact['wake_write'] == 1
    episode, = model.consolidation.memory.episodes
    assert episode.context == (1, 2) and episode.target == 42
    assert memory_before['fast'] != memory_state(model)['fast']
    after = model_snapshot(model)
    assert {k: v for k, v in after.items() if not k.startswith('runtime.')} == {
        k: v for k, v in snapshot.items() if not k.startswith('runtime.')
    }


def test_live_reset_drop_and_distillation_only_transfer(gated_model, monkeypatch):
    model = gated_model()
    memory = model.consolidation
    context, target = (7, 8), 42
    model.step(mx.array(context[0]), frozen=True)
    wake(model, context[-1], target, context[:-1])
    live = query(model, context)
    assert mx.argmax(live).item() == target

    saved = memory.checkpoint_tensors()
    memory.clear_fast()
    reset = query(model, context)
    assert mx.argmax(reset).item() == ord('#')
    assert mx.softmax(live)[target].item() - mx.softmax(reset)[target].item() > 0.75
    memory.restore_tensors(saved)
    assert mx.array_equal(query(model, context), live).item()

    train = model.train_step
    calls = []

    def observe(inputs, terms, **kwargs):
        assert kwargs['include_base_loss'] is False
        result = train(inputs, terms, **kwargs)
        calls.append(set(terms))
        return result

    monkeypatch.setattr(model, 'train_step', observe)
    sleep = memory.sleep(model)
    assert sleep.steps == 16
    assert calls == [{'teacher_kl', 'anchor_kl'}] * sleep.steps
    assert memory.memory.seen == 0 and not memory.memory.episodes
    assert mx.all(memory.checkpoint_tensors()['fast'] == 0).item()
    assert mx.argmax(query(model, context)).item() == target
    assert memory.sleep(model).steps == 0


def test_format_control_only_uses_prior_arrival_kl(gated_model, monkeypatch):
    model = gated_model()
    memory = model.consolidation
    logits = query(model, (1, 2)).astype(mx.float16)
    prior = Episode((1, 2), 3, logits, logits + 1)
    control = memory.format_control((prior,), anchor_only=True)
    wake(model, 10, 11)
    train = model.train_step
    calls = []

    def observe(inputs, terms, **kwargs):
        assert inputs == (2, 3, False)
        assert kwargs['include_base_loss'] is False
        result = train(inputs, terms, **kwargs)
        calls.append(set(terms))
        return result

    monkeypatch.setattr(model, 'train_step', observe)
    report = memory.sleep(model, control=control)
    assert report.teacher_kl == 0.0
    assert calls == [{'anchor_kl'}] * report.steps


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('key', [
    'c.fast', 'c.arrival', 'c.teacher', 'm.blocks.1.states',
    'm.blocks.1.decaytrace', 'm.blocks.1.embedrows',
])
def test_nonfinite_runtime_rejected_before_save_load_or_restore(tmp_path, gated_model, model_snapshot, key, bad):
    path = tmp_path / 'model.safetensors'
    corrupt_path = tmp_path / 'corrupt.safetensors'
    model = gated_model(layers=2)
    model.train_step((5, 6, False))  # Populate both sets of eligibility traces.
    wake(model, 7, 8, (5,))
    checkpoint.save(path, model, model.config, None)
    original = path.read_bytes()
    tensors = mx.load(path)
    corrupt = mx.full(tensors[key].shape, bad, dtype=tensors[key].dtype)
    tensors[key] = corrupt
    meta = checkpoint.dump_headers(model.config, None)
    mx.save_safetensors(corrupt_path, tensors, metadata={'tmt': meta})
    with pytest.raises(ValidationError, match='finite'):
        checkpoint.load(corrupt_path)

    initial, memory = model_snapshot(model), memory_state(model)
    if key.startswith('c.'):
        name = key[2:]
        saved = model.consolidation.checkpoint_tensors()
        candidate = {**saved, 'fast': mx.zeros_like(saved['fast']), name: corrupt}
        with pytest.raises(ValidationError, match='finite'):
            model.consolidation.restore_tensors(candidate)
        assert memory_state(model) == memory
        assert mx.array_equal(saved[name], model.consolidation.checkpoint_tensors()[name]).item()
        if name == 'fast':
            model.consolidation._fast = corrupt
        else:
            entry, = model.consolidation.memory.episodes
            fields = {'arrival': entry.arrival, 'teacher': entry.teacher, name: corrupt[0]}
            model.consolidation.memory._episodes[0] = Episode(entry.context, entry.target, **fields)
    else:
        name = key.split('.')[-1]
        candidate = model.snapshot()
        candidate[0]['states'] = mx.zeros_like(candidate[0]['states'])
        candidate[1][name] = corrupt
        with pytest.raises(ValidationError, match='finite'):
            model.restore(candidate)
        assert model_snapshot(model) == initial
        setattr(model.blocks[1], name, corrupt)
    with pytest.raises(ValidationError, match='finite'):
        checkpoint.save(path, model, model.config, None)
    assert path.read_bytes() == original


def test_gated_checkpoint_resumes_mid_sequence(tmp_path, gated_model, model_snapshot):
    path = tmp_path / 'model.safetensors'
    model = gated_model(decoder_bias=7.0)
    wake(model, 4, 5)
    wake(model, 5, 6, (4,))
    checkpoint.save(path, model, model.config, None)
    resumed, config = checkpoint.load(path)
    assert config == model.config
    assert memory_state(resumed) == memory_state(model)
    assert model_snapshot(resumed) == model_snapshot(model)
    for current, target, prefix in [(6, 7, (4, 5)), (7, ord('#'), (4, 5, 6)), (8, 9, (4, 5, 6, 7))]:
        expected, expected_metrics = wake(model, current, target, prefix)
        actual, metrics = wake(resumed, current, target, prefix)
        assert mx.array_equal(actual, expected).item()
        assert metrics == expected_metrics
    assert memory_state(resumed) == memory_state(model)
    assert resumed.consolidation.sleep(resumed) == model.consolidation.sleep(model)
    assert model_snapshot(resumed) == model_snapshot(model)
    assert memory_state(resumed) == memory_state(model)


@pytest.mark.parametrize('options,pattern', [
    ({'wake_gate': 'unknown'}, 'wake_gate'),
    ({'wake_gate': 'learnability_gain'}, 'wake_threshold'),
    ({'wake_min_gain': math.nan}, 'wake_min_gain'),
    ({'wake_max_post_loss': 0.0}, 'wake_max_post_loss'),
    ({'wake_min_recurrence': 1}, 'wake_min_recurrence'),
    ({'three_tier_sleep_prior_ratio': 1.0}, 'prior_ratio'),
    ({'three_tier_sleep_prior_ratio': 0.5, 'sleep_steps': 1}, 'sleep steps'),
    ({'sleep_distinct_wake': 'yes'}, 'sleep_distinct_wake'),
    ({'sleep_objective': 'unknown'}, 'sleep_objective'),
    ({'sleep_objective': 'prior_anchor_kl'}, 'prior ratio'),
    ({'sleep_teacher_temperature': math.nan}, 'sleep_teacher_temperature.*finite'),
    ({'sleep_teacher_temperature': math.inf}, 'sleep_teacher_temperature.*finite'),
    ({'sleep_teacher_temperature': 0}, 'sleep_teacher_temperature.*positive'),
    ({'sleep_teacher_temperature': 2}, 'sleep_teacher_temperature requires prior_anchor_kl'),
    ({'sleep_prior_temperature': math.inf}, 'sleep_prior_temperature.*finite'),
])
def test_invalid_gate_or_rehearsal_config(options, pattern):
    with pytest.raises(ValidationError, match=pattern):
        ConsolidationConfig(**options)


def test_learnability_rejects_high_post_loss_then_writes_compressible_target(gated_model):
    model = gated_model(wake_gate='learnability_gain', fast_lr=4.0)
    initial = memory_state(model)
    decoder = model.decoder.decode
    decoder.bias = decoder.bias.at[40].add(-30.0).at[41].add(2.0)
    _, rare = wake(model, 2, 40)
    assert rare['wake_gain'] >= model.consolidation.config.wake_min_gain
    assert rare['wake_post_ce'] > model.consolidation.config.wake_max_post_loss
    assert rare['wake_write'] == rare['wake_promote'] == 0
    assert memory_state(model) == initial

    model.reset()
    model.step(mx.array(1), frozen=True)
    _, fact = wake(model, 2, 41, (1,))
    assert fact['wake_gain'] >= model.consolidation.config.wake_min_gain
    assert fact['wake_post_ce'] < model.consolidation.config.wake_max_post_loss
    assert fact['wake_write'] == fact['wake_promote'] == 1
    assert model.consolidation.memory.episodes[0].target == 41


def test_learnability_requires_gain_as_well_as_post_loss(gated_model):
    model = gated_model(wake_gate='learnability_gain', wake_min_gain=10.0)
    initial = memory_state(model)
    _, metrics = wake(model, 2, 41)
    assert metrics['wake_ce'] > model.consolidation.config.wake_threshold
    assert metrics['wake_post_ce'] < model.consolidation.config.wake_max_post_loss
    assert metrics['wake_write'] == metrics['wake_promote'] == 0
    assert memory_state(model) == initial


def test_recurrence_tracks_context_and_target_with_bounded_checkpointable_history(tmp_path, gated_model):
    model = gated_model(wake_gate='recurrence_surprise')

    def observe(candidate, prefix, target):
        candidate.reset()
        candidate.step(mx.array(prefix), frozen=True)
        _, metrics = wake(candidate, 7, target, (prefix,))
        assert metrics['wake_write'] == metrics['wake_promote']
        return metrics['wake_write']

    assert observe(model, 4, 40) == observe(model, 5, 40) == 0
    assert observe(model, 4, 41) == 0  # Evicts the oldest pattern, even with the same target input.
    assert model.consolidation.memory.seen == 0
    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, model, model.config, None)
    resumed, _ = checkpoint.load(path)
    for candidate in (model, resumed):
        assert observe(candidate, 4, 40) == 0
        assert observe(candidate, 4, 41) == 1
        episode, = candidate.consolidation.memory.episodes
        assert episode.context == (4, 7) and episode.target == 41
    assert memory_state(model) == memory_state(resumed)
    assert resumed.consolidation.sleep(resumed).steps == 16
    assert memory_state(resumed)['recurrences'] == []


def test_recurrence_still_requires_surprise(gated_model):
    model = gated_model(decoder_bias=9.0, wake_gate='recurrence_surprise')
    for _ in range(3):
        _, metrics = wake(model, 7, ord('#'))
        assert metrics['wake_write'] == metrics['wake_promote'] == 0
    assert model.consolidation.memory.seen == 0


def test_two_stage_gate_uses_learnability_on_first_arrival_and_slow_surprise_on_repeat(tmp_path, gated_model):
    model = gated_model(wake_gate='recurrence_learnability', fast_lr=4.0, wake_threshold=1.5)
    model.decoder.decode.bias = model.decoder.decode.bias.at[40].add(-30.0).at[41].add(2.0)
    _, first = wake(model, 2, 40)
    assert first['wake_post_ce'] > model.consolidation.config.wake_max_post_loss
    assert first['wake_write'] == first['wake_promote'] == 0
    model.reset()
    _, learnable = wake(model, 3, 41)
    assert learnable['wake_write'] == learnable['wake_promote'] == 1
    assert learnable['wake_post_ce'] < model.consolidation.config.wake_threshold

    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, model, model.config, None)
    resumed, _ = checkpoint.load(path)
    for candidate in (model, resumed):
        candidate.reset()
        _, repeat = wake(candidate, 3, 41)
        assert repeat['wake_ce'] < candidate.consolidation.config.wake_threshold
        assert repeat['wake_write'] == repeat['wake_promote'] == 1
        assert 'wake_post_ce' not in repeat
    assert memory_state(model) == memory_state(resumed)


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_two_stage_gate_rejects_nonfinite_slow_surprise_before_commit(gated_model, monkeypatch, bad):
    model = gated_model(wake_gate='recurrence_learnability')
    memory = model.consolidation
    wake(model, 2, 40)
    before = memory_state(model)
    step = model.step

    def corrupted_step(*args, **kwargs):
        state, (logits, stop) = step(*args, **kwargs)
        return state, (logits.at[40].add(bad), stop)

    # Keep live surprise finite to exercise the repeated-arrival slow check.
    monkeypatch.setattr(model, 'step', corrupted_step)
    monkeypatch.setattr(memory, 'predict', lambda features, logits: mx.zeros_like(logits))
    with pytest.raises(ValidationError, match='wake slow surprise.*finite'):
        wake(model, 2, 40)
    assert memory_state(model) == before


@pytest.mark.parametrize('objective', ['episode_kl', 'ce_replay', 'prior_anchor_kl'])
def test_two_stage_benchmark_labels_do_not_affect_adaptation_and_budget(tmp_path, monkeypatch, objective):
    seed = benchmark.SEEDS[0]
    path = tmp_path / 'warmup.safetensors'
    options = dict(
        wake_gate='recurrence_learnability', three_tier_sleep_prior_ratio=0.625,
        sleep_distinct_wake=True, sleep_objective=objective,
    )
    candidates = {'candidate': options}
    original = benchmark.run_seed(seed, path, candidates=candidates)['arms']['candidate']
    arrivals, replay = benchmark.wake_stream(seed)
    rename = dict(zip(benchmark.KINDS, reversed(benchmark.KINDS), strict=True))

    def relabel(examples):
        return [replace(example, kind=rename[example.kind]) for example in examples]

    monkeypatch.setattr(benchmark, 'wake_stream', lambda _: (relabel(arrivals), relabel(replay)))
    renamed = benchmark.run_seed(seed, path, candidates=candidates)['arms']['candidate']
    assert renamed['counts'] == {rename[kind]: counts for kind, counts in original['counts'].items()}
    for phase in ('live', 'reset'):
        assert renamed[phase]['scores'] == original[phase]['scores']
        assert renamed[phase]['slow_updates'] == original[phase]['slow_updates'] == 0
    assert renamed['scores'] == original['scores']
    assert renamed['sleep'] == original['sleep']
    assert renamed['slow_updates'] == original['slow_updates'] == 128
    assert (original['sleep']['prior_steps'], original['sleep']['wake_steps']) == (80, 48)
    if objective == 'ce_replay':
        assert original['sleep']['teacher_kl'] == original['sleep']['anchor_kl'] == 0
        assert original['sleep']['loss'] > 0


def test_distinct_wake_replay_keeps_the_strongest_teacher_per_pattern(gated_model, monkeypatch):
    model = gated_model(capacity=4, sleep_distinct_wake=True, sleep_steps=6)
    memory = model.consolidation
    logits = query(model, (2,)).astype(mx.float16)
    strong = logits.at[40].add(8.0)
    memory.memory.add(Episode((2,), 40, logits, strong))
    memory.memory.add(Episode((2,), 40, logits, logits))
    memory.memory.add(Episode((2,), 41, logits, logits))
    distill = memory._distill
    replayed = []

    def observe(student, episode, **kwargs):
        replayed.append((episode.target, episode.teacher[episode.target].item()))
        return distill(student, episode, **kwargs)

    monkeypatch.setattr(memory, '_distill', observe)
    assert memory.sleep(model).wake_steps == 6
    assert replayed.count((40, strong[40].item())) == 3
    assert replayed.count((41, logits[41].item())) == 3


def test_balanced_sleep_round_trips_anchors_and_interleaves_exact_quota(tmp_path, gated_model, monkeypatch):
    model = gated_model(three_tier_sleep_prior_ratio=0.4, sleep_steps=7)
    logits = query(model, (1, 2)).astype(mx.float16)
    model.consolidation.set_sleep_prior((Episode((1, 2), 3, logits, logits + 1),))
    wake(model, 10, 11)
    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, model, model.config, None)
    model, _ = checkpoint.load(path)
    memory = model.consolidation
    before = memory_state(model)
    train = model.train_step
    calls = []

    def observe(inputs, terms, **kwargs):
        assert kwargs['include_base_loss'] is False
        result = train(inputs, terms, **kwargs)
        calls.append((inputs[1], set(terms)))
        return result

    monkeypatch.setattr(model, 'train_step', observe)
    report = memory.sleep(model)
    assert (report.steps, report.wake_steps, report.prior_steps) == (7, 4, 3)
    anchor, wake_loss = (3, {'anchor_kl'}), (11, {'anchor_kl', 'teacher_kl'})
    assert calls == [wake_loss, wake_loss, anchor, wake_loss, anchor, wake_loss, anchor]
    assert {k: v for k, v in memory_state(model).items() if k.startswith('prior_')} == {
        k: v for k, v in before.items() if k.startswith('prior_')
    }
    assert not memory.memory.episodes
    assert mx.all(memory.checkpoint_tensors()['fast'] == 0).item()


def test_balanced_sleep_requires_anchors_and_can_rehearse_without_writes(gated_model):
    model = gated_model(three_tier_sleep_prior_ratio=0.5)
    memory = model.consolidation
    with pytest.raises(ValidationError, match='requires prior anchors'):
        memory.sleep(model)
    logits = query(model, (1,)).astype(mx.float16)
    memory.set_sleep_prior((Episode((1,), 2, logits, logits),))
    report = memory.sleep(model)
    assert (report.steps, report.wake_steps, report.prior_steps) == (16, 0, 16)


def test_prior_anchor_kl_uses_frozen_prior_and_final_live_teachers(tmp_path, gated_model, monkeypatch):
    model = gated_model(
        three_tier_sleep_prior_ratio=0.5, sleep_objective='prior_anchor_kl', sleep_teacher_temperature=2.0,
        sleep_prior_temperature=4.0,
    )
    logits = query(model, (9,)).astype(mx.float16)
    prior = Episode((9,), 41, logits, logits.at[41].add(30.0))
    model.consolidation.set_sleep_prior((prior,))
    wake(model, 2, 42)
    wake(model, 3, 43)
    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, model, model.config, None)
    model, _ = checkpoint.load(path)
    memory = model.consolidation
    expected = {ep.target: query(model, ep.context).astype(mx.float16) for ep in memory.memory.episodes}
    assert any(not mx.array_equal(ep.teacher, expected[ep.target]).item() for ep in memory.memory.episodes)

    train, distill = model.train_step, memory._distill_reference
    calls, references = [], []

    def observe_train(inputs, terms, **kwargs):
        assert kwargs['include_base_loss'] is False
        loss, (student, stop) = train(inputs, terms, **kwargs)
        episode, teacher_only = references[-1]
        if teacher_only:
            teacher = expected[episode.target]
            assert mx.array_equal(episode.teacher, teacher).item()
            scale = 2
            metric = 'teacher_kl'
        else:
            teacher = prior.arrival
            scale = 4
            metric = 'anchor_kl'
        reference = mx.softmax(teacher.astype(mx.float32) / scale)
        prediction = mx.softmax(student / scale)
        kl = mx.sum(reference * (mx.log(reference) - mx.log(prediction)))
        assert terms[metric] == pytest.approx(scale**2 * kl.item(), abs=1e-5)
        calls.append((inputs[1], set(terms)))
        return loss, (student, stop)

    def observe_teacher(student, episode, *, prior):
        references.append((episode, not prior))
        return distill(student, episode, prior=prior)

    monkeypatch.setattr(model, 'train_step', observe_train)
    monkeypatch.setattr(memory, '_distill_reference', observe_teacher)
    step = model.optimizer.opt.state['step'].item()
    report = memory.sleep(model)
    assert (report.steps, report.prior_steps, report.wake_steps) == (16, 8, 8)
    assert model.optimizer.opt.state['step'].item() == step + 16
    assert calls[1::2] == [(41, {'anchor_kl'})] * 8
    assert {target for target, _ in calls[::2]} == {42, 43}
    assert all(terms == {'teacher_kl'} for _, terms in calls[::2])
    assert not memory.memory.episodes and mx.all(memory.checkpoint_tensors()['fast'] == 0).item()
    assert mx.array_equal(memory.checkpoint_tensors()['prior_arrival'][0], prior.arrival).item()


@pytest.mark.parametrize('bad', [math.nan, math.inf, 1e6])
def test_prior_anchor_kl_rejects_nonfinite_live_teacher_before_updates(gated_model, model_snapshot, monkeypatch, bad):
    model = gated_model(three_tier_sleep_prior_ratio=0.5, sleep_objective='prior_anchor_kl')
    memory = model.consolidation
    logits = query(model, (1,)).astype(mx.float16)
    memory.set_sleep_prior((Episode((1,), 2, logits, logits),))
    wake(model, 3, 4)
    before, stored = model_snapshot(model), memory_state(model)
    step = model.step

    def corrupted_step(*args, **kwargs):
        state, (logits, stop) = step(*args, **kwargs)
        return state, (logits.at[4].add(bad) if kwargs.get('fast', True) else logits, stop)

    monkeypatch.setattr(model, 'step', corrupted_step)
    with pytest.raises(ValidationError, match='live wake teacher logits.*finite'):
        memory.sleep(model)
    assert model_snapshot(model) == before
    assert memory_state(model) == stored
