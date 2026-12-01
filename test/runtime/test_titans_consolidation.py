import random

import mlx.core as mx
from mlx.utils import tree_flatten
import pytest

from tmt.cli.cli import main
from tmt.runtime import checkpoint, consolidation
from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime.titans_episodic_benchmark import episodes
from tmt.util.validation import ValidationError


TITANS = {
    'block': 'titans', 'loss': 'ceonly', 'titans_learned_memory': True,
    'titans_working_memory': True, 'lr': (0, 24, 0.012),
}


def test_frozen_wake_and_fresh_morning(model_init, model_snapshot, monkeypatch):
    model = model_init(TITANS)
    working = model.blocks[-1]
    working.weights.weight = mx.eye(model.config['dim']) * 0.2
    query = mx.array([[40, 44, 64]])
    context = mx.array([[8, 64, 220, 17, 18]])
    for token in (64, 223):
        model.step(mx.array(token), frozen = True)
    before = model_snapshot(model)
    original = model.blocks[0].sequence
    incoming = []

    def record(x, state, **kwargs):
        incoming.append(state)
        return original(x, state, **kwargs)

    monkeypatch.setattr(model.blocks[0], 'sequence', record)
    scores = consolidation.wake(model, context, query)
    fresh, live, reset = incoming
    assert all(mx.all(value == 0).item() for value in fresh.values())
    assert mx.any(live['M'] != 0).item()
    assert mx.all(reset['M'] == 0).item()
    for name in ('S', 'prevkey'):
        assert mx.array_equal(live[name], reset[name]).item()
    assert not mx.array_equal(scores['live'], scores['reset_M']).item()
    incoming.clear()
    logits = consolidation.morning(model, query)
    alternate = consolidation.morning(model, mx.array([[41, 45, 64]]))
    assert not incoming
    assert not mx.array_equal(logits, alternate).item()  # The recurrent trunk reads the prefix.
    assert model_snapshot(model) == before


def test_sleep_learns_soft_teacher_and_preserves_anchor(model_init):
    model = model_init(TITANS)
    unanchored = model_init(TITANS)
    wake_parameters = dict(tree_flatten(model.blocks[0].trainable_parameters()))
    prior_query = mx.array([[32, 34, 65]])
    new_query = mx.array([[33, 34, 64]])
    teacher = mx.full((1, model.aux['vocab']), -5.0)
    teacher = teacher.at[0, 221].add(12.0).at[0, 222].add(10.0)
    prior = consolidation.morning(model, prior_query)
    before = consolidation.morning(model, new_query)
    new_replay = consolidation.ReplayBatch(new_query, teacher)
    prior_replay = consolidation.ReplayBatch(prior_query, prior)

    def score(logits):
        return mx.softmax(logits, axis = -1)[0, 221].item()

    losses = [consolidation.sleep_step(model, new_replay, prior_replay) for _ in range(24)]
    for _ in range(24):
        consolidation.sleep_step(unanchored, new_replay, new_replay)
    assert losses[-1] < losses[0]
    after = consolidation.morning(model, new_query)
    assert score(after) > score(before)
    anchored_prior = consolidation.morning(model, prior_query)
    unanchored_prior = consolidation.morning(unanchored, prior_query)
    assert consolidation._kl(anchored_prior, prior).item() < consolidation._kl(unanchored_prior, prior).item()
    assert mx.all(model.blocks[0].M == 0).item()
    for key, param in tree_flatten(model.blocks[0].trainable_parameters()):
        assert mx.array_equal(param, wake_parameters[key]).item()


def test_token_scoped_sleep_preserves_prior_logits_and_unselected_moments(model_init, model_snapshot):
    model = model_init(TITANS)
    old_query = mx.array([[32, 34, 65]])
    new_query = mx.array([[32, 34, 64]])
    consolidation.sleep_step(model, consolidation.ReplayBatch(old_query, mx.array([222])))
    old_logits = consolidation.morning(model, old_query)
    new_logits = consolidation.morning(model, new_query)
    replay = consolidation.ReplayBatch(new_query, mx.array([223]))
    before = model_snapshot(model)
    consolidation.sleep_step(model, replay, trainable_tokens = (64,))
    assert mx.array_equal(old_logits, consolidation.morning(model, old_query)).item()
    assert not mx.array_equal(new_logits, consolidation.morning(model, new_query)).item()
    after = model_snapshot(model)
    for key in before:
        if key in ('optimizer.step', 'optimizer.learning_rate'):
            continue
        if 'encoder.embed.weight' in key:
            assert before[key][:64] == after[key][:64] and before[key][65:] == after[key][65:]
        else:
            assert before[key] == after[key]


def test_sleep_resume_with_reconstructed_frozen_teacher(model_init, model_snapshot, tmp_path):
    model = model_init(TITANS)
    origin_path = tmp_path / 'origin.safetensors'
    mid_path = tmp_path / 'middle.safetensors'
    query = mx.array([[32, 34, 64], [33, 34, 65]])
    context = mx.array([[8, 64, 220, 17], [9, 65, 221, 18]])

    def replay(teacher):
        return consolidation.ReplayBatch(query, consolidation.wake(teacher, context, query)['live'])

    checkpoint.save(origin_path, model, model.config, None)
    frozen_replay = replay(model)
    consolidation.sleep_step(model, frozen_replay)
    checkpoint.save(mid_path, model, model.config, None)
    resumed, _ = checkpoint.load(mid_path)
    teacher, _ = checkpoint.load(origin_path)
    rebuilt = replay(teacher)
    assert mx.array_equal(frozen_replay.targets, rebuilt.targets).item()
    for _ in range(3):
        lhs = consolidation.sleep_step(model, frozen_replay)
        rhs = consolidation.sleep_step(resumed, rebuilt)
        assert lhs == pytest.approx(rhs, abs = 1e-7)
    left, right = model_snapshot(model), model_snapshot(resumed)
    assert left.keys() == right.keys()
    for key, value in left.items():
        assert mx.allclose(mx.array(value), mx.array(right[key]), atol = 1e-7).item(), key


def test_sleep_rejects_nan_targets_before_differentiating(model_init, model_snapshot, monkeypatch, forbid_call):
    model = model_init(TITANS)
    before = model_snapshot(model)
    replay = consolidation.ReplayBatch(mx.array([[32, 34, 64]]), mx.full((1, model.aux['vocab']), float('nan')))
    monkeypatch.setattr(mx, 'value_and_grad', forbid_call)
    with pytest.raises(ValidationError, match = 'non-finite replay logits'):
        consolidation.sleep_step(model, replay)
    assert model_snapshot(model) == before


@pytest.mark.parametrize('warm_steps', [0, 1])
def test_sleep_rolls_back_nonfinite_optimizer_update(model_init, model_snapshot, monkeypatch, warm_steps):
    model = model_init(TITANS)
    replay = consolidation.ReplayBatch(mx.array([[32, 34, 64]]), mx.array([220]))
    for _ in range(warm_steps):
        consolidation.sleep_step(model, replay)
    before = model_snapshot(model)
    apply = model.optimizer.opt.apply_gradients

    def poison(gradients, params):
        updates = apply(gradients, params)
        weights = updates['decoder']['decode']['weight']
        updates['decoder']['decode']['weight'] = mx.full(weights.shape, float('inf'))
        return updates

    with monkeypatch.context() as patch:
        patch.setattr(model.optimizer.opt, 'apply_gradients', poison)
        with pytest.raises(ValidationError, match = 'non-finite Sleep parameters or optimizer state'):
            consolidation.sleep_step(model, replay)
    assert model_snapshot(model) == before
    assert model.optimizer.compiled is None
    consolidation.sleep_step(model, replay)
    assert model.optimizer.opt.step.item() == warm_steps + 1


def test_leakage_and_matching_budgets(model_init, monkeypatch):
    model = model_init(TITANS)
    heldout = {token for pair in bench.MORNING_WRAPPERS for token in pair}
    for spans in ((0, False), (8, False), (32, False), (0, True)):
        for record in episodes(7, 'train', 128, spans[0], interleave = spans[1], warmup = spans[1]):
            assert heldout.isdisjoint((*record.context, *record.query, record.target))

    woken = []
    updates = []
    original_wake = consolidation.wake
    original_sleep = consolidation.sleep_step

    def wake(model, context, query, **options):
        predictions = original_wake(model, context, query, **options)
        woken.append((context.tolist(), query.tolist(), predictions['live']))
        return predictions

    def sleep(model, *replay, **options):
        updates.append(replay)
        return original_sleep(model, *replay, **options)

    monkeypatch.setattr(consolidation, 'wake', wake)
    monkeypatch.setattr(consolidation, 'sleep_step', sleep)
    result = bench.trial(model, 7, 2)
    rng = random.Random(90_007)
    prior = {key for key, _ in bench.session(rng, bench.SPLITS['development'][0]).facts}
    novel = {key for key, _ in bench.session(rng, bench.SPLITS['test'][0]).facts}

    assert [result['arms'][arm]['updates'] for arm in bench.ARMS] == [0, 0, 2, 2, 2, 2, 2, 2]
    assert len(updates) == 14  # Initial prior sleep followed by six matched arms.
    assert sum(any(heldout.intersection(query) for query in rows) for _, rows, _ in woken) == 1
    assert all(heldout.isdisjoint(row) for contexts, _, _ in woken for row in contexts)
    training_calls = [(rows, logits) for _, rows, logits in woken if heldout.isdisjoint(rows[0])]
    expected_sources = [
        (prior, prior), (novel, novel), (novel, prior), (novel, novel),
        (novel, prior), (prior, prior), (novel, novel),
    ]
    for index, batches in enumerate(updates):
        sources = expected_sources[index // 2]
        for replay, entities in zip(batches, sources, strict = True):
            rows = replay.query.tolist()
            assert len(rows) == bench.FACTS_PER_NIGHT
            assert {row[-1] for row in rows} == entities
            assert all(tuple(row[:2]) in bench.TRAIN_WRAPPERS and heldout.isdisjoint(row) for row in rows)
        if index // 2 in (0, 3, 4, 6):
            assert any(rows == batches[0].query.tolist() and mx.array_equal(logits, batches[0].targets).item()
                       for rows, logits in training_calls)
    for step in range(2):
        # FormatControl preserves the query scaffolding while substituting prior-only facts.
        for online, control in zip(updates[2 + step], updates[10 + step], strict = True):
            assert mx.array_equal(online.query[:, :2], control.query[:, :2]).item()


def test_cli_writes_per_seed_and_aggregate_results(tmp_path):
    output = tmp_path / 'consolidation.json'
    main(['titans-consolidate', str(output), '--seeds', '7', '--pretrain-steps', '2',
          '--batch-size', '2', '--eval-count', '4', '--sleep-steps', '2', '--diagnose-pretraining'])
    report = checkpoint.read_json(output)
    assert list(report['seeds']) == ['7']
    assert list(report['arms']) == list(bench.ARMS)
    assert set(report['pretraining']) == set(bench.VARIANTS)
    assert report['arms']['sleep_kl_anchor']['new_accuracy']['sd'] is None
