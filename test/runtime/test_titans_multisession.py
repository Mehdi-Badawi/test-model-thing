from itertools import combinations
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import pytest

from tmt.cli.cli import main
from tmt.model import blocks
from tmt.runtime import checkpoint, consolidation, episodic, titans_pretraining
from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime import titans_multisession as multi
from tmt.util.validation import ValidationError


def test_shared_curriculum_revises_exactly_eight_values():
    for seed in (11, 22, 33, 44, 55):
        streams = multi.sessions(seed)
        disjoint, shared = streams.values()
        assert disjoint[:2] == shared[:2] and disjoint[3] == shared[3]
        entity_sets = [{key for key, _ in records.facts} for records in disjoint]
        assert all(len(keys) == bench.FACTS_PER_NIGHT for keys in entity_sets)
        assert all(left.isdisjoint(right) for left, right in combinations(entity_sets, 2))
        assert all(keys.isdisjoint(bench.SPLITS['train'][0]) for keys in entity_sets)
        old, third = dict(shared[0].facts), dict(shared[2].facts)
        overlap = old.keys() & third.keys()
        assert len(overlap) == 8
        assert all(old[key] != third[key] for key in overlap)
        assert shared[2].facts[8:] == disjoint[2].facts[8:]
        assert [value for _, value in shared[2].facts] == [value for _, value in disjoint[2].facts]
        probe = multi.Probe.build(shared)
        previous, latest = (multi.Probe.indices(indices) for indices in probe.revisions)
        assert mx.array_equal(probe.batch.query[previous], probe.batch.query[latest]).item()
        assert mx.all(probe.batch.targets[previous] != probe.batch.targets[latest]).item()
        assert len(probe.latest) == 56


def test_batched_wake_replay_matches_independent_uncompiled_presentations(model_init, monkeypatch):
    model = model_init({
        'block': 'titans', 'loss': 'ceonly', 'dim': 32, 'titans_surprise_threshold': 0.65,
        'titans_learned_memory': True, 'titans_working_memory': True,
    })
    working = model.blocks[-1]
    working.weights.weight = mx.ones_like(working.weights.weight) * 0.05
    session = multi.sessions(11)['shared'][2]
    wrappers = bench.training_wrappers(11)
    wrappers = (*wrappers[:-1], wrappers[-1] * 2)
    actual = multi._wake_cache(model, session, wrappers, 11)
    rollout = episodic.rollout

    def uncompiled(model, tokens, state, **options):
        return rollout(model, tokens, state, trace = [], **options)

    monkeypatch.setattr(episodic, 'rollout', uncompiled)
    monkeypatch.setattr(blocks, '_titans_advance_compiled', blocks._titans_advance)
    expected = bench._wake_cache(model, session, wrappers, 11)
    for candidate, reference in zip(actual, expected, strict = True):
        assert mx.array_equal(candidate.query, reference.query).item()
        assert mx.max(mx.abs(candidate.targets - reference.targets)).item() <= 1e-6


def test_multisession_keeps_heldout_wrappers_in_fresh_morning_probes(monkeypatch):
    monkeypatch.setattr(multi, 'SLEEP_STEPS', 2)
    heldout = {token for pair in bench.MORNING_WRAPPERS for token in pair}
    rollout = episodic.rollout
    train_episode = titans_pretraining.episodic.train_episode_batch
    sleep_step = consolidation.sleep_step
    morning = consolidation.morning
    first, _, third, _ = multi.sessions(11)['shared']
    revised_ids = dict(first.facts).keys() & dict(third.facts).keys()
    calls = {'pretrain': 0, 'probe': 0, 'sleep': 0, 'wake': 0, 'rolling_anchor': 0}

    def check_rollout(model, tokens, state, **options):
        rows = tokens.tolist()
        if any(heldout.intersection(row) for row in rows):
            calls['probe'] += 1
            assert all(tuple(row[:2]) in bench.MORNING_WRAPPERS and row[-1] not in heldout for row in rows)
            assert options['fast'] is False
            assert all(mx.all(value == 0).item() for _, value in tree_flatten(state))
            outputs, end = rollout(model, tokens, state, **options)
            assert all(mx.all(fields['M'] == 0).item() for fields in end if 'M' in fields)
            return outputs, end
        if tokens.shape[1] == 12 + bench.DISTRACTORS:
            calls['wake'] += 1
            assert len(tokens) == bench.PRESENTATIONS * len(first.groups)
            assert all(heldout.isdisjoint(row) for row in rows)
        return rollout(model, tokens, state, **options)

    def check_pretrain(model, data, **options):
        calls['pretrain'] += 1
        assert options['clip_norm'] == titans_pretraining.CLIP_NORM
        assert all(heldout.isdisjoint(row) for array in (data.context, data.query) for row in array.tolist())
        assert heldout.isdisjoint(data.targets.tolist())
        return train_episode(model, data, **options)

    def check_sleep(model, *batches, **options):
        calls['sleep'] += 1
        assert len(batches) == 2
        for batch in batches:
            assert len(batch.query) == bench.FACTS_PER_NIGHT
            assert all(tuple(row[:2]) in bench.TRAIN_WRAPPERS and heldout.isdisjoint(row)
                       for row in batch.query.tolist())
            if batch.targets.ndim == 1:
                assert heldout.isdisjoint(batch.targets.tolist())
        return sleep_step(model, *batches, **options)

    def check_morning(model, query):
        if len(query) == len(revised_ids) and tuple(query[0, :2].tolist()) in bench.TRAIN_WRAPPERS:
            calls['rolling_anchor'] += 1
            assert model.optimizer.opt.step.item() == 0
            assert {row[-1] for row in query.tolist()} == revised_ids
            assert all(tuple(row[:2]) in bench.TRAIN_WRAPPERS for row in query.tolist())
        return morning(model, query)

    monkeypatch.setattr(episodic, 'rollout', check_rollout)
    monkeypatch.setattr(episodic, 'train_episode_batch', check_pretrain)
    monkeypatch.setattr(consolidation, 'sleep_step', check_sleep)
    monkeypatch.setattr(consolidation, 'morning', check_morning)
    report = multi.run((11,), pretrain_steps = 2, batch_size = 2)
    assert calls == {'pretrain': 2, 'probe': 128, 'sleep': 112, 'wake': 40, 'rolling_anchor': 8}
    for scenario in multi.SCENARIOS:
        arms = report['seeds']['11'][scenario]
        assert {arm: [row['updates'] for row in rows] for arm, rows in arms.items()} == {
            arm: [0 if arm == 'wake_reset' else 2] * 4 for arm in multi.ARMS
        }
        for arm in multi.SCOPED_ARMS:
            assert [row['unchanged_prior_logit_drift'] for row in arms[arm]] == [None, 0.0, 0.0, 0.0]
        if scenario == 'disjoint':
            assert arms[multi.SCOPED_ARMS[0]] == arms[multi.SCOPED_ARMS[1]]
    shared = report['seeds']['11']['shared']['sleep_kl_scoped']
    assert shared[2]['revision']['logit_drift'] > 0
    assert shared[3]['revision']['logit_drift'] == 0


def test_cli_entering_night_two_preserves_every_tensor_and_metric(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(multi, 'SLEEP_STEPS', 2)
    options = ['--seeds', '11', '--pretrain-steps', '2', '--batch-size', '2']
    direct, split = tmp_path / 'direct', tmp_path / 'split'
    first, expected, actual = [tmp_path / f'{name}.json' for name in ('first', 'expected', 'actual')]
    main(['titans-multisession', str(expected), '--checkpoint-dir', str(direct), '--through-night', '2', *options])
    main(['titans-multisession', str(first), '--checkpoint-dir', str(split), '--through-night', '1', *options])
    monkeypatch.setattr(multi, 'pretrain', lambda *_: pytest.fail('resume must use the saved arm state'))
    main(['titans-multisession', str(actual), '--checkpoint-dir', str(split), '--through-night', '2', '--resume',
          *options])
    assert expected.read_bytes() == actual.read_bytes()
    names = sorted(path.name for path in direct.glob('*.safetensors'))
    assert len(names) == len(multi.ARMS) * len(multi.SCENARIOS)
    for name in names:
        left, right = mx.load(direct / name), mx.load(split / name)
        assert left.keys() == right.keys()
        for tensor in left:
            assert mx.array_equal(left[tensor], right[tensor]).item(), (name, tensor)


def test_rolling_lwf_mixes_probabilities_only_for_shared_rows(monkeypatch):
    prior = bench.Session((((144, 220),),))
    current = bench.Session((((145, 220), (144, 221)),))
    queries = mx.array([[32, 33, 145], [32, 33, 144]])
    live = mx.array([[0.1, -0.3], [0.5, 2.0]])
    anchor = mx.array([[3.0, -1.0]])

    def check_anchor(_model, query):
        assert mx.array_equal(query, queries[1:]).item()
        return anchor

    monkeypatch.setattr(consolidation, 'morning', check_anchor)
    (batch,) = multi._rolling_targets(None, (consolidation.ReplayBatch(queries, live),), current, (prior,))
    assert mx.array_equal(batch.targets[0], live[0]).item()
    assert mx.array_equal(live[1], mx.array([0.5, 2.0])).item()
    expected = (1 - multi.ROLLING_ANCHOR_WEIGHT) * mx.softmax(live[1:], axis = -1)
    expected += multi.ROLLING_ANCHOR_WEIGHT * mx.softmax(anchor, axis = -1)
    assert mx.allclose(mx.softmax(batch.targets[1:], axis = -1), expected, atol = 1e-7, rtol = 0).item()


def test_scoped_sleep_rolls_back_a_nonfinite_optimizer_moment(model_init, model_snapshot, monkeypatch):
    model = model_init({'block': 'titans', 'titans_working_memory': True})
    replay = consolidation.ReplayBatch(mx.array([[32, 33, 144]]), mx.array([220]))
    consolidation.sleep_step(model, replay, trainable_tokens = (144,))
    before = model_snapshot(model)
    apply = model.optimizer.opt.apply_gradients

    def poison(gradients, params):
        updates = apply(gradients, params)
        moments = model.optimizer.opt.state['encoder']['embed']['weight']
        moments['m'] = mx.full(moments['m'].shape, float('inf'))
        return updates

    with monkeypatch.context() as patch:
        patch.setattr(model.optimizer.opt, 'apply_gradients', poison)
        with pytest.raises(ValidationError, match = 'non-finite Sleep parameters or optimizer state'):
            consolidation.sleep_step(model, replay, trainable_tokens = (144,))
    assert model_snapshot(model) == before
    consolidation.sleep_step(model, replay, trainable_tokens = (144,))
    assert model.optimizer.opt.step.item() == 2
