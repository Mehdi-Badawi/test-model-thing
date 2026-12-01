from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import pytest

from tmt.cli.cli import main
from tmt.runtime import checkpoint, consolidation, episodic, titans_pretraining
from tmt.runtime import three_tier_benchmark as bench
from tmt.runtime import titans_multisession as multi
from tmt.util.validation import ValidationError


def test_shared_curriculum_revises_exactly_eight_values():
    for seed in bench.SEEDS:
        streams = multi.sessions(seed)
        disjoint, shared = streams.values()
        assert disjoint[:2] == shared[:2] and disjoint[3] == shared[3]
        assert len({key for records in disjoint for key, _ in records.facts}) == 64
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


def test_multisession_keeps_heldout_wrappers_in_fresh_morning_probes(monkeypatch):
    monkeypatch.setattr(multi, 'SLEEP_STEPS', 2)
    heldout = {token for pair in bench.MORNING_WRAPPERS for token in pair}
    rollout = episodic.rollout
    train_episode = titans_pretraining.episodic.train_episode_batch
    sleep_step = consolidation.sleep_step
    calls = {'pretrain': 0, 'probe': 0, 'sleep': 0, 'wake': 0}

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

    monkeypatch.setattr(episodic, 'rollout', check_rollout)
    monkeypatch.setattr(episodic, 'train_episode_batch', check_pretrain)
    monkeypatch.setattr(consolidation, 'sleep_step', check_sleep)
    report = multi.run((11,), pretrain_steps = 2, batch_size = 2)
    assert calls == {'pretrain': 2, 'probe': 112, 'sleep': 96, 'wake': 256}
    for scenario in multi.SCENARIOS:
        arms = report['seeds']['11'][scenario]
        assert {arm: [row['updates'] for row in rows] for arm, rows in arms.items()} == {
            arm: [0 if arm == 'wake_reset' else 2] * 4 for arm in multi.ARMS
        }
        assert [row['unchanged_prior_logit_drift'] for row in arms['sleep_kl_scoped']] == [None, 0.0, 0.0, 0.0]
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
