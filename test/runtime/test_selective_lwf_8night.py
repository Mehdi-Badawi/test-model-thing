import json
import sys
from types import ModuleType

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.runtime import lwf_8night_stress as stress, selective_lwf as selective
from tmt.runtime import selective_lwf_8night as bench
from tmt.runtime.consolidation import Consolidation, Episode, EpisodicMemory
from tmt.runtime.regularization import FrozenTeacher, kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import WRAPPER, scoped_stream
from tmt.util.validation import ValidationError


MASK = selective.Mask(1.0, 2.0, 1.0)


@pytest.mark.parametrize('rule', ('opposition', 'agreement'))
def test_mask_uses_predictions_and_is_detached(rule):
    mask = selective.Mask(1.0, 2.0, 1.0, rule)
    logits = mx.array([3.0, 0.0, -1.0])
    teachers = (mx.array([-2.0, 2.0, 0.0]), logits)
    weights = tuple(selective.mask_weight(log_probs(logits), log_probs(teacher), 0, mask) for teacher in teachers)
    assert weights[0].item() < weights[1].item()
    assert weights[1].item() > 0.85
    actual = mx.grad(lambda values: selective.masked_kl(values, teachers, 0, mask, 0.5))(logits)
    expected = mx.grad(lambda values: 0.25 * sum(
        weight * kl_divergence(log_probs(values / 0.5), log_probs(teacher / 0.5))
        for weight, teacher in zip(weights, teachers, strict = True)
    ) / 2)(logits)
    assert actual.tolist() == pytest.approx(expected.tolist(), abs = 1e-7)
    # Even at saturated student confidence, the detached ratio stays finite.
    saturated = mx.array([100.0, -100.0, 0.0])
    assert mx.isfinite(selective.masked_kl(saturated, teachers, 0, mask)).item()


def test_buffer_gate_checks_the_student_and_stored_prediction():
    old, new = mx.array([4.0, 0.0]), mx.array([-1.0, 3.0])
    stored = Episode((1,), 0, old, old)
    assert selective.buffer_conflict(new, stored, 1.0)
    assert not selective.buffer_conflict(new, stored, 5.0)
    assert not selective.buffer_conflict(old, stored, 1.0)
    assert not selective.buffer_conflict(new, Episode((1,), 0, old, new), 1.0)
    with pytest.raises(ValidationError, match = 'buffer conflict logits'):
        selective.buffer_conflict(mx.array([float('nan'), 0.0]), stored, 1.0)


@pytest.mark.parametrize('name', ('beta', 'gamma', 'buffer_gap'))
@pytest.mark.parametrize('invalid', (float('nan'), float('inf'), -1.0))
def test_mask_rejects_nonfinite_or_negative_config(name, invalid):
    options = {'beta': 1.0, 'gamma': 1.0, 'buffer_gap': 1.0, name: invalid}
    with pytest.raises(ValidationError, match = name):
        selective.Mask(**options)


def test_nonfinite_anchor_loss_cannot_advance_slow_optimizer(model_init, model_snapshot, monkeypatch):
    arm = selective.Arm(model_init({'loss': 'ceonly'}), selective.ROLLING, 11, stress.BALANCE, MASK)
    model = arm.model
    before = model_snapshot(model)
    monkeypatch.setattr(FrozenTeacher, 'logits', lambda *args: mx.full((257,), float('nan')))
    with pytest.raises(ValidationError, match = 'regularized training loss and logits'):
        arm._learn_anchored((ord('b'),), ord('0'), (FrozenTeacher(model),))
    assert model_snapshot(model) == before


@pytest.mark.parametrize('name', selective.ARMS)
@pytest.mark.parametrize('track', stress.TRACKS)
def test_training_isolated_from_revision_labels_and_scoring(name, track, model_init, monkeypatch):
    arm = selective.Arm(model_init({'loss': 'ceonly'}), name, 11, stress.BALANCE, MASK)
    zero_buffer = name != selective.HYBRID
    training = False
    prefix = ()
    updates, teacher_calls, wrapped = [], [], set()
    train_night = arm.train_night
    train_step, replay_prefix, context_logits = Model.train_step, Model.replay_prefix, Model.context_logits
    teacher_logits, wake_step = FrozenTeacher.logits, Consolidation.wake_step
    add, episodes = EpisodicMemory.add, EpisodicMemory.episodes.fget

    class OracleTrap(stress.Fact):
        def __getattribute__(self, name):
            assert name not in ('revision', 'is_revision', 'revised', 'revision_flag')
            assert not training
            return super().__getattribute__(name)

        def __iter__(self):
            assert not training
            return super().__iter__()

        def __getitem__(self, index):
            assert not training
            return super().__getitem__(index)

    def observe_night(origin, arrivals, night, **kwargs):
        nonlocal training
        assert all(type(context) is tuple and all(type(token) is int for token in (*context, target))
                   for context, target in arrivals)
        training = True
        try:
            return train_night(origin, arrivals, night, **kwargs)
        finally:
            training = False

    def observe_prefix(model, context):
        nonlocal prefix
        if training:
            assert WRAPPER not in context
        if model is arm.model:
            prefix = context
        return replay_prefix(model, context)

    def observe_update(model, inputs, *args, **kwargs):
        assert training and model is arm.model
        assert WRAPPER not in inputs[:2]
        updates.append(((*prefix, inputs[0]), inputs[1]))
        return train_step(model, inputs, *args, **kwargs)

    def observe_context(model, context, **kwargs):
        if WRAPPER in context:
            assert not training and model is arm.model and context[0] == WRAPPER and len(context) == 4
            wrapped.add(context[1:])
        return context_logits(model, context, **kwargs)

    def observe_teacher(teacher, context):
        assert training and WRAPPER not in context
        teacher_calls.append((teacher, context))
        return teacher_logits(teacher, context)

    def observe_wake(memory, model, inputs, prefix = (), **kwargs):
        assert training and not zero_buffer and WRAPPER not in (*prefix, *inputs[:2])
        return wake_step(memory, model, inputs, prefix, **kwargs)

    def observe_add(buffer, episode):
        assert training and not zero_buffer and WRAPPER not in (*episode.context, episode.target)
        return add(buffer, episode)

    def observe_read(buffer):
        assert training and not zero_buffer
        return episodes(buffer)

    monkeypatch.setattr(arm, 'train_night', observe_night)
    monkeypatch.setattr(Model, 'replay_prefix', observe_prefix)
    monkeypatch.setattr(Model, 'train_step', observe_update)
    monkeypatch.setattr(Model, 'context_logits', observe_context)
    monkeypatch.setattr(FrozenTeacher, 'logits', observe_teacher)
    monkeypatch.setattr(Consolidation, 'wake_step', observe_wake)
    monkeypatch.setattr(EpisodicMemory, 'add', observe_add)
    monkeypatch.setattr(EpisodicMemory, 'episodes', property(observe_read))

    if zero_buffer:
        assert arm.prior is arm.model.consolidation is None
    scores = stress.Scorecard()
    expected_queries = set()
    for night, current in enumerate(stress.sessions(11, track), 1):
        guarded = tuple(OracleTrap(*fact) for fact in current)
        updates.clear()
        teacher_calls.clear()
        wrapped.clear()
        expected_queries.update((scope[0], delimiter, key) for scope, key, _ in current for delimiter in b':=')
        row = stress.run_night(arm, scores, guarded, night)
        assert row['slow_updates'] == len(updates) == 64
        assert wrapped == expected_queries
        assert row['prior_buffer_bytes'] == (0 if zero_buffer else 6312)
        stream = scoped_stream(list(current), 4, 11 + (night - 1) * 100)
        if zero_buffer:
            assert updates == stream
            assert row['suppressed_prior_slots'] == 0
        else:
            assert sum(pair not in stream for pair in updates) + row['suppressed_prior_slots'] == 6
        teachers = {teacher for teacher, _ in teacher_calls}
        assert len(teachers) == (1 if name == selective.ROLLING or night == 1 else 2)
        assert row['anchor_bytes'] == sum(teacher.nbytes for teacher in teachers)
        for teacher in teachers:
            assert [context for owner, context in teacher_calls if owner is teacher] == [
                context for context, _ in updates
            ]


@pytest.mark.parametrize('name', selective.ARMS)
def test_cli_n4_resume_matches_uninterrupted_n8(name, tmp_path, model_init, model_snapshot, monkeypatch, capsys):
    frozen = ModuleType('tmt.runtime.selective_lwf_frozen')
    frozen.MASKS = {name: MASK}
    monkeypatch.setitem(sys.modules, frozen.__name__, frozen)
    monkeypatch.setattr(bench, 'pretrain', lambda *args: model_init({'loss': 'ceonly', 'lr': (1000, 2000, 0.02)}))
    run_arm = bench.run_arm
    snapshots = {}

    def observe(arm, sequence, *, after, until):
        results = run_arm(arm, sequence, after = after, until = until)
        snapshots[after, until] = model_snapshot(arm.model)
        return results

    monkeypatch.setattr(bench, 'run_arm', observe)
    args = ['frozen-dev', '--seed', '11', '--track', 'revisions', '--arm', name]
    path = str(tmp_path / 'night4.safetensors')
    bench.main(args)
    full = json.loads(capsys.readouterr().out)
    bench.main([*args, '--save-night4', path])
    first = json.loads(capsys.readouterr().out)
    bench.main([*args, '--resume', path])
    tail = json.loads(capsys.readouterr().out)
    for row in (*full['results'], *first['results'], *tail['results']):
        del row['wall_seconds']
    assert first['results'] + tail['results'] == full['results']
    assert snapshots[0, 8] == snapshots[4, 8]
    args[2] = '22'
    with pytest.raises(ValidationError, match = 'checkpoint run metadata mismatch'):
        bench.main([*args, '--resume', path])


def test_selection_and_cli_reject_held_out_seeds_in_dev():
    with pytest.raises(ValidationError, match = 'complete dev matrix'):
        bench.select([{'seed': 44, 'track': 'revisions'}])
    with pytest.raises(SystemExit, match = '2'):
        bench.main(['dev', '--seed', '44'])
    with pytest.raises(SystemExit, match = '2'):
        bench.main(['held-out', '--seed', '11'])
