import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.runtime import checkpoint, lwf_8night_stress as stress, lwf_sleep_benchmark as replay
from tmt.runtime.consolidation import Consolidation, Episode, EpisodicMemory
from tmt.runtime.regularization import FrozenTeacher, kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import WRAPPER, scoped_stream


ZERO_BUFFER = (replay.ONLINE, replay.ROLLING, replay.PLAIN, replay.DUAL)


@pytest.mark.parametrize('seed', (*replay.DEV_SEEDS, *replay.TEST_SEEDS))
def test_paired_tracks_revise_the_original_prompt(seed):
    disjoint = stress.sessions(seed, 'disjoint')
    revisions = stress.sessions(seed, 'revisions')
    assert len(disjoint) == len(revisions) == 8
    assert len({fact.key for night in disjoint for fact in night}) == 64
    for index, (clean, conflicting) in enumerate(zip(disjoint, revisions), 1):
        assert len(clean) == len(conflicting) == 8
        assert len({fact.scope for fact in clean}) == 1
        assert sorted(fact.value for fact in clean) == sorted(fact.value for fact in conflicting) == sorted(b'00001111')
        if index not in (5, 6):
            assert conflicting == clean
            continue
        assert conflicting[4:] == clean[4:]
        for original, revision in zip(disjoint[index - 5][:4], conflicting[:4], strict=True):
            assert original.identity == revision.identity
            assert {original.value, revision.value} == set(b'01')


@pytest.mark.parametrize('track', stress.TRACKS)
@pytest.mark.parametrize('name', stress.ARMS)
def test_eight_night_budget_and_wrapper_isolation(name, track, model_init, monkeypatch):
    arm = replay.Arm(model_init({'loss': 'ceonly'}), name, 44, stress.BALANCE)
    scorecard = stress.Scorecard()
    zero_buffer = name in ZERO_BUFFER
    prefix = ()
    updates, teacher_contexts, wrapped = [], [], set()
    replay_prefix = Model.replay_prefix
    train_step = Model.train_step
    wake_step = Consolidation.wake_step
    context_logits = Model.context_logits
    teacher_logits = FrozenTeacher.logits
    add, episodes = EpisodicMemory.add, EpisodicMemory.episodes.fget

    def observe_prefix(model, context):
        nonlocal prefix
        if model is arm.model:
            prefix = context
        return replay_prefix(model, context)

    def observe_update(model, inputs, *args, **kwargs):
        assert model is arm.model
        context = (*prefix, inputs[0])
        assert WRAPPER not in (*context, inputs[1])
        updates.append((context, inputs[1]))
        return train_step(model, inputs, *args, **kwargs)

    def observe_wake(memory, model, inputs, prefix=(), **kwargs):
        assert not zero_buffer
        assert WRAPPER not in (*prefix, *inputs[:2])
        return wake_step(memory, model, inputs, prefix, **kwargs)

    def observe_add(buffer, episode):
        assert not zero_buffer
        assert WRAPPER not in (*episode.context, episode.target)
        return add(buffer, episode)

    def observe_read(buffer):
        assert not zero_buffer
        return episodes(buffer)

    def observe_teacher(teacher, context):
        assert WRAPPER not in context
        teacher_contexts.append((teacher, context))
        return teacher_logits(teacher, context)

    def observe_context(model, context):
        if WRAPPER in context:
            assert model is arm.model and len(context) == 4 and context[0] == WRAPPER
            wrapped.add(context[1:])
        return context_logits(model, context)

    monkeypatch.setattr(Model, 'replay_prefix', observe_prefix)
    monkeypatch.setattr(Model, 'train_step', observe_update)
    monkeypatch.setattr(Model, 'context_logits', observe_context)
    monkeypatch.setattr(Consolidation, 'wake_step', observe_wake)
    monkeypatch.setattr(EpisodicMemory, 'add', observe_add)
    monkeypatch.setattr(EpisodicMemory, 'episodes', property(observe_read))
    monkeypatch.setattr(FrozenTeacher, 'logits', observe_teacher)

    if zero_buffer:
        assert arm.prior is arm.model.consolidation is None
    expected_queries = set()
    teachers_by_night = []
    for night, facts in enumerate(stress.sessions(44, track), 1):
        updates.clear()
        teacher_contexts.clear()
        wrapped.clear()
        expected_queries.update((scope[0], delimiter, key) for scope, key, _ in facts for delimiter in b':=')
        row = stress.run_night(arm, scorecard, facts, night)
        assert row['slow_updates'] == len(updates) == 64
        assert wrapped == expected_queries
        assert row['prior_buffer_bytes'] == (0 if zero_buffer else 6312 if name == replay.DUAL_HYBRID else 67328)
        training = scoped_stream(list(facts), 4, 44 + (night - 1) * 100)
        if zero_buffer:
            assert updates == training
        if name == replay.DUAL_HYBRID:
            assert sum(example not in training for example in updates) == 6
        if name == replay.FORMAT:
            assert {context[0] for context, _ in updates} == set(stress.ORIGIN.scope)
        teachers = {teacher for teacher, _ in teacher_contexts}
        expected_teachers = 0
        if name in replay.DUAL_ARMS:
            expected_teachers = 1 if night == 1 else 2
        elif name in (replay.ROLLING, replay.PLAIN):
            expected_teachers = 1
        assert len(teachers) == expected_teachers
        assert row['anchor_bytes'] == sum(teacher.nbytes for teacher in teachers)
        for teacher in teachers:
            assert [context for owner, context in teacher_contexts if owner is teacher] == [context for context, _ in updates]
        teachers_by_night.append(teachers)

    if name == replay.ROLLING:
        assert len(set.union(*teachers_by_night)) == 8
    if name == replay.PLAIN or name in replay.DUAL_ARMS:
        assert set.intersection(*teachers_by_night) == {arm.teacher}
    if name in replay.DUAL_ARMS:
        assert len(set.union(*teachers_by_night)) == 8


def test_revisions_distinguish_failed_uptake_from_later_reversal(monkeypatch):
    original = stress.Fact(b'B', ord('a'), ord('0'))
    revision = original._replace(value=ord('1'))
    new = stress.Fact(b'F', ord('b'), ord('1'))
    later = stress.Fact(b'G', ord('c'), ord('0'))
    scorecard = stress.Scorecard()
    margins = (1.0, -1.0)

    def fake_margins(model, key, value, scope):
        return margins if key == original.key else (1.0, 1.0)

    monkeypatch.setattr(stress, 'fact_margins', fake_margins)
    monkeypatch.setattr(stress, 'format_probability', lambda *args: 1.0)
    first = scorecard.score(None, (original,))
    assert first['revision_latest_accuracy'] is None

    post_revision = scorecard.score(None, (revision, new))
    assert post_revision['session_recall'] == [0.5, 1.0]
    assert post_revision['current_recall'] == 0.75
    assert post_revision['revision_latest_accuracy'] == post_revision['obsolete_reversal_rate'] == 0.5
    assert post_revision['learned_revision_probes'] == 1
    assert post_revision['reverted_revision_probes'] == 0

    margins = (-1.0, 0.0)
    future = scorecard.score(None, (later,))
    assert future['revision_latest_accuracy'] == 0.0
    assert future['obsolete_reversal_rate'] == 0.5  # A tie is neither latest nor obsolete.
    assert future['learned_revision_probes'] == future['reverted_revision_probes'] == 1


def test_hybrid_splits_the_frozen_kl_weight_without_changing_wake_kl(model_init):
    memory = replay.Arm(model_init(), replay.DUAL_HYBRID, 44, stress.BALANCE).model.consolidation
    student = mx.array([0.0, 2.0])
    episode = Episode((0,), 0, student, mx.array([3.0, 0.0]))
    origin, rolling = mx.array([2.0, -2.0]), mx.array([0.0, 1.0])
    beta, temperature = stress.BALANCE.beta_anchor, stress.BALANCE.temperature
    terms = memory._distill(student, episode, (origin, rolling))
    softened = log_probs(student / temperature)
    expected = sum(kl_divergence(softened, log_probs(teacher / temperature)).item()
                   for teacher in (origin, rolling)) / 2
    assert terms['anchor_kl'].item() == pytest.approx(beta * temperature ** 2 * expected)
    assert terms['teacher_kl'].item() == pytest.approx(
        0.5 * kl_divergence(log_probs(student), log_probs(episode.teacher)).item()
    )


def test_rolling_night_four_checkpoint_parity(tmp_path, model_init, model_snapshot):
    base = model_init({'loss': 'ceonly', 'lr': (1000, 2000, 0.02)})
    continuous = replay.Arm(base, replay.ROLLING, 44, stress.BALANCE)
    sequence = stress.sessions(44, 'revisions')
    first_scorecard, resumed_scorecard = stress.Scorecard(), stress.Scorecard()
    for night, current in enumerate(sequence[:4], 1):
        stress.run_night(continuous, first_scorecard, current, night)
        # Before N5 the scorecard records identities but has no revision outcomes to restore.
        resumed_scorecard.score(continuous.model, current)

    path = tmp_path / 'night4.safetensors'
    model = continuous.model
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    resumed = replay.Arm(base, replay.ROLLING, 44, stress.BALANCE)
    resumed.model, _ = checkpoint.load(path)
    for night, current in enumerate(sequence[4:], 5):
        uninterrupted = stress.run_night(continuous, first_scorecard, current, night)
        restored = stress.run_night(resumed, resumed_scorecard, current, night)
        uninterrupted.pop('wall_seconds')
        restored.pop('wall_seconds')
        assert restored == uninterrupted
        assert model_snapshot(resumed.model) == model_snapshot(continuous.model)
