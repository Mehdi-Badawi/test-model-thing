import math

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.runtime import lwf_sleep_benchmark as bench
from tmt.runtime.consolidation import Episode, EpisodicMemory
from tmt.runtime.regularization import FrozenTeacher, kl_divergence, log_probs
from tmt.runtime.regularization_benchmark import BUDGET, WRAPPER


@pytest.mark.parametrize('name', (*bench.TEST_ARMS, bench.ROLLING, bench.FULL_CE))
def test_night_budgets_and_no_wrapper_leakage(name, model_init, monkeypatch):
    sequence = bench.sessions()
    anchored = name in (bench.PLAIN, bench.ROLLING, bench.TUNED, bench.HYBRID)
    caps = {**dict.fromkeys(bench.SMALL_ARMS, 6), **dict.fromkeys(bench.FULL_ARMS, 64)}
    cap = caps.get(name, 0)
    arm = bench.Arm(model_init({'loss': 'ceonly'}), name, 11, bench.Balance(2.0, 0.5))
    reads, updates, teachers, scored = [], [], [], []
    prefixes = {}
    active_scope = None

    examples = bench.Session.examples
    replay_prefix = Model.replay_prefix
    train_step = Model.train_step
    wake_step = type(arm.model.consolidation).wake_step if arm.model.consolidation else None
    context_logits = Model.context_logits
    teacher_logits = FrozenTeacher.logits
    episodes = EpisodicMemory.episodes.fget

    def observe_examples(session, seed):
        reads.append(session.scope)
        return examples(session, seed)

    def observe_prefix(model, prefix):
        prefixes[id(model)] = prefix
        replay_prefix(model, prefix)

    def observe_training(model, inputs, *args, **kwargs):
        context = (*prefixes[id(model)], inputs[0])
        assert WRAPPER not in (*context, inputs[1])
        updates.append(bytes(context[:1]))
        return train_step(model, inputs, *args, **kwargs)

    def observe_wake(memory, model, inputs, prefix=(), **kwargs):
        assert WRAPPER not in (*prefix, *inputs[:2])
        assert bytes(prefix[:1]) in ((b'A', active_scope) if cap else (active_scope,))
        return wake_step(memory, model, inputs, prefix, **kwargs)

    def observe_read(reservoir):
        rows = episodes(reservoir)
        if cap == 0:
            assert all(bytes(row.context[:1]) == active_scope for row in rows)
        if reservoir is arm.prior:
            assert len(rows) <= cap
        return rows

    def observe_scoring(model, context):
        if WRAPPER in context:
            assert context[0] == WRAPPER
            scored.append(context[1])
        return context_logits(model, context)

    def observe_teacher(teacher, context):
        assert WRAPPER not in context
        if cap == 0:
            assert bytes(context[:1]) == active_scope
        teachers.append(teacher)
        return teacher_logits(teacher, context)

    monkeypatch.setattr(bench.Session, 'examples', observe_examples)
    monkeypatch.setattr(Model, 'replay_prefix', observe_prefix)
    monkeypatch.setattr(Model, 'train_step', observe_training)
    monkeypatch.setattr(EpisodicMemory, 'episodes', property(observe_read))
    monkeypatch.setattr(Model, 'context_logits', observe_scoring)
    monkeypatch.setattr(FrozenTeacher, 'logits', observe_teacher)
    if wake_step:
        monkeypatch.setattr(type(arm.model.consolidation), 'wake_step', observe_wake)

    nights = 1 if name == bench.FORMAT else 2
    for night in range(1, nights + 1):
        active_scope = sequence[night].scope
        updates.clear()
        scored.clear()
        result = arm.run_night(sequence[:night], sequence[night], retain=night < nights)
        assert result.prior_buffer_bytes == cap * 1052
        assert result.anchor_bytes == (arm.teacher.nbytes if anchored else 0)
        assert result.slow_updates == len(updates) == BUDGET
        assert set(scored) == {session.scope[0] for session in sequence[:night + 1]}
        if name in bench.SMALL_ARMS:
            assert sum(scope != active_scope for scope in updates) == 6
            assert result.prior_buffer_bytes <= 67_328 * 0.10 < result.prior_buffer_bytes + 1052
            assert len(arm.prior.episodes) == arm.prior.capacity == 6
        if cap == 0:
            assert arm.prior is None
            assert set(updates) == {active_scope}
        if name == bench.FORMAT:
            assert set(updates) == {b'A'}

    assert reads.count(b'A') == int(cap > 0)
    assert len(teachers) == (nights * BUDGET if anchored else 0)
    assert len(set(teachers)) == (nights if name == bench.ROLLING else int(anchored))


def test_temperature_scales_frozen_kl_only(model_init):
    base = model_init()
    balance = bench.Balance(3.0, 2.0)
    memory = bench.Arm(base, bench.TUNED, 11, balance).model.consolidation
    student, wake, anchor = mx.array([0.0, 2.0]), mx.array([3.0, 0.0]), mx.array([2.0, -2.0])
    episode = Episode((0,), 0, student, wake)
    terms = memory._distill(student, episode, anchor)
    wake_kl = kl_divergence(log_probs(student), log_probs(wake)).item()
    anchor_kl = kl_divergence(log_probs(student / 2), log_probs(anchor / 2)).item()
    assert math.isfinite(terms['anchor_kl'].item())
    assert terms['teacher_kl'].item() == pytest.approx(0.5 * wake_kl)
    assert terms['anchor_kl'].item() == pytest.approx(3.0 * 4.0 * anchor_kl)
