from __future__ import annotations

from collections import Counter
from dataclasses import replace

import mlx.core as mx
import pytest

from tmt.runtime import consolidation, multisession as cl
from tmt.runtime.multisession import Arm, ArmRun
from tmt.util.validation import ValidationError


@pytest.fixture(scope='module')
def warmup_snapshot():
    return cl.warmup(11)


def memory_state(run):
    memory = run.model.consolidation
    return {name: value.tolist() for name, value in memory.checkpoint_tensors().items()}


def test_scoped_curriculum_introduces_balanced_facts_and_excludes_wrappers(monkeypatch):
    prior = {}
    source_counts = [0, 1, 2, 3]
    scopes = set()
    held_starts = {marker for marker, _ in cl.HELD_WRAPPERS}
    for night, (scope, facts) in enumerate(cl.CURRICULUM, 1):
        assert scope not in scopes
        scopes.add(scope)
        assert len(set(dict(facts))) == len(facts) == 8
        assert Counter(label for _, label in facts) == {ord('0'): 4, ord('1'): 4}
        reused = {key: label for key, label in facts if key in prior}
        assert len(reused) == (4 if night > 1 else 0)
        assert len({prior[key][0] for key in reused}) == source_counts[night - 1]
        assert all(label == cl.LABEL_SUM - prior[key][1] for key, label in reused.items())
        prior.update((key, (scope, label)) for key, label in facts)

        arrivals = cl.session_stream(night, 11)
        expected = Counter()
        for delimiter in cl.TRAIN_DELIMITERS:
            for key, label in facts:
                prompt = (scope, delimiter, key)
                expected[prompt, label] = 2
                expected[(*prompt, label), cl.PUNCTUATION] = 2
        assert len(arrivals) == cl.NIGHT_STEPS
        assert Counter(arrivals) == expected
        assert all(held_starts.isdisjoint(context) for context, _ in arrivals)

    warmup_calls = []
    monkeypatch.setattr(cl, 'learn', lambda model, context, target: warmup_calls.append((context, target)))
    cl.warmup(11)
    assert len(warmup_calls) == cl.WARMUP_STEPS
    assert all(context[0] not in scopes and context[2] not in prior and held_starts.isdisjoint(context)
               and target == cl.PUNCTUATION for context, target in warmup_calls)


def test_arms_clone_same_warmup_and_optimizer(warmup_snapshot, model_snapshot):
    expected = model_snapshot(warmup_snapshot)
    runs = [ArmRun.start(arm, 11, warmup_snapshot) for arm in Arm]
    assert all(model_snapshot(run.model) == expected for run in runs)
    runs[0].advance()
    assert model_snapshot(warmup_snapshot) == expected
    assert all(model_snapshot(run.model) == expected for run in runs[1:])


@pytest.mark.parametrize('arm', [Arm.UNIFORM, Arm.GATED])
def test_every_wake_preserves_slow_state_and_every_sleep_resets_fast(
    warmup_snapshot, model_snapshot, monkeypatch, arm,
):
    run = ArmRun.start(arm, 11, warmup_snapshot)
    memory = run.model.consolidation
    sleep = memory.sleep
    nights_checked = []

    def inspected_sleep(model, **kwargs):
        assert model_snapshot(model) == before
        assert mx.any(memory.checkpoint_tensors()['fast'] != 0).item()
        report = sleep(model, **kwargs)
        assert report.steps == cl.NIGHT_STEPS
        assert mx.all(memory.checkpoint_tensors()['fast'] == 0).item()
        nights_checked.append(memory.memory.seen)
        return report

    monkeypatch.setattr(memory, 'sleep', inspected_sleep)
    for _ in range(cl.NIGHTS):
        run.model.step(mx.array(7), frozen=True)
        before = model_snapshot(run.model)
        run.advance()
    assert nights_checked == [64, 128, 192, 256]


def test_matched_budget_and_replay_reservoir_across_four_nights(warmup_snapshot, monkeypatch):
    schedule = consolidation.replay_schedule
    schedules = []

    def inspect(episodes, steps, seed):
        ordered = tuple(schedule(episodes, steps, seed))
        schedules.append(tuple((ep.context, ep.target) if isinstance(ep, consolidation.Episode) else ep
                               for ep in ordered))
        return iter(ordered)

    monkeypatch.setattr(consolidation, 'replay_schedule', inspect)
    monkeypatch.setattr(cl, 'replay_schedule', inspect)
    runs = [ArmRun.start(arm, 11, warmup_snapshot) for arm in Arm if arm not in cl.RECENCY_ARMS]
    for night in range(1, cl.NIGHTS + 1):
        schedules.clear()
        for run in runs:
            row = run.advance()
            assert row.night == night
            assert row.slow_updates == cl.NIGHT_STEPS
            assert cl.optimizer_step(run.model) == cl.WARMUP_STEPS + night * cl.NIGHT_STEPS
            assert len(row.probes) == cl.NIGHTS
            assert all(0 <= probe.accuracy <= 1 and 0 <= probe.format_probability <= 1 for probe in row.probes)
            if run.arm == Arm.ONLINE:
                assert row.reservoir_size == row.reservoir_seen == 0
            else:
                assert row.reservoir_size == cl.CAPACITY
                arrivals = 1 if run.arm == Arm.FORMAT_CONTROL else night
                assert row.reservoir_seen == arrivals * cl.NIGHT_STEPS

        ce, ce_stratified, uniform, gated, origin_uniform, origin_gated, control = schedules
        assert all(len(order) == cl.NIGHT_STEPS for order in schedules)
        assert ce == uniform == gated
        assert ce_stratified == origin_uniform == origin_gated
        assert {context[0] for context, _ in ce} == {scope for scope, _ in cl.CURRICULUM[:night]}
        quota, remainder = divmod(cl.CAPACITY, night)
        expected = tuple(quota + (i < remainder) if i < night else 0 for i in range(cl.NIGHTS))
        for arm in (Arm.CE_STRATIFIED, Arm.ORIGIN_UNIFORM, Arm.ORIGIN_GATED):
            assert next(run for run in runs if run.arm == arm).nights[-1].reservoir_by_session == expected


def test_recency_arms_use_the_same_exact_stratified_updates(warmup_snapshot, monkeypatch):
    schedule = consolidation.recency_replay_schedule
    schedules = []

    def inspect(buckets, steps, current_steps, seed):
        order = tuple(schedule(buckets, steps, current_steps, seed))
        schedules.append(tuple((ep.context, ep.target) if isinstance(ep, consolidation.Episode) else ep
                               for ep in order))
        return iter(order)

    monkeypatch.setattr(consolidation, 'recency_replay_schedule', inspect)
    monkeypatch.setattr(cl, 'recency_replay_schedule', inspect)
    runs = [ArmRun.start(arm, 11, warmup_snapshot) for arm in cl.RECENCY_ARMS]
    counts = [(64, 0, 0, 0), (32, 32, 0, 0), (16, 16, 32, 0), (11, 11, 10, 32)]
    for night, expected in enumerate(counts, 1):
        schedules.clear()
        for run in runs:
            row = run.advance()
            assert row.updates_by_session == expected
            assert row.slow_updates == cl.NIGHT_STEPS
            assert cl.optimizer_step(run.model) == cl.WARMUP_STEPS + night * cl.NIGHT_STEPS
            assert row.reservoir_size == cl.CAPACITY and row.reservoir_seen == night * cl.NIGHT_STEPS
        ce, origin, dual = schedules
        assert ce == origin == dual
        assert len(ce) == cl.NIGHT_STEPS
        allowed = {example for session in range(1, night + 1) for example in cl.session_stream(session, 11)}
        assert set(ce) <= allowed


@pytest.mark.parametrize('arm', cl.RECENCY_ARMS)
def test_wrapper_leak_fails_before_training(arm, warmup_snapshot, monkeypatch):
    run = ArmRun.start(arm, 11, warmup_snapshot)
    allowed = cl.session_stream(1, 11)
    with monkeypatch.context() as patch:
        patch.setattr(cl, 'session_stream', lambda *args: [*allowed, ((ord('['), ord('A'), ord(':')), ord('0'))])
        with pytest.raises(ValidationError, match='held-out wrapper marker'):
            run.advance()
    assert cl.optimizer_step(run.model) == cl.WARMUP_STEPS
    memory = run.replay if run.replay is not None else run.model.consolidation.memory
    assert memory.seen == 0
    assert run.advance().updates_by_session == (64, 0, 0, 0)


def test_format_control_never_requests_later_streams(warmup_snapshot, monkeypatch, tmp_path):
    stream = cl.session_stream
    allowed = set(stream(1, 11))
    requested = []
    replayed = []
    schedule = consolidation.replay_schedule

    def s1_only(night, seed):
        requested.append(night)
        assert night == 1
        return stream(night, seed)

    def inspect(episodes, steps, seed):
        for episode in schedule(episodes, steps, seed):
            replayed.append((episode.context, episode.target))
            yield episode

    monkeypatch.setattr(cl, 'session_stream', s1_only)
    monkeypatch.setattr(consolidation, 'replay_schedule', inspect)
    run = ArmRun.start(Arm.FORMAT_CONTROL, 11, warmup_snapshot)
    run.advance()
    s1_memory = memory_state(run)
    for night in range(2, cl.NIGHTS + 1):
        run.advance()
        if night == 2:
            path = tmp_path / 'format-control.safetensors'
            run.save(path)
            run = ArmRun.load(path, Arm.FORMAT_CONTROL, 11)
        assert memory_state(run) == s1_memory
    assert requested == [1]
    assert len(replayed) == cl.NIGHTS * cl.NIGHT_STEPS
    assert set(replayed) == allowed


def test_scoring_reads_both_wrappers_for_every_session_without_updating_model(
    warmup_snapshot, model_snapshot, monkeypatch,
):
    run = ArmRun.start(Arm.UNIFORM, 11, warmup_snapshot)
    model = run.model
    model.step(mx.array(7), frozen=True)
    context, target = cl.session_stream(1, 11)[0]
    model.consolidation.wake_step(model, (context[-1], target, False), context[:-1])
    before, episodes = model_snapshot(model), memory_state(run)
    assert mx.any(model.consolidation.checkpoint_tensors()['fast'] != 0).item()
    tokens = []
    step = model.step

    def observe(token, *, frozen, fast):
        assert frozen and not fast
        tokens.append(token.item())
        return step(token, frozen=frozen, fast=fast)

    monkeypatch.setattr(model, 'step', observe)
    assert len(cl.score(model)) == cl.NIGHTS
    assert tokens == [
        token for scope, facts in cl.CURRICULUM for key, label in facts
        for marker, delimiter in cl.HELD_WRAPPERS for token in (marker, scope, delimiter, key, label)
    ]
    assert model_snapshot(model) == before
    assert memory_state(run) == episodes


@pytest.mark.parametrize('arm', list(Arm))
def test_resume_after_sleep_two_matches_uninterrupted_run(arm, warmup_snapshot, model_snapshot, tmp_path):
    run = ArmRun.start(arm, 11, warmup_snapshot)
    for _ in range(2):
        run.advance()
    path = tmp_path / 'after-night-2.safetensors'
    run.save(path)
    if arm == Arm.ORIGIN_GATED:
        interrupted = ArmRun.load(path, arm, 11)
        train_step = interrupted.model.train_step

        def interrupt(*args, **kwargs):
            train_step(*args, **kwargs)
            raise KeyboardInterrupt

        interrupted.model.train_step = interrupt
        with pytest.raises(KeyboardInterrupt):
            interrupted.advance()
    resumed = ArmRun.load(path, arm, 11)

    assert resumed.nights == run.nights
    assert model_snapshot(resumed.model) == model_snapshot(run.model)
    if run.replay is not None:
        assert resumed.replay.session_seen == run.replay.session_seen
        assert resumed.replay.episodes == run.replay.episodes
    if run.model.consolidation is not None:
        assert memory_state(resumed) == memory_state(run)

    for night in (3, 4):
        expected = run.advance()
        actual = resumed.advance()
        assert actual.night == night
        assert replace(actual, seconds=expected.seconds) == expected
        assert model_snapshot(resumed.model) == model_snapshot(run.model)
        if run.replay is not None:
            assert resumed.replay.episodes == run.replay.episodes
        if run.model.consolidation is not None:
            assert memory_state(resumed) == memory_state(run)
    with pytest.raises(ValidationError, match='different arm, seed, or protocol'):
        ArmRun.load(path, arm, 22)


def test_final_metrics_preserve_signed_backward_transfer_and_forgetting(warmup_snapshot):
    run = ArmRun.start(Arm.ONLINE, 11, warmup_snapshot)
    accuracy = [(0.75, 0.25, 0.5, 0.5), (1, 0.75, 0.25, 0.5), (0.5, 1, 1, 0.25), (0.75, 0.5, 0.75, 1)]
    run.nights = [cl.NightResult(i, tuple(cl.ProbeScore(a, 0) for a in row), 64, 0, 0, 0)
                  for i, row in enumerate(accuracy, 1)]
    assert cl.final_metrics(run) == pytest.approx((2 / 3, 1, -1 / 6, 1 / 3))
