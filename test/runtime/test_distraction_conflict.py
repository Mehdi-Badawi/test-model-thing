from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_conflict import (
    ARMS, BASE_COMMIT, DEV_SEEDS, HELD_OUT_SEEDS, MINIMUM_SUPPORT, audit_invariance, batches, calibrate,
    observations, scheduler_for, train_cycle, validate_seed,
)
from tmt.runtime.distraction_conflict_data import CONTESTED, FRESH, REPEATED, SINGLE, WAVE_REGIMES, WRONG, make_conflict_corpus
from tmt.runtime.distraction_conflict_report import PREREGISTRATION, paired_interval, verify_freeze
from tmt.runtime.distraction_prose import BaseSettings, new_prose_model
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_revision import Observation, RevisionGate
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, train_record
from tmt.runtime import distraction_prose, distraction_sleep


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_single_wrong_occurs_once_per_visit_and_leaks_through_both_baselines(seed, monkeypatch):
    corpus = make_conflict_corpus(seed, SINGLE, 0)

    class Model:
        optimizer = None

    class Teacher:
        def replay_targets(self, record):
            return None

    monkeypatch.setattr(distraction_prose, 'answer_nll', lambda *_: 0.1)
    monkeypatch.setattr(distraction_sleep, 'train_record', lambda _, record, **kwargs: record.target_tokens)
    for arm in ARMS:
        scheduler = scheduler_for(arm, Teacher(), corpus.focus, seed)
        wrong_writes = 0
        for slots, revisions in list(batches(corpus))[:4]:
            counts = Counter(slot.incoming for slot in slots if slot.partition == 'familiar_noise')
            assert len(counts) == 2 and set(counts.values()) == {1}
            plan, wake, sleep = train_cycle(arm, Model(), scheduler, slots, revisions)
            assert wake == sleep == 60
            wrong_writes += sum(slots[i].partition == 'familiar_noise' for i in set(plan.wake).union(plan.recent))
        assert wrong_writes == {'R8': 4, 'R8-Conflict': 2, 'R11': 0}[arm]


@pytest.mark.parametrize(('seed', 'regime'), tuple(product(DEV_SEEDS, WAVE_REGIMES)))
def test_r11_routes_all_current_source_records_and_zero_chatter_or_stale(seed, regime):
    corpus = make_conflict_corpus(seed, regime, 0)
    gate = RevisionGate(corpus.focus, MINIMUM_SUPPORT)
    arrived_updates = set()
    chosen_updates = set()
    for cycle, (slots, revisions) in enumerate(batches(corpus)):
        eligible = gate.select(observations(slots, revisions))
        assert set(eligible) == {i for i, slot in enumerate(slots) if slot.partition in ('updated', 'novel_update')}
        assert not any(slots[i].partition in (*WRONG, 'stale') for i in eligible)
        assert {slot.incoming.target_tokens for slot in slots} == {5}
        arrived_updates.update(slot.incoming.prompt for slot in slots if slot.partition == 'updated')
        chosen_updates.update(slots[i].incoming.prompt for i in eligible if slots[i].partition == 'updated')
        if cycle == 39:
            assert len(arrived_updates) == len(chosen_updates) == 64
    assert len(corpus.stream) == 10 * len(corpus.focus)


@pytest.mark.parametrize('regime', CONTESTED)
def test_contested_edits_confront_old_answers_in_same_prompt_and_prior_visits(regime):
    corpus = make_conflict_corpus(DEV_SEEDS[0], regime, 0)
    cycles = list(batches(corpus))
    first_edit = 3 if regime == REPEATED else 0
    slots, _ = cycles[first_edit]
    edits = {slot.incoming.prompt: slot.incoming for slot in slots if slot.partition == 'updated'}
    assert len(edits) == 2
    old = Counter(slot.incoming for slot in slots if slot.partition == 'stale')
    assert {record.prompt for record in old} == edits.keys()
    assert set(old.values()) == {4}
    assert all(record.answer != edits[record.prompt].answer for record in old)
    for prior, revisions in cycles[:first_edit]:
        assert not any(slot.partition == 'updated' for slot in prior)
        assert all(revision == 0 for slot, revision in zip(prior, revisions, strict=True) if slot.incoming in old)
        assert all(sum(slot.incoming == record for slot in prior) == 6 for record in old)


def test_revision_gate_uses_provenance_for_identical_text_and_fences_revision_conflict():
    old, new, other = (prose_record(FOCUS, 'Alderbank', value) for value in ('viable', 'feasible', 'resilient'))
    same_text = (Observation(new), Observation(new, 1), Observation(new, 1))
    gate = RevisionGate((old,), 2)
    assert gate.select(same_text) == (1, 2)
    assert gate.select((Observation(old, 0),) * 5) == ()
    for batch in ((Observation(new, 1), Observation(other, 1)), (Observation(other, 1), Observation(new, 1))):
        gate = RevisionGate((old,), 2)
        assert gate.select(batch + (Observation(new, 1),)) == ()
        assert gate.select((Observation(new, 1),) * 2) == ()
        assert gate.select((Observation(old, 2),) * 2) == (0, 1)


def test_unverified_arrivals_age_support_without_reopening_a_retired_revision():
    old, new = (prose_record(FOCUS, 'Alderbank', value) for value in ('viable', 'feasible'))
    gate = RevisionGate((old,), 2)
    assert gate.select((Observation(new, 3),)) == ()
    assert gate.select((Observation(old),) * 192) == ()
    assert not gate.support
    assert gate.select((Observation(old, 2),) * 3) == ()
    assert gate.select((Observation(new, 3),) * 2) == (0, 1)
    with pytest.raises(ValueError, match='nonnegative'):
        Observation(new, -1)


@pytest.mark.parametrize('regime', (SINGLE, FRESH, REPEATED))
def test_real_r11_weights_and_schedule_ignore_partition_labels(regime):
    seed = DEV_SEEDS[0]
    corpus = make_conflict_corpus(seed, regime, 0)
    settings = BaseSettings(dim=16)
    model = new_prose_model(seed, settings)
    train_record(model, corpus.focus[0])
    snapshot = ModelState.capture(model)
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(snapshot.parameters)
    audit = audit_invariance('R11', seed, settings, snapshot, teacher, corpus)
    assert audit['cycles'] == 4 and audit['changed_labels'] > 0
    slots, revisions = next(batches(corpus))
    scrubbed = tuple(replace(slot, partition='audit-only', neutral=slot.incoming) for slot in slots)
    assert observations(slots, revisions) == observations(scrubbed, revisions)


def test_split_guards_reject_all_prior_seeds_and_accept_only_preregistered_sets():
    for seed in (*range(600), -1, 600, 602, 660, 601.0, True):
        with pytest.raises(ValueError):
            validate_seed('held-out', seed)
    for seed in HELD_OUT_SEEDS:
        validate_seed('held-out', seed)
        with pytest.raises(ValueError):
            validate_seed('dev', seed)
    for seed in DEV_SEEDS:
        validate_seed('dev', seed)
    with pytest.raises(ValueError, match='development seeds'):
        calibrate(seeds=(*DEV_SEEDS, HELD_OUT_SEEDS[0]))
    assert calibrate()['selected'] == MINIMUM_SUPPORT


def test_verify_freeze_requires_clean_exact_head_and_preregistration(tmp_path):
    commit = 'f' * 40
    prereg = tmp_path / PREREGISTRATION
    prereg.parent.mkdir()
    prereg.touch()
    clean = lambda _: (commit, [BASE_COMMIT], [])
    verify_freeze(commit, tmp_path, snapshot=clean)
    for invalid in (None, 'f' * 39, 'F' * 40, 'g' * 40, '-' * 40):
        with pytest.raises(ValueError, match='40-character'):
            verify_freeze(invalid, tmp_path, snapshot=clean)
    with pytest.raises(ValueError, match='does not match'):
        verify_freeze('a' * 40, tmp_path, snapshot=clean)
    with pytest.raises(ValueError, match='must be clean'):
        verify_freeze(commit, tmp_path, snapshot=lambda _: (commit, [BASE_COMMIT], ['?? untracked.py']))
    with pytest.raises(ValueError, match='directly descend'):
        verify_freeze(commit, tmp_path, snapshot=lambda _: (commit, ['a' * 40], []))
    prereg.unlink()
    with pytest.raises(ValueError, match='preregistration'):
        verify_freeze(commit, tmp_path, snapshot=clean)


def test_paired_ci_uses_between_seed_differences_and_student_t():
    control = [4, 2, 3, 2, 1, 4]
    assert paired_interval(control, control) == (0, 0, 0)
    assert paired_interval([4, 3, 5, 5, 5, 9], control) == pytest.approx((2.5, 0.5366857, 4.4633143))
    with pytest.raises(ValueError, match='six seeds'):
        paired_interval(control[:-1], control[:-1])
