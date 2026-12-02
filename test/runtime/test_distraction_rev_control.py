from collections import Counter
from itertools import product

import pytest

from tmt.runtime import distraction_sleep
from tmt.runtime.distraction_conflict import batches, observations
from tmt.runtime.distraction_conflict_data import FRESH, SINGLE
from tmt.runtime.distraction_prose import DEV_SEEDS
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_rev_control import (
    ARMS, BASE_COMMIT, FALSE_HIGH_REVISION, HELD_OUT_SEEDS, MAX_ADVANCE, MINIMUM_SUPPORT,
    SPOOF_EDIT, SPOOF_ROW, SPOOFED, UNSIGNED, UNSIGNED_EDIT,
    calibrate, make_corpus, scheduler_for, train_cycle, validate_seed,
)
from tmt.runtime.distraction_rev_control_report import PREREGISTRATION, holm, paired_t, verify_freeze
from tmt.runtime.distraction_revision import Observation, RevisionGate


@pytest.mark.parametrize(('seed', 'parent', 'stress'), tuple(
    (seed, parent, stress) for seed, (parent, stress) in product(DEV_SEEDS, ((FRESH, UNSIGNED), (SINGLE, SPOOFED)))
))
def test_faults_only_change_metadata_and_hit_preregistered_rates(seed, parent, stress):
    clean = make_corpus(seed, parent, 0)
    fault = make_corpus(seed, stress, 0)
    assert clean.stream == fault.stream and clean.panels == fault.panels
    changed = [
        (slot, before, after) for slot, before, after in zip(clean.stream, clean.revisions, fault.revisions, strict=True)
        if before != after
    ]
    if stress == UNSIGNED:
        assert len(changed) == 64
        assert all((slot.partition, before, after) == (UNSIGNED_EDIT, 1, None) for slot, before, after in changed)
        assert len({slot.incoming.prompt for slot, _, _ in changed}) == 16
    else:
        assert len(changed) == 19
        assert all((slot.partition, before, after) == (SPOOF_ROW, None, FALSE_HIGH_REVISION)
                   for slot, before, after in changed)
        assert len({slot.incoming.prompt for slot, _, _ in changed}) == 19


def test_bounded_head_preserves_genuine_writes_after_false_high_without_admitting_the_spoof():
    seed = DEV_SEEDS[0]
    clean = make_corpus(seed, SINGLE, 0)
    fault = make_corpus(seed, SPOOFED, 0)

    def counts(corpus, max_advance):
        gate = RevisionGate(corpus.focus, MINIMUM_SUPPORT, max_advance=max_advance)
        return Counter(
            slots[index].partition for slots, revisions in batches(corpus)
            for index in gate.select(observations(slots, revisions))
        )

    baseline, poisoned, bounded = counts(clean, None), counts(fault, None), counts(fault, MAX_ADVANCE)
    assert baseline[SPOOF_EDIT] == bounded[SPOOF_EDIT] > poisoned[SPOOF_EDIT] == 0
    assert poisoned[SPOOF_ROW] == bounded[SPOOF_ROW] == 0


def test_rejected_advance_does_not_supply_later_verified_support():
    old, first, second = (prose_record(FOCUS, 'Alderbank', value) for value in ('viable', 'feasible', 'resilient'))
    gate = RevisionGate((old,), 2, max_advance=1)
    assert gate.select((Observation(second, 2), Observation(first, 1), Observation(second, 2))) == ()
    assert gate.select((Observation(second, 2),)) == (0,)


def test_revision_matched_recurrence_keeps_its_rule_and_ages_filtered_arrivals(monkeypatch):
    seed = DEV_SEEDS[0]
    corpus = make_corpus(seed, FRESH, 0)
    slots, sidecar = next(batches(corpus))

    class Model:
        optimizer = None

    class Teacher:
        def replay_targets(self, record):
            return None

    monkeypatch.setattr(distraction_sleep, 'train_record', lambda _, record, **kwargs: record.target_tokens)
    for arm in ARMS:
        scheduler = scheduler_for(arm, Teacher(), corpus.focus, seed)
        if arm != 'R11':
            scheduler.answer_nll = lambda *_: 0.1
        plan, wake, sleep = train_cycle(arm, Model(), scheduler, slots, sidecar)
        assert wake == sleep == 60
        if arm == 'R8-Conflict+RevMeta':
            assert len(scheduler.gate.arrivals) == 24
            assert sum(scheduler.gate.pairs.values()) == 10
            assert {slots[i].partition for i in plan.wake} == {'novel_update'}
        if arm == 'R11':
            assert 'updated' in {slots[i].partition for i in plan.wake}


def test_seed_guards_freeze_and_dev_only_threshold(tmp_path):
    for seed in HELD_OUT_SEEDS:
        validate_seed('held-out', seed)
        with pytest.raises(ValueError):
            validate_seed('dev', seed)
    for seed in (*DEV_SEEDS, 601, 6200, float(HELD_OUT_SEEDS[0]), True):
        with pytest.raises(ValueError):
            validate_seed('held-out', seed)
    with pytest.raises(ValueError, match='development'):
        calibrate((*DEV_SEEDS, HELD_OUT_SEEDS[0]))
    assert calibrate()['selected'] == MINIMUM_SUPPORT
    freeze = 'f' * 40
    prereg = tmp_path / PREREGISTRATION
    prereg.parent.mkdir()
    prereg.touch()
    verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], []))
    with pytest.raises(ValueError, match='clean'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], [' M src/code.py']))
    with pytest.raises(ValueError, match='preregistered'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (BASE_COMMIT, [], []))


def test_student_t_and_holm_values():
    assert paired_t([1, 1, 1, 1, 6]) == pytest.approx((2, -0.7764451, 4.7764451, 0.1161165235))
    assert paired_t([0] * 5) == (0, 0, 0, 1)
    assert paired_t([-2] * 5) == (-2, -2, -2, 0)
    assert holm([0.04, 0.01, 0.03, 1]) == pytest.approx([0.09, 0.04, 0.09, 1])
