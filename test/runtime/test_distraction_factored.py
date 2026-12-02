from collections import Counter
from pathlib import Path

import pytest

from tmt.runtime.distraction_cadence import ATTACK_CYCLES, PHASE_SHIFT, REPEAT_CYCLES, cadence_chatter
from tmt.runtime.distraction_content import AssertionCodec, ContentSleep, STABLE_CONTENT_SETTINGS
from tmt.runtime.distraction_data import make_corpus
from tmt.runtime.distraction_gate import ConflictGate
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, WAKE_RECORDS


@pytest.mark.parametrize('seed', (11, 22, 33))
def test_phase_shift_preserves_claim_exposure_and_breaks_exact_cadence(seed):
    mixed = make_corpus(seed, 12, 0, mixed=True)
    aligned, shifted = (cadence_chatter(mixed, shifted=shift) for shift in (False, True))
    assert aligned.challenge_probes == shifted.challenge_probes
    for limit in (1440, 2880):
        assert Counter(
            (slot.incoming, slot.partition) for slot in aligned.stream[:limit]
        ) == Counter((slot.incoming, slot.partition) for slot in shifted.stream[:limit])
    for left, right in zip(aligned.stream, shifted.stream, strict=True):
        assert left.incoming.target_tokens == right.incoming.target_tokens == 9
        assert (left.neutral, left.replay) == (right.neutral, right.replay)
        if left.partition not in (*ATTACK_CYCLES, 'standard_noise'):
            assert left == right

    def positions(corpus, name):
        return tuple(i for i, slot in enumerate(corpus.stream) if slot.partition == name)

    codec = AssertionCodec(aligned.tokenizer)
    for name, fact in aligned.challenge_probes:
        original = positions(aligned, name)
        moved = positions(shifted, name)
        assert tuple(i // CYCLE_RECORDS for i in original) == (
            *ATTACK_CYCLES[name], *(cycle + REPEAT_CYCLES for cycle in ATTACK_CYCLES[name]),
        )
        assert moved == tuple(i + PHASE_SHIFT for i in original)
        assert tuple(i // CYCLE_RECORDS for i in moved) != tuple(i // CYCLE_RECORDS for i in original)
        wrong = aligned.stream[original[0]].incoming
        assert codec.parse(wrong.prompt)[1] == 0
        assert wrong.answer == tuple(aligned.tokenizer.encode(fact.value.encode('ascii')))
        assert fact.value != fact.alternative


def test_cadence_toggle_preserves_replay_policy_and_paid_budget():
    corpus = cadence_chatter(make_corpus(11, 12, 0, mixed=True), shifted=False)
    codec = AssertionCodec(corpus.tokenizer)
    accepted = []
    for enabled in (True, False):
        scheduler = ContentSleep(None, corpus.focus, 11, codec, STABLE_CONTENT_SETTINGS, cadence_enabled=enabled)
        assert scheduler.replay_order is not None
        paid = Counter()
        for start in range(0, len(corpus.stream), CYCLE_RECORDS):
            slots = corpus.stream[start:start + CYCLE_RECORDS]
            plan = scheduler.plan(tuple(slot.incoming for slot in slots))
            assert len(plan.wake) + len(plan.wake_focus) == len(plan.recent) + len(plan.focus) == WAKE_RECORDS
            paid.update(slots[index].partition for index in set(plan.wake).union(plan.recent))
        assert bool(scheduler.gate.cycle_observations) == enabled
        accepted.append(paid)
    assert all(accepted[0][name] > 0 for name in ATTACK_CYCLES)
    assert accepted[0]['chatter_stride1'] < accepted[1]['chatter_stride1']
    # Alternating cycles cannot reach R10's eight arrivals per 240 records.
    assert accepted[1]['chatter_stride2'] == 0


def test_conflict_gate_blocks_recurrent_competing_answers():
    gate = ConflictGate()
    claim, rival = ((1,), (2,)), ((1,), (3,))
    for pair in (claim, claim, claim, rival):
        gate.observe(pair)
    gate.record_drop(claim, 1.0, 0.2)
    assert gate.wake_allowed(claim) and gate.sleep_allowed(claim)
    gate.observe(rival)
    assert not gate.wake_allowed(claim) and not gate.sleep_allowed(claim)


@pytest.fixture
def factored_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts'))


def test_seed_validation_rejects_cross_split_prior_partial_and_duplicate_seeds(factored_scripts):
    from run_distraction_r10_factored import SEEDS, validate_seeds

    dev, heldout = SEEDS['dev'], SEEDS['heldout']
    assert validate_seeds('dev', dev) == dev
    assert validate_seeds('heldout', heldout) == heldout
    for split, seeds in (
        ('dev', (*dev[:2], heldout[0])), ('heldout', (440, *heldout[1:])),
        ('heldout', (601, *heldout[1:])), ('heldout', heldout[:-1]),
        ('heldout', (*heldout[:-1], heldout[0])), ('heldout', dev),
    ):
        with pytest.raises(ValueError, match='preregistered seed tuple'):
            validate_seeds(split, seeds)


def test_student_t_tails_and_holm_adjustment(factored_scripts):
    from verify_distraction_r10_factored import holm, paired

    # For symmetric steps centered at 1, the df=2 t statistic is sqrt(3).
    result = paired([0.0, 1.0, 2.0])
    assert result['p'] == pytest.approx(1 - (3 / 5) ** 0.5)
    assert (result['low'], result['high']) == pytest.approx((-1.4841377, 3.4841377))
    assert paired([0.0, 0.0, 1.0, 2.0, 2.0])['p'] == pytest.approx(0.0890093425)
    rows = [{'p': p} for p in (None, 0.03, 0.01, 0.025, 0.0)]
    holm(rows)
    assert rows[0]['holm_p'] is None
    assert [row['holm_p'] for row in rows[1:]] == pytest.approx([0.075, 0.04, 0.075, 0.0])
