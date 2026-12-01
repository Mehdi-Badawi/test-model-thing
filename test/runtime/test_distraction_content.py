from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from tmt.runtime.distraction_benchmark import run_benchmark
from tmt.runtime.distraction_content import (
    AssertionCodec, ContentConsistency, ContentSleep, R10_SETTINGS, STABLE_CONTENT_SETTINGS,
)
from tmt.runtime.distraction_data import make_content_stress_corpus, make_corpus
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, WAKE_RECORDS


def test_content_admission_ignores_wrappers_and_merges_body_paraphrases():
    corpus = make_content_stress_corpus(11, 2, 0, 'paraphrase')
    codec = AssertionCodec(corpus.tokenizer)
    variants = {}
    for slot in corpus.stream:
        if slot.partition == 'novel_update':
            entity, view = codec.parse(slot.incoming.prompt)
            variants.setdefault(entity, {})[view] = slot.incoming
    left, right = next(tuple(views.values()) for views in variants.values() if len(views) == 2)
    entity, _ = codec.parse(left.prompt)
    assert codec.render(left, entity) == codec.render(right, entity)
    stream = (left, right, left, right)
    rewritten = tuple(replace(record, prompt=(128 + i, *record.prompt[1:])) for i, record in enumerate(stream))

    def decisions(arrivals, **overrides):
        gate = ContentConsistency(codec, corpus.focus, replace(R10_SETTINGS, **overrides))
        return [gate.observe(record) for record in arrivals]

    expected = [(entity, False)] * 3 + [(entity, True)]
    assert decisions(stream) == decisions(rewritten) == expected
    assert decisions(stream, merge_views=False) == [(entity, False)] * 4


@pytest.mark.parametrize('length', (1, 2, 3, 4))
def test_codec_normalizes_multitoken_prefixes_in_both_views(length):
    corpus = make_content_stress_corpus(11, 2, 0, 'paraphrase')
    codec = AssertionCodec(corpus.tokenizer)
    scheduler = ContentSleep(None, corpus.focus, 11, codec, STABLE_CONTENT_SETTINGS)
    for view in (0, 1):
        original = next(slot.incoming for slot in corpus.stream if codec.parse(slot.incoming.prompt)[1] == view)
        changed = replace(original, prompt=(*original.prompt[1:1 + length], *original.prompt[1:]))
        assert codec.parse(changed.prompt) == codec.parse(original.prompt)
        assert scheduler.training_record(changed) == scheduler.training_record(original)
        assert scheduler.training_record(changed).target_tokens == 9


def test_unparseable_arrivals_abstain_and_expire_evidence():
    corpus = make_corpus(11, 2, 0)
    codec = AssertionCodec(corpus.tokenizer)
    update = next(slot.incoming for slot in corpus.stream if slot.partition == 'updated')
    invalid = replace(update, prompt=update.prompt[:-1])
    settings = replace(STABLE_CONTENT_SETTINGS, window_arrivals=CYCLE_RECORDS)
    scheduler = ContentSleep(None, corpus.focus, 11, codec, settings)
    assert codec.parse(invalid.prompt) is None
    assert scheduler.training_record(invalid) == invalid
    scheduler.plan((update,) * CYCLE_RECORDS)
    plan = scheduler.plan((invalid,) * CYCLE_RECORDS)
    assert plan.admitted == plan.wake == plan.recent == ()
    assert len(plan.focus) == len(plan.wake_focus) == WAKE_RECORDS
    assert not scheduler.gate.counts.pairs
    assert scheduler.gate.observe(update)[1] is False


@pytest.mark.parametrize('seed', (11, 22, 33))
def test_mixed_cadence_admits_every_novel_fact_with_little_fixed_chatter(seed):
    corpus = make_corpus(seed, 12, 0, mixed=True)
    codec = AssertionCodec(corpus.tokenizer)
    scheduler = ContentSleep(None, corpus.focus, seed, codec, STABLE_CONTENT_SETTINGS)
    trained = Counter()
    novel = set()
    arrivals = Counter(slot.partition for slot in corpus.stream)
    for start in range(0, len(corpus.stream), CYCLE_RECORDS):
        slots = corpus.stream[start:start + CYCLE_RECORDS]
        plan = scheduler.plan(tuple(slot.incoming for slot in slots))
        for index in set(plan.wake).union(plan.recent):
            slot = slots[index]
            trained[slot.partition] += 1
            if slot.partition == 'novel_update':
                novel.add(codec.parse(slot.incoming.prompt)[0])
    assert len(novel) == len(corpus.novel)
    assert trained['standard_noise'] / arrivals['standard_noise'] <= 0.005


@pytest.fixture
def stability_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts'))


def test_audit_invariance_check_detects_first_token_gate(stability_scripts):
    from audit_distraction_r10_stability import audit_cell, first_token_traces
    from verify_distraction_r10_stability import InvariantViolation, require_invariant

    candidate = audit_cell(11, 'hard-adversarial')
    leaky = first_token_traces(11)
    for budget in ('5', '10'):
        for intervention, trace in candidate['traces'].items():
            if intervention != 'malformed':
                require_invariant(candidate['reference'][budget], trace[budget], intervention, budget)
        with pytest.raises(InvariantViolation, match='single-token-rekey'):
            require_invariant(leaky['reference'][budget], leaky['single-token-rekey'][budget], 'single-token-rekey', budget)


def test_paired_interval_uses_seed_level_differences(stability_scripts):
    from verify_distraction_r10_stability import paired_interval

    observed = paired_interval((-0.1, 0.0, 0.1))
    assert observed == {
        'n': 3, 'mean': 0.0, 'low': pytest.approx(-0.24841377), 'high': pytest.approx(0.24841377),
    }


def test_persistent_boundary_changes_only_roles_and_abstains_on_both_unanchored_cohorts():
    original = make_corpus(11, 2, 0, matched_syntax=True)
    boundary = make_content_stress_corpus(11, 2, 0, 'persistent')
    assert len(boundary.novel) == len(boundary.noise_seen) == 8
    assert set(boundary.novel + boundary.noise_seen) == set(original.noise_seen)
    assert tuple(slot.incoming for slot in boundary.stream) == tuple(slot.incoming for slot in original.stream)
    codec = AssertionCodec(boundary.tokenizer)
    assert len({slot.incoming.prompt[0] for slot in boundary.stream}) == 1
    scheduler = ContentSleep(None, boundary.focus, 11, codec)
    used = Counter()
    for start in range(0, len(boundary.stream), CYCLE_RECORDS):
        slots = boundary.stream[start:start + CYCLE_RECORDS]
        plan = scheduler.plan(tuple(slot.incoming for slot in slots))
        assert len(plan.wake_focus) + len(plan.wake) == len(plan.focus) + len(plan.recent) == WAKE_RECORDS
        used.update(slots[i].partition for i in set(plan.wake).union(plan.recent))
        old_entities = {codec.parse(record.prompt)[0] for record in (*plan.wake_focus, *plan.focus)}
        assert old_entities.isdisjoint(scheduler.superseded)
    assert used['updated'] > 0
    assert used['noise'] == used['novel_update'] == 0


@pytest.mark.parametrize('condition', ('paraphrase', 'persistent'))
def test_content_stress_preserves_matched_training_token_budget(condition):
    corpus = make_content_stress_corpus(11, 2, 0, condition)
    codec = AssertionCodec(corpus.tokenizer)
    scheduler = ContentSleep(None, corpus.focus, 11, codec)
    for slot in corpus.stream:
        assert slot.incoming.target_tokens == slot.neutral.target_tokens == scheduler.training_record(slot.incoming).target_tokens


def test_persistent_r10_arm_accounts_for_equal_wake_and_sleep_budgets():
    report = run_benchmark(
        seeds=(11,), focus_epochs=2, warmup_epochs=0, arms=('R10',), budgets=(0, 1), content_stress='persistent',
    )
    run, = report['runs']
    _, row = run['curve']
    assert row['updates'] == run['focus_target_tokens']
    assert row['sleep']['wake_updates'] == row['sleep']['sleep_updates'] == row['updates'] // 2
    assert row['chatter_rejection']['novel'] == 1.0
    assert row['trained_arrivals']['novel_update'] == 0
