from collections import Counter, defaultdict
from math import log

import pytest

from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_prose import (
    DEV_SEEDS, SLEEP_ARMS, BaseSettings, ConflictGate, ProseRecurrenceGate, check_label_invariance, make_scheduler,
    new_prose_model, summarize_ifr,
)
from tmt.runtime.distraction_prose_data import FOCUS, REGIMES, make_prose_corpus, prose_record, prose_tokenizer
from tmt.runtime import distraction_prose, distraction_sleep
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, FocusTeacher, train_record


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_fixed_token_budgets_and_independent_probe_entities(seed):
    corpora = [make_prose_corpus(seed, regime, 1) for regime in REGIMES]
    standard = corpora[0]
    for corpus in corpora:
        assert (corpus.focus, corpus.warmup, corpus.panels) == (standard.focus, standard.warmup, standard.panels)
        assert len(corpus.stream) == 10 * len(corpus.focus)
        assert 5 * len(corpus.focus) % CYCLE_RECORDS == 0
        assert {slot.neutral.target_tokens for slot in corpus.stream} == {5}
        assert {slot.incoming.target_tokens for slot in corpus.stream} == {5}
        for panel, facts in corpus.panels.items():
            assert len({fact.entity for fact in facts}) == len(facts) == (128 if panel == 'unchanged' else 64)
            assert all(fact.value != fact.alternative for fact in facts)

    persistent = corpora[-1]
    stream = persistent.stream[:5 * len(persistent.focus)]
    expected = {
        prose_record(FOCUS, fact.entity, fact.value).prompt: (
            prose_record(FOCUS, fact.entity, fact.value).answer,
            prose_record(FOCUS, other.entity, other.value).answer,
        )
        for fact, other in zip(persistent.panels['revised'], persistent.panels['familiar_chatter'], strict=True)
    }
    covered = set()
    for index in range(0, len(stream), CYCLE_RECORDS):
        answers = defaultdict(Counter)
        for slot in stream[index:index + CYCLE_RECORDS]:
            if slot.partition in ('updated', 'familiar_noise'):
                answers[slot.incoming.prompt][slot.incoming.answer] += 1
        for prompt, counts in answers.items():
            true, wrong = expected[prompt]
            assert len(counts) == 2 and counts[true] == 2 and counts[wrong] == 4
        covered.update(answers)
    assert covered == expected.keys()
    sample, = standard.focus[:1]
    text = b''.join(map(prose_tokenizer().decode, sample.tokens))
    assert text.startswith(b'Records confirm ') and text.endswith(b'.')


def test_conflict_gate_abstains_after_a_second_recurrent_answer():
    gate = ConflictGate()
    correct, wrong, singleton = (((1,), (token,)) for token in (10, 11, 12))
    gate.begin_cycle()
    for pair in (correct, singleton, correct, correct):
        gate.observe(pair)
    gate.record_drop(correct, 1.0, 0.5)
    assert gate.wake_allowed(correct) and gate.sleep_allowed(correct)
    for pair in (wrong,) * 4:
        gate.observe(pair)
    gate.record_drop(wrong, 1.0, 0.5)
    assert all(not gate.wake_allowed(pair) and not gate.sleep_allowed(pair) for pair in (correct, wrong))
    for _ in range(gate.settings.window_arrivals):
        gate.observe(((2,), (20,)))
    assert gate.wake_allowed(correct)


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_real_schedulers_ignore_shuffled_partition_labels(seed):
    corpus = make_prose_corpus(seed, 'persistent-answer', 0)
    settings = BaseSettings(dim=16)
    model = new_prose_model(seed, settings)
    train_record(model, corpus.focus[0])
    snapshot = ModelState.capture(model)
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(snapshot.parameters)
    for arm in SLEEP_ARMS:
        result = check_label_invariance(arm, seed, settings, snapshot, teacher, corpus)
        assert result['cycles'] == 2 and result['changed_labels'] > 0


def test_ifr_summary_keeps_heavy_tail_visible():
    rows = [{'ifr': value, 'log_ifr': log(value)} for value in (0.1, 1, 10_000)]
    summary = summarize_ifr(rows)
    assert summary == pytest.approx({'arithmetic': (0.1 + 1 + 10_000) / 3, 'median': 1, 'geometric': 10})


def test_prose_gate_keeps_the_content_word_at_start_of_prompt():
    record = prose_record(FOCUS, 'Alderbank', 'viable')
    assert ProseRecurrenceGate.key(record) == (record.prompt, record.answer)


@pytest.mark.parametrize('seed', DEV_SEEDS)
def test_conflict_abstention_uses_the_same_paid_budget_as_r8(seed, monkeypatch):
    corpus = make_prose_corpus(seed, 'persistent-answer', 0)
    cycle = corpus.stream[:CYCLE_RECORDS]
    incoming = tuple(slot.incoming for slot in cycle)
    wrong = {index for index, slot in enumerate(cycle) if slot.partition == 'familiar_noise'}
    contested = wrong | {index for index, slot in enumerate(cycle) if slot.partition == 'updated'}

    class Teacher:
        def replay_targets(self, record):
            return None

    class Model:
        optimizer = None

    monkeypatch.setattr(distraction_prose, 'answer_nll', lambda *_: 0.1)
    monkeypatch.setattr(distraction_sleep, 'train_record', lambda _, record, **kwargs: record.target_tokens)
    r8, wake, sleep = make_scheduler('R8', Teacher(), corpus.focus, seed).train_cycle(Model(), incoming)
    conflict, masked_wake, masked_sleep = make_scheduler(
        'R8-Conflict', Teacher(), corpus.focus, seed,
    ).train_cycle(Model(), incoming)
    assert wake == sleep == masked_wake == masked_sleep == CYCLE_RECORDS * incoming[0].target_tokens // 2
    assert wrong.intersection(r8.wake, r8.recent)
    assert contested.isdisjoint((*conflict.wake, *conflict.recent))
