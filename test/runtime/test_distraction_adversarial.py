from collections import Counter, defaultdict
from dataclasses import replace
import json
import math

import pytest

from tmt.cli import cli
from tmt.runtime import distraction_benchmark as benchmark
from tmt.runtime import distraction_sleep as sleep
from tmt.runtime.distraction_data import ADVERSARIAL_BUDGETS, make_corpus
from tmt.runtime.distraction_gate import RecurrenceGate, RecurrenceSettings, RecurrenceSleep


def test_hard_stream_crosses_novelty_with_importance_at_every_budget():
    corpus = make_corpus(11, 2, 1, adversarial=True)
    standard = make_corpus(11, 2, 1)
    assert (corpus.focus, corpus.warmup) == (standard.focus, standard.warmup)
    assert corpus.stream == make_corpus(11, 2, 1, adversarial=True).stream

    def pair(record):
        entity = corpus.tokenizer.decode(record.prompt[4]).decode('ascii')
        value = b''.join(corpus.tokenizer.decode(token) for token in record.answer).decode('ascii')
        return entity, value

    familiar = {pair(record)[0] for record in corpus.focus}
    pre_stream = familiar | {pair(record)[0] for record in corpus.warmup}
    for budget in ADVERSARIAL_BUDGETS[1:]:
        stream = corpus.stream[:budget * len(corpus.focus)]
        counts = Counter(slot.partition for slot in stream)
        assert counts['updated'] == counts['novel_update'] == len(stream) // 8
        assert counts['familiar_noise'] == counts['noise'] == 3 * len(stream) // 8
        assert {slot.incoming.prompt[0] for slot in stream} == {corpus.focus[0].prompt[0]}
        assert sum(slot.replay is not None for slot in stream) == len(stream) // 2
        answers = defaultdict(lambda: defaultdict(set))
        occurrences = Counter()
        for slot in stream:
            entity, value = pair(slot.incoming)
            answers[slot.partition][entity].add(value)
            occurrences[slot.partition, entity] += 1
            assert slot.neutral.target_tokens == slot.incoming.target_tokens
            if slot.replay is not None:
                assert slot.partition in ('familiar_noise', 'noise')
                assert slot.replay.target_tokens == slot.incoming.target_tokens
        assert set(answers['updated']) <= set(answers['familiar_noise']) <= familiar
        assert set(answers['noise']).isdisjoint(pre_stream | set(answers['novel_update']))
        assert set(answers['novel_update']).isdisjoint(pre_stream)
        for partition, facts in (('updated', corpus.updated), ('novel_update', corpus.novel)):
            assert answers[partition] == {fact.entity: {fact.value} for fact in facts}
            assert min(occurrences[partition, fact.entity] for fact in facts) > 1
        for partition, facts in (('familiar_noise', corpus.noise_familiar), ('noise', corpus.noise_seen)):
            assert any(len(values) > 1 for values in answers[partition].values())
            assert all(fact.alternative not in answers[partition][fact.entity] for fact in facts)


def test_r8_is_causal_and_ignores_partition_and_wrapper(monkeypatch):
    corpus = make_corpus(11, 2, 0, adversarial=True)
    revised = next(slot for slot in corpus.stream if slot.partition == 'updated')
    other = next(slot for slot in corpus.stream if slot.partition == 'noise')
    slots = (revised, other, revised, revised, *([other] * (sleep.CYCLE_RECORDS - 4)))
    relabeled = tuple(
        replace(slot, partition='unrelated', incoming=replace(slot.incoming, prompt=(-1, *slot.incoming.prompt[1:])))
        for slot in slots
    )
    key = RecurrenceGate.key(revised.incoming)

    class Teacher:
        def replay_targets(self, record):
            assert record in corpus.focus

    class Model:
        optimizer = None
        trained = False

    def train(model, record, *, teacher_log_probs=None):
        model.trained = True
        return record.target_tokens

    def nll(model, prompt, answer):
        assert prompt in (revised.incoming.prompt[1:], other.incoming.prompt[1:])
        if not model.trained:
            return 2.0
        return 0.5 if (prompt, answer) == key else 2.0

    monkeypatch.setattr(sleep, 'train_record', train)
    outputs = []
    for stream in (slots, relabeled):
        scheduler = RecurrenceSleep(Teacher(), corpus.focus, 11, nll)
        plan, wake_steps, sleep_steps = scheduler.train_cycle(Model(), tuple(slot.incoming for slot in stream))
        assert set(plan.wake).isdisjoint((0, 1, 2))
        assert 3 in plan.wake
        assert plan.admitted == plan.recent == (3,)
        assert wake_steps == sleep_steps == sleep.WAKE_RECORDS * revised.incoming.target_tokens
        outputs.append(plan)
    assert outputs[0] == outputs[1]


def test_r8_bounds_recurrence_and_requires_finite_learnability():
    gate = RecurrenceGate(RecurrenceSettings(window_arrivals=4, pair_minimum=2))
    a, b = ((1,), (2,)), ((1,), (3,))
    assert [gate.observe(pair) for pair in (a, a, b, b, b, a)] == [False, True, False, True, True, False]
    assert gate.pairs == {a: 1, b: 3}
    gate.begin_cycle()
    assert gate.wake_allowed(a) and not gate.sleep_allowed(a)
    for before, after in ((math.nan, 0.1), (math.inf, 0.1), (1.0, -math.inf), (2.0, 2.0)):
        gate.record_drop(a, before, after)
        assert not gate.wake_allowed(a) and not gate.sleep_allowed(a)
    gate.record_drop(b, 0.20, 0.21)
    assert gate.wake_allowed(b) and gate.sleep_allowed(b)
    gate.begin_cycle()
    assert not gate.wake_allowed(a)
    gate.begin_cycle()
    assert gate.wake_allowed(a) and not gate.sleep_allowed(b)


def test_hard_matrix_counts_real_optimizer_steps_and_unique_arrivals():
    report = benchmark.run_benchmark(seeds=(11,), focus_epochs=2, warmup_epochs=0, adversarial=True, budgets=(0, 2))
    run, = report['runs']
    rows = {row['arm']: row for row in run['curve'] if row['multiple'] == 2}
    assert tuple(rows) == benchmark.MATRIX_ARMS
    for arm, row in rows.items():
        expected = 0 if arm == 'R0' else 2 * run['focus_target_tokens']
        assert row['updates'] == expected
        assert row['optimizer_step'] == run['focus_target_tokens'] + expected
        assert sum(row['trained_records'].values()) == (row['stream_records'] if expected else 0)
        assert all(count <= row['arrivals'][key] for key, count in row['trained_arrivals'].items())
        if 'sleep' in row:
            assert row['sleep']['wake_updates'] == row['sleep']['sleep_updates'] == expected // 2
    for partition in ('updated', 'novel_update'):
        assert rows['R2']['trained_arrivals'][partition] == rows['R1']['trained_arrivals'][partition]
        assert rows['R7']['sleep']['buffer_admitted_records'][partition] == rows['R5']['sleep']['buffer_admitted_records'][partition]


def test_adversarial_cli_serializes_nonfinite_results(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, 'version', lambda: 'tmt test')

    def diverged(*, adversarial, budgets, matched_syntax, progress):
        assert adversarial and budgets == [0, 2] and not matched_syntax
        return {'runs': [{'metrics': {'loss': math.nan, 'ifr': math.inf, 'margin': -math.inf}, 'updates': 864}]}

    monkeypatch.setattr(benchmark, 'run_benchmark', diverged)
    args = ['distraction-benchmark', '--adversarial', '--budgets', '0', '2']
    cli.main(args)
    stdout = capsys.readouterr().out
    output = tmp_path / 'trace.json'
    cli.main([*args, '--output', str(output)])
    assert output.read_text() == stdout
    assert json.loads(stdout) == {'runs': [{'metrics': {'loss': None, 'ifr': None, 'margin': None}, 'updates': 864}]}
