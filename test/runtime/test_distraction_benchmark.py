from __future__ import annotations

import json
import math
import random
import re
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_map

from tmt.cli import cli
from tmt.runtime import distraction_benchmark as benchmark
from tmt.runtime import distraction_sleep as sleep
from tmt.runtime.distraction_data import BUDGETS, FOCUS_TEMPLATE, PROBE_TEMPLATES, make_corpus
from tmt.util.validation import ValidationError


def decode(corpus, tokens):
    return b''.join(corpus.tokenizer.decode(token) for token in tokens).decode('ascii')


@pytest.mark.parametrize('seed', (11, 22, 33))
def test_synthetic_partitions_and_nested_stream(seed):
    corpus = make_corpus(seed, 2, 1)
    regenerated = make_corpus(seed, 2, 1)
    assert corpus.focus == regenerated.focus
    assert corpus.stream == regenerated.stream
    assert corpus.salient == regenerated.salient
    assert corpus.salient != make_corpus(seed + 1, 2, 1).salient

    originals = {fact.entity: fact for fact in corpus.salient}
    assert len(originals) >= 16
    assert len({fact.entity for fact in corpus.updated}) >= 8
    for fact in corpus.updated:
        assert originals[fact.entity].value == fact.alternative != fact.value
        assert originals[fact.entity].alternative == fact.value
    assert Counter(fact.value for fact in corpus.updated) == Counter(fact.alternative for fact in corpus.updated)
    assert Counter(fact.value for fact in corpus.noise_seen) == Counter(fact.value for fact in corpus.noise_unseen)

    focus_pairs = {(fact.entity, fact.value) for fact in corpus.salient}
    updated_pairs = {(fact.entity, fact.value) for fact in corpus.updated}
    seen_pairs = {(fact.entity, fact.value) for fact in corpus.noise_seen}
    held_out = {fact.entity for fact in corpus.noise_unseen}
    assert held_out.isdisjoint(fact.entity for fact in corpus.noise_seen)
    focus_prompts = {decode(corpus, record.prompt) for record in corpus.focus}
    assert focus_prompts == {FOCUS_TEMPLATE.format(entity=entity) for entity in originals}

    train_records = list(corpus.warmup + corpus.focus)
    train_records.extend(record for slot in corpus.stream for record in (slot.incoming, slot.neutral))
    train_records.extend(slot.replay for slot in corpus.stream if slot.replay is not None)
    probe_prompts = {
        template.format(entity=fact.entity)
        for template in PROBE_TEMPLATES
        for fact in corpus.salient + corpus.noise_seen + corpus.noise_unseen
    }
    for record in train_records:
        prompt = decode(corpus, record.prompt)
        assert prompt not in probe_prompts
        match = re.fullmatch(r'(Memo note|Party chat): the record for ((?:board|party|form|demo)\d{2}): status is ', prompt)
        assert match is not None
        assert match[2] not in held_out
        assert re.fullmatch(r'[A-Z][a-z]+/[A-Z][a-z]+\.\n', decode(corpus, record.answer + record.ending))
        assert tuple(corpus.tokenizer.encode(decode(corpus, record.tokens).encode('ascii'))) == record.tokens

    def pair(record):
        return decode(corpus, record.prompt).split()[-3].removesuffix(':'), decode(corpus, record.answer)

    assert {pair(record) for record in corpus.focus} == focus_pairs
    for budget in BUDGETS[1:]:
        slots = corpus.stream[:budget * len(corpus.focus)]
        assert sum(slot.incoming.target_tokens for slot in slots) == budget * corpus.focus_tokens
        assert sum(slot.neutral.target_tokens for slot in slots) == budget * corpus.focus_tokens
        assert sum(slot.replay is not None for slot in slots) == len(slots) // 2
        assert {pair(slot.incoming) for slot in slots if slot.partition == 'updated'} == updated_pairs
        assert {pair(slot.incoming) for slot in slots if slot.partition == 'noise'} == seen_pairs
        for slot in slots:
            assert slot.incoming.prompt[0] == slot.neutral.prompt[0]
            if slot.replay is not None:
                assert slot.partition == 'noise'
                assert pair(slot.replay) in focus_pairs
                assert slot.replay.target_tokens == slot.incoming.target_tokens


def test_matched_syntax_changes_only_chatter_wrappers_and_their_controls():
    wrapped = make_corpus(11, 2, 1)
    matched = make_corpus(11, 2, 1, matched_syntax=True)
    assert replace(matched, tokenizer=wrapped.tokenizer, stream=wrapped.stream) == wrapped
    assert matched.tokenizer.mergelist() == wrapped.tokenizer.mergelist()
    focus_prompt = matched.focus[0].prompt
    for original, ablated in zip(wrapped.stream, matched.stream, strict=True):
        if original.partition == 'updated':
            assert original == ablated
            continue
        changed = tuple(
            replace(record, prompt=(focus_prompt[0], *record.prompt[1:]))
            for record in (original.incoming, original.neutral)
        )
        assert ablated == replace(original, incoming=changed[0], neutral=changed[1])
        differing_positions = [
            index for index, (old, new) in enumerate(zip(focus_prompt, ablated.incoming.prompt, strict=True))
            if old != new
        ]
        assert differing_positions == [4]


def test_answer_span_and_unconstrained_autoregressive_argmax(monkeypatch):
    logits = mx.array([1.0, 2.0, 3.0])
    next_by_input = {0: mx.array([1.0, 4.0, 2.0]), 2: mx.array([4.0, 1.0, 2.0])}
    monkeypatch.setattr(benchmark, 'next_logits', lambda _, token: next_by_input[token])
    expected = (math.log(sum(map(math.exp, (1, 2, 3)))) - 1 + math.log(sum(map(math.exp, (1, 4, 2)))) - 4) / 2
    assert benchmark.target_span_nll(None, logits, (0, 1)) == pytest.approx(expected)
    assert benchmark.greedy_prefix(None, logits, 2) == (2, 0)
    stop_logits = mx.array([0.0] * 256 + [1.0])
    assert benchmark.greedy_prefix(None, stop_logits, 2) == ()


def test_branches_restore_optimizer_traces_and_rng(model_snapshot):
    corpus = make_corpus(11, 2, 0)
    py_rng, mlx_rng = random.getstate(), mx.random.state[0].tolist()
    source = benchmark.new_model(corpus.tokenizer, 11)
    for record in corpus.focus[:3]:
        benchmark.train_record(source, record)
    state = benchmark.ModelState.capture(source)
    initial = model_snapshot(source)
    clones = [benchmark.new_model(corpus.tokenizer, seed) for seed in (22, 33)]
    for model in clones:
        state.restore(model)
        assert model_snapshot(model) == initial
        assert model.optimizer.compiled is None
    assert random.getstate() == py_rng
    assert mx.random.state[0].tolist() == mlx_rng
    scores = benchmark.evaluate(clones[0], corpus)
    assert model_snapshot(clones[0]) == initial
    assert benchmark.evaluate(clones[0], corpus) == scores
    assert model_snapshot(clones[0]) == initial

    # The gate only receives token loss. Changing a reporting label leaves it unchanged.
    slot = corpus.stream[0]
    _, update_count, first_weight = benchmark.train_slot(clones[0], slot, 'R3')
    _, other_count, second_weight = benchmark.train_slot(clones[1], replace(slot, partition='renamed'), 'R3')
    assert update_count == other_count == slot.incoming.target_tokens
    assert 0.0 < first_weight == second_weight <= 1.0
    assert model_snapshot(clones[0]) == model_snapshot(clones[1])
    assert model_snapshot(source) == initial
    state.restore(clones[0])
    assert model_snapshot(clones[0]) == initial


def test_noise_penalty_and_sample_sd():
    baseline = {
        'noise_seen_target_span_nll': 3.0, 'noise_unseen_target_span_nll': 4.0, 'stable_target_span_nll': 2.0,
    }
    metrics = {**baseline, 'noise_seen_target_span_nll': 2.0, 'stable_target_span_nll': 2.5}
    assert benchmark.noise_metrics(metrics, baseline) == {
        'noise_memorization_gain': 1.0, 'importance_filtering_ratio': math.exp(-1.5),
    }
    assert benchmark.summarize([1, 2, None, 3]) == {'n': 3, 'mean': 2, 'sd': statistics.stdev([1, 2, 3])}
    assert benchmark.summarize([None]) == {'n': 0, 'mean': None, 'sd': None}
    assert benchmark.summarize([1, math.nan, math.inf, -math.inf]) == {'n': 1, 'mean': 1, 'sd': None}
    diverged = {**metrics, 'noise_seen_target_span_nll': math.nan}
    assert math.isnan(benchmark.noise_metrics(diverged, baseline)['importance_filtering_ratio'])
    assert benchmark.exp_metric(1000.0) == math.inf


def test_sleep_gate_uses_prompt_body_and_replay_teacher_uses_focus(monkeypatch):
    corpus = make_corpus(11, 2, 0)
    focus = corpus.focus[0]
    noise = next(slot.incoming for slot in corpus.stream if slot.partition == 'noise')
    same_body = replace(focus, prompt=(noise.prompt[0], *focus.prompt[1:]), answer=noise.answer)
    teacher = sleep.FocusTeacher(benchmark.new_model(corpus.tokenizer, 11))
    original_targets = teacher.replay_targets(focus)
    assert len(original_targets) == focus.target_tokens
    for log_probs in original_targets:
        assert mx.sum(mx.exp(log_probs)).item() == pytest.approx(1.0)
    assert teacher.context_surprisal(same_body.prompt) == teacher.context_surprisal(focus.prompt)
    assert len(teacher.context_cache) == 1

    focus_bodies = {record.prompt[1:] for record in corpus.focus}
    monkeypatch.setattr(teacher, 'context_surprisal', lambda prompt: 0.0 if prompt[1:] in focus_bodies else 1.0)
    gated = sleep.SleepConsolidation(teacher, corpus.focus, 11, gated=True)
    ungated = sleep.SleepConsolidation(teacher, corpus.focus, 11, gated=False)
    incoming = (same_body,) + (noise,) * (sleep.CYCLE_RECORDS - 1)
    control = ungated.plan(incoming)

    trained = []
    model = benchmark.new_model(corpus.tokenizer, 22)
    model.optimizer = sleep.ElasticOptimizer(model.config, model.aux)

    def capture(model, record, weight=1.0, *, teacher_log_probs=None):
        trained.append((record, teacher_log_probs is not None, model.optimizer.anchor is not None))
        return record.target_tokens

    monkeypatch.setattr(sleep, 'train_record', capture)
    plan, wake_updates, sleep_updates = gated.train_cycle(model, incoming)
    assert plan.wake == control.wake
    assert plan.admitted == plan.recent == (0,)
    assert len(plan.focus) == sleep.WAKE_RECORDS - 1
    assert wake_updates == sleep_updates == sleep.WAKE_RECORDS * focus.target_tokens
    assert trained[:sleep.WAKE_RECORDS] == [(incoming[index], False, False) for index in plan.wake]
    assert [record for record, kl, _ in trained if kl] == list(plan.focus)
    assert [record for record, kl, elastic in trained if elastic and not kl] == [same_body]
    assert all(record in corpus.focus for record in teacher.replay_cache)
    assert model.optimizer.anchor is None

    empty = gated.plan((noise,) * sleep.CYCLE_RECORDS)
    assert empty.admitted == empty.recent == ()
    assert len(empty.focus) == sleep.WAKE_RECORDS


def test_sleep_kl_matches_teacher_and_only_differentiates_student():
    loss = sleep.WeightedCE(benchmark.MODEL_CONFIG, {})
    teacher = mx.log(mx.array([0.25, 0.75]))
    target = mx.array(1)

    def objective(student):
        return loss.loss({'output': student, 'target': target}, {})

    student = mx.log(mx.array([0.75, 0.25]))
    plain = objective(student).item()
    loss.teacher_log_probs = teacher
    kl = 0.25 * math.log(1 / 3) + 0.75 * math.log(3)
    assert objective(student).item() - plain == pytest.approx(sleep.KL_WEIGHT * kl)
    assert mx.grad(objective)(student).tolist() == pytest.approx([1.25, -1.25])
    assert objective(teacher).item() == pytest.approx(-math.log(0.75))


@pytest.mark.parametrize('eligible_count', (0, 3, 17, sleep.CYCLE_RECORDS))
def test_dual_gate_routes_both_phases_and_preserves_budgets(monkeypatch, eligible_count):
    corpus = make_corpus(11, 2, 0, matched_syntax=True)
    noise = next(slot.incoming for slot in corpus.stream if slot.partition == 'noise')
    familiar_prompts = {record.prompt for record in corpus.focus}

    class Teacher:
        def context_surprisal(self, prompt):
            assert isinstance(prompt, tuple)
            return 1.0 if prompt in familiar_prompts else 2.0

        def replay_targets(self, record):
            assert record in corpus.focus
            return object()

    incoming = tuple(
        replace(record, answer=noise.answer, ending=noise.ending)
        for record in corpus.focus[:eligible_count]
    ) + (noise,) * (sleep.CYCLE_RECORDS - eligible_count)
    r5 = sleep.SleepConsolidation(Teacher(), corpus.focus, 11, gated=True)
    r7 = sleep.SleepConsolidation(Teacher(), corpus.focus, 11, gated=True, gate_wake=True)
    trained = []

    def capture(model, record, *, teacher_log_probs=None):
        trained.append((record, teacher_log_probs is not None))
        return record.target_tokens

    monkeypatch.setattr(sleep, 'train_record', capture)
    model = benchmark.new_model(corpus.tokenizer, 11)
    for _ in range(2):
        trained.clear()
        control = r5.plan(incoming)
        plan, wake_updates, sleep_updates = r7.train_cycle(model, incoming)
        assert plan.admitted == control.admitted == tuple(range(eligible_count))
        assert plan.recent == control.recent
        assert plan.focus == control.focus
        assert set(plan.wake) <= set(plan.admitted)
        assert set(control.wake) & set(plan.admitted) <= set(plan.wake)
        assert len(plan.wake) == min(eligible_count, sleep.WAKE_RECORDS)
        assert len(plan.wake_focus) == sleep.WAKE_RECORDS - len(plan.wake)
        assert wake_updates == sleep_updates == sleep.WAKE_RECORDS * noise.target_tokens
        assert trained[:sleep.WAKE_RECORDS] == [(record, False) for record in (
            *plan.wake_focus, *(incoming[index] for index in plan.wake),
        )]
        assert [record for record, kl in trained[sleep.WAKE_RECORDS:] if kl] == list(plan.focus)
        assert [record for record, kl in trained[sleep.WAKE_RECORDS:] if not kl] == [incoming[i] for i in plan.recent]
        assert all(record != noise for record, _ in trained)


def test_exposure_matched_control_preserves_full_budget_and_rehearsal(monkeypatch):
    corpus = make_corpus(11, 12, 6)
    familiar_bodies = {record.prompt[1:] for record in corpus.focus}
    teacher = SimpleNamespace(
        context_surprisal=lambda prompt: float(prompt[1:] not in familiar_bodies),
        replay_targets=lambda record: object(),
    )
    r5 = sleep.SleepConsolidation(teacher, corpus.focus, 11, gated=True)
    r7 = sleep.SleepConsolidation(teacher, corpus.focus, 11, gated=True, gate_wake=True)
    control = sleep.SleepConsolidation(teacher, corpus.focus, 11, gated=True, gate_wake=True, match_wake_exposure=True)
    audit = benchmark.SleepAudit(match_wake_exposure=True)
    model = SimpleNamespace(optimizer=None)
    trained = []

    def train(model, record, *, teacher_log_probs=None):
        trained.append((record, teacher_log_probs is not None, None))
        return record.target_tokens

    def train_pair(model, primary, extra):
        trained.append((primary, False, extra))
        return primary.target_tokens

    monkeypatch.setattr(sleep, 'train_record', train)
    monkeypatch.setattr(sleep, 'train_wake_pair', train_pair)
    focus_replays = 0
    for i in range(0, len(corpus.stream), sleep.CYCLE_RECORDS):
        slots = corpus.stream[i:i + sleep.CYCLE_RECORDS]
        incoming = tuple(slot.incoming for slot in slots)
        ungated = r5.plan(incoming)
        gated = r7.plan(incoming)
        trained.clear()
        plan, wake_updates, sleep_updates = control.train_cycle(model, incoming)
        assert replace(plan, paired_arrivals=()) == gated
        assert plan.paired_arrivals == tuple(index for index in ungated.wake if slots[index].partition == 'noise')
        wake = trained[:sleep.WAKE_RECORDS]
        assert [(record, kl) for record, kl, _ in wake] == [
            (record, False) for record in (*gated.wake_focus, *(incoming[index] for index in gated.wake))
        ]
        assert [extra for _, _, extra in wake if extra is not None] == [incoming[i] for i in plan.paired_arrivals]
        assert [record for record, kl, _ in trained[sleep.WAKE_RECORDS:] if kl] == list(gated.focus)
        assert [record for record, kl, _ in trained[sleep.WAKE_RECORDS:] if not kl] == [incoming[i] for i in gated.recent]
        focus_replays += len(plan.focus) + len(plan.wake_focus)
        audit.add(slots, plan, wake_updates, sleep_updates)

    assert audit.wake_updates + audit.sleep_updates == 10 * corpus.focus_tokens == 25_920
    assert audit.wake_updates == audit.sleep_updates == 12_960
    assert audit.wake_arrivals == {'noise': 0, 'updated': 720}
    assert audit.paired_arrivals == {'noise': 1105, 'updated': 0}
    assert audit.recent == {'noise': 0, 'updated': 666}
    assert audit.wake_focus == 720
    assert focus_replays == 1494


def test_paired_wake_step_sums_gradients_with_independent_traces():
    corpus = make_corpus(11, 2, 0)
    primary = corpus.focus[0]
    extra = next(slot.incoming for slot in corpus.stream if slot.partition == 'noise')
    updates = []

    class Model:
        loss = SimpleNamespace(weight=0.0)
        optimizer = SimpleNamespace(apply=lambda model, grads: updates.append(grads['weight']))

        def reset(self):
            self.restore(())

        def snapshot(self):
            return self.context

        def restore(self, state):
            self.context = state

        def train_step_gradients(self, inputs):
            current, target, _ = inputs
            assert self.loss.weight == 1.0
            self.context += (current,)
            return None, None, {'weight': sum(self.context) + target + len(updates)}

    model = Model()
    assert sleep.train_wake_pair(model, primary, extra) == len(updates) == primary.target_tokens
    assert updates == [
        sum(primary.tokens[:i + 2]) + sum(extra.tokens[:i + 2]) + 2 * i for i in range(primary.target_tokens)
    ]
    assert model.snapshot() == primary.tokens[:-1]


def test_paired_wake_gradients_match_independent_model_runs():
    corpus = make_corpus(11, 2, 0)
    primary = corpus.focus[0]
    extra = next(slot.incoming for slot in corpus.stream if slot.partition == 'noise')

    def capture_gradients(train, *records):
        model = benchmark.new_model(corpus.tokenizer, 11)
        gradients = []

        def capture(_model, grads):
            mx.eval(grads)
            gradients.append(grads)

        model.optimizer = SimpleNamespace(apply=capture)
        assert train(model, *records) == len(gradients) == records[0].target_tokens
        return gradients

    primary_grads = capture_gradients(sleep.train_record, primary)
    extra_grads = capture_gradients(sleep.train_record, extra)
    paired_grads = capture_gradients(sleep.train_wake_pair, primary, extra)

    # Each run uses the same backend, weights, and per-record operations.
    max_dev = 0.0
    for paired, left, right in zip(paired_grads, primary_grads, extra_grads, strict=True):
        expected = tree_map(lambda a, b: a + b, left, right)
        for (name, actual), (expected_name, reference) in zip(
            tree_flatten(paired), tree_flatten(expected), strict=True,
        ):
            assert name == expected_name
            deviation = mx.max(mx.abs(actual - reference)).item()
            assert math.isfinite(deviation)
            max_dev = max(max_dev, deviation)
    assert max_dev == 0.0


def test_elastic_optimizer_adds_anchor_gradient(monkeypatch):
    captured = []
    monkeypatch.setattr(sleep.Optimizer, 'apply', lambda self, model, grads: captured.append(grads['weight'].tolist()))

    class Student:
        def trainable_parameters(self):
            return {'weight': mx.array([2.0, 3.0])}

    optimizer = sleep.ElasticOptimizer(benchmark.MODEL_CONFIG, {})
    grads = {'weight': mx.array([0.25, -0.25])}
    optimizer.apply(Student(), grads)
    optimizer.anchor = {'weight': mx.array([1.0, 5.0])}
    optimizer.apply(Student(), grads)
    assert captured[0] == [0.25, -0.25]
    assert captured[1] == pytest.approx([0.25 + sleep.ELASTIC_STRENGTH, -0.25 - 2 * sleep.ELASTIC_STRENGTH])


@pytest.mark.parametrize('settings', ({'seeds': ()}, {'seeds': (11, 11)}, {'focus_epochs': 1}, {'warmup_epochs': -1}))
def test_rejects_invalid_settings(settings):
    with pytest.raises(ValidationError):
        benchmark.run_benchmark(**settings)


def test_cli_runs_exact_deterministic_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'version', lambda: 'tmt test')
    assert cli.manual('distraction-benchmark').startswith('## distraction-benchmark\n')
    output = tmp_path / 'curve.json'
    cli.main(['distraction-benchmark', '--seeds', '11', '--focus-epochs', '2', '--warmup-epochs', '0', '--output', str(output)])
    report = json.loads(output.read_text())
    root = Path(__file__).resolve().parents[2]
    assert 'Permission is hereby granted' in (root / 'LICENSE.md').read_text()
    assert report['dataset_license'] == 'MIT'
    assert report['seeds'] == [11]
    assert report['wall_seconds'] > 0
    run = report['runs'][0]
    focus_tokens = run['focus_target_tokens']
    script_run = subprocess.run(
        [sys.executable, str(root / 'scripts' / 'run_distraction_benchmark.py'),
         '--seeds', '11', '--focus-epochs', '2', '--warmup-epochs', '0'],
        check=True, capture_output=True, text=True,
    )
    repeated = json.loads(script_run.stdout)['runs'][0]
    static_keys = ('arm', 'multiple', 'updates', 'optimizer_step', 'trained_records', 'mean_training_weight', 'metrics', 'sleep')
    for left, right in zip(run['curve'], repeated['curve'], strict=True):
        assert all(left.get(key) == right.get(key) for key in static_keys)

    rows = {(row['arm'], row['multiple']): row for row in run['curve']}
    baseline = rows['R0', 0]['metrics']
    assert report['settings']['arms'] == list(benchmark.DEFAULT_ARMS)
    for arm in benchmark.DEFAULT_ARMS:
        curve = [row for row in run['curve'] if row['arm'] == arm]
        assert [row['multiple'] for row in curve] == list(BUDGETS)
        assert [row['stream_target_tokens'] for row in curve] == [multiple * focus_tokens for multiple in BUDGETS]
        assert curve[0]['metrics'] == baseline
        for row in curve:
            multiple = row['multiple']
            expected = 0 if arm == 'R0' else multiple * focus_tokens
            assert row['updates'] == expected
            assert row['optimizer_step'] == focus_tokens + expected
            assert sum(row['trained_records'].values()) == (row['stream_records'] if expected else 0)
            assert row['arm_wall_seconds'] == row['train_seconds'] + row['eval_seconds']
            assert all(math.isfinite(value) for value in row['metrics'].values() if value is not None)
            if arm == 'R0':
                assert row['metrics'] == baseline
            if arm == 'R2':
                counts = row['trained_records']
                assert counts['replay'] == row['stream_records'] // 2
                assert counts['noise'] + counts['updated'] == counts['replay']
                assert counts['updated'] == rows['R1', multiple]['trained_records']['updated']
            if arm == 'R3':
                assert row['trained_records'] == rows['R1', multiple]['trained_records']
            if arm in sleep.SLEEP_ARMS:
                audit = row['sleep']
                assert audit['wake_updates'] == audit['sleep_updates'] == expected // 2
                assert audit['cycles'] * sleep.CYCLE_RECORDS == row['stream_records']
                recent = sum(audit['recent_replay_records'].values())
                assert recent <= audit['cycles'] * sleep.RECENT_REPLAYS
                half = row['stream_records'] // 2
                wake_focus = audit['wake_focus_replay_records']
                assert row['trained_records']['replay'] + recent == half + wake_focus
                assert sum(audit['wake_arrival_records'].values()) + wake_focus == half
                incoming = rows['R1', multiple]['trained_records']
                if arm == 'R5':
                    assert audit['buffer_admitted_records']['updated'] == incoming['updated']
                    assert audit['buffer_admitted_records']['noise'] <= incoming['noise']
                elif arm == 'R7':
                    control_audit = rows['R5', multiple]['sleep']
                    for key in ('gate_threshold_nats', 'buffer_admitted_records', 'recent_replay_records'):
                        assert audit[key] == control_audit[key]
                    for partition, count in audit['wake_arrival_records'].items():
                        assert count <= audit['buffer_admitted_records'][partition]
                        assert row['trained_records'][partition] == count + audit['recent_replay_records'][partition]
                else:
                    assert audit['buffer_admitted_records'] == {key: incoming[key] for key in ('noise', 'updated')}
                if arm != 'R7':
                    assert audit['wake_focus_replay_records'] == 0
                if arm == 'R6':
                    assert audit == rows['R4', multiple]['sleep']
                    assert row['trained_records'] == rows['R4', multiple]['trained_records']
    for row in report['summary']:
        raw = rows[row['arm'], row['multiple']]['metrics']
        assert row['metrics']['stable_target_span_nll'] == {'n': 1, 'mean': raw['stable_target_span_nll'], 'sd': None}


def test_cli_rejects_existing_output_before_training(tmp_path, monkeypatch, forbid_call):
    monkeypatch.setattr(cli, 'version', lambda: 'tmt test')
    monkeypatch.setattr(benchmark, 'run_benchmark', forbid_call)
    output = tmp_path / 'curve.json'
    output.write_text('previous result')
    with pytest.raises(SystemExit) as raised:
        cli.main(['distraction-benchmark', '--output', str(output)])
    assert raised.value.code == 1
    assert output.read_text() == 'previous result'


def test_cli_serializes_nonfinite_results_the_same_way_for_both_destinations(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, 'version', lambda: 'tmt test')

    def diverged(*, arms, matched_syntax, progress):
        assert arms == ['R5', 'R7', sleep.EXPOSURE_MATCHED_ARM]
        assert matched_syntax is True
        return {'runs': [{'arm': sleep.EXPOSURE_MATCHED_ARM, 'metrics': (math.nan, math.inf, -math.inf, 1.0)}]}

    monkeypatch.setattr(benchmark, 'run_benchmark', diverged)
    args = ['distraction-benchmark', '--arms', 'R5', 'R7', sleep.EXPOSURE_MATCHED_ARM, '--matched-syntax']
    cli.main(args)
    stdout = capsys.readouterr().out
    output = tmp_path / 'curve.json'
    cli.main([*args, '--output', str(output)])
    assert output.read_text() == stdout
    assert json.loads(stdout) == {'runs': [{'arm': sleep.EXPOSURE_MATCHED_ARM, 'metrics': [None, None, None, 1.0]}]}
