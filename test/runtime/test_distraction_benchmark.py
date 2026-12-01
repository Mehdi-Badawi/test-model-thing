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

import mlx.core as mx
import pytest

from tmt.cli import cli
from tmt.runtime import distraction_benchmark as benchmark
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
    static_keys = ('arm', 'multiple', 'updates', 'optimizer_step', 'trained_records', 'mean_training_weight', 'metrics')
    for left, right in zip(run['curve'], repeated['curve'], strict=True):
        assert all(left[key] == right[key] for key in static_keys)

    rows = {(row['arm'], row['multiple']): row for row in run['curve']}
    baseline = rows['R0', 0]['metrics']
    for arm in benchmark.ARMS:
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
