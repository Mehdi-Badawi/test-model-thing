import json
import random
import statistics
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from tmt.model.model import Model
from tmt.runtime import budget, cl_benchmark as cl


def test_corpus_has_disjoint_probes_and_matched_control():
    corpus = cl.make_corpus(11)
    assert corpus == cl.make_corpus(11)
    assert corpus != cl.make_corpus(22)

    facts = corpus.unchanged + corpus.new + corpus.updated
    assert len({fact.name for fact in facts}) == len(facts)
    for partition in cl.PARTITIONS:
        group = getattr(corpus, partition)
        assert sorted(fact.target for fact in group) == ['jade', 'jade', 'opal', 'opal']

    training = set(corpus.base + corpus.shift + corpus.control)
    probes = {
        f"{template.format(fact.name)} {value}.".encode()
        for template in (cl.PROBE_TEMPLATE, cl.STREAM_TEMPLATE)
        for fact in facts
        for value in (fact.target, fact.alternative)
    }
    assert training.isdisjoint(probes)
    assert all(probe.rsplit(b' ', 1)[0] not in doc for doc in training for probe in probes)
    assert set(corpus.control) < set(corpus.base)
    assert set(corpus.control).isdisjoint(corpus.shift)
    for shift, control in zip(corpus.shift, corpus.control, strict = True):
        assert len(shift) == len(control)
        assert shift[:9] == control[:9]
        assert shift[12:] == control[12:]

    for template in cl.TRAIN_TEMPLATES:
        for fact in corpus.updated:
            assert f'{template.format(fact.name)} {fact.alternative}.'.encode() in corpus.base
            assert fact.text(template) in corpus.shift
            assert fact.text(template) not in corpus.base
        for fact in corpus.new:
            assert fact.text(template) in corpus.shift
            assert all(fact.name.encode() not in doc for doc in corpus.base)


def test_cl_benchmark_schema_reproducibility_and_live_model(model_init, model_snapshot):
    model = model_init()
    model.train_step((65, 66, False))
    original = model_snapshot(model)
    optimizer = model.optimizer
    compiled = optimizer.compiled
    rng = random.getstate()
    mx_rng = mx.random.state[0].tolist()
    config = model.config.copy()
    clause_size = len(cl.make_corpus(11).shift[0])
    options = dict(warmup_updates = 24, updates = 2 * clause_size, rank = 1)
    report = cl.cl_benchmark(model, seeds = [11, 22], **options)
    repeat = cl.cl_benchmark(model, seed = 11, **options)
    assert report['runs'][0] == repeat['runs'][0]
    assert model_snapshot(model) == original
    assert model.optimizer is optimizer and model.optimizer.compiled is compiled
    assert model.config == config
    assert random.getstate() == rng
    assert mx.random.state[0].tolist() == mx_rng

    assert json.loads(json.dumps(report, allow_nan = False)) == report
    assert report['schema_version'] == 1
    assert report['seeds'] == [11, 22]
    assert report['budget'] == {'warmup_updates': 24, 'updates': 2 * clause_size, 'wall_clock_seconds': None}
    assert report['initialization'] == 'checkpoint'
    assert report['tokenizer'] == {'mode': 'byte', 'vocab': 257}
    expected = {
        f'{part}_{metric}'
        for part in cl.PARTITIONS
        for metric in ('bpb', 'target_nll', 'margin', 'recall')
    }
    for run in report['runs']:
        assert set(run['before']) == expected
        assert tuple(run['arms']) == cl.ARMS
        frozen = run['arms']['R0']
        assert frozen['after'] == run['before']
        assert frozen['forgetting_delta'] == frozen['acquisition_delta'] == 0
        assert frozen['obsolete_reversed'] == 0
        assert frozen['training'] == {
            'updates': 0, 'replay_updates': 0, 'stop_reason': 'frozen', 'trainable_parameters': 0,
        }
        for name in cl.ARMS[1:]:
            arm = run['arms'][name]
            assert set(arm['after']) == expected
            assert arm['after'] != run['before']
            assert arm['training']['updates'] == 2 * clause_size
            assert arm['training']['replay_updates'] == (clause_size if name == 'R2' else 0)
            assert arm['training']['stop_reason'] == 'updates'
            assert arm['training']['trainable_parameters'] == (261 if name == 'R3' else report['param_count'])
            assert arm['forgetting_delta'] == arm['after']['unchanged_bpb'] - run['before']['unchanged_bpb']
            assert arm['acquisition_delta'] == arm['after']['new_bpb'] - run['before']['new_bpb']
            denominator = arm['obsolete_preferred_before']
            assert arm['obsolete_reversal_rate'] == (arm['obsolete_reversed'] / denominator if denominator else None)
        assert run['arms']['R1']['after'] != run['arms']['FormatControl']['after']

    vals = [row['arms']['R2']['forgetting_delta'] for row in report['runs']]
    assert report['aggregate']['R2']['forgetting_delta'] == {
        'n': 2, 'mean': statistics.mean(vals), 'std': statistics.stdev(vals),
    }
    assert repeat['aggregate_before']['new_bpb']['std'] is None


def test_adapter_trains_only_low_rank_factors(model_init):
    model = model_init()
    adapter = cl.DecoderAdapter(model, 1, 11)
    (features, _, _), (logits, _) = model.step(mx.array(65))
    original = {name: value.tolist() for name, value in tree_flatten(model.trainable_parameters())}
    assert mx.array_equal(adapter(features, logits), logits).item()
    cl.train_stream(model, [(b'ABC', False)], 8, adapter = adapter)
    assert not mx.array_equal(adapter(features, logits), logits).item()
    assert {name: value.tolist() for name, value in tree_flatten(model.trainable_parameters())} == original
    assert model.optimizer.opt.state['step'].item() == 0


def test_bpe_target_nll_with_merge_across_boundary(model_settings, model_snapshot):
    model = Model(model_settings, [[65, 32], [32, 106]])
    # Full tokenization would merge b'A ' across the boundary of prompt b'A' and value b' j'.
    assert model.tokenizer.encode(b'A j') == [257, 106]
    total, scored_bytes, target = cl.score_tokens(model, b'A', b' j', b'', None)
    model.reset()
    _, (logits, _) = model.step(mx.array(65), frozen = True)
    assert total == target == pytest.approx((mx.logsumexp(logits) - logits[258]).item())
    assert scored_bytes == 2
    original = model_snapshot(model)
    report = cl.cl_benchmark(model, seed = 11, warmup_updates = 0, updates = 1)
    assert report['tokenizer'] == {'mode': 'bpe', 'vocab': 259}
    assert model_snapshot(model) == original


def test_updated_margin_uses_obsolete_nll_minus_new_nll(monkeypatch):
    corpus = cl.make_corpus(11)
    updated = {cl.PROBE_TEMPLATE.format(fact.name).encode(): fact for fact in corpus.updated}
    favored = list(updated)[:3]

    def score(model, prompt, completion, suffix, adapter):
        fact = updated.get(prompt)
        loss = 2
        if fact and completion.strip().decode() == fact.alternative:
            if prompt in favored: loss = 6
        return 10, 5, loss

    monkeypatch.setattr(cl, 'score_tokens', score)
    scores, margins = cl.evaluate(None, corpus)
    assert margins == [4, 4, 4, 0]
    assert scores['updated_margin'] == 3
    assert scores['updated_recall'] == 0.75
    assert scores['updated_target_nll'] == 2


def test_cl_time_budget_excludes_probe_and_matches_limits(monkeypatch, model_settings):
    now = 0.0
    monkeypatch.setattr(budget, 'time', SimpleNamespace(perf_counter = lambda: now))
    full_step = Model.train_step
    adapter_step = cl.DecoderAdapter.train_step

    def slow_step(self, *args, **kwargs):
        nonlocal now
        now += 0.4
        return full_step(self, *args, **kwargs)

    def fast_step(self, *args, **kwargs):
        nonlocal now
        now += 0.25
        return adapter_step(self, *args, **kwargs)

    monkeypatch.setattr(Model, 'train_step', slow_step)
    monkeypatch.setattr(cl.DecoderAdapter, 'train_step', fast_step)
    report = cl.cl_benchmark(config = model_settings, seed = 11, warmup_updates = 1, wall_clock_seconds = 1)
    arms = report['runs'][0]['arms']
    assert report['budget']['updates'] is None
    for arm in cl.ARMS[1:]:
        stats = arms[arm]['training']
        assert stats['stop_reason'] == 'wall_clock_seconds'
        assert stats['elapsed_seconds'] >= 1
        assert stats['updates'] == (4 if arm == 'R3' else 3)
