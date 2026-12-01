from collections import Counter
from random import Random

import mlx.core as mx
import pytest

from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime import temporal_wiki as bench
from tmt.runtime.temporal_wiki_data import NAMES, PROBES, TRAIN, VALUES, fit_tokenizer, make_wiki, prompt


def test_wiki_uses_bpe_and_has_disjoint_paraphrases_and_slot_matched_controls():
    tokenizer = fit_tokenizer()
    assert isinstance(tokenizer, BPE)
    assert tokenizer.size > 257
    assert tokenizer.mergelist() == fit_tokenizer().mergelist()
    assert all(len(tokenizer.encode(value.encode())) == 1 for value in VALUES)
    assert all(len(tokenizer.encode(f' {name}'.encode())) == 1 for name in NAMES)
    for seed in bench.DEV_SEEDS:
        wiki = make_wiki(seed, tokenizer)
        assert wiki == make_wiki(seed, tokenizer)
        for name in wiki.stable:
            assert len({snapshot[name] for snapshot in wiki.snapshots}) == 1
        for name in wiki.revised:
            assert len({snapshot[name] for snapshot in wiki.snapshots}) == 3
        train_contexts = {row.tokens[:-2] for snapshot in wiki.arrivals for row in snapshot}
        assert train_contexts.isdisjoint(prompt(tokenizer, template, name)
                                         for template in PROBES for name in wiki.snapshots[0])
        for stage in (1, 2):
            assert Counter(row.name for row in wiki.arrivals[stage]) == dict.fromkeys(wiki.revised, len(TRAIN))
            assert Counter(row.name for row in wiki.controls[stage]) == dict.fromkeys(wiki.stable, len(TRAIN))
            for row, control in zip(wiki.arrivals[stage], wiki.controls[stage], strict=True):
                assert row.template == control.template
                assert row.answer == control.answer
                assert len(row.tokens) == len(control.tokens)
                raw = b''.join(tokenizer.decode(token) for token in row.tokens)
                assert raw == (TRAIN[row.template].format(f' {row.name}').encode()
                               + tokenizer.decode(row.answer) + b'.')


def test_sleep_pool_sampling_keeps_full_batches_and_exact_buffer_fraction():
    tokenizer = fit_tokenizer()
    wiki = make_wiki(bench.DEV_SEEDS[0], tokenizer)

    def episodes(stage):
        return tuple(bench.Episode(row, mx.zeros((len(row.tokens), tokenizer.size), dtype=mx.float16),
                                   mx.zeros((len(row.tokens), tokenizer.size), dtype=mx.float16))
                     for row in wiki.arrivals[stage])

    previous, current = episodes(0), episodes(1)
    prior = bench.retain(previous, 10, Random(11))
    assert sum(row.nbytes for row in prior) * 10 == sum(row.nbytes for row in previous)
    assert bench.retain(previous, 100, Random(11)) == previous
    replay = list(bench.stream_batches(wiki.arrivals[1], 6, Random(11), (*prior, *current)))
    online = list(bench.stream_batches(wiki.arrivals[1], 6, Random(11)))
    assert len(replay) == len(online)
    for a, b in zip(replay, online, strict=True):
        assert len(a) == len(b) == bench.BATCH
        assert [ep.article.template for ep in a] == [row.template for row in b]
        assert [len(ep.article.tokens) for ep in a] == [len(row.tokens) for row in b]
    assert {id(ep) for batch in replay for ep in batch} == {id(ep) for ep in (*prior, *current)}


@pytest.mark.parametrize('configuration', ('tmt0', bench.ADAPTER))
def test_anchor_stays_independent_after_student_update(configuration):
    tokenizer = fit_tokenizer()
    seed = bench.DEV_SEEDS[0]
    model = Model(bench.config_for(configuration, bench.Protocol()), tokenizer.mergelist())
    adapter = bench.DecoderAdapter(model, bench.RANK, seed) if configuration == bench.ADAPTER else None
    learner = bench.Learner(model, adapter)
    anchor = bench.Anchor(learner, seed)
    rows = make_wiki(seed, tokenizer).arrivals[0][:bench.BATCH]
    inputs = [row.tokens for row in rows]
    original = anchor.logits(rows)
    assert mx.array_equal(original, learner.features_logits(inputs)[1]).item()
    learner.train(rows)
    assert not mx.array_equal(original, learner.features_logits(inputs)[1]).item()
    assert mx.array_equal(original, anchor.logits(rows)).item()


def test_freeze_gate_checks_head_and_source_state(monkeypatch):
    sha = 'a' * 40
    output = {('rev-parse', 'HEAD'): sha, ('status', '--porcelain', '--untracked-files=all', '--', 'src'): ''}
    monkeypatch.setattr(bench.subprocess, 'check_output', lambda args, **kwargs: output[tuple(args[3:])])
    bench.verify_freeze(sha)
    with pytest.raises(ValueError, match='exact freeze SHA'):
        bench.verify_freeze('b' * 40)
    output[('status', '--porcelain', '--untracked-files=all', '--', 'src')] = ' M src/tmt/runtime/temporal_wiki.py'
    with pytest.raises(ValueError, match='clean source tree'):
        bench.verify_freeze(sha)


def test_adapter_matrix_pairs_updates_and_replay_budgets():
    seed = bench.DEV_SEEDS[0]
    tokenizer = fit_tokenizer()
    wiki = make_wiki(seed, tokenizer)
    protocol = bench.Protocol(warmup_epochs=1, shift_epochs=1)
    report = bench.run_configuration(seed, bench.ADAPTER, tokenizer, wiki, protocol)
    assert report['adaptation_parameters'] == bench.RANK * (128 + tokenizer.size)
    assert report['parameters'] > report['adaptation_parameters']
    assert tuple(report['arms']) == bench.ARMS
    arms = report['arms']
    score_keys = ('unchanged_nll', 'revised_nll', 'current_minus_previous')
    assert all(arms[bench.PLAIN]['T1'][key] == arms[bench.ROLLING]['T1'][key] for key in score_keys)
    for stage in ('T1', 'T2'):
        rows = [arm[stage] for arm in arms.values()]
        assert {row['updates'] for row in rows} == {4}
        assert len({row['optimized_tokens'] for row in rows}) == 1
        full, hybrid = arms[bench.FULL][stage], arms[bench.HYBRID][stage]
        assert 0 < hybrid['prior_buffer_bytes'] * 10 == full['prior_buffer_bytes']
        assert full['replay_tokens'] > 0
        assert all(row['fresh_optimized_tokens'] + row['replay_tokens'] == row['optimized_tokens'] for row in rows)
        assert 0 <= full['stale_replay_tokens'] <= full['replay_tokens']
        assert full['anchor_weight_bytes'] == 0
        assert hybrid['anchor_weight_bytes'] == arms[bench.PLAIN][stage]['anchor_weight_bytes'] > 0
        assert arms[bench.PLAIN][stage]['prior_buffer_bytes'] == 0
        assert arms[bench.ROLLING][stage]['prior_buffer_bytes'] == 0
        ewc = arms[bench.EWC][stage]
        assert ewc['fisher_bytes'] == ewc['ewc_reference_bytes'] > 0
