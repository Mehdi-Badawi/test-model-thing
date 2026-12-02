from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.span_starvation as ss
from tmt.util.validation import ValidationError

TINY_TASK = ss.Task(keys = 3, values = 3, fillers = 4, density = 0.5, spans = (2, 5), lead = 3)
TINY = dataclasses.replace(
    ss.PROTOCOL, task = TINY_TASK, heads = 1, rank = 2, smt_rank = 3, cms_rank = 2, spread = 16,
    anchor_dim = 8, steps = 3, batch = 4, warmup = 1, eval_episodes = 6, max_spread = 0.5,
)

# task

def test_task_validation():
    for bad in ({'keys': 1}, {'values': 1}, {'keys': 17, 'values': 8}, {'fillers': 0}, {'density': 1.5}, {'spans': ()}, {'spans': (0,)}, {'lead': 0}):
        with pytest.raises(ValidationError): ss.Task(**bad)

def test_task_episodes_are_exact_and_leak_free():
    task = ss.Task(keys = 8, values = 8, spans = (3, 12, 30), lead = 6, density = 0.6)

    for span in task.spans:
        for index in range(60):
            tokens, answer, stale = ss.make_episode(random.Random(index), task, span)
            query, target = len(tokens) - 1, len(tokens) - span - 2

            assert len(tokens) == task.length
            assert all(0 <= token < 256 for token in tokens)
            assert tokens[query] >= ss.QUERY0
            key = tokens[query] - ss.QUERY0

            # the target binding sits exactly `span` tokens before the query and is the latest one
            assert tokens[target] // task.values == key
            assert answer == ss.ANSWER0 + tokens[target] % task.values
            assert ss.latest_binding(tokens, task, key) == answer - ss.ANSWER0
            assert not any(
                token < task.keys * task.values and token // task.values == key
                for token in tokens[target + 1:query]
            )

            # an older binding of the same key exists before the target, and the stale value is not the answer
            assert any(token < task.keys * task.values and token // task.values == key for token in tokens[:target])
            assert stale != answer

def test_task_distractor_density():
    pairs = lambda tokens: sum(token < 64 for token in tokens)

    empty = ss.Task(keys = 8, values = 8, density = 0.0, spans = (10,), lead = 4)
    tokens, _, _ = ss.make_episode(random.Random(0), empty, 10)
    assert pairs(tokens) == 2    # the forced stale binding and the target only

    full = ss.Task(keys = 8, values = 8, density = 1.0, spans = (10,), lead = 4)
    tokens, _, _ = ss.make_episode(random.Random(0), full, 10)
    assert pairs(tokens) == len(tokens) - 1 and tokens[-1] >= ss.QUERY0

def test_task_is_deterministic_and_seeded():
    first = ss.make_episode(random.Random('1:eval:32'), ss.Task(), 32)
    assert first == ss.make_episode(random.Random('1:eval:32'), ss.Task(), 32)
    assert first != ss.make_episode(random.Random('2:eval:32'), ss.Task(), 32)

def test_task_chance():
    assert ss.Task(values = 8).chance == 0.125

# variants and parameter parity

def test_variants_cover_the_requested_comparison():
    names = set(ss.VARIANTS)
    assert {'tmt0', 'gdn@0.125', 'gdn@0.5', 'gdn@1.0', 'gdn@0.5+smt', 'gdn@0.5+cms'} <= names
    assert {variant.mix for variant in ss.VARIANTS.values() if variant.block.startswith('gdn')} == {0.125, 0.5, 1.0}

def test_parameter_parity_within_five_percent():
    matched = ss.match_dims(ss.PROTOCOL)

    assert set(matched) == set(ss.VARIANTS)
    assert ss.parameter_spread(matched) <= 0.05
    assert ss.PROTOCOL.max_spread <= 0.05

    # the three mix ratios share one architecture, so they have identical counts
    assert len({matched[name] for name in ('gdn@0.125', 'gdn@0.5', 'gdn@1.0')}) == 1

def test_parity_check_rejects_a_large_spread():
    with pytest.raises(ValidationError): ss.match_dims(dataclasses.replace(ss.PROTOCOL, max_spread = 1e-9))

# batched forward equals the repo's block-by-block step

@pytest.mark.parametrize('name', list(ss.VARIANTS))
def test_batched_forward_matches_model_step(name):
    variant = ss.VARIANTS[name]
    model = ss.build_model(variant, 8, TINY, 5)
    tokens = [3, 40, 7, 130, 2, 161]

    model.reset()
    for token in tokens[:-1]: model.step(mx.array(token), frozen = True)
    (_, _, _), (expected, _) = model.step(mx.array(tokens[-1]), frozen = True)

    step = ss.make_step(model)
    batch = mx.array([tokens, tokens], dtype = mx.int32)
    logits, _ = ss.final_logits(model, step, batch, ss.forward_prefix(model, step, batch))

    assert mx.allclose(logits[0], expected, atol = 1e-4).item()
    assert mx.allclose(logits[1], expected, atol = 1e-4).item()

# strict M-state zero-reset isolation

def prefix_states(name: str):
    model = ss.build_model(ss.VARIANTS[name], 8, TINY, 3)
    step = ss.make_step(model)
    tokens, answers, _ = ss.make_batch(random.Random(1), TINY_TASK, [5, 5, 2, 2])
    states = ss.forward_prefix(model, step, tokens)
    mx.eval(states)
    return model, step, tokens, states

@pytest.mark.parametrize('name', list(ss.VARIANTS))
def test_reset_zeroes_exactly_the_memory_fields(name):
    model, _, _, states = prefix_states(name)
    block = ss.VARIANTS[name].block
    memory = ss.LOCAL_MEMORY[block] + ss.GLOBAL_MEMORY[block]

    assert set(memory) <= set(model.blocks[0].statefields)
    assert any(float(mx.sum(mx.abs(states[0][field])).item()) > 0 for field in memory)

    reset = ss.zero_fields(states, memory)
    for field, value in states[0].items():
        if field in memory: assert float(mx.sum(mx.abs(reset[0][field])).item()) == 0.0
        else: assert mx.array_equal(reset[0][field], value).item()

@pytest.mark.parametrize('name', list(ss.VARIANTS))
def test_reset_logits_equal_a_fresh_model_seeing_only_the_query(name):
    model, step, tokens, states = prefix_states(name)
    block = ss.VARIANTS[name].block

    reset = ss.zero_fields(states, ss.LOCAL_MEMORY[block] + ss.GLOBAL_MEMORY[block])
    logits, _ = ss.final_logits(model, step, tokens, reset)

    fresh, _ = ss.final_logits(model, step, tokens, ss.zero_states(model, tokens.shape[0]))
    assert mx.allclose(logits, fresh, atol = 1e-5).item()

def test_local_and_global_resets_are_independent():
    model, step, tokens, states = prefix_states('gdn@0.5+smt')

    local = ss.zero_fields(states, ss.LOCAL_MEMORY['gdn_smt'])
    assert mx.array_equal(local[0]['titans_M'], states[0]['titans_M']).item()
    assert float(mx.sum(mx.abs(local[0]['memory'])).item()) == 0.0

    remote = ss.zero_fields(states, ss.GLOBAL_MEMORY['gdn_smt'])
    assert mx.array_equal(remote[0]['memory'], states[0]['memory']).item()
    assert float(mx.sum(mx.abs(remote[0]['titans_S'])).item()) == 0.0

def test_zero_read_weights_leave_no_live_minus_reset_gap():
    model, step, tokens, states = prefix_states('gdn@1.0')
    model.blocks[0].out_proj.weight = mx.zeros_like(model.blocks[0].out_proj.weight)

    live, _ = ss.final_logits(model, step, tokens, states)
    reset, _ = ss.final_logits(model, step, tokens, ss.zero_fields(states, ('memory',)))
    assert mx.allclose(live, reset, atol = 1e-6).item()

def test_cms_control_has_a_global_reset_but_no_titans_fields():
    model, _, _, states = prefix_states('gdn@0.5+cms')

    assert ss.GLOBAL_MEMORY['gdn_cms'] == ('cms_states', )
    assert 'titans_M' not in states[0]
    assert float(mx.sum(mx.abs(states[0]['cms_states'])).item()) > 0.0

# evaluation and training

@pytest.mark.parametrize('name', ['tmt0', 'gdn@0.5', 'gdn@0.5+smt', 'gdn@0.5+cms'])
def test_run_variant_end_to_end(name):
    result = ss.run_variant(ss.VARIANTS[name], 11, TINY, dim = 8)

    assert result['variant'] == name and result['seed'] == 11 and result['protocol'] == TINY.digest()
    assert result['tokens'] == TINY.steps * TINY.batch * TINY_TASK.length
    assert math.isfinite(result['final_loss'])

    assert set(result['spans']) == {'2', '5'}
    for row in result['spans'].values():
        assert 0.0 <= row['live'] <= 1.0 and 0.0 <= row['reset_all'] <= 1.0
        assert row['gap'] == pytest.approx(row['live'] - row['reset_all'])
        assert row['local_norm'] > 0.0 and row['global_norm'] >= 0.0
        assert ('reset_global' in row) == (name.endswith(('+smt', '+cms')))

    # a training and evaluation run leaves the block memory zeroed, not holding tracers
    model_zero = ss.build_model(ss.VARIANTS[name], 8, TINY, 11)
    assert result['params'] == model_zero.count()

def test_titans_read_is_nonzero_only_with_smt():
    smt = ss.run_variant(ss.VARIANTS['gdn@0.5+smt'], 11, TINY, dim = 8)
    base = ss.run_variant(ss.VARIANTS['gdn@0.5'], 11, TINY, dim = 8)

    assert smt['spans']['5']['global_norm'] > 0.0
    assert base['spans']['5']['global_norm'] == 0.0

def test_run_is_reproducible_for_a_seed():
    first = ss.run_variant(ss.VARIANTS['gdn@1.0'], 22, TINY, dim = 8)
    second = ss.run_variant(ss.VARIANTS['gdn@1.0'], 22, TINY, dim = 8)

    assert first['final_loss'] == second['final_loss']
    assert first['spans'] == second['spans']

def test_non_finite_loss_stops_training():
    broken = dataclasses.replace(TINY, lr = 1e30, steps = 6)
    with pytest.raises(ValidationError): ss.run_variant(ss.VARIANTS['gdn@1.0'], 11, broken, dim = 8)

# statistics

def test_t_quantiles_match_tables():
    assert ss.t_quantile(0.975, 4) == pytest.approx(2.7764451, abs = 1e-5)
    assert ss.t_quantile(0.975, 2) == pytest.approx(4.3026527, abs = 1e-5)
    assert ss.t_quantile(0.995, 4) == pytest.approx(4.6040949, abs = 1e-5)
    assert ss.t_cdf(0.0, 4) == pytest.approx(0.5)
    assert ss.t_cdf(1.3, 7) + ss.t_cdf(-1.3, 7) == pytest.approx(1.0)

def test_paired_t_reference():
    stats = ss.paired_t([1.0, 2.0, 3.0, 4.0, 5.0])

    assert stats['mean'] == 3.0 and stats['n'] == 5
    assert stats['se'] == pytest.approx(math.sqrt(2.5 / 5))
    assert stats['t'] == pytest.approx(3.0 / math.sqrt(0.5))
    assert stats['p'] == pytest.approx(0.0132356, abs = 1e-6)   # t = 4.2426, df = 4

    half = 2.7764451 * math.sqrt(0.5)
    assert (stats['lo'], stats['hi']) == pytest.approx((3.0 - half, 3.0 + half), abs = 1e-4)

def test_paired_t_degenerate_cases():
    assert ss.paired_t([0.0] * 5)['p'] == 1.0
    assert ss.paired_t([0.5] * 5)['p'] == 0.0
    with pytest.raises(ValidationError): ss.paired_t([1.0])

def test_holm_adjustment_and_intervals_agree():
    families = {
        'strong': [0.9, 1.1, 1.0, 0.95, 1.05],
        'weak': [0.5, -0.4, 0.3, -0.2, 0.6],
        'none': [0.01, -0.02, 0.0, 0.015, -0.01],
    }
    stats = ss.holm(families)
    raw = {name: ss.paired_t(values) for name, values in families.items()}

    assert stats['strong']['p_holm'] == pytest.approx(min(1.0, 3 * raw['strong']['p']))
    assert all(stats[name]['p_holm'] >= raw[name]['p'] - 1e-12 for name in families)

    order = sorted(families, key = lambda name: stats[name]['p'])
    assert [stats[name]['p_holm'] for name in order] == sorted(stats[name]['p_holm'] for name in order)

    for name, row in stats.items():
        excludes_zero = row['ci_lo'] > 0 or row['ci_hi'] < 0
        assert excludes_zero == row['reject']
        assert row['ci_lo'] <= row['mean'] <= row['ci_hi']

    assert stats['strong']['reject'] and not stats['none']['reject']

def test_holm_intervals_are_wider_than_unadjusted():
    stats = ss.holm({'a': [1.0, 2.0, 3.0, 2.5, 1.5], 'b': [0.1, -0.2, 0.3, 0.0, 0.1]})
    raw = ss.paired_t([1.0, 2.0, 3.0, 2.5, 1.5])

    assert stats['a']['ci_hi'] - stats['a']['ci_lo'] >= raw['hi'] - raw['lo'] - 1e-9

# guards

def test_dev_mode_never_runs_held_out_seeds():
    ss.check_seeds('dev', list(ss.DEV_SEEDS))
    ss.check_seeds('dev', [11])

    for seeds in ([7201], [11, 7212], list(ss.HELDOUT_SEEDS), [44]):
        with pytest.raises(ValidationError): ss.check_seeds('dev', seeds)

def test_held_out_mode_needs_exactly_the_held_out_seeds():
    assert ss.HELDOUT_SEEDS == (7201, 7212, 7223, 7234, 7245)
    ss.check_seeds('heldout', list(ss.HELDOUT_SEEDS))

    for seeds in ([7201], list(ss.HELDOUT_SEEDS) + [11], [11, 22, 33], list(ss.HELDOUT_SEEDS[:4]) + [7201]):
        with pytest.raises(ValidationError): ss.check_seeds('heldout', seeds)

    with pytest.raises(ValidationError): ss.check_seeds('other', [11])

def test_dev_and_held_out_seeds_are_disjoint():
    assert not set(ss.DEV_SEEDS) & set(ss.HELDOUT_SEEDS)

def test_attempt_marker_allows_one_attempt(tmp_path):
    path = tmp_path / 'heldout' / 'ATTEMPT.json'

    ss.claim_attempt(path, {'freeze_sha': 'abc'})
    assert json.loads(path.read_text(encoding = 'utf-8')) == {'freeze_sha': 'abc'}

    with pytest.raises(ValueError, match = 'runs once'): ss.claim_attempt(path, {'freeze_sha': 'def'})
    assert json.loads(path.read_text(encoding = 'utf-8')) == {'freeze_sha': 'abc'}

SHA = 'a' * 40

def test_frozen_check_compares_the_source_digest(monkeypatch):
    monkeypatch.setattr(ss, 'digests', lambda *args: {'overall': 'digest'})
    assert ss.check_frozen(SHA, 'digest') == SHA

    with pytest.raises(ValidationError): ss.check_frozen(SHA, 'other')
    for sha in ('', 'abc', 'A' * 40, 'g' * 40, 'a' * 39):
        with pytest.raises(ValidationError): ss.check_frozen(sha, 'digest')

def test_frozen_check_notices_an_edit_to_src_or_test(tmp_path, monkeypatch):
    for top in ('src', 'test'):
        (tmp_path / top).mkdir()
        (tmp_path / top / 'a.py').write_text('x = 1\n', encoding = 'utf-8')
    monkeypatch.chdir(tmp_path)

    frozen = ss.digests()['overall']
    assert ss.check_frozen(SHA, frozen) == SHA

    (tmp_path / 'test' / 'a.py').write_text('x = 2\n', encoding = 'utf-8')
    with pytest.raises(ValidationError): ss.check_frozen(SHA, frozen)

    (tmp_path / 'test' / 'a.py').write_text('x = 1\n', encoding = 'utf-8')
    assert ss.check_frozen(SHA, frozen) == SHA

    (tmp_path / 'src' / 'b.py').write_text('', encoding = 'utf-8')
    with pytest.raises(ValidationError): ss.check_frozen(SHA, frozen)

def test_a_second_held_out_claim_is_refused_but_an_identical_resume_is_allowed(tmp_path):
    marker = tmp_path / 'attempt.json'
    claim = {'freeze_sha': 'abc', 'protocol': 'p', 'seeds': [1], 'variants': ['v'], 'out': 'runs/heldout'}

    assert ss.claim_or_resume(marker, claim) is False
    assert ss.claim_or_resume(marker, claim) is True

    for changed in ({**claim, 'out': 'runs/other'}, {**claim, 'freeze_sha': 'def'}, {**claim, 'protocol': 'q'}, {**claim, 'seeds': [2]}):
        with pytest.raises(ValueError, match = 'runs once'): ss.claim_or_resume(marker, changed)

    assert json.loads(marker.read_text(encoding = 'utf-8')) == claim

def test_held_out_run_needs_a_freeze_sha_and_claims_the_global_marker(tmp_path, monkeypatch):
    marker = tmp_path / 'attempt.json'
    monkeypatch.setattr(ss, 'ATTEMPT_MARKER', marker)
    monkeypatch.setattr(ss, 'check_frozen', lambda sha, digest: sha)
    monkeypatch.setattr(ss.subprocess, 'Popen', lambda *args, **kwargs: pytest.fail('no job should start'))

    seeds = [str(seed) for seed in ss.HELDOUT_SEEDS]
    with pytest.raises(ValidationError): ss.launch(ss.parse(['run', '--mode', 'heldout', '--out', str(tmp_path / 'a'), '--seeds', *seeds]))
    assert not marker.exists()

    # every job already has a result, so the claim is made and nothing is launched
    for seed in ss.HELDOUT_SEEDS:
        ss.result_path(tmp_path / 'a', 'tmt0', seed).parent.mkdir(exist_ok = True)
        ss.result_path(tmp_path / 'a', 'tmt0', seed).write_text('{}', encoding = 'utf-8')

    arguments = ['run', '--mode', 'heldout', '--freeze-sha', SHA, '--freeze-digest', 'digest', '--variants', 'tmt0', '--seeds', *seeds]
    ss.launch(ss.parse([*arguments[:1], '--out', str(tmp_path / 'a'), *arguments[1:]]))
    claimed = json.loads(marker.read_text(encoding = 'utf-8'))
    assert claimed['freeze_sha'] == SHA and claimed['freeze_digest'] == 'digest'

    # resuming the same claim is allowed
    ss.launch(ss.parse([*arguments[:1], '--out', str(tmp_path / 'a'), *arguments[1:]]))

    # a different output directory is a different claim
    with pytest.raises(ValueError, match = 'runs once'):
        ss.launch(ss.parse([*arguments[:1], '--out', str(tmp_path / 'b'), *arguments[1:]]))

def test_held_out_worker_needs_a_claimed_attempt_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(ss, 'ATTEMPT_MARKER', tmp_path / 'missing.json')
    args = ss.parse(['worker', '--mode', 'heldout', '--out', str(tmp_path), '--variant', 'gdn@1.0', '--seed', '7201'])
    with pytest.raises(ValidationError): ss.worker(args)

    dev = ss.parse(['worker', '--mode', 'dev', '--out', str(tmp_path), '--variant', 'gdn@1.0', '--seed', '7201'])
    with pytest.raises(ValidationError): ss.worker(dev)

    existing = ss.result_path(tmp_path, 'gdn@1.0', 11)
    existing.write_text('{}', encoding = 'utf-8')
    with pytest.raises(ValidationError): ss.worker(ss.parse(['worker', '--mode', 'dev', '--out', str(tmp_path), '--variant', 'gdn@1.0', '--seed', '11']))

def test_run_command_rejects_wrong_seeds_before_any_work(tmp_path):
    with pytest.raises(ValidationError): ss.launch(ss.parse(['run', '--mode', 'dev', '--out', str(tmp_path), '--seeds', '7201']))
    with pytest.raises(ValidationError): ss.launch(ss.parse(['run', '--mode', 'heldout', '--out', str(tmp_path), '--seeds', '11', '22', '33']))
    assert not list(tmp_path.iterdir())

def test_protocol_digest_changes_with_every_knob():
    base = ss.PROTOCOL.digest()

    assert base == ss.PROTOCOL.digest()
    assert dataclasses.replace(ss.PROTOCOL, steps = ss.PROTOCOL.steps + 1).digest() != base
    assert dataclasses.replace(ss.PROTOCOL, task = dataclasses.replace(ss.PROTOCOL.task, density = 0.3)).digest() != base

# summary

def synthetic(seed_offset: float, live: float, gap: float, local: float, remote: float) -> dict:
    return {'dim': 8, 'params': 100, 'spans': {
        '32': {'live': live, 'reset_all': live - gap, 'gap': gap, 'stale_rate': 0.1, 'local_norm': local, 'global_norm': remote},
        '64': {'live': live - 0.02, 'reset_all': live - gap, 'gap': gap - 0.02, 'stale_rate': 0.1, 'local_norm': local, 'global_norm': remote},
    }}

def test_summarize_builds_paired_contrasts_per_family():
    results = {}
    for name, live in (('gdn@1.0', 0.6), ('gdn@0.5', 0.7), ('gdn@0.125', 0.65), ('tmt0', 0.2), ('gdn@0.5+smt', 0.8),
                       ('gdn@0.5+cms', 0.7), ('gdn@0.125+smt', 0.7), ('gdn@1.0+smt', 0.75)):
        results[name] = {
            seed: {**synthetic(0, live + 0.01 * index, 0.5, 2.0 if name.startswith('gdn@1') else 1.0, 0.3), 'variant': name, 'seed': seed}
            for index, seed in enumerate(ss.HELDOUT_SEEDS)
        }

    summary = ss.summarize(results)
    assert set(summary['families']) == {'live recall', 'live - reset M gap', 'telemetry norms'}
    assert len(summary['families']['live recall']) == len(ss.CONTRASTS)
    assert summary['families']['live recall']['mix 0.5 vs 1.0 (gdn)']['mean'] == pytest.approx(0.1)
    assert summary['families']['live recall']['mix 0.5 vs 1.0 (gdn)']['reject']
    assert summary['families']['telemetry norms']['local residual norm, gdn mix 1.0 vs 0.125']['mean'] == pytest.approx(1.0)
    assert summary['spans'] == ['32', '64']
    assert summary['parameter_spread'] == 0.0

def test_summarize_skips_contrasts_without_two_paired_seeds():
    row = {'variant': 'gdn@1.0', 'seed': 7201, **synthetic(0, 0.5, 0.4, 1.0, 0.0)}
    summary = ss.summarize({'gdn@1.0': {7201: row}, 'gdn@0.5': {7201: {**row, 'variant': 'gdn@0.5'}}})
    assert summary['families']['live recall'] == {}

# write-up helpers

def test_markdown_tables_come_from_the_summary():
    results = {}
    for name, live in (('gdn@1.0', 0.6), ('gdn@0.5', 0.7), ('gdn@0.125', 0.65), ('tmt0', 0.2), ('gdn@0.5+smt', 0.8),
                       ('gdn@0.5+cms', 0.7), ('gdn@0.125+smt', 0.7), ('gdn@1.0+smt', 0.75)):
        results[name] = {
            seed: {**synthetic(0, live + 0.01 * index, 0.5, 2.0, 0.3), 'variant': name, 'seed': seed}
            for index, seed in enumerate(ss.HELDOUT_SEEDS)
        }

    text = ss.render_markdown(ss.summarize(results))

    assert '| `gdn@1.0` | 8 | 100 | ' in text
    assert 'live @32' in text and 'live @64' in text
    assert '**live recall**' in text and '**telemetry norms**' in text and '**live - reset M gap**' in text
    assert '| mix 0.5 vs 1.0 (gdn) | +10.00 pp |' in text
    assert all(len(line.split('|')) == len(text.splitlines()[0].split('|')) for line in text.splitlines()[:10])

def test_mean_sd():
    assert ss.mean_sd([1.0, 3.0]) == (2.0, math.sqrt(2.0))
    assert ss.mean_sd([5.0]) == (5.0, 0.0)

def test_digests_cover_src_and_test_but_not_bytecode(tmp_path, monkeypatch):
    for path, text in (('src/p/a.py', 'a'), ('test/t/b.py', 'b'), ('src/p/__pycache__/a.pyc', 'c'), ('src/x.egg-info/PKG', 'd'), ('docs/e.md', 'e')):
        (tmp_path / path).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / path).write_text(text, encoding = 'utf-8')
    (tmp_path / 'art').mkdir()
    (tmp_path / 'art' / 'a.json').write_text('{}', encoding = 'utf-8')
    monkeypatch.chdir(tmp_path)

    result = ss.digests(Path('art'))
    assert list(result['files']) == ['src/p/a.py', 'test/t/b.py']
    assert result['artifacts'] == {'a.json': ss.sha256_file(Path('art/a.json'))}
    assert len(result['overall']) == 64

def test_digest_ignores_line_endings_like_git(tmp_path):
    lf, crlf = tmp_path / 'lf.py', tmp_path / 'crlf.py'
    lf.write_bytes(b'a = 1\nb = 2\n')
    crlf.write_bytes(b'a = 1\r\nb = 2\r\n')

    assert ss.sha256_file(lf) == ss.sha256_file(crlf) == hashlib.sha256(b'a = 1\nb = 2\n').hexdigest()

def test_the_repository_sources_are_digested():
    files = ss.digests()['files']

    assert 'src/tmt/runtime/span_starvation.py' in files and 'test/runtime/test_span_starvation.py' in files
    assert all(path.startswith(('src/', 'test/')) for path in files)
