from __future__ import annotations

import concurrent.futures
import math
import random
import runpy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.model.w31_unsup_salience_sparse import UnsupervisedSparseOverwriteKVSWABlock, sparse_selection
from tmt.runtime import w31_unsup_code_distractors as bench


@pytest.mark.parametrize('arm', bench.ARMS)
@pytest.mark.parametrize('aligned_init', [False, True])
def test_causal_forward_matches_streaming(arm, aligned_init):
    hp = replace(bench.Hyperparams(), aligned_init=aligned_init)
    model = bench.build_arm_model(bench.arm_configs(hp)[arm], 11, hp)
    rng = random.Random(22)
    tokens = [rng.randrange(32, 127) for _ in range(73)]
    changed = tokens[:53] + [65] * (len(tokens) - 53)
    query = mx.arange(len(tokens))[None]
    batch, _ = bench.forward(model, mx.array([tokens]), query)
    other, _ = bench.forward(model, mx.array([changed]), query)
    assert mx.max(mx.abs(batch[:, :53] - other[:, :53])).item() == 0.0

    def stream(sequence):
        model.reset()
        return mx.stack([model.step(mx.array(token), frozen=True)[1][0] for token in sequence])

    step, step_changed = stream(tokens), stream(changed)
    assert mx.max(mx.abs(step[:53] - step_changed[:53])).item() == 0.0
    assert mx.max(mx.abs(batch[0] - step)).item() <= 1e-5


def test_relaxed_exploration_is_causal():
    model = build_stack_model(bench.arm_configs(bench.Hyperparams())[bench.ARMS[-1]], model_seed=11)
    original = mx.array([[65] * 50 + [66] * 22])
    changed = mx.array([[65] * 50 + [67] * 22])
    queries = mx.arange(50)[None]
    logits, _ = bench.forward(model, original, queries, relaxed=True)
    other, _ = bench.forward(model, changed, queries, relaxed=True)
    assert mx.max(mx.abs(logits - other)).item() == 0.0


def test_actual_parameter_match():
    configs = bench.arm_configs(bench.Hyperparams())
    counts = [build_stack_model(config).count() for config in configs.values()]
    assert counts[1] == counts[2] == counts[3]
    assert (max(counts) - min(counts)) / min(counts) <= 0.02


@pytest.mark.parametrize('relaxed', [False, True])
def test_training_reads_only_raw_bytes_and_derives_its_loss_targets(monkeypatch, relaxed):
    class RawOnly:
        text = b'~A1\n' + b'print(foo) ' * 3 + b'?A1'

        def __getattr__(self, name):
            pytest.fail(f'training tried to read episode annotation {name}')

    monkeypatch.setattr(bench, 'episode', lambda *args, **kwargs: RawOnly())
    hp = replace(bench.Hyperparams(), updates=1, batch_mult=1, hard_budget=True, cache_weight=0.5)
    streams = next(bench.train_batches(11, hp))
    assert streams == [RawOnly.text]
    model = build_stack_model(bench.arm_configs(hp)[bench.ARMS[-1]], model_seed=11)
    block = model.blocks[-1]
    before_gate, before_key = block.sal_cur.weight, block.k_prev_proj.weight
    original_forward, original_loss, original_budget = bench.forward, bench.next_byte_loss, bench.write_budget_loss
    original_cache = bench.raw_cache_loss
    observed = set()

    def forward(model_arg, tokens, queries, *, relaxed):
        assert tokens.tolist() == [list(RawOnly.text[:-1])]
        assert queries.tolist() == [list(range(len(RawOnly.text) - 1))]
        observed.add('forward')
        return original_forward(model_arg, tokens, queries, relaxed=relaxed)

    def loss(logits, tokens):
        assert tokens.tolist() == [list(RawOnly.text)]
        observed.add('loss')
        return original_loss(logits, tokens)

    def budget(scores, eligible, cutoff, target_rate, *, hard_budget):
        assert scores.shape == eligible.shape
        assert eligible.tolist() == [[i + block.window < len(RawOnly.text) - 1 for i in range(scores.size)]]
        assert cutoff == block.cutoff and target_rate == hp.target_rate
        assert hard_budget == hp.hard_budget
        observed.add('budget')
        return original_budget(scores, eligible, cutoff, target_rate, hard_budget=hard_budget)

    def cache(scores, tokens, window, cutoff):
        assert tokens.tolist() == [list(RawOnly.text)]
        assert window == block.window and cutoff == block.cutoff
        observed.add('cache')
        return original_cache(scores, tokens, window, cutoff)

    monkeypatch.setattr(bench, 'forward', forward)
    monkeypatch.setattr(bench, 'next_byte_loss', loss)
    monkeypatch.setattr(bench, 'write_budget_loss', budget)
    monkeypatch.setattr(bench, 'raw_cache_loss', cache)
    assert math.isfinite(bench.train_update(model, streams, hp, relaxed=relaxed))
    assert observed == {'forward', 'loss', 'budget', 'cache'}
    assert mx.any(block.sal_cur.weight != before_gate).item()
    assert mx.any(block.k_prev_proj.weight != before_key).item()
    with pytest.raises(TypeError, match='raw non-NUL byte streams'):
        bench.train_update(model, [RawOnly()], hp, relaxed=relaxed)


def test_eval_annotations_only_change_scoring(monkeypatch):
    ep = bench.episode(random.Random(11), random.Random(22), 80, 'K8', 0.4)
    model = build_stack_model(bench.arm_configs(bench.Hyperparams())[bench.ARMS[-1]], model_seed=11)
    altered = replace(ep, code=(True,) * len(ep.text), definitions=(),
                      answers=((ep.answers[0] + 1) % 4,), value=0)
    original_forward = bench.forward
    observed = []

    def forward(model_arg, tokens, queries, *, capture):
        assert tokens.tolist() == [list(ep.text[:ep.queries[0] + 1])]
        assert queries.tolist() == [[ep.queries[0]]]
        logits, info = original_forward(model_arg, tokens, queries, capture=capture)
        observed.append((logits, info['index'], info['valid']))
        return logits, info

    monkeypatch.setattr(bench, 'forward', forward)
    monkeypatch.setattr(bench, 'next_byte_loss', lambda *_: pytest.fail('evaluation invoked training loss'))
    monkeypatch.setattr(bench, 'write_budget_loss', lambda *_: pytest.fail('evaluation invoked write loss'))
    monkeypatch.setattr(bench, 'raw_cache_loss', lambda *_: pytest.fail('evaluation invoked cache loss'))
    first = bench.probe_cell(model, [ep])
    second = bench.probe_cell(model, [altered])
    assert first['definition_offers'] > second['definition_offers']
    assert first['code_offers'] < second['code_offers']
    assert len(observed) == 2
    assert all(mx.array_equal(a, b).item() for a, b in zip(*observed))


def test_raw_cache_loss_rewards_a_recent_predictive_successor_without_byte_roles():
    tokens = bench.pad_tokens([b'a1xxa2xxxxa2'])
    renamed = bench.pad_tokens([b'QmyyQvyyyyQv'])
    scores = mx.zeros(tokens[:, :-1].shape)
    def loss(score, ids):
        return bench.raw_cache_loss(score, ids, window=3, cutoff=0.0)

    first, grad = mx.value_and_grad(loss)(scores, tokens)
    assert first.item() == loss(scores, renamed).item()
    assert grad[0, 1].item() > 0
    assert grad[0, 5].item() < 0


def test_hard_budget_measures_admissions_with_a_soft_gradient():
    scores = mx.array([[-0.8, -0.4, 0.3, 1.0]])
    eligible = mx.array([[True, True, True, False]])

    def penalty(values):
        return bench.write_budget_loss(values, eligible, 0.0, 0.1, hard_budget=True)

    value, grad = mx.value_and_grad(penalty)(scores)
    assert value.item() == pytest.approx((1 / 3 - 0.1) ** 2 + 0.02 / 3)
    assert mx.all(grad[0, :3] > 0).item()
    assert grad[0, 3].item() == 0.0


def policy(window, slots, threshold):
    return SimpleNamespace(window=window, slots=slots, threshold=threshold, margin=0.05, cutoff=0.0)


def test_sparse_bank_admission_and_unique_address_replacement():
    # The negative offer matches slot zero but cannot overwrite it. The final
    # admitted offer matches slot zero and updates its position in place.
    scores = mx.array([[1.0, 1.0, -1.0, 0.1, 0.0]])
    addresses = mx.array([[[1., 0.], [0., 1.], [1., 0.], [1., 0.], [1., 0.]]])
    index, valid = sparse_selection(scores, addresses, policy(1, 2, 0.95))
    assert valid[0].tolist() == [[False, False], [True, False], [True, True], [True, True], [True, True]]
    assert index[0].tolist() == [[0, 0], [0, 0], [0, 1], [0, 1], [3, 1]]


def test_ambiguous_address_is_not_overwritten():
    scores = mx.array([[1.0, 2.0, 3.0, 0.0]])
    addresses = mx.array([[[1., 0., 0.], [.96, .28, 0.], [.99, .07, .122], [0., 0., 0.]]])
    index, _ = sparse_selection(scores, addresses, policy(1, 3, 0.97))
    assert index[0, -1].tolist() == [0, 1, 2]


def test_streaming_bank_matches_replay_through_overwrite_and_eviction():
    config = {'dim': 8, 'swa_heads': 1, 'swa_head_dim': 4, 'swa_window': 3, 'kv_slots': 2,
              'kv_unsup_margin_milli': 50, 'kv_unsup_cutoff_milli': 0}
    block = UnsupervisedSparseOverwriteKVSWABlock(config, {})
    block.sal_cur.weight = mx.array([[0., 0., 0., 2., 3., 0., 0., 0.]])
    block.sal_cur.bias = mx.zeros((1,))
    block.sal_prev.weight = mx.zeros((1, 8))
    block.k_prev_proj.weight = mx.eye(8)[:4]
    block.create_schema()
    x = mx.eye(8)[mx.array([0, 3, 1, 3, 0, 3, 2, 4, 5, 5, 5, 5])]
    normed = block.norm(x)
    previous = mx.concatenate([mx.zeros_like(normed[:1]), normed[:-1]], axis=0)
    positions, masks = sparse_selection(
        block.salience(normed, previous)[None], block.address(previous)[None],
        block,
    )
    for t, current in enumerate(x):
        filled = block.bank_filled > 0.5
        assert mx.array_equal(filled, masks[0, t]).item()
        assert mx.array_equal(mx.where(filled, block.bank_pos, -1), mx.where(filled, positions[0, t], -1)).item()
        _, fields, _ = block({'x': current, 'enc': current}, block.probe())
        block.commit(fields, {})
        block.evaluate()
    assert positions[0, 8].tolist() == [5, 3]  # repeated A overwrites slot zero
    assert positions[0, 10].tolist() == [7, 3]  # high-score C evicts newest low-score slot


@pytest.mark.parametrize('cell', bench.CELLS)
def test_aligned_layout_and_code_attribution(cell):
    variants = [
        bench.episode(random.Random(11), random.Random(22), 80, cell, ratio, answer='3')
        for ratio in bench.RATIOS
    ]
    first = variants[0]
    assert first.queries[0] - first.value == 80
    assert first.text[first.value] == ord('3')
    assert not any(first.code)
    assert any(variants[2].code)
    for ep in variants:
        assert ep.definitions == first.definitions and ep.queries == first.queries and ep.answers == first.answers
        assert all(not ep.code[pos] and chr(ep.text[pos - 1]) in bench.w30.SYMBOLS for pos in ep.definitions)
        if cell == 'revised':
            assert ep.old_value < ep.value and ep.text[ep.old_value] != ep.text[ep.value]


def test_code_ratio_changes_aggregate_snippet_coverage():
    totals = [
        sum(sum(bench.distractor(random.Random(seed), 100, ratio)[1]) for seed in range(32))
        for ratio in bench.RATIOS
    ]
    assert totals[0] == 0 < totals[1] < totals[2]


def test_code_write_telemetry_counts_a_displaced_definition(monkeypatch):
    info = {
        'index': mx.array([[[0], [0], [0], [0], [1], [2]]]),
        'valid': mx.array([[[False], [False], [False], [False], [True], [True]]]),
        'score': mx.array([[-1., 2., -1., -1., -1., -1.]]),
    }
    monkeypatch.setattr(bench, 'forward', lambda *args, **kwargs: (mx.zeros((1, 1, 257)), info))
    model = SimpleNamespace(blocks=[SimpleNamespace(window=3)])
    ep = bench.Episode(b'A1bY?A', (False, False, True, False, False, False),
                       (1,), (5,), (0,), 1)
    result = bench.probe_cell(model, [ep])
    for name in ('code_offers', 'code_writes', 'code_displaced_defs', 'definition_writes', 'bank_code'):
        assert result[name] == 1
    assert result['bank_hit'] == 0
    assert result['acc_given_hit'] is None
    assert result['code_gate_positive'] == 0
    result = bench.probe_cell(model, [replace(ep, value=2)])
    assert result['bank_hit'] == 1
    assert result['acc_given_miss'] is None


def test_atomic_single_attempt_lock(tmp_path, monkeypatch):
    path = tmp_path / 'held.lock'
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.DEV_SEEDS)

    def attempt():
        try:
            bench.acquire_heldout_lock(path, {})
        except FileExistsError:
            return False
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: attempt(), range(4)))
    assert sum(results) == 1


@pytest.mark.parametrize('mode', ('dev', 'held_out'))
def test_existing_output_refused_before_lock_or_work(tmp_path, monkeypatch, mode):
    out = tmp_path / 'output.json'
    out.write_text('previous result', encoding='utf-8')
    lock = tmp_path / 'lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'arm_configs', lambda _: pytest.fail('started work'))
    with pytest.raises(FileExistsError):
        bench.run_benchmark(mode, out, 4)
    assert out.read_text(encoding='utf-8') == 'previous result'
    assert not lock.exists()


def test_held_out_lock_cannot_be_bypassed_with_another_output(tmp_path, monkeypatch):
    lock = tmp_path / 'lock'
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.DEV_SEEDS)
    bench.acquire_heldout_lock(lock, {})
    monkeypatch.setattr(bench.os, 'nice', lambda _: 10)
    monkeypatch.setattr(bench, 'frozen_identity', lambda _: {})
    monkeypatch.setattr(bench, 'heldout_host', lambda _: None)
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor', lambda **_: pytest.fail('started work'))
    another = tmp_path / 'another.json'
    with pytest.raises(FileExistsError) as caught:
        bench.run_benchmark('held_out', another, 4, freeze='fixture')
    assert caught.value.filename == str(lock)
    assert not another.exists()
    assert not another.with_suffix('.rows.jsonl').exists()


def test_exclusive_publication_keeps_existing_output(tmp_path):
    path = tmp_path / 'out.json'
    bench.publish_output(path, {'first': True})
    with pytest.raises(FileExistsError):
        bench.publish_output(path, {'first': False})
    assert path.read_text() == '{\n  "first": true\n}\n'
    assert list(tmp_path.iterdir()) == [path]


def test_freeze_uses_windows_worktree_git_and_lf_digests(tmp_path, monkeypatch):
    (tmp_path / '.git').write_text('gitdir: D:/repo/.git/worktrees/w31\n', encoding='utf-8')
    for name in bench.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'content\r\n')

    status = ''

    def git(args, *, cwd, text):
        assert args[0] == 'git.exe' and cwd == tmp_path and text
        if args[1] == 'rev-parse':
            return bench.BASE if args[-1] == 'HEAD^' else 'freeze'
        if args[1] == 'diff':
            assert '--no-renames' in args and '--name-status' in args
            return '\r\n'.join(f'A\t{name}' for name in bench.FROZEN_FILES)
        assert args[1] == 'status'
        return status

    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench.subprocess, 'check_output', git)
    digest = sha256(b'content\n').hexdigest()
    assert bench.frozen_identity('freeze') == {
        'commit': 'freeze', 'lf_sha256': dict.fromkeys(bench.FROZEN_FILES, digest),
    }
    status = ' M ' + bench.FROZEN_FILES[0]
    with pytest.raises(ValueError, match='uncommitted changes'):
        bench.frozen_identity('freeze')


@pytest.mark.parametrize('bad', (('--workers', '5'), ('--workers=5',)))
@pytest.mark.parametrize('suffix', ((), ('--workers', '1')))
def test_cli_rejects_every_invalid_worker_occurrence(tmp_path, bad, suffix):
    cli = runpy.run_path(str(Path(__file__).parents[2] / 'scripts/run_w31_unsup_code_distractors.py'))
    with pytest.raises(SystemExit) as exc:
        cli['main'](['--mode', 'dev', '--out', str(tmp_path / 'result.json'), *bad, *suffix])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_holm_families_use_eight_paired_seeds():
    seeds = tuple(range(8))
    rows = []
    for seed in seeds:
        for index, arm in enumerate(bench.ARMS):
            cells = {}
            for ratio in bench.RATIOS:
                value = (20 + seed + index * (10 + seed * ratio)) / 100
                cells[str(ratio)] = {
                    name: {'48': {'recall': value, 'obsolete': 1 - value}}
                    for name in bench.CELLS
                }
            rows.append({'seed': seed, 'arm': arm, 'cells': cells})
    ordinary = bench.contrasts(rows[::-1], seeds, bench.ARMS)
    load = bench.load_contrasts(rows[::-1], seeds, bench.ARMS)
    for metric in bench.METRICS:
        direction = -1 if metric == 'obsolete' else 1
        assert sorted(row['holm_rank'] for row in ordinary[metric]) == list(range(1, 19))
        assert sorted(row['holm_rank'] for row in load[metric]) == [1, 2, 3, 4]
        for family in (ordinary[metric], load[metric]):
            by_rank = sorted(family, key=lambda row: row['holm_rank'])
            adjusted = [row['p_holm'] for row in by_rank]
            assert adjusted == sorted(adjusted)
        for row in ordinary[metric] + load[metric]:
            assert row['df'] == 7
            assert row['p_raw'] <= row['p_holm'] <= 1
            assert direction * row['mean_diff'] > 0
            assert 'holm_ci_low' not in row and 'holm_ci_high' not in row


def test_practical_criterion_requires_both_retention_and_low_code_writes():
    rows = []
    for arm in bench.ARMS[1:]:
        for seed in (11, 22, 33):
            sparse = arm == bench.ARMS[-1]
            row = {'seed': seed, 'arm': arm, 'cells': {}}
            for ratio in bench.RATIOS[1:]:
                cell = {'recall': 0.95, 'obsolete': 0.0, 'code_offers': 100,
                        'code_writes': int(ratio > 0.15) if sparse else 5}
                row['cells'][str(ratio)] = {name: {'48': dict(cell)} for name in bench.CELLS}
            rows.append(row)
    rows[-1]['cells']['0.4']['revised']['48']['recall'] = 0.65
    summary = bench.summarize_practical(rows, bench.ARMS)
    assert summary['0.15']['passes']
    assert not summary['0.4']['passes']
    assert summary['0.4']['arms'][bench.ARMS[-1]]['max_seed_rate'] == 0.01
