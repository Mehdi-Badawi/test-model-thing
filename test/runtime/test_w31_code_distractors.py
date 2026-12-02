from __future__ import annotations

import concurrent.futures
import math
import random
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.model.w31_salience_sparse import SparseOverwriteKVSWABlock, sparse_selection
from tmt.runtime import w31_code_distractor_benchmark as bench


@pytest.mark.parametrize('arm', bench.ARMS)
def test_causal_forward_matches_streaming(arm):
    model = build_stack_model(bench.arm_configs(bench.Hyperparams())[arm], model_seed=11)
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


def test_actual_parameter_match():
    configs = bench.arm_configs(bench.Hyperparams())
    counts = [build_stack_model(config).count() for config in configs.values()]
    assert counts[1] == counts[2] == counts[3]
    assert (max(counts) - min(counts)) / min(counts) <= 0.02


def test_sparse_update_backpropagates_through_first_token_and_padding():
    hp = bench.Hyperparams(updates=2)
    episodes = [
        bench.episode(random.Random(11), random.Random(22), span, 'revised', .4, query_count=4)
        for span in (48, 80)
    ]
    model = build_stack_model(bench.arm_configs(hp)[bench.ARMS[-1]], model_seed=11)
    block = model.blocks[-1]
    before_gate, before_address = block.sal_cur.weight, block.k_prev_proj.weight
    first = bench.train_update(model, episodes, hp)
    second = bench.train_update(model, episodes, hp)
    assert math.isfinite(first) and math.isfinite(second) and first != second
    assert mx.any(block.sal_cur.weight != before_gate).item()
    assert mx.any(block.k_prev_proj.weight != before_address).item()


def test_sparse_bank_admission_and_unique_address_replacement():
    # The negative offer matches slot zero but cannot overwrite it. The final
    # admitted offer matches slot zero and updates its position in place.
    scores = mx.array([[1.0, 1.0, -1.0, 0.1, 0.0]])
    addresses = mx.array([[[1., 0.], [0., 1.], [1., 0.], [1., 0.], [1., 0.]]])
    index, valid = sparse_selection(scores, addresses, 1, 2, 0.95)
    assert valid[0].tolist() == [[False, False], [True, False], [True, True], [True, True], [True, True]]
    assert index[0].tolist() == [[0, 0], [0, 0], [0, 1], [0, 1], [3, 1]]


def test_ambiguous_address_is_not_overwritten():
    scores = mx.array([[1.0, 2.0, 3.0, 0.0]])
    addresses = mx.array([[[1., 0., 0.], [.96, .28, 0.], [.99, .07, .122], [0., 0., 0.]]])
    index, _ = sparse_selection(scores, addresses, 1, 3, 0.97)
    assert index[0, -1].tolist() == [0, 1, 2]


def test_streaming_bank_matches_replay_through_overwrite_and_eviction():
    config = {'dim': 8, 'swa_heads': 1, 'swa_head_dim': 4, 'swa_window': 3, 'kv_slots': 2}
    block = SparseOverwriteKVSWABlock(config, {})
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
        block.window, block.slots, block.threshold,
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
        assert all(not ep.code[pos] and ep.text[pos - 1] == symbol for pos, symbol in ep.definitions)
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
                       ((1, ord('A')),), (5,), (0,), 1)
    result = bench.probe_cell(model, [ep])
    for name in ('code_offers', 'code_writes', 'code_displaced_defs', 'definition_writes', 'bank_code'):
        assert result[name] == 1
    assert result['bank_hit'] == 0
    assert result['code_gate_positive'] == 0


def test_atomic_single_attempt_lock(tmp_path):
    path = tmp_path / 'held.lock'

    def attempt():
        try:
            bench.acquire_heldout_lock(path)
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


def test_held_out_cohort_cannot_run_in_dev(tmp_path):
    with pytest.raises(ValueError, match='dev seeds'):
        bench.run_benchmark('dev', tmp_path / 'out.json', 4, seeds=(bench.HELDOUT_SEEDS[0],))


def test_held_out_lock_cannot_be_bypassed_with_another_output(tmp_path, monkeypatch):
    lock = tmp_path / 'lock'
    bench.acquire_heldout_lock(lock)
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'arm_configs', lambda _: pytest.fail('started work'))
    another = tmp_path / 'another.json'
    with pytest.raises(FileExistsError) as caught:
        bench.run_benchmark('held_out', another, 4)
    assert caught.value.filename == str(lock)
    assert not another.exists()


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
        for row in ordinary[metric] + load[metric]:
            assert row['df'] == 7
            assert row['p_raw'] <= row['p_holm'] <= 1
            assert direction * row['mean_diff'] > 0
