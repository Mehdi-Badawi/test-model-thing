from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils as util
import pytest

import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.runtime.d51_unequal_blocks_hnet import (
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    HETERO_VRAM_PROFILES,
    U_ARCH_ORDER,
    U_HNET_MODE_ORDER,
    U_PARTITIONS,
    U_REGIME_ORDER,
    AlignHead,
    UnequalHNetHyperparams,
    acquire_heldout_lock,
    alignment_loss,
    apply_dual_stage_params,
    build_unequal_hnet_configs,
    build_unequal_stack_configs,
    dual_res_byte_view,
    dual_res_stage_loss,
    hetero_fit_index,
    hnet_aux_param_counts,
    hnet_stage_mem_bytes,
    make_dual_res_aux,
    run_benchmark,
    stage_mem_bytes,
    verify_seed_split,
)

SMALL = dict(base_dim = 16, hnet_base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.15)


def _small_hp(**kw: Any) -> UnequalHNetHyperparams:
    return UnequalHNetHyperparams(**{**SMALL, **kw})


def _max_abs_tree(tree: Any) -> float:
    flat = util.tree_flatten(tree)
    if not flat:
        return 0.0
    return max(float(mx.max(mx.abs(arr)).item()) for _, arr in flat)


# ---------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------

def test_partition_definitions_are_unequal_and_sum_to_six() -> None:
    assert U_PARTITIONS['diff_k3_222'] == (2, 2, 2)
    assert U_PARTITIONS['diff_k3_123'] == (1, 2, 3)
    assert U_PARTITIONS['diff_k3_132'] == (1, 3, 2)
    assert U_PARTITIONS['diff_k3_321'] == (3, 2, 1)
    assert U_PARTITIONS['e2e_k1'] == (6,)
    for name in U_REGIME_ORDER:
        assert sum(U_PARTITIONS[name]) == 6


def test_zero_percent_param_diff_across_unequal_partitions() -> None:
    hp = UnequalHNetHyperparams()
    cfgs = build_unequal_stack_configs(hp)
    assert tuple(cfgs) == U_ARCH_ORDER
    for arch, cfg in cfgs.items():
        counts = {
            regime: w26._count_trainable_params(build_stack_model(cfg, model_seed = 7))
            for regime in U_REGIME_ORDER
        }
        assert len(set(counts.values())) == 1, f'{arch}: {counts}'


def test_unequal_partition_forward_invariance_exact() -> None:
    """Partitioning is a pure re-grouping: logits and every layer output are bit-identical."""

    cfg = build_unequal_stack_configs(_small_hp())['tmt0x5+swa']
    model = build_stack_model(cfg, model_seed = 3)
    ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72]], dtype = mx.int32)
    ref = w26.forward_k_staged_batched(model, ids, (6,), detach_boundaries = False)['logits']
    for regime in U_REGIME_ORDER:
        part = U_PARTITIONS[regime]
        for detach in (False, True):
            out = w26.forward_k_staged_batched(model, ids, part, detach_boundaries = detach)
            assert float(mx.max(mx.abs(out['logits'] - ref)).item()) == 0.0, f'{regime} detach={detach}'
            assert len(out['stage_outputs']) == len(part)


def test_unequal_partition_exact_future_token_causality() -> None:
    hp = _small_hp()
    seq_a = [65, 66, 67, 68, 69, 70, 71, 72]
    seq_b = [65, 66, 67, 68, 90, 91, 92, 93]
    in_a = mx.array([seq_a], dtype = mx.int32)
    in_b = mx.array([seq_b], dtype = mx.int32)
    for arch, cfg in build_unequal_stack_configs(hp).items():
        model = build_stack_model(cfg, model_seed = 13)
        for regime in U_REGIME_ORDER:
            part = U_PARTITIONS[regime]
            a = w26.forward_k_staged_batched(model, in_a, part, detach_boundaries = True)['logits']
            b = w26.forward_k_staged_batched(model, in_b, part, detach_boundaries = True)['logits']
            assert float(mx.max(mx.abs(a[:, :4, :] - b[:, :4, :])).item()) == 0.0, f'{arch}/{regime}'


@pytest.mark.parametrize('regime', ('diff_k3_222', 'diff_k3_123', 'diff_k3_132', 'diff_k3_321'))
def test_zero_cross_stage_gradient_unequal_partitions(regime: str) -> None:
    cfg = build_unequal_stack_configs(_small_hp())['tmt0x5+swa']
    model = build_stack_model(cfg, model_seed = 17)
    partition = U_PARTITIONS[regime]
    ids = mx.array([[65, 66, 67, 68, 69, 70]], dtype = mx.int32)
    params = model.trainable_parameters()

    cur = 0
    for s, size in enumerate(partition):
        start, end = cur, cur + size
        cur = end

        def stage_obj(p_all: Any, _s: int = s) -> mx.array:
            model.update(p_all)
            out = w26.forward_k_staged_batched(model, ids, partition, detach_boundaries = True)
            return mx.sum(out['stage_outputs'][_s] ** 2)

        grads = mx.grad(stage_obj)(params)
        if s > 0:
            assert _max_abs_tree(grads['encoder']) == 0.0
        for i in range(start):
            assert _max_abs_tree(grads['blocks'][i]) == 0.0, f'{regime} stage {s} leaked into block {i}'
        for i in range(end, 6):
            assert _max_abs_tree(grads['blocks'][i]) == 0.0, f'{regime} stage {s} grad on later block {i}'
        assert max(_max_abs_tree(grads['blocks'][i]) for i in range(start, end)) > 0.0


def test_stage_memory_accounting_and_hetero_fit() -> None:
    bsz, t, d = 3, 20, 16
    unit = bsz * t * d * 4
    for regime, part in U_PARTITIONS.items():
        mem = stage_mem_bytes(part, bsz, t, d)
        assert mem == [p * unit for p in part], regime
        assert sum(mem) == 6 * unit  # every layer's activations live in exactly one stage
    assert max(stage_mem_bytes((2, 2, 2), bsz, t, d)) == 2 * unit
    assert max(stage_mem_bytes((1, 2, 3), bsz, t, d)) == 3 * unit
    assert max(stage_mem_bytes((6,), bsz, t, d)) == 6 * unit

    # Uniform VRAM: symmetric is the best (1.0); unequal partitions pay 1.5x
    assert hetero_fit_index((2, 2, 2), HETERO_VRAM_PROFILES['uniform']) == pytest.approx(1.0)
    assert hetero_fit_index((1, 2, 3), HETERO_VRAM_PROFILES['uniform']) == pytest.approx(1.5)
    # Rear-big VRAM (1,1,2): [1,2,3] balances better than [3,2,1] / [1,3,2]
    rear = HETERO_VRAM_PROFILES['rear_big']
    assert hetero_fit_index((1, 2, 3), rear) < hetero_fit_index((3, 2, 1), rear)
    assert hetero_fit_index((1, 2, 3), rear) < hetero_fit_index((1, 3, 2), rear)
    # Perfectly proportional partition == 1.0
    assert hetero_fit_index((1, 1, 4), (1.0, 1.0, 4.0)) == pytest.approx(1.0)
    with pytest.raises(validation.ValidationError):
        hetero_fit_index((2, 2), (1.0, 1.0, 1.0))
    with pytest.raises(validation.ValidationError):
        stage_mem_bytes((2, 0, 4), bsz, t, d)


# ---------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------

def test_hnet_param_parity_and_dual_res_shares_latent_model() -> None:
    hp = UnequalHNetHyperparams()
    cfgs = build_unequal_hnet_configs(hp)
    assert tuple(cfgs) == U_HNET_MODE_ORDER
    counts = [int(c['params']) for c in cfgs.values()]
    assert (max(counts) - min(counts)) / float(min(counts)) <= hp.max_param_spread
    # Matched dim = 48 vs latent bridge and e2e (the confound W26 flagged for env adapter, dim 38)
    assert cfgs['hnet_dual_res_bridge_k3']['dim'] == cfgs['hnet_latent_bridge_k3']['dim'] == 48
    assert cfgs['hnet_dual_res_bridge_k3']['params'] == cfgs['hnet_latent_bridge_k3']['params']
    dim = int(cfgs['hnet_dual_res_bridge_k3']['dim'])
    model = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
    assert w26._count_trainable_params(model) == cfgs['hnet_dual_res_bridge_k3']['params']
    aux = hnet_aux_param_counts(dim)
    assert aux['hnet_e2e'] == 0
    assert aux['hnet_dual_res_bridge_k3'] > aux['hnet_latent_bridge_k3'] > aux['hnet_env_adapter_k3'] > 0


def test_dual_res_alignment_target_is_detached_and_shape_checked() -> None:
    mx.random.seed(5)
    pred_src = mx.random.normal((2, 6, 8))
    tgt_src = mx.random.normal((2, 6, 8))
    w = mx.ones((2, 6))
    head = AlignHead(8)

    def f(tgt: mx.array) -> mx.array:
        return alignment_loss(head(pred_src), tgt, w)

    g = mx.grad(f)(tgt_src)
    assert float(mx.max(mx.abs(g)).item()) == 0.0  # target is stop_gradient
    assert float(f(tgt_src).item()) > 0.0
    with pytest.raises(validation.ValidationError):
        alignment_loss(mx.zeros((2, 6, 8)), mx.zeros((2, 5, 8)), w)


def test_dual_res_byte_view_and_target_exact_causality() -> None:
    hp = _small_hp()
    dim = 16
    mx.random.seed(23)
    model = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
    aux = make_dual_res_aux(dim, 257)
    base = [65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75]
    pert_odd = [65, 66, 67, 68, 69, 99, 71, 72, 73, 74, 75]
    pert_even = [65, 66, 67, 68, 69, 70, 99, 72, 73, 74, 75]

    def views(seq: list[int]) -> list[mx.array]:
        ids = mx.array([seq], dtype = mx.int32)
        out = model.forward_stages(ids, detach_boundaries = True)
        byte_h = out['byte_h']
        res = [dual_res_byte_view(model, out['stage_outputs'][s], aux['ce_ups'][s], byte_h, len(seq)) for s in range(2)]
        res.append(byte_h + model.up(out['stage_outputs'][2], len(seq)))  # alignment target
        return res

    vb, vo, ve = views(base), views(pert_odd), views(pert_even)
    for a, o, e in zip(vb, vo, ve):
        assert float(mx.max(mx.abs(a[:, :5] - o[:, :5])).item()) == 0.0
        assert float(mx.max(mx.abs(a[:, :6] - e[:, :6])).item()) == 0.0


@pytest.mark.parametrize('target', ('merged', 'byte', 'readout'))
@pytest.mark.parametrize('s', (0, 1, 2))
def test_dual_res_zero_cross_stage_gradients(s: int, target: str) -> None:
    hp = _small_hp(dual_align_target = target)
    dim = 16
    mx.random.seed(29)
    model = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
    aux = make_dual_res_aux(dim, 257)
    if target == 'readout':
        shadow = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
        shadow.update(model.parameters())
        aux['shadow'] = [shadow]
    ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76]], dtype = mx.int32)
    tgt = mx.array([[66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77]], dtype = mx.int32)
    weights = mx.ones((1, 12), dtype = mx.float32)
    seq_len, tc = 12, 6

    fwd = model.forward_stages(ids, detach_boundaries = True)
    h_sg = [mx.stop_gradient(h) for h in fwd['stage_outputs']]
    byte_h_sg = mx.stop_gradient(fwd['byte_h'])
    ctx = {
        'in_ids': ids, 'tgt_ids': tgt, 'weights': weights, 'chunk_weights': mx.ones((1, tc)),
        'grid_t': w26._causal_grid(seq_len, byte_h_sg.dtype), 'grid_c': w26._causal_grid(tc, byte_h_sg.dtype),
        'byte_h_sg': byte_h_sg, 'c0_sg': mx.stop_gradient(fwd['c0']), 'h_sg': h_sg,
        'merged_sg': byte_h_sg + mx.stop_gradient(model.up(h_sg[2], seq_len)),
        'tau': mx.array([0.4], dtype = mx.float32), 'eps': mx.random.normal((1, tc, dim)),
    }

    def obj(p: Any) -> mx.array:
        model.update(p)
        return dual_res_stage_loss(model, s, aux, ctx, hp)

    grads = mx.grad(obj)(model.trainable_parameters())
    owned_blocks = {2 * s, 2 * s + 1}
    for i in range(6):
        g = _max_abs_tree(grads['core_blocks'][i])
        if i in owned_blocks:
            assert g > 0.0, f'stage {s} should train core block {i}'
        else:
            assert g == 0.0, f'stage {s} leaked gradient into core block {i}'
    if s == 0:
        assert _max_abs_tree(grads['embed']) > 0.0 and _max_abs_tree(grads['byte_enc']) > 0.0
        assert _max_abs_tree(grads['down']) > 0.0
        for k in ('up', 'byte_dec', 'decoder'):
            assert _max_abs_tree(grads[k]) == 0.0
    else:
        for k in ('embed', 'byte_enc', 'down'):
            assert _max_abs_tree(grads[k]) == 0.0, f'stage {s} leaked into {k}'
        if s == 1:
            for k in ('up', 'byte_dec', 'decoder'):
                assert _max_abs_tree(grads[k]) == 0.0
        else:
            for k in ('up', 'byte_dec', 'decoder'):
                assert _max_abs_tree(grads[k]) > 0.0


def test_dual_res_rejects_unknown_alignment_target() -> None:
    hp = _small_hp(dual_align_target = 'bogus')
    dim = 16
    model = w26.HNetModel('hnet_latent_bridge_k3', dim, hp = hp, vocab = 257)
    aux = make_dual_res_aux(dim, 257)
    ids = mx.array([[65, 66, 67, 68]], dtype = mx.int32)
    fwd = model.forward_stages(ids, detach_boundaries = True)
    byte_h = mx.stop_gradient(fwd['byte_h'])
    ctx = {
        'in_ids': ids, 'tgt_ids': ids, 'weights': mx.ones((1, 4)), 'chunk_weights': mx.ones((1, 2)),
        'grid_t': w26._causal_grid(4, byte_h.dtype), 'grid_c': w26._causal_grid(2, byte_h.dtype),
        'byte_h_sg': byte_h, 'c0_sg': mx.stop_gradient(fwd['c0']),
        'h_sg': [mx.stop_gradient(h) for h in fwd['stage_outputs']], 'merged_sg': byte_h,
        'tau': mx.array([0.5]), 'eps': mx.zeros((1, 2, dim)),
    }
    with pytest.raises(validation.ValidationError, match = 'dual_align_target'):
        dual_res_stage_loss(model, 0, aux, ctx, hp)


def test_apply_dual_stage_params_roundtrip() -> None:
    hp = _small_hp()
    mx.random.seed(3)
    model = w26.HNetModel('hnet_latent_bridge_k3', 16, hp = hp, vocab = 257)
    params = model.trainable_parameters()
    st = {'blocks': params['core_blocks'][2:4]}
    apply_dual_stage_params(model, 1, st)  # no-op on equal params; must not raise
    assert _max_abs_tree(
        util.tree_map(lambda a, b: a - b, params['core_blocks'][2:4], model.trainable_parameters()['core_blocks'][2:4])
    ) == 0.0


def test_hnet_stage_mem_inventory() -> None:
    bsz, t, d = 2, 32, 16
    tc = 16
    u = bsz * d * 4
    assert hnet_stage_mem_bytes('hnet_e2e', bsz, t, d) == [(2 * t + 6 * tc) * u]
    assert hnet_stage_mem_bytes('hnet_env_adapter_k3', bsz, t, d)[0] == (2 * t + 2 * tc) * u
    lat = hnet_stage_mem_bytes('hnet_latent_bridge_k3', bsz, t, d)
    assert len(lat) == 3 and max(lat) == (2 * t + 3 * tc) * u  # full inventory incl. byte-res local-CE tensor
    no_ce = hnet_stage_mem_bytes('hnet_latent_bridge_k3', bsz, t, d, local_ce = False)
    assert no_ce[0] == (t + 3 * tc) * u  # W26-convention stage-0 figure (no byte-res CE tensor)
    assert max(no_ce) == (2 * t + 2 * tc) * u  # final stage (byte_dec + merged) then dominates
    dual = hnet_stage_mem_bytes('hnet_dual_res_bridge_k3', bsz, t, d)
    assert max(dual) > max(lat)  # alignment adds byte-resolution tensors: honest cost
    odd = hnet_stage_mem_bytes('hnet_e2e', 1, 11, 4)
    assert odd == [(2 * 11 + 6 * 6) * 1 * 4 * 4]  # T_c = ceil(11/2) = 6
    with pytest.raises(validation.ValidationError):
        hnet_stage_mem_bytes('nope', bsz, t, d)


# ---------------------------------------------------------------------------
# Seeds, lock, end-to-end
# ---------------------------------------------------------------------------

def test_seed_cohort_disjointness_and_guards() -> None:
    assert HELDOUT_SEEDS == (26701, 26712, 26723, 26734, 26745)
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w26.HELDOUT_SEEDS)
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(w26.HELDOUT_SEEDS, 'dev')  # prior-wave held-out seeds are not dev material
    with pytest.raises(validation.ValidationError):
        verify_seed_split(w26.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(DEV_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(HELDOUT_SEEDS[:-1], 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, 11), 'dev')
    assert DEFAULT_HELDOUT_LOCK == Path('runs/held_out_w27_d51_unequal_hnet.lock')


def test_exclusive_lock_blocks_second_attempt(tmp_path: Path) -> None:
    lock = tmp_path / 'held_out_w27.lock'
    acquire_heldout_lock(lock)
    assert lock.exists() and json.loads(lock.read_text().strip())['pid'] > 0
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        acquire_heldout_lock(lock)
    # run_benchmark must refuse a held-out re-run before doing any work
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        run_benchmark(mode = 'held_out', hp = _small_hp(), lock_path = lock)
    with pytest.raises(validation.ValidationError):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, hp = _small_hp(), lock_path = tmp_path / 'other.lock')
    assert not (tmp_path / 'other.lock').exists()  # seed guard fires before the lock is taken


@pytest.mark.parametrize('target', ('merged', 'byte', 'readout'))
def test_dual_res_training_runs_for_every_alignment_target(target: str) -> None:
    hp = _small_hp(updates = 2, batch_mult = 1, eval_assoc_count = 4, eval_multihop_count = 4, eval_prose_docs = 2,
                   dual_align_target = target)
    payload = run_benchmark(
        mode = 'dev', seeds = (11, 22), hp = hp, arches = ('tmt0',), regimes = ('e2e_k1',),
        hnet_modes = ('hnet_dual_res_bridge_k3',),
    )
    rows = payload['hnet_runs']
    assert len(rows) == 2
    for r in rows:
        assert r['prose_bpb'] > 0.0 and r['bridge_mse'] >= 0.0
        assert r['params'] == payload['hnet_configs']['hnet_latent_bridge_k3']['params']


def test_tiny_end_to_end_smoke(tmp_path: Path) -> None:
    hp = _small_hp(updates = 2, batch_mult = 1, eval_assoc_count = 4, eval_multihop_count = 4, eval_prose_docs = 2)
    out = tmp_path / 'smoke.json'
    payload = run_benchmark(
        mode = 'dev', seeds = (11, 22), hp = hp, out_path = out, workers = 1,
        arches = ('tmt0x5+swa',), regimes = U_REGIME_ORDER, hnet_modes = U_HNET_MODE_ORDER,
    )
    assert out.exists()
    assert len(payload['k_runs']) == 2 * len(U_REGIME_ORDER)
    assert len(payload['hnet_runs']) == 2 * len(U_HNET_MODE_ORDER)
    for r in payload['k_runs']:
        assert len(r['stage_mem_bytes']) == len(r['partition'])
        assert r['act_mem_proxy_bytes'] == max(r['stage_mem_bytes'])
    assert len({r['params'] for r in payload['k_runs']}) == 1
    holm = payload['summary']['k_scaling_holm']['tmt0x5+swa']['prose_bpb']
    assert len(holm) == 8
    assert len(payload['summary']['hnet_holm']['prose_bpb']) == 6
    assert 'gap_closure_fraction' in payload['summary']['hnet_gap_closure']
    dual_rows = [r for r in payload['hnet_runs'] if r['mode'] == 'hnet_dual_res_bridge_k3']
    assert dual_rows and all(r['bridge_mse'] >= 0.0 and r['stage_mem_peak_bytes'] > 0 for r in dual_rows)
