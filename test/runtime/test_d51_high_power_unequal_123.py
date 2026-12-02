from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils as util
import pytest

import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.runtime.d51_high_power_unequal_123 import (
    BOTTLENECK_RANK,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    HP_ARCH_ORDER,
    HP_HNET_MODE_ORDER,
    HP_PARTITIONS,
    HP_REGIME_ORDER,
    PRIOR_HELDOUT_SEEDS,
    BottleneckEnvBundle,
    acquire_heldout_lock,
    bottleneck_stage_loss,
    bottleneck_up_param_count,
    build_hp_hnet_configs,
    build_hp_stack_configs,
    compress_channels,
    compressed_byte_boundary,
    hnet_aux_param_counts,
    hnet_bottleneck_stage_mem_bytes,
    make_bottleneck_aux,
    project_heldout_wall_sec,
    run_benchmark,
    verify_seed_split,
)

SMALL = dict(base_dim = 16, hnet_base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.50)


def _small_hp(**kw: Any) -> w26.KScalingHNetHyperparams:
    return w26.KScalingHNetHyperparams(**{**SMALL, **kw})


def _max_abs_tree(tree: Any) -> float:
    flat = util.tree_flatten(tree)
    if not flat:
        return 0.0
    return max(float(mx.max(mx.abs(arr)).item()) for _, arr in flat)


def test_regimes_drop_heavy_front_and_keep_zero_param_diff() -> None:
    assert HP_REGIME_ORDER == ('e2e_k1', 'diff_k3_222', 'diff_k3_123', 'diff_k3_132')
    assert 'diff_k3_321' not in HP_REGIME_ORDER
    assert HP_PARTITIONS['diff_k3_123'] == (1, 2, 3)
    assert HP_PARTITIONS['diff_k3_222'] == (2, 2, 2)
    assert 'tmt0' in HP_ARCH_ORDER and 'tmt0x5+swa' in HP_ARCH_ORDER
    hp = w26.KScalingHNetHyperparams()
    cfgs = build_hp_stack_configs(hp, HP_ARCH_ORDER)
    for arch, cfg in cfgs.items():
        counts = {
            regime: w26._count_trainable_params(build_stack_model(cfg, model_seed = 7))
            for regime in HP_REGIME_ORDER
        }
        assert len(set(counts.values())) == 1, f'{arch}: {counts}'


def test_bottleneck_matches_dim_48_and_stays_inside_three_percent() -> None:
    hp = w26.KScalingHNetHyperparams()
    cfgs = build_hp_hnet_configs(hp)
    assert tuple(cfgs) == HP_HNET_MODE_ORDER
    assert cfgs['hnet_bottleneck_env_k3']['dim'] == cfgs['hnet_e2e']['dim'] == 48
    assert cfgs['hnet_latent_bridge_k3']['dim'] == 48
    counts = [int(c['params']) for c in cfgs.values()]
    spread = (max(counts) - min(counts)) / float(min(counts))
    assert spread <= 0.03
    extra = int(cfgs['hnet_bottleneck_env_k3']['params']) - int(cfgs['hnet_e2e']['params'])
    assert extra == 2 * bottleneck_up_param_count(48, BOTTLENECK_RANK)
    assert extra / float(cfgs['hnet_e2e']['params']) <= 0.03
    mx.random.seed(0)
    bundle = BottleneckEnvBundle(48, hp, vocab = 257)
    assert w26._count_trainable_params(bundle) == cfgs['hnet_bottleneck_env_k3']['params']
    aux = hnet_aux_param_counts(48)
    assert aux['hnet_bottleneck_env_k3'] == aux['hnet_latent_bridge_k3']
    assert aux['hnet_e2e'] == 0


def test_zero_init_upsample_matches_latent_trunk_forward() -> None:
    hp = _small_hp()
    mx.random.seed(4)
    bundle = BottleneckEnvBundle(16, hp, vocab = 257)
    ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72]], dtype = mx.int32)
    ref = bundle.trunk.forward_logits(ids)
    got = bundle.forward_logits(ids)
    assert float(mx.max(mx.abs(got - ref)).item()) == 0.0


def test_compress_is_exact_channel_half_and_pointwise() -> None:
    x = mx.arange(2 * 3 * 4, dtype = mx.float32).reshape((2, 3, 4))
    z = compress_channels(x)
    assert tuple(int(v) for v in z.shape) == (2, 3, 2)
    manual = 0.5 * (x[..., :2] + x[..., 2:])
    assert float(mx.max(mx.abs(z - manual)).item()) == 0.0
    with pytest.raises(validation.ValidationError):
        compress_channels(mx.zeros((1, 2, 3)))


def test_bottleneck_boundary_exact_future_token_causality() -> None:
    hp = _small_hp()
    mx.random.seed(6)
    bundle = BottleneckEnvBundle(16, hp, vocab = 257)
    base = [65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75]
    pert = list(base)
    pert[5] = 99
    pert_even = list(base)
    pert_even[6] = 99

    def pack(seq: list[int], detach: bool) -> dict[str, Any]:
        ids = mx.array([seq], dtype = mx.int32)
        return bundle.forward_stages(ids, detach_boundaries = detach)

    for detach in (False, True):
        a, b, c = pack(base, detach), pack(pert, detach), pack(pert_even, detach)
        assert float(mx.max(mx.abs(a['logits'][:, :5, :] - b['logits'][:, :5, :])).item()) == 0.0
        assert float(mx.max(mx.abs(a['logits'][:, :6, :] - c['logits'][:, :6, :])).item()) == 0.0
        for za, zb, zc in zip(a['boundaries'], b['boundaries'], c['boundaries']):
            assert float(mx.max(mx.abs(za[:, :5, :] - zb[:, :5, :])).item()) == 0.0
            assert float(mx.max(mx.abs(za[:, :6, :] - zc[:, :6, :])).item()) == 0.0
        view_a = compressed_byte_boundary(a['byte_h'], a['stage_outputs'][0], len(base))
        view_b = compressed_byte_boundary(b['byte_h'], b['stage_outputs'][0], len(base))
        assert float(mx.max(mx.abs(view_a[:, :5, :] - view_b[:, :5, :])).item()) == 0.0


def _stage_ctx(bundle: BottleneckEnvBundle, s_unused: int = 0) -> dict[str, Any]:
    del s_unused
    dim = bundle.dim
    ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76]], dtype = mx.int32)
    tgt = mx.array([[66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77]], dtype = mx.int32)
    weights = mx.ones((1, 12), dtype = mx.float32)
    fwd = bundle.forward_stages(ids, detach_boundaries = True)
    byte_h = mx.stop_gradient(fwd['byte_h'])
    tc = 6
    return {
        'in_ids': ids,
        'tgt_ids': tgt,
        'weights': weights,
        'chunk_weights': mx.ones((1, tc), dtype = mx.float32),
        'grid_t': w26._causal_grid(12, byte_h.dtype),
        'grid_c': w26._causal_grid(tc, byte_h.dtype),
        'byte_h_sg': byte_h,
        'c0_sg': mx.stop_gradient(fwd['c0']),
        'h_sg': [mx.stop_gradient(h) for h in fwd['stage_outputs']],
        'z_sg': [mx.stop_gradient(z) for z in fwd['boundaries']],
        'tau': mx.array([0.4], dtype = mx.float32),
        'eps': mx.random.normal((1, tc, dim)),
    }


@pytest.mark.parametrize('s', (0, 1, 2))
def test_zero_cross_stage_gradients(s: int) -> None:
    hp = _small_hp()
    mx.random.seed(9)
    bundle = BottleneckEnvBundle(16, hp, vocab = 257)
    aux = make_bottleneck_aux(16, 257)
    ctx = _stage_ctx(bundle)

    def obj(p: Any) -> mx.array:
        bundle.update(p)
        return bottleneck_stage_loss(bundle, s, aux, ctx, hp)

    grads = mx.grad(obj)(bundle.trainable_parameters())
    trunk = grads['trunk']
    owned = {2 * s, 2 * s + 1}
    for i in range(6):
        g = _max_abs_tree(trunk['core_blocks'][i])
        if i in owned:
            assert g > 0.0, f'stage {s} should train core block {i}'
        else:
            assert g == 0.0, f'stage {s} leaked into core block {i}'
    if s == 0:
        assert _max_abs_tree(trunk['embed']) > 0.0
        assert _max_abs_tree(trunk['down']) > 0.0
        for k in ('up', 'byte_dec', 'decoder'):
            assert _max_abs_tree(trunk[k]) == 0.0
        assert _max_abs_tree(grads['ups'][0]) == 0.0
        assert _max_abs_tree(grads['ups'][1]) == 0.0
    elif s == 1:
        for k in ('embed', 'byte_enc', 'down', 'up', 'byte_dec', 'decoder'):
            assert _max_abs_tree(trunk[k]) == 0.0, f'stage 1 leaked into {k}'
        assert _max_abs_tree(grads['ups'][0]) > 0.0
        assert _max_abs_tree(grads['ups'][1]) == 0.0
    else:
        for k in ('embed', 'byte_enc', 'down'):
            assert _max_abs_tree(trunk[k]) == 0.0
        for k in ('up', 'byte_dec', 'decoder'):
            assert _max_abs_tree(trunk[k]) > 0.0
        assert _max_abs_tree(grads['ups'][0]) == 0.0
        assert _max_abs_tree(grads['ups'][1]) > 0.0


def test_passed_boundary_has_zero_upstream_gradient() -> None:
    hp = _small_hp()
    mx.random.seed(12)
    bundle = BottleneckEnvBundle(16, hp, vocab = 257)
    aux = make_bottleneck_aux(16, 257)
    ctx = _stage_ctx(bundle)
    live = mx.random.normal((1, 12, 8))

    def f(z_in: mx.array) -> mx.array:
        ctx['z_sg'] = [z_in, ctx['z_sg'][1]]
        return bottleneck_stage_loss(bundle, 1, aux, ctx, hp)

    g = mx.grad(f)(live)
    assert float(mx.max(mx.abs(g)).item()) == 0.0


def test_full_inventory_counts_half_width_boundary_not_rss() -> None:
    bsz, t, d = 2, 32, 16
    full = bsz * d * 4
    half = bsz * (d // 2) * 4
    tc = 16
    mem = hnet_bottleneck_stage_mem_bytes(bsz, t, d)
    latent = w27.hnet_stage_mem_bytes('hnet_latent_bridge_k3', bsz, t, d)
    emit = full * t + half * t
    receive = half * t + full * t + full * tc
    assert mem[0] - latent[0] == emit
    assert mem[1] - latent[1] == max(emit, receive)
    assert mem[2] - latent[2] == receive
    dual = w27.hnet_stage_mem_bytes('hnet_dual_res_bridge_k3', bsz, t, d)
    assert max(mem) < max(dual)
    # Odd length stays integral because D is even: D/2 tensor bytes are an integer.
    odd = hnet_bottleneck_stage_mem_bytes(1, 11, 16)
    assert all(isinstance(v, int) for v in odd)
    assert odd[0] % 1 == 0
    with pytest.raises(validation.ValidationError):
        hnet_bottleneck_stage_mem_bytes(1, 8, 15)


def test_seed_cohort_is_fresh_and_locked() -> None:
    assert HELDOUT_SEEDS == (27201, 27212, 27223, 27234, 27245, 27256, 27267, 27278, 27289, 27300)
    assert len(HELDOUT_SEEDS) == 10
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(PRIOR_HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w26.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w27.HELDOUT_SEEDS)
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(w27.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(HELDOUT_SEEDS[:-1], 'held_out')
    assert DEFAULT_HELDOUT_LOCK == Path('runs/held_out_w28_d51_hp_unequal_123.lock')
    assert project_heldout_wall_sec(100.0, n_seeds = 10, workers = 5) == 200.0


def test_exclusive_lock_blocks_second_attempt(tmp_path: Path) -> None:
    lock = tmp_path / 'held_out_w28.lock'
    acquire_heldout_lock(lock)
    assert lock.exists() and json.loads(lock.read_text().strip())['pid'] > 0
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        acquire_heldout_lock(lock)
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        run_benchmark(mode = 'held_out', hp = _small_hp(), lock_path = lock)
    with pytest.raises(validation.ValidationError):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, hp = _small_hp(), lock_path = tmp_path / 'other.lock')
    assert not (tmp_path / 'other.lock').exists()


def test_bottleneck_training_smoke() -> None:
    hp = _small_hp(updates = 1, batch_mult = 1, eval_assoc_count = 2, eval_multihop_count = 2, eval_prose_docs = 1)
    payload = run_benchmark(
        mode = 'dev',
        seeds = (11,),
        hp = hp,
        arches = ('tmt0',),
        regimes = ('diff_k3_123',),
        hnet_modes = ('hnet_bottleneck_env_k3',),
    )
    assert payload['k_runs'][0]['partition'] == [1, 2, 3]
    assert payload['k_runs'][0]['prose_bpb'] > 0.0
    row = payload['hnet_runs'][0]
    assert row['mode'] == 'hnet_bottleneck_env_k3'
    assert row['dim'] % 2 == 0
    assert row['stage_mem_kind'] == 'analytic_full_inventory'
    assert row['stage_mem_peak_bytes'] == max(row['stage_mem_bytes'])
    assert row['peak_rss_mb'] > 0.0
    assert payload['summary']['hnet_gap_closure'] == {}
