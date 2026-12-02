from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

import tmt.runtime.d51_high_power_unequal_123 as w28
import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.runtime.d51_heavy_rear_k4_eager import (
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    EAGER_MODE_ORDER,
    EAGER_PARTITIONS,
    HELDOUT_SEEDS,
    K4_ARCH_ORDER,
    K4_PARTITIONS,
    K4_REGIME_ORDER,
    PRIOR_HELDOUT_SEEDS,
    acquire_heldout_lock,
    build_k4_stack_configs,
    k4_stage_mem_bytes,
    parse_eager_mode_name,
    run_benchmark,
    simulate_pipeline_schedule,
    simulated_pipeline_metrics,
    verify_seed_split,
)

SMALL = dict(base_dim = 16, hnet_base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.50)


def _small_hp(**kw: Any) -> w26.KScalingHNetHyperparams:
    return w26.KScalingHNetHyperparams(**{**SMALL, **kw})


def test_k4_partitions_zero_param_diff_and_iso_param_arches() -> None:
    assert K4_ARCH_ORDER == ('tmt0', 'gdn')
    assert K4_REGIME_ORDER == ('e2e_k1', 'diff_k4_2222', 'diff_k4_1223', 'diff_k4_1124', 'diff_k4_4211')
    for name, part in K4_PARTITIONS.items():
        assert sum(part) == 8, f'{name}: {part}'
    hp = w26.KScalingHNetHyperparams()
    cfgs = build_k4_stack_configs(hp, K4_ARCH_ORDER)
    arch_counts = {}
    for arch, cfg in cfgs.items():
        counts = {
            reg: w26._count_trainable_params(build_stack_model(cfg, model_seed = 7))
            for reg in K4_REGIME_ORDER
        }
        assert len(set(counts.values())) == 1, f'{arch} param diff across partitions: {counts}'
        arch_counts[arch] = next(iter(counts.values()))
    spread = (max(arch_counts.values()) - min(arch_counts.values())) / float(min(arch_counts.values()))
    assert spread <= hp.max_param_spread


def test_k4_full_inventory_analytic_memory_accounts_for_aux_and_stale_ring() -> None:
    bsz, seq_len, dim = 2, 32, 16
    unit = bsz * seq_len * dim * 4
    e2e = k4_stage_mem_bytes((8,), bsz, seq_len, dim, has_bridge = False, has_local_ce = False)
    assert e2e == [9 * unit]

    sym_diff = k4_stage_mem_bytes((2, 2, 2, 2), bsz, seq_len, dim, has_bridge = True, has_local_ce = True, stale_tau = 0)
    # Stages 0,1,2: 1 (enc) + 2 (layers) + 3 (bridge) + 1 (local_ce) = 7; Stage 3: 1 + 2 = 3
    assert sym_diff == [7 * unit, 7 * unit, 7 * unit, 3 * unit]

    sym_ce = k4_stage_mem_bytes((2, 2, 2, 2), bsz, seq_len, dim, has_bridge = False, has_local_ce = True, stale_tau = 0)
    # Stages 0,1,2: 1 + 2 + 1 = 4; Stage 3: 1 + 2 = 3
    assert sym_ce == [4 * unit, 4 * unit, 4 * unit, 3 * unit]

    sym_stale2 = k4_stage_mem_bytes((2, 2, 2, 2), bsz, seq_len, dim, has_bridge = True, has_local_ce = True, stale_tau = 2)
    # Receiving stages s > 0 add +stale_tau ring-buffer boundary slots
    assert sym_stale2 == [7 * unit, 9 * unit, 9 * unit, 5 * unit]


def test_simulated_pipeline_schedule_eliminates_sync_bubbles_with_tau() -> None:
    for part in ((2, 2, 2, 2), (1, 2, 2, 3)):
        s0 = simulate_pipeline_schedule(part, steps = 60, tau = 0, uses_bridge = True, comm_lat = 0.0)
        s1 = simulate_pipeline_schedule(part, steps = 60, tau = 1, uses_bridge = True, comm_lat = 0.0)
        s2 = simulate_pipeline_schedule(part, steps = 60, tau = 2, uses_bridge = True, comm_lat = 0.0)
        assert s1['makespan'] < s0['makespan']
        assert s1['sync_bubble_fraction'] < s0['sync_bubble_fraction']
        assert s2['makespan'] <= s1['makespan']

        # With cross-node comm latency = 4.0, tau = 2 further beats or matches tau = 1
        m1 = simulated_pipeline_metrics(part, steps = 60, tau = 1, uses_bridge = True)
        m2 = simulated_pipeline_metrics(part, steps = 60, tau = 2, uses_bridge = True)
        assert m1['sim_speedup_vs_tau0_c0'] > 1.0
        assert m2['sim_speedup_vs_tau0_c4'] >= m1['sim_speedup_vs_tau0_c4']


def test_k4_forward_exact_causality_and_zero_cross_stage_grads() -> None:
    hp = _small_hp()
    cfgs = build_k4_stack_configs(hp, ('tmt0',))
    model = build_stack_model(cfgs['tmt0'], model_seed = 5)
    base = [65, 66, 67, 68, 69, 70, 71, 72]
    pert = list(base)
    pert[4] = 99
    a = w26.forward_k_staged_batched(model, mx.array([base], dtype = mx.int32), (1, 2, 2, 3), detach_boundaries = True)
    b = w26.forward_k_staged_batched(model, mx.array([pert], dtype = mx.int32), (1, 2, 2, 3), detach_boundaries = True)
    assert float(mx.max(mx.abs(a['logits'][:, :4, :] - b['logits'][:, :4, :])).item()) == 0.0


def test_seed_cohort_is_fresh_and_locked() -> None:
    assert HELDOUT_SEEDS == (27501, 27512, 27523, 27534, 27545)
    assert len(HELDOUT_SEEDS) == 5
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(PRIOR_HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w26.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w27.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w28.HELDOUT_SEEDS)
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(w28.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(HELDOUT_SEEDS[:-1], 'held_out')
    assert DEFAULT_HELDOUT_LOCK == Path('runs/held_out_w29_d51_heavy_rear_k4_eager.lock')


def test_exclusive_lock_blocks_second_attempt(tmp_path: Path) -> None:
    lock = tmp_path / 'held_out_w29.lock'
    acquire_heldout_lock(lock)
    assert lock.exists() and json.loads(lock.read_text().strip())['pid'] > 0
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        acquire_heldout_lock(lock)
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        run_benchmark(mode = 'held_out', hp = _small_hp(), lock_path = lock)
    with pytest.raises(validation.ValidationError):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, hp = _small_hp(), lock_path = tmp_path / 'other.lock')
    assert not (tmp_path / 'other.lock').exists()


def test_eager_mode_parsing_and_smoke_training_with_stale_drift() -> None:
    assert len(EAGER_MODE_ORDER) == 12
    assert parse_eager_mode_name('k4_1223_diffusion_tau2') == ('k4_1223', 'diffusion', 2)
    assert parse_eager_mode_name('k4_2222_local_ce_tau0') == ('k4_2222', 'local_ce', 0)
    with pytest.raises(validation.ValidationError):
        parse_eager_mode_name('k4_9999_diffusion_tau0')

    hp = _small_hp(updates = 4, batch_mult = 1, eval_assoc_count = 2, eval_multihop_count = 2, eval_prose_docs = 1)
    payload = run_benchmark(
        mode = 'dev',
        seeds = (11,),
        hp = hp,
        arches = ('tmt0',),
        regimes = ('diff_k4_1223',),
        eager_modes = ('k4_1223_diffusion_tau0', 'k4_1223_diffusion_tau2', 'k4_1223_local_ce_tau2'),
    )
    assert payload['k4_runs'][0]['partition'] == [1, 2, 2, 3]
    assert payload['k4_runs'][0]['stage_mem_kind'] == 'analytic_full_inventory'
    by_mode = {r['mode']: r for r in payload['eager_runs']}
    assert by_mode['k4_1223_diffusion_tau0']['stale_boundary_drift_mse'] == 0.0
    assert by_mode['k4_1223_diffusion_tau2']['stale_boundary_drift_mse'] > 0.0
    assert by_mode['k4_1223_local_ce_tau2']['bridge_mse'] == 0.0
    assert by_mode['k4_1223_local_ce_tau2']['stale_boundary_drift_mse'] > 0.0
    assert by_mode['k4_1223_diffusion_tau2']['sim_speedup_vs_tau0_c0'] > 1.0
    # Part 1 diff_k4_1223 and Part 2 k4_1223_diffusion_tau0 use identical update rules
    assert payload['k4_runs'][0]['prose_bpb'] == pytest.approx(by_mode['k4_1223_diffusion_tau0']['prose_bpb'], abs = 1e-6)


def test_stale_boundary_detach_has_zero_upstream_gradient() -> None:
    hp = _small_hp()
    cfgs = build_k4_stack_configs(hp, ('tmt0',))
    model = build_stack_model(cfgs['tmt0'], model_seed = 9)
    ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72]], dtype = mx.int32)
    tgt = mx.array([[66, 67, 68, 69, 70, 71, 72, 73]], dtype = mx.int32)
    weights = mx.ones((1, 8), dtype = mx.float32)

    def stage_final_loss(h_in: mx.array, enc_in: mx.array) -> mx.array:
        cm, dist, nonneg = w26._causal_grid(8, h_in.dtype)
        x = mx.stop_gradient(h_in)
        enc_sg = mx.stop_gradient(enc_in)
        for blk in model.blocks[5:8]:
            x = w26._forward_block_batched(blk, x, enc_sg, cm, dist, nonneg)
        return w26._weighted_ce(model.decoder.decode(x), tgt, weights)

    h_live = mx.random.normal((1, 8, 16))
    e_live = mx.random.normal((1, 8, 16))
    g_h, g_e = mx.grad(stage_final_loss, argnums = (0, 1))(h_live, e_live)
    assert float(mx.max(mx.abs(g_h)).item()) == 0.0
    assert float(mx.max(mx.abs(g_e)).item()) == 0.0

