from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

import tmt.runtime.d51_heavy_rear_k4_eager as w29
import tmt.runtime.d51_high_power_unequal_123 as w28
import tmt.runtime.d51_k_scaling_hnet as w26
import tmt.runtime.d51_local_ce_async_pipeline as pipeline
import tmt.runtime.d51_unequal_blocks_hnet as w27
import tmt.util.validation as validation
from tmt.model.hybrid import CausalSWABlock, build_stack_model
from tmt.runtime.d51_local_ce_async_pipeline import (
    ARCH_ORDER,
    DEFAULT_HELDOUT_LOCK,
    DEV_SEEDS,
    E2E_GAP_CONTRAST_PAIRS,
    HELDOUT_SEEDS,
    OBJECTIVE_CONTRAST_PAIRS,
    PARTITION_CONTRAST_PAIRS,
    PARTITIONS,
    PRIOR_HELDOUT_SEEDS,
    REGIME_ORDER,
    LocalCEAsyncHyperparams,
    _weighted_kl_distill,
    acquire_heldout_lock,
    build_stack_configs,
    parse_regime_name,
    run_benchmark,
    simulate_async_pipeline_schedule,
    simulated_async_pipeline_metrics,
    verify_seed_split,
)

SMALL = dict(
    base_dim = 16,
    hnet_base_dim = 16,
    swa_window = 24,
    swa_heads = 2,
    swa_head_dim = 4,
    max_param_spread = 0.50,
)


def _small_hp(**kw: Any) -> LocalCEAsyncHyperparams:
    return LocalCEAsyncHyperparams(**{**SMALL, **kw})


def test_iso_param_configs_and_zero_intra_arch_param_parity() -> None:
    assert ARCH_ORDER == ('tmt0', 'gdn', 'tmt0x7+swa')
    assert len(REGIME_ORDER) == 10
    assert len(OBJECTIVE_CONTRAST_PAIRS) == 9
    assert len(PARTITION_CONTRAST_PAIRS) == 9
    assert len(E2E_GAP_CONTRAST_PAIRS) == 9

    hp = LocalCEAsyncHyperparams()
    assert hp.swa_window == 24
    cfgs = build_stack_configs(hp, ARCH_ORDER)
    assert cfgs['tmt0x7+swa']['swa_window'] == 24
    assert cfgs['tmt0x7+swa']['block_stack'] == ('tmt0',) * 7 + ('swa',)

    arch_counts: dict[str, int] = {}
    for arch, cfg in cfgs.items():
        counts = {
            reg: w26._count_trainable_params(build_stack_model(cfg, model_seed = 7))
            for reg in REGIME_ORDER
        }
        assert len(set(counts.values())) == 1, f'{arch} intra-arch param diff: {counts}'
        arch_counts[arch] = next(iter(counts.values()))

    spread = (max(arch_counts.values()) - min(arch_counts.values())) / float(min(arch_counts.values()))
    assert spread <= hp.max_param_spread


def test_tmt0x7_swa_w24_exact_causality_and_window_bound() -> None:
    hp = LocalCEAsyncHyperparams()
    cfgs = build_stack_configs(hp, ('tmt0x7+swa',))
    model = build_stack_model(cfgs['tmt0x7+swa'], model_seed = 13)
    assert isinstance(model.blocks[-1], CausalSWABlock)
    assert model.blocks[-1].window_size == 24

    seq_len = 36
    base = [65 + (i % 26) for i in range(seq_len)]
    pert = list(base)
    pert[18] = 120
    a = w26.forward_k_staged_batched(model, mx.array([base], dtype = mx.int32), (1, 1, 2, 4), detach_boundaries = True)
    b = w26.forward_k_staged_batched(model, mx.array([pert], dtype = mx.int32), (1, 1, 2, 4), detach_boundaries = True)
    causal_err = float(mx.max(mx.abs(a['logits'][:, :18, :] - b['logits'][:, :18, :])).item())
    assert causal_err == 0.0

    # Also verify pure SWA block strictly masks tokens at distance >= W = 24
    swa_blk = model.blocks[-1]
    x_base = mx.random.normal((1, seq_len, int(cfgs['tmt0x7+swa']['dim'])))
    x_pert = mx.array(x_base)
    delta = mx.zeros_like(x_base)
    delta_np = mx.concatenate([mx.ones((1, 1, x_base.shape[-1])), mx.zeros((1, seq_len - 1, x_base.shape[-1]))], axis = 1)
    x_pert = x_base + 5.0 * delta_np
    cm, dist, nonneg = w26._causal_grid(seq_len, x_base.dtype)
    y_base = w26._forward_block_batched(swa_blk, x_base, x_base, cm, dist, nonneg)
    y_pert = w26._forward_block_batched(swa_blk, x_pert, x_pert, cm, dist, nonneg)
    # Position 0 is at distance >= 25 for positions >= 25 (k_prev uses pos 0 at pos 1, so dist <= 24 reaches pos 24/25)
    # Specifically for pos >= 26, neither pos 0 nor pos 1 is in window [pos - 23, pos]
    far_err = float(mx.max(mx.abs(y_base[:, 26:, :] - y_pert[:, 26:, :])).item())
    assert far_err == 0.0


def test_distill_zero_upstream_and_zero_teacher_gradients() -> None:
    hp = _small_hp()
    cfgs = build_stack_configs(hp, ('tmt0x7+swa',))
    model = build_stack_model(cfgs['tmt0x7+swa'], model_seed = 9)
    local_head = w26.LocalCEHead(int(cfgs['tmt0x7+swa']['dim']), vocab = 257)
    tgt = mx.array([[66, 67, 68, 69, 70, 71, 72, 73]], dtype = mx.int32)
    weights = mx.ones((1, 8), dtype = mx.float32)

    def stage_distill_loss(h_in: mx.array, enc_in: mx.array, teacher_logits: mx.array) -> mx.array:
        cm, dist, nonneg = w26._causal_grid(8, h_in.dtype)
        x = mx.stop_gradient(h_in)
        enc_sg = mx.stop_gradient(enc_in)
        for blk in model.blocks[1:3]:
            x = w26._forward_block_batched(blk, x, enc_sg, cm, dist, nonneg)
        s_logits = local_head(x)
        ce = w26._weighted_ce(s_logits, tgt, weights)
        kl = _weighted_kl_distill(s_logits, teacher_logits, weights, hp.distill_temp)
        return (1.0 - hp.distill_weight) * ce + hp.distill_weight * kl

    h_live = mx.random.normal((1, 8, int(cfgs['tmt0x7+swa']['dim'])))
    e_live = mx.random.normal((1, 8, int(cfgs['tmt0x7+swa']['dim'])))
    t_live = mx.random.normal((1, 8, 257))
    g_h, g_e, g_t = mx.grad(stage_distill_loss, argnums = (0, 1, 2))(h_live, e_live, t_live)
    assert float(mx.max(mx.abs(g_h)).item()) == 0.0
    assert float(mx.max(mx.abs(g_e)).item()) == 0.0
    assert float(mx.max(mx.abs(g_t)).item()) == 0.0


def test_async_pipeline_simulator_eliminates_all_sync_bubbles_at_tau1() -> None:
    for part in PARTITIONS.values():
        for obj in ('diffusion', 'local_ce', 'local_ce_boundary_distill'):
            m = simulated_async_pipeline_metrics(part, steps = 120, tau = 1, objective = obj)  # type: ignore[arg-type]
            assert m['sim_sync_bubble_c0'] == 0.0
            assert m['sim_sync_bubble_c4'] == 0.0
            assert m['sim_bubble_eliminated_c4'] == 1.0
            if obj in ('diffusion', 'local_ce_boundary_distill'):
                assert m['sim_speedup_vs_tau0_c4'] > 1.5
            s0 = simulate_async_pipeline_schedule(part, steps = 120, tau = 0, objective = obj, comm_lat = 4.0)  # type: ignore[arg-type]
            s1 = simulate_async_pipeline_schedule(part, steps = 120, tau = 1, objective = obj, comm_lat = 4.0)  # type: ignore[arg-type]
            assert s1['makespan'] <= s0['makespan']


def test_seed_cohort_freshness_and_exclusive_lock(tmp_path: Path) -> None:
    assert HELDOUT_SEEDS == (27801, 27812, 27823, 27834, 27845)
    assert len(HELDOUT_SEEDS) == 5
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(PRIOR_HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w26.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w27.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w28.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(w29.HELDOUT_SEEDS)
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(w29.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        verify_seed_split(HELDOUT_SEEDS[:-1], 'held_out')

    lock = tmp_path / 'held_out_d51_local_ce.lock'
    acquire_heldout_lock(lock)
    assert lock.exists() and json.loads(lock.read_text().strip())['pid'] > 0
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        acquire_heldout_lock(lock)
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        run_benchmark(mode = 'held_out', hp = _small_hp(), lock_path = lock)
    assert DEFAULT_HELDOUT_LOCK == Path('runs/held_out_w29_d51_local_ce_async_pipeline.lock')


def test_run_benchmark_rejects_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / 'result.json'
    original = b'{"keep": true}\n'
    out.write_bytes(original)

    def unexpected_work(*args: Any) -> None:
        pytest.fail('Benchmark work started with an existing output path')

    monkeypatch.setattr(pipeline, 'build_stack_configs', unexpected_work)
    with pytest.raises(FileExistsError, match = 'Output path already exists:'):
        run_benchmark(mode = 'dev', out_path = out)
    assert out.read_bytes() == original


def test_cli_rejects_existing_output(tmp_path: Path) -> None:
    out = tmp_path / 'result.json'
    original = b'{"keep": true}\n'
    out.write_bytes(original)
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, 'scripts/run_d51_local_ce_async_pipeline.py', '--mode', 'dev', '--out', str(out),
         '--seeds', '11', '--arches', 'tmt0', '--regimes', 'e2e_k1', '--updates', '1'],
        cwd = repo,
        capture_output = True,
        text = True,
    )
    assert result.returncode != 0
    assert f'FileExistsError: Output path already exists: {out}' in result.stderr
    assert out.read_bytes() == original


@pytest.mark.parametrize('late_collision', [False, True], ids = ['fresh-output', 'late-collision'])
def test_benchmark_output_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late_collision: bool) -> None:
    out = tmp_path / 'output' / 'result.json'
    original = b'{"first_writer": true}\n'
    if late_collision:
        summarize = pipeline.summarize_benchmark

        def summarize_with_collision(*args: Any) -> dict[str, Any]:
            summary = summarize(*args)
            out.parent.mkdir()
            out.write_bytes(original)
            return summary

        monkeypatch.setattr(pipeline, 'summarize_benchmark', summarize_with_collision)

    options = dict(
        mode = 'dev',
        seeds = (11,),
        hp = _small_hp(updates = 1, batch_mult = 1, eval_assoc_count = 2, eval_multihop_count = 2, eval_prose_docs = 1),
        out_path = out,
        arches = ('tmt0',),
        regimes = ('e2e_k1',),
    )
    if late_collision:
        with pytest.raises(FileExistsError):
            run_benchmark(**options)
        assert out.read_bytes() == original
    else:
        payload = run_benchmark(**options)
        raw = out.read_bytes()
        assert raw.endswith(b'\n')
        assert json.loads(raw.decode('utf-8')) == payload


def test_regime_parsing_and_smoke_benchmark_on_tmt0x7_swa() -> None:
    assert parse_regime_name('e2e_k1') == ('e2e', (8,), 0)
    assert parse_regime_name('diff_k4_1124_tau1') == ('diffusion', (1, 1, 2, 4), 1)
    assert parse_regime_name('ce_k4_1223_tau1') == ('local_ce', (1, 2, 2, 3), 1)
    assert parse_regime_name('distill_k4_2222_tau1') == ('local_ce_boundary_distill', (2, 2, 2, 2), 1)
    with pytest.raises(validation.ValidationError):
        parse_regime_name('bogus_k4_1223_tau1')

    hp = _small_hp(updates = 4, batch_mult = 1, eval_assoc_count = 2, eval_multihop_count = 2, eval_prose_docs = 1)
    payload = run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        arches = ('tmt0x7+swa',),
        regimes = ('e2e_k1', 'diff_k4_1223_tau1', 'ce_k4_1223_tau1', 'distill_k4_1223_tau1'),
    )
    by_reg = {r['regime']: r for r in payload['runs'] if r['seed'] == 11}
    assert by_reg['e2e_k1']['stale_boundary_drift_mse'] == 0.0
    assert by_reg['diff_k4_1223_tau1']['stale_boundary_drift_mse'] > 0.0
    assert by_reg['ce_k4_1223_tau1']['stale_boundary_drift_mse'] > 0.0
    assert by_reg['distill_k4_1223_tau1']['stale_boundary_drift_mse'] > 0.0
    assert by_reg['ce_k4_1223_tau1']['distill_kl_loss'] == 0.0
    assert by_reg['distill_k4_1223_tau1']['distill_kl_loss'] > 0.0
    # local_ce and local_ce_boundary_distill share identical (B, T, D) hidden stage memory, strictly below diffusion
    assert by_reg['distill_k4_1223_tau1']['stage_mem_peak_bytes'] == by_reg['ce_k4_1223_tau1']['stage_mem_peak_bytes']
    assert by_reg['distill_k4_1223_tau1']['stage_mem_peak_bytes'] < by_reg['diff_k4_1223_tau1']['stage_mem_peak_bytes']
    assert by_reg['distill_k4_1223_tau1']['teacher_logit_payload_bytes'] > 0
    assert by_reg['ce_k4_1223_tau1']['teacher_logit_payload_bytes'] == 0
    assert by_reg['distill_k4_1223_tau1']['sim_bubble_eliminated_c4'] == 1.0
