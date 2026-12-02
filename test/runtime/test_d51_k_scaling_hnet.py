from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils as util
import pytest

import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.runtime.d51_k_scaling_hnet import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    HNET_MODE_ORDER,
    K_ARCH_ORDER,
    K_PARTITIONS,
    K_REGIME_ORDER,
    CausalStridedDownsample,
    CausalStridedUpsample,
    DiffusionBridgeHead,
    HNetModel,
    KScalingHNetHyperparams,
    _count_trainable_params,
    _diffusion_bridge_loss_and_mse,
    acquire_heldout_lock,
    build_hnet_configs,
    build_k_scaling_stack_configs,
    estimate_hnet_params,
    forward_k_staged_batched,
    run_benchmark,
    validate_symmetric_stage_io,
    verify_seed_split,
)


def _max_abs_tree(tree: Any) -> float:
    flat = util.tree_flatten(tree)
    if not flat:
        return 0.0
    return max(float(mx.max(mx.abs(arr)).item()) for _, arr in flat)


def test_k_scaling_and_hnet_parameter_parity() -> None:
    hp = KScalingHNetHyperparams()
    k_cfgs = build_k_scaling_stack_configs(hp)

    arch_counts: dict[str, int] = {}
    for arch in K_ARCH_ORDER:
        m = build_stack_model(k_cfgs[arch], model_seed = 7)
        cnt = _count_trainable_params(m)
        arch_counts[arch] = cnt
        # Iso-parameter across all K partition counts (exact 0.0% difference)
        for regime in K_REGIME_ORDER:
            assert sum(K_PARTITIONS[regime]) == len(m.blocks) == 6
            m_k = build_stack_model(k_cfgs[arch], model_seed = 7)
            assert _count_trainable_params(m_k) == cnt

    min_k, max_k = min(arch_counts.values()), max(arch_counts.values())
    assert (max_k - min_k) / float(min_k) <= hp.max_param_spread

    # Part 2 H-Net parameter parity (<= 3% spread) and exact analytic count
    hnet_cfgs = build_hnet_configs(hp)
    hnet_counts: dict[str, int] = {}
    for mode in HNET_MODE_ORDER:
        dim = int(hnet_cfgs[mode]['dim'])
        hm = HNetModel(mode, dim, hp = hp, vocab = 257)  # type: ignore[arg-type]
        actual = _count_trainable_params(hm)
        analytic = estimate_hnet_params(mode, dim, hp, vocab = 257)  # type: ignore[arg-type]
        assert actual == analytic
        hnet_counts[mode] = actual

    min_h, max_h = min(hnet_counts.values()), max(hnet_counts.values())
    assert (max_h - min_h) / float(min_h) <= hp.max_param_spread


def test_k_scaling_exact_causality_and_step_equivalence() -> None:
    hp = KScalingHNetHyperparams(base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.15)
    k_cfgs = build_k_scaling_stack_configs(hp)

    seq_a = [65, 66, 67, 68, 69, 70, 71, 72]
    seq_b = [65, 66, 67, 68, 90, 91, 92, 93]  # diverges at index 4
    in_a = mx.array([seq_a], dtype = mx.int32)
    in_b = mx.array([seq_b], dtype = mx.int32)

    for arch in K_ARCH_ORDER:
        model = build_stack_model(k_cfgs[arch], model_seed = 13)
        # Step-by-step reference
        model.reset()
        step_logits = []
        for tok in seq_a:
            _, (tok_logits, _) = model.step(mx.array(tok), frozen = True)
            step_logits.append(tok_logits)
        ref_logits = mx.stack(step_logits, axis = 0)[None, :, :]

        for regime in ('e2e_k1', 'diff_k2', 'diff_k3', 'diff_k4', 'diff_k6'):
            part = K_PARTITIONS[regime]
            out_a = forward_k_staged_batched(model, in_a, part, detach_boundaries = True)['logits']
            out_b = forward_k_staged_batched(model, in_b, part, detach_boundaries = True)['logits']

            # Exact 0.0 causal invariance on prefix [0..3]
            prefix_diff = float(mx.max(mx.abs(out_a[:, :4, :] - out_b[:, :4, :])).item())
            assert prefix_diff == 0.0, f'{arch}/{regime} leaked future tokens: {prefix_diff}'

            # Batched staged forward matches step-by-step Model.step
            step_diff = float(mx.max(mx.abs(out_a - ref_logits)).item())
            assert step_diff < 1e-4, f'{arch}/{regime} diverged from step-by-step: {step_diff}'


@pytest.mark.parametrize('regime', ('diff_k2', 'diff_k3', 'diff_k4', 'diff_k6'))
def test_zero_inter_stage_gradient_flow_all_k(regime: str) -> None:
    hp = KScalingHNetHyperparams(base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.15)
    cfg = build_k_scaling_stack_configs(hp)['tmt0x5+swa']
    model = build_stack_model(cfg, model_seed = 17)
    partition = K_PARTITIONS[regime]

    in_ids = mx.array([[65, 66, 67, 68, 69, 70]], dtype = mx.int32)
    params = model.trainable_parameters()

    # For every stage s >= 1, differentiating stage s's output w.r.t. the ENTIRE model
    # must produce exact 0.0 gradient on encoder and all earlier blocks (< start_s).
    cur = 0
    for s, size in enumerate(partition):
        start, end = cur, cur + size
        cur = end
        if s == 0:
            continue

        def stage_obj(p_all: Any, _s: int = s) -> mx.array:
            model.update(p_all)
            out = forward_k_staged_batched(model, in_ids, partition, detach_boundaries = True)
            return mx.sum(out['stage_outputs'][_s] ** 2)

        grads = mx.grad(stage_obj)(params)
        assert _max_abs_tree(grads['encoder']) == 0.0
        for earlier_idx in range(start):
            assert _max_abs_tree(grads['blocks'][earlier_idx]) == 0.0
        # Current stage blocks must have non-zero gradient
        cur_grad = max(_max_abs_tree(grads['blocks'][i]) for i in range(start, end))
        assert cur_grad > 0.0


def test_hnet_exact_causality_even_and_odd_positions() -> None:
    hp = KScalingHNetHyperparams(hnet_base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.15)
    hnet_cfgs = build_hnet_configs(hp)

    # Test perturbations at BOTH an odd position (idx=5) and an even position (idx=6)
    base_seq = [65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75]
    pert_odd = [65, 66, 67, 68, 69, 99, 71, 72, 73, 74, 75]   # diverges at idx 5 (odd)
    pert_even = [65, 66, 67, 68, 69, 70, 99, 72, 73, 74, 75]  # diverges at idx 6 (even)

    in_base = mx.array([base_seq], dtype = mx.int32)
    in_odd = mx.array([pert_odd], dtype = mx.int32)
    in_even = mx.array([pert_even], dtype = mx.int32)

    for mode in HNET_MODE_ORDER:
        mx.random.seed(23)
        model = HNetModel(mode, int(hnet_cfgs[mode]['dim']), hp = hp, vocab = 257)  # type: ignore[arg-type]
        out_base = model.forward_logits(in_base)
        out_odd = model.forward_logits(in_odd)
        out_even = model.forward_logits(in_even)

        # Prefix [:5] must be exact 0.0 when token 5 changes (critical even-index 4 check!)
        diff_odd = float(mx.max(mx.abs(out_base[:, :5, :] - out_odd[:, :5, :])).item())
        assert diff_odd == 0.0, f'{mode} leaked odd token 5 into prefix [:5]: {diff_odd}'

        # Prefix [:6] must be exact 0.0 when token 6 changes
        diff_even = float(mx.max(mx.abs(out_base[:, :6, :] - out_even[:, :6, :])).item())
        assert diff_even == 0.0, f'{mode} leaked even token 6 into prefix [:6]: {diff_even}'


def test_naive_asymmetric_stage_breaks_symmetric_diffusion_io_and_workarounds_pass() -> None:
    mx.random.seed(31)
    dim = 16
    bsz, seq_len = 2, 12
    x_full = mx.random.normal((bsz, seq_len, dim))
    down = CausalStridedDownsample(dim)
    x_half = down(x_full)
    assert x_half.shape == (bsz, seq_len // 2, dim)

    bridge = DiffusionBridgeHead(dim)
    tau = mx.array([0.3, 0.7], dtype = mx.float32)
    eps_full = mx.random.normal((bsz, seq_len, dim))
    weights_full = mx.ones((bsz, seq_len), dtype = mx.float32)

    # Naive raw shape-mismatched internal stage (B, T, D) vs (B, T/2, D) MUST fail symmetric I/O
    with pytest.raises(validation.ValidationError, match = 'asymmetric stage I/O mismatch'):
        validate_symmetric_stage_io(x_full, x_half, eps_full)

    with pytest.raises(validation.ValidationError, match = 'asymmetric stage I/O mismatch'):
        _diffusion_bridge_loss_and_mse(bridge, x_full, x_half, weights_full, tau, eps_full)

    # Symmetric noise shape mismatch against compressed target also fails
    with pytest.raises(validation.ValidationError, match = 'symmetric noise shape mismatch'):
        validate_symmetric_stage_io(x_half, x_half, eps_full)

    # Workaround 1 (Symmetric-Boundary Envelope Adapter): all stages emit (B, T, D)
    hp = KScalingHNetHyperparams(hnet_base_dim = 16, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.15)
    in_ids = mx.array([[65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76]], dtype = mx.int32)
    env_model = HNetModel('hnet_env_adapter_k3', 16, hp = hp, vocab = 257)
    env_out = env_model.forward_stages(in_ids, detach_boundaries = True)
    assert len(env_out['stage_outputs']) == 3
    for h in env_out['stage_outputs']:
        assert h.shape == (1, 12, 16)
    validate_symmetric_stage_io(env_out['stage_outputs'][0], env_out['stage_outputs'][1])

    # Workaround 2 (Latent-Space Diffusion Bridge): all stages emit (B, T/2, D)
    lat_model = HNetModel('hnet_latent_bridge_k3', 16, hp = hp, vocab = 257)
    lat_out = lat_model.forward_stages(in_ids, detach_boundaries = True)
    assert len(lat_out['stage_outputs']) == 3
    for h in lat_out['stage_outputs']:
        assert h.shape == (1, 6, 16)
    validate_symmetric_stage_io(lat_out['stage_outputs'][0], lat_out['stage_outputs'][1])

    # Verify exact 0.0 inter-stage gradient flow on both decoupled H-Net workarounds
    for model in (env_model, lat_model):
        p_all = model.trainable_parameters()

        def stage2_obj(p: Any, _m: HNetModel = model) -> mx.array:
            _m.update(p)
            out = _m.forward_stages(in_ids, detach_boundaries = True)
            return mx.sum(out['stage_outputs'][2] ** 2)

        grads = mx.grad(stage2_obj)(p_all)
        assert _max_abs_tree(grads['embed']) == 0.0
        assert _max_abs_tree(grads['byte_enc']) == 0.0
        for idx in range(4):
            assert _max_abs_tree(grads['core_blocks'][idx]) == 0.0
        assert max(_max_abs_tree(grads['core_blocks'][4]), _max_abs_tree(grads['core_blocks'][5])) > 0.0


def test_seed_guard_and_exclusive_lock(tmp_path: Path) -> None:
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS

    with pytest.raises(validation.ValidationError):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')

    with pytest.raises(validation.ValidationError):
        verify_seed_split(DEV_SEEDS, 'held_out')

    with pytest.raises(validation.ValidationError):
        verify_seed_split(HELDOUT_SEEDS[:-1], 'held_out')

    lock_file = tmp_path / 'held_out_w26_d51_k_hnet.lock'
    acquire_heldout_lock(lock_file)
    assert lock_file.exists()
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        acquire_heldout_lock(lock_file)


def test_tiny_end_to_end_smoke(tmp_path: Path) -> None:
    hp = KScalingHNetHyperparams(
        base_dim = 16,
        hnet_base_dim = 16,
        swa_window = 12,
        swa_heads = 2,
        swa_head_dim = 4,
        max_param_spread = 0.15,
        updates = 2,
        batch_mult = 1,
        eval_assoc_count = 4,
        eval_multihop_count = 4,
        eval_prose_docs = 2,
    )
    out_file = tmp_path / 'smoke.json'
    payload = run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        out_path = out_file,
        workers = 1,
        arches = ('tmt0x5+swa',),
        regimes = ('e2e_k1', 'diff_k3', 'local_ce_k3'),
        hnet_modes = HNET_MODE_ORDER,
    )
    assert out_file.exists()
    assert len(payload['k_runs']) == 6
    assert len(payload['hnet_runs']) == 6
    assert 'tmt0x5+swa' in payload['summary']['k_scaling_holm']
    assert 'prose_bpb' in payload['summary']['hnet_holm']
