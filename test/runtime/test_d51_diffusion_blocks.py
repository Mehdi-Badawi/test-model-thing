from __future__ import annotations

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.runtime.d51_diffusion_blocks import (
    D51_ARCH_ORDER,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    D51Hyperparams,
    DiffusionBridgeHead,
    _diffusion_bridge_loss,
    _weighted_ce,
    acquire_heldout_lock,
    build_d51_stack_configs,
    dequantize_int8_delta,
    forward_staged_batched,
    int8_delta_comm_bytes,
    quantize_int8_delta,
    verify_d51_seed_split,
)
from tmt.runtime.i48_benchmark import forward_batched_logits
from tmt.util.validation import ValidationError


def test_d51_parameter_parity_within_3_percent():
    hp = D51Hyperparams()
    configs = build_d51_stack_configs(hp)
    assert tuple(configs.keys()) == D51_ARCH_ORDER

    counts = {arch: build_stack_model(cfg, model_seed = 11).count() for arch, cfg in configs.items()}
    min_p, max_p = min(counts.values()), max(counts.values())
    spread = (max_p - min_p) / float(min_p)
    assert spread <= 0.03, f'spread {spread:.4f} > 0.03: {counts}'


@pytest.mark.parametrize('arch', D51_ARCH_ORDER)
def test_d51_exact_zero_causal_invariance(arch):
    hp = D51Hyperparams(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.08)
    configs = build_d51_stack_configs(hp)
    model = build_stack_model(configs[arch], model_seed = 17)

    seq_a = [ord(c) for c in 'ka=1;kb=2;kc=3;kd=4;calm;?kb=2']
    cutoff = 14
    seq_b = seq_a[:cutoff + 1] + [ord('X') for _ in seq_a[cutoff + 1:]]

    # Step-by-step causal invariance
    model.reset()
    logits_step_a = []
    for tok in seq_a[:cutoff + 1]:
        _, (lg, _) = model.step(mx.array(tok), frozen = True)
        logits_step_a.append(lg)

    model.reset()
    logits_step_b = []
    for tok in seq_b[:cutoff + 1]:
        _, (lg, _) = model.step(mx.array(tok), frozen = True)
        logits_step_b.append(lg)

    step_diff = float(mx.max(mx.abs(mx.stack(logits_step_a) - mx.stack(logits_step_b))).item())
    assert step_diff == 0.0

    # Staged batched causal invariance
    out_a = forward_staged_batched(model, mx.array([seq_a], dtype = mx.int32), split_idx = 2, detach_stage1 = False)
    out_b = forward_staged_batched(model, mx.array([seq_b], dtype = mx.int32), split_idx = 2, detach_stage1 = False)
    batched_diff = float(mx.max(mx.abs(out_a['logits'][0, :cutoff + 1] - out_b['logits'][0, :cutoff + 1])).item())
    assert batched_diff == 0.0

    # Staged batched equivalence with i48.forward_batched_logits
    ref_logits = forward_batched_logits(model, mx.array([seq_a], dtype = mx.int32))
    eq_diff = float(mx.max(mx.abs(out_a['logits'] - ref_logits)).item())
    assert eq_diff < 1e-5


@pytest.mark.parametrize('arch', D51_ARCH_ORDER)
def test_d51_zero_cross_stage_gradient_in_decoupled_regimes(arch):
    hp = D51Hyperparams(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.08)
    configs = build_d51_stack_configs(hp)
    model = build_stack_model(configs[arch], model_seed = 23)
    dim = int(configs[arch]['dim'])
    bridge2 = DiffusionBridgeHead(dim)

    tokens = mx.array([[ord(c) for c in 'a1;b2;c3;d4;?b2']], dtype = mx.int32)
    in_ids = tokens[:, :-1]
    tgt_ids = tokens[:, 1:]
    weights = mx.ones(tgt_ids.shape, dtype = mx.float32)
    tau = mx.array([0.4], dtype = mx.float32)
    eps = mx.ones((1, int(in_ids.shape[1]), dim), dtype = mx.float32) * 0.1

    params = model.trainable_parameters()
    stage1_only = {'encoder': params['encoder'], 'blocks': params['blocks'][:2]}
    stage2_only = {'blocks': params['blocks'][2:], 'decoder': params['decoder']}

    def stage2_loss_wrt_stage1(s1):
        model.update({'encoder': s1['encoder'], 'blocks': list(s1['blocks']) + list(stage2_only['blocks']), 'decoder': stage2_only['decoder']})
        out = forward_staged_batched(model, in_ids, split_idx = 2, detach_stage1 = True)
        tgt_emb = mx.stop_gradient(model.encoder.embed(tgt_ids))
        l_ce2 = _weighted_ce(out['logits'], tgt_ids, weights)
        l_br2 = _diffusion_bridge_loss(bridge2, out['h2'], tgt_emb, weights, tau, eps)
        return l_ce2 + l_br2

    grads_on_s1 = mx.grad(stage2_loss_wrt_stage1)(stage1_only)
    max_cross_grad = max(float(mx.max(mx.abs(arr)).item()) for _, arr in util.tree_flatten(grads_on_s1))
    assert max_cross_grad == 0.0


def test_d51_int8_quantization_and_comm_bytes():
    delta = mx.array([[0.0, 0.5, -1.27], [0.25, -0.1, 1.27]], dtype = mx.float32)
    q, scale = quantize_int8_delta(delta)
    assert q.dtype == mx.int8
    assert scale.dtype == mx.float32
    recon = dequantize_int8_delta(q, scale)
    max_err = float(mx.max(mx.abs(delta - recon)).item())
    assert max_err <= float(scale.item()) * 0.55

    tree = {'a': mx.zeros((4, 5)), 'b': mx.zeros((3,))}
    comm_bytes, n_tensors = int8_delta_comm_bytes(tree)
    assert n_tensors == 2
    assert comm_bytes == (20 + 3) + 2 * 4


def test_d51_seed_guards_and_excl_lock(tmp_path):
    assert verify_d51_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_d51_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS

    with pytest.raises(ValidationError, match = 'forbidden in dev mode'):
        verify_d51_seed_split((11, 26101), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_d51_seed_split((26101, 26112), 'held_out')

    lock_file = tmp_path / 'held_out_w26_d51.lock'
    acquire_heldout_lock(lock_file)
    assert lock_file.exists()
    with pytest.raises(ValidationError, match = 'single-attempt held-out lock'):
        acquire_heldout_lock(lock_file)
