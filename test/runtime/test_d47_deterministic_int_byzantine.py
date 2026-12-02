from __future__ import annotations

import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model
from tmt.runtime.d47_deterministic_int_byzantine import (
    DEV_SEEDS,
    HELDOUT_SEEDS,
    Calibration,
    D47Hyperparams,
    SpaceThresholds,
    acquire_heldout_lock,
    aggregate_outer,
    apply_attack,
    build_d47_stack_configs,
    coupled_commit,
    coupled_proof_accepts,
    dequantize_array,
    decoupled_proof_accepts,
    directional_poison,
    execution_receipt,
    flatten_sorted,
    hash_u32,
    hash_u32_py,
    payload_bytes,
    peer_is_outlier,
    quantize_array,
    select_replica_tol,
    select_space,
    verify_d47_seed_split,
    vector_scores,
)
from tmt.util.validation import ValidationError


def _wide_calibration() -> Calibration:
    wide = SpaceThresholds(tol_rel = 1e6, cos_min = -1.0, norm_lo = 0.0, norm_hi = 1e6)
    return Calibration(
        max_abs = {'tmt0': {}, 'gdn': {}},
        fp32 = wide,
        int16 = wide,
        int8 = wide,
        replica_tol_int16 = 1e6,
        replica_tol_int8 = 1e6,
        allow_missing_scales = True,
        source = 'test',
    )


def _tight_calibration() -> Calibration:
    """Thresholds from a tight honest cluster, as the preregistered rule would emit."""

    rels = [0.001, 0.002, 0.0015]
    cosines = [0.999, 0.998, 0.997]
    norms = [0.99, 1.01, 1.0]
    space = select_space(rels, cosines, norms)
    replica = select_replica_tol([0.001, 0.002])
    return Calibration(
        max_abs = {'tmt0': {'w': 1.0}, 'gdn': {'w': 1.0}},
        fp32 = space,
        int16 = space,
        int8 = space,
        replica_tol_int16 = replica,
        replica_tol_int8 = replica,
        allow_missing_scales = True,
        source = 'test',
    )


def test_d47_parameter_parity_within_3_percent():
    configs = build_d47_stack_configs(D47Hyperparams())
    counts = {arch: build_stack_model(cfg, model_seed = 11).count() for arch, cfg in configs.items()}
    assert set(counts) == {'tmt0', 'gdn'}
    spread = (max(counts.values()) - min(counts.values())) / float(min(counts.values()))
    assert spread <= 0.03, counts


@pytest.mark.parametrize('arch', ('tmt0', 'gdn'))
def test_d47_exact_zero_causality(arch):
    hp = D47Hyperparams(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4, max_param_spread = 0.2)
    model = build_stack_model(build_d47_stack_configs(hp)[arch], model_seed = 17)
    seq_a = [ord(c) for c in 'ka=1;kb=2;kc=3;kd=4;calm;?kb=2']
    cutoff = 14
    seq_b = seq_a[:cutoff + 1] + [ord('X') for _ in seq_a[cutoff + 1:]]

    def stepped(seq: list[int]) -> mx.array:
        model.reset()
        logits = []
        for tok in seq[:cutoff + 1]:
            _, (lg, _) = model.step(mx.array(tok), frozen = True)
            logits.append(lg)
        return mx.stack(logits)

    diff = float(mx.max(mx.abs(stepped(seq_a) - stepped(seq_b))).item())
    assert diff == 0.0


def test_index_prng_matches_python_and_is_order_invariant():
    key = 0x1234ABCD
    hashed = hash_u32(64, key)
    mx.eval(hashed)
    got = [int(v) for v in hashed.tolist()]
    expect = [hash_u32_py(i, key) for i in range(64)]
    assert got == expect

    scale = 0.25
    values = mx.array([0.125, -0.125, 0.375, 1.0, -0.5, 0.0], dtype = mx.float32)
    full, _sat = quantize_array(values, scale, 127, key)
    mx.eval(full)
    sequential = []
    for index in range(int(values.shape[0])):
        one, _sat = quantize_array(values[index:index + 1], scale, 127, key, index_offset = index)
        mx.eval(one)
        sequential.append(int(one.item()))
    order = [4, 1, 5, 0, 3, 2]
    shuffled = [None] * len(order)
    for index in order:
        one, _sat = quantize_array(values[index:index + 1], scale, 127, key, index_offset = index)
        mx.eval(one)
        shuffled[index] = int(one.item())
    assert shuffled == sequential == [int(v) for v in full.tolist()]


def test_counter_prng_changes_with_loop_order_while_index_prng_does_not():
    scale = 1.0
    values = [0.5, 1.5, -0.5, 2.5]

    def bad(order: list[int]) -> list[int]:
        acc = [0] * len(values)
        counter = 0
        for index in order:
            scaled = values[index] / scale
            floor = math.floor(scaled)
            frac = scaled - floor
            if abs(frac - 0.5) <= 1e-6:
                choice = floor + (counter & 1)
            else:
                choice = int(round(scaled))
            acc[index] = int(choice)
            counter += 1
        return acc

    forward = list(range(4))
    backward = [3, 2, 1, 0]
    assert bad(forward) != bad(backward)

    tensor = mx.array(values, dtype = mx.float32)
    key = 99
    left, _sat = quantize_array(tensor, scale, 127, key)
    rebuilt = [0] * 4
    for index in backward:
        one, _sat = quantize_array(tensor[index:index + 1], scale, 127, key, index_offset = index)
        rebuilt[index] = int(one.item())
    mx.eval(left)
    assert rebuilt == [int(v) for v in left.tolist()]


def test_integer_round_trip_stays_within_half_scale():
    scale = 0.02
    values = mx.array([-1.2, -0.01, 0.0, 0.125, 0.5, 1.27], dtype = mx.float32)
    quantized, saturated = quantize_array(values, scale, 127, key = 7)
    assert saturated == 0
    recon = dequantize_array(quantized, scale)
    err = float(mx.max(mx.abs(values - recon)).item())
    assert err <= scale * 0.5 + 1e-5


def test_selection_rule_zero_false_rejects_and_ignores_attack_tightening():
    rels = [0.01, 0.02, 0.015, 0.018]
    cosines = [0.99, 0.97, 0.98, 0.96]
    norms = [0.95, 1.05, 1.0, 1.02]
    space = select_space(rels, cosines, norms)
    for rel, cosine, norm in zip(rels, cosines, norms):
        assert peer_is_outlier(rel, cosine, norm, space) is False
    assert peer_is_outlier(2.0, -1.0, 1.0, space) is True
    assert peer_is_outlier(0.2, 0.98, 1.02, space) is True

    wide_honest_rel = [1.05, 1.20, 0.90]
    wide = select_space(wide_honest_rel, [0.2, 0.4, 0.3], [0.8, 1.2, 1.0])
    assert wide.tol_rel >= max(wide_honest_rel) * 1.25 - 1e-9
    assert peer_is_outlier(0.2, 0.35, 1.02, wide) is False


def test_decoupled_proof_accepts_poison_and_coupled_commitment_rejects_it():
    honest = {'w': mx.array([0.2, -0.1, 0.05], dtype = mx.float32)}
    poisoned = apply_attack(honest, 'sign_flip', key = 3)
    scale = 0.01
    honest_q, _sat = quantize_array(honest['w'], scale, 127, key = 3)
    poison_q, _sat = quantize_array(poisoned['w'], scale, 127, key = 3)
    honest_payload = bytes(memoryview(mx.reshape(honest_q, (-1,))))
    poison_payload = bytes(memoryview(mx.reshape(poison_q, (-1,))))
    assert honest_payload != poison_payload

    decoupled_receipt = execution_receipt('tmt0', 'decoupled_proof_attack', 11, 4, 3)
    assert decoupled_proof_accepts(
        decoupled_receipt, 'tmt0', 'decoupled_proof_attack', 11, 4, 3,
    ) is True

    coupled_receipt = execution_receipt('tmt0', 'coupled_commit_byzantine_screen', 11, 4, 3)
    honest_commit = coupled_commit(coupled_receipt, honest_payload)
    assert coupled_proof_accepts(
        honest_commit, poison_payload, 'tmt0', 'coupled_commit_byzantine_screen', 11, 4, 3,
    ) is False
    rebound = coupled_commit(coupled_receipt, poison_payload)
    assert coupled_proof_accepts(
        rebound, poison_payload, 'tmt0', 'coupled_commit_byzantine_screen', 11, 4, 3,
    ) is True


def test_aggregate_coupled_blocks_unbound_poison_and_det_screen_flags_sign_flip():
    base = {'w': mx.arange(8, dtype = mx.float32) * mx.array(0.05, dtype = mx.float32) + mx.array(0.2, dtype = mx.float32)}
    clean = [base, base, base, base]
    cal = _tight_calibration()
    cal.max_abs['tmt0']['w'] = 1.0

    coupled = aggregate_outer(
        clean,
        regime = 'coupled_commit_byzantine_screen',
        arch = 'tmt0',
        calibration = cal,
        attack = 'sign_flip',
        jitter = 0.0,
        seed = 11,
        step = 2,
        attacker = 3,
    )
    assert coupled['attacker_excluded'] is True
    assert coupled['attacker_commitment_rejected'] is True
    assert coupled['honest_flags'] == [False, False, False, False]

    decoupled = aggregate_outer(
        clean,
        regime = 'decoupled_proof_attack',
        arch = 'tmt0',
        calibration = cal,
        attack = 'sign_flip',
        jitter = 0.0,
        seed = 11,
        step = 2,
        attacker = 3,
    )
    assert decoupled['attacker_excluded'] is False

    screened = aggregate_outer(
        clean,
        regime = 'det_int16_index_prng',
        arch = 'tmt0',
        calibration = cal,
        attack = 'sign_flip',
        jitter = 1e-3,
        seed = 11,
        step = 2,
        attacker = 3,
    )
    assert screened['attacker_excluded'] is True
    assert screened['honest_flags'] == [False, False, False, False]
    assert screened['replica']['int16_false_rejection'] == 0.0

    benign = aggregate_outer(
        clean,
        regime = 'det_int8_index_prng',
        arch = 'tmt0',
        calibration = cal,
        attack = None,
        jitter = 1e-3,
        seed = 11,
        step = 2,
        attacker = 3,
    )
    assert benign['honest_flags'] == [False, False, False, False]
    assert benign['replica']['int8_false_rejection'] == 0.0


def test_directional_poison_is_orthogonal_and_scale_10_is_large():
    tree = {'w': mx.array([1.0, 0.0, -0.5, 0.25], dtype = mx.float32)}
    poisoned = directional_poison(tree, 0.2, key = 5)
    base = flatten_sorted(tree)
    pert = flatten_sorted(poisoned)
    delta = pert - base
    rel = float(mx.sqrt(mx.sum(delta * delta)).item()) / float(mx.sqrt(mx.sum(base * base)).item())
    dot = float(mx.sum(delta * base).item())
    assert abs(rel - 0.2) < 1e-4
    assert abs(dot) < 1e-4
    flipped = flatten_sorted(apply_attack(tree, 'scale10', key = 1))
    ratio = float(mx.sqrt(mx.sum(flipped * flipped)).item()) / float(mx.sqrt(mx.sum(base * base)).item())
    assert abs(ratio - 10.0) < 1e-4


def test_communication_bytes_shrink_from_fp32_to_int8():
    fp32 = payload_bytes('fp32_plain_mean', 1000, 4)
    decoupled = payload_bytes('decoupled_proof_attack', 1000, 4)
    int16 = payload_bytes('det_int16_index_prng', 1000, 4)
    int8 = payload_bytes('det_int8_index_prng', 1000, 4)
    coupled = payload_bytes('coupled_commit_byzantine_screen', 1000, 4)
    assert fp32 < decoupled
    assert int8 < int16 < fp32
    assert coupled < fp32
    assert coupled == int8 + 32


def test_seed_guards_are_disjoint_and_lock_is_exclusive(tmp_path):
    assert verify_d47_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_d47_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS)
    assert HELDOUT_SEEDS == (26801, 26812, 26823, 26834, 26845)

    with pytest.raises(ValidationError, match = 'forbidden in dev mode'):
        verify_d47_seed_split((11, 26801), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_d47_seed_split((26801, 26812), 'held_out')

    lock = tmp_path / 'held_out_w27_d47_det_byz.lock'
    acquire_heldout_lock(lock)
    assert lock.exists()
    with pytest.raises(ValidationError, match = 'single-attempt held-out lock'):
        acquire_heldout_lock(lock)


def test_vector_scores_of_identical_replicas_are_clean():
    center = mx.array([1.0, -2.0, 0.5], dtype = mx.float32)
    rel, cosine, norm_ratio = vector_scores(center, center)
    assert rel == 0.0
    assert abs(cosine - 1.0) < 1e-6
    assert abs(norm_ratio - 1.0) < 1e-6
    util.tree_flatten({'w': center})
