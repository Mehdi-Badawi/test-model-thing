from __future__ import annotations

import mlx.core as mx
import pytest

from tmt.model.hybrid import build_matched_stack_configs, build_stack_model
from tmt.runtime.hybrid_swa_cl import (
    CL_ARCHS,
    CL_STRATEGIES,
    HELD_OUT_SEEDS_W26,
    MAX_AUX_BYTES,
    W26CLHyperparams,
    acquire_held_out_marker,
    build_topk_prose_anchor,
    build_w26_seed_datasets,
    decode_replay_record,
    dequantize_model_int4,
    encode_replay_record,
    pack_replay_buffer,
    quantize_model_int4,
    run_arch_cl_suite,
    validate_byte_budget,
    verify_w26_seed_split,
)
from tmt.runtime.i48_benchmark import DEV_SEEDS, forward_sequence_logits
from tmt.util.validation import ValidationError


def test_w26_parameter_parity_within_3_percent():
    hp = W26CLHyperparams()
    configs = build_matched_stack_configs(
        base_dim=hp.base_dim,
        spread=hp.spread,
        swa_window=hp.swa_window,
        swa_heads=hp.swa_heads,
        swa_head_dim=hp.swa_head_dim,
        max_spread=hp.max_param_spread,
    )
    counts = {arch: build_stack_model(configs[arch], model_seed=11).count() for arch in CL_ARCHS}
    min_p, max_p = min(counts.values()), max(counts.values())
    spread = (max_p - min_p) / float(min_p)
    assert spread <= 0.03, f'parameter spread {spread:.4f} > 0.03: {counts}'


def test_w26_strict_future_token_causality_tmt0x3_swa():
    configs = build_matched_stack_configs(base_dim=24, swa_window=12, swa_heads=2, swa_head_dim=4)
    model = build_stack_model(configs['tmt0x3+swa'], model_seed=17)

    seq_a = [ord(c) for c in 'fact:fa00=1;the calm;?fa00=1']
    cutoff = 12
    seq_b = seq_a[:cutoff + 1] + [((tok + 17) % 90) + 33 for tok in seq_a[cutoff + 1:]]

    # Step-by-step causality
    def rollout(seq):
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen=True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    out_a = rollout(seq_a)
    out_b = rollout(seq_b)
    for t in range(cutoff + 1):
        assert float(mx.max(mx.abs(out_a[t] - out_b[t])).item()) == 0.0

    # Batched differentiable causality
    lg_a = forward_sequence_logits(model, seq_a, differentiable=True)
    lg_b = forward_sequence_logits(model, seq_b, differentiable=True)
    mx.eval(lg_a, lg_b)
    assert float(mx.max(mx.abs(lg_a[:cutoff + 1] - lg_b[:cutoff + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(lg_a[cutoff + 1:] - lg_b[cutoff + 1:])).item()) > 0.0


def test_byte_budget_enforcement_and_overflow_rejection():
    assert validate_byte_budget(0, 0) == {
        'bytes_replay': 0,
        'bytes_anchor': 0,
        'bytes_total': 0,
        'max_aux_bytes': MAX_AUX_BYTES,
    }
    assert validate_byte_budget(15_000, 10_000)['bytes_total'] == 25_000

    with pytest.raises(ValidationError, match='overflow'):
        validate_byte_budget(25_001, 0)
    with pytest.raises(ValidationError, match='overflow'):
        validate_byte_budget(15_000, 10_001)
    with pytest.raises(ValidationError, match='non-negative'):
        validate_byte_budget(-1, 0)

    # Replay roundtrip and packing cap
    ex = (tuple(b'fact:fa00=1'), tuple(b'act:fa00=1.'), (0.005,) * 10 + (1.0,))
    blob = encode_replay_record(ex)
    decoded = decode_replay_record(blob)
    assert decoded[0] == ex[0] and decoded[1] == ex[1]
    assert all(abs(a - b) < 1e-6 for a, b in zip(decoded[2], ex[2]))

    records, used = pack_replay_buffer([(float(i), ex) for i in range(1000)], max_bytes=1_000)
    assert used <= 1_000
    assert len(records) * len(blob) == used

    # Quantized int4 teacher & top-K prose anchor respect tight caps
    configs = build_matched_stack_configs(base_dim=24, swa_window=12, swa_heads=2, swa_head_dim=4)
    m = build_stack_model(configs['tmt0x3+swa'], model_seed=11)
    packed, n_bytes = quantize_model_int4(m, max_bytes=MAX_AUX_BYTES)
    assert 0 < n_bytes <= MAX_AUX_BYTES
    restored = dequantize_model_int4(packed)
    assert len(restored) > 0
    with pytest.raises(ValidationError, match='overflow'):
        quantize_model_int4(m, max_bytes=100)

    anchors, a_bytes = build_topk_prose_anchor(m, [ex], topk=4, max_bytes=MAX_AUX_BYTES)
    assert len(anchors) == 1 and 0 < a_bytes <= MAX_AUX_BYTES


def test_nonfinite_restore_and_checkpoint_rejection(tmp_path):
    from tmt.runtime.checkpoint import load, save

    configs = build_matched_stack_configs(base_dim=24, swa_window=8, swa_heads=2, swa_head_dim=4)
    model = build_stack_model(configs['tmt0x3+swa'], model_seed=11)
    model.train_step((65, 66, False))

    swa = model.blocks[-1]
    saved = swa.snapshot()
    for bad_val in (float('nan'), float('inf')):
        bad = {**saved, 'readout': mx.full(saved['readout'].shape, bad_val)}
        with pytest.raises(ValidationError):
            swa.restore(bad)
        assert mx.array_equal(swa.readout, saved['readout']).item()

    ckpt = tmp_path / 'bad.safetensors'
    save(ckpt, model, model.config, model.tokenizer.mergelist())
    loaded, _ = load(ckpt)
    assert loaded.count() == model.count()


def test_zero_domain_ab_and_prose_leakage():
    hp = W26CLHyperparams(phase1_updates=8, phase2_updates=4, eval_assoc_count=8, eval_multihop_count=8)
    ds = build_w26_seed_datasets(11, hp)

    domain_a_prompts = {row[1] for row in ds['cl_domain_a']}
    domain_b_prompts = {row[1] for row in ds['cl_domain_b']}
    assert domain_a_prompts.isdisjoint(domain_b_prompts)

    # Phase 2 batches must have zero Domain A or train prose
    for batch in ds['phase2_batches']:
        for inputs, _, _ in batch:
            seq = bytes(inputs)
            assert b'fact:fa' not in seq

    # Format control batches must have zero Domain B and zero eval_prose
    eval_prose_set = set(ds['eval_prose'])
    for batch in ds['format_control_batches']:
        for inputs, _, _ in batch:
            seq = bytes(inputs)
            assert b'fact:fb' not in seq
            assert seq not in eval_prose_set


def test_seed_split_and_o_excl_marker_guard(tmp_path):
    assert verify_w26_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_w26_seed_split(HELD_OUT_SEEDS_W26, 'held_out') == HELD_OUT_SEEDS_W26

    with pytest.raises(ValidationError, match='> 7645'):
        verify_w26_seed_split((7645, 7712, 7723, 7734, 7745), 'held_out')
    with pytest.raises(ValidationError, match='<= 7645'):
        verify_w26_seed_split((7646,), 'dev')
    with pytest.raises(ValidationError, match='held-out seeds'):
        verify_w26_seed_split((7701,), 'dev')

    marker = tmp_path / 'held_out.lock'
    assert acquire_held_out_marker(marker) == marker
    with pytest.raises(ValidationError, match='already exists'):
        acquire_held_out_marker(marker)


def test_exact_optimizer_update_parity_across_all_6_strategies():
    hp = W26CLHyperparams(
        base_dim=24,
        swa_window=16,
        swa_heads=2,
        swa_head_dim=4,
        phase1_updates=4,
        phase2_updates=3,
        batch_mult=1,
        eval_assoc_count=4,
        eval_multihop_count=4,
        eval_prose_docs=2,
        replay_batch_size=2,
        anchor_prose_docs=2,
        anchor_topk=4,
    )
    configs = build_matched_stack_configs(
        base_dim=hp.base_dim,
        spread=hp.spread,
        swa_window=hp.swa_window,
        swa_heads=hp.swa_heads,
        swa_head_dim=hp.swa_head_dim,
        max_spread=0.10,
    )
    ds = build_w26_seed_datasets(11, hp)
    for arch in CL_ARCHS:
        rows = run_arch_cl_suite(arch, configs[arch], 11, ds, hp)
        assert len(rows) == len(CL_STRATEGIES)
        for row in rows:
            assert row['train_updates_p1'] == 4
            assert row['train_updates_p2'] == 3
            assert row['train_updates_total'] == 7
            assert row['opt_step'] == 7
            assert row['byte_ledger']['bytes_total'] <= MAX_AUX_BYTES
            if row['strategy'] == 'selective_rolling_lwf':
                assert row['byte_ledger']['bytes_replay'] == 0
