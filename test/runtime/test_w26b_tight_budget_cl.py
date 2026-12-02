from __future__ import annotations

import struct

import pytest

from tmt.model.hybrid import build_matched_stack_configs, build_stack_model
from tmt.runtime.hybrid_swa_cl import (
    decode_replay_record,
    dequantize_model_int4,
    encode_replay_record,
    quantize_model_int4,
)
from tmt.runtime.i48_benchmark import DEV_SEEDS, _weighted_example, build_cl_domain
from tmt.runtime.w26b_tight_budget_cl import (
    BYTE_CAPS,
    FROZEN_ARMS,
    HELD_OUT_SEEDS_W26B,
    W26BHyperparams,
    acquire_held_out_marker,
    anchor_doc_fits,
    anchor_record_nbytes,
    build_float32_prose_anchor,
    build_w26b_seed_datasets,
    decode_anchor_record,
    encode_anchor_record,
    fact_ids_in_records,
    float32_roundtrip,
    holm_families,
    replay_record_nbytes,
    run_arch_suite,
    select_dev_config,
    select_replay_records,
    strategy_cap,
    summarize_w26b_benchmark,
    verify_w26b_seed_split,
    DevCandidate,
)
from tmt.util.validation import ValidationError
import random


def _multi_answer_example():
    inputs = tuple(range(30, 50))
    targets = tuple(range(31, 51))
    weights = (0.01,) * 18 + (0.5, 0.5)
    return inputs, targets, weights


def test_replay_byte_formula_matches_wave26_encoder_and_float32_header():
    example = _multi_answer_example()
    blob = encode_replay_record(example)
    n, n_ans, ctx_w = struct.unpack('<HHf', blob[:8])
    seq = blob[8:8 + n + 1]
    assert n_ans == 2
    assert len(seq) == n + 1
    assert len(blob) == replay_record_nbytes(len(seq), n_ans)
    assert len(blob) == 8 + len(seq) + 2 * n_ans
    assert ctx_w == float32_roundtrip(ctx_w)
    decoded = decode_replay_record(blob)
    assert decoded[0] == example[0]
    assert decoded[1] == example[1]

    rng = random.Random(0)
    facts = []
    for prefix in ('fa', 'fb', 'fc', 'fd'):
        facts.extend(build_cl_domain(rng, prefix, 16))
    assert len(facts) == 64
    total = 0
    prompts = []
    for full, prompt, _answer in facts:
        prompts.append(prompt)
        ex = _weighted_example(full, [len(prompt) - 1], 0.05)
        rec = encode_replay_record(ex)
        assert len(rec) == replay_record_nbytes(len(full), 1)
        total += len(rec)
    assert len(set(prompts)) == 64
    assert total < 4_000


def test_int4_scale_and_anchor_logprob_float32_roundtrip():
    configs = build_matched_stack_configs(base_dim=24, swa_window=12, swa_heads=2, swa_head_dim=4, max_spread=0.10)
    model = build_stack_model(configs['tmt0x3+swa'], model_seed=11)
    packed, n_bytes = quantize_model_int4(model, max_bytes=25_000)
    assert 0 < n_bytes <= 25_000
    for name, (nibbles, meta, shape, scale, vmin) in packed.items():
        scale_rt, vmin_rt = struct.unpack('<ff', meta)
        assert scale_rt == float32_roundtrip(scale)
        assert vmin_rt == float32_roundtrip(vmin)
        assert struct.pack('<ff', scale_rt, vmin_rt) == meta
        restored = dequantize_model_int4({name: packed[name]})[name]
        assert tuple(int(dim) for dim in restored.shape) == shape
        flat = [float(v) for v in restored.reshape((-1,)).tolist()]
        nibble0 = nibbles[0] & 0x0F
        assert flat
        assert abs(flat[0] - (vmin + nibble0 * scale)) < 1e-5

    prose = _weighted_example(b'The calm otter crossed the quiet bay.\n', (), 1.0)
    items, used = build_float32_prose_anchor(model, [prose], topk=4, cap=4_000, soft_limit=1_000)
    assert len(items) == 1
    assert used == items[0]['bytes']
    assert used == anchor_record_nbytes(len(items[0]['inputs']), len(items[0]['top_ids']), 4)
    for row in items[0]['top_lp']:
        for value in row:
            assert value == float32_roundtrip(value)
    again = decode_anchor_record(encode_anchor_record(items[0]['inputs'], items[0]['top_ids'], items[0]['top_lp']))
    assert again['top_lp'] == items[0]['top_lp']
    assert not anchor_doc_fits(index=1, nbytes=used, used=used, soft_limit=1_000, cap=4_000)
    assert anchor_doc_fits(index=0, nbytes=1_800, used=0, soft_limit=1_000, cap=4_000)


def test_eviction_at_every_tight_cap_and_fact_coverage_accounting():
    big = (tuple(range(80)), tuple(range(1, 81)), (1.0,) * 80)
    candidates = [(1.0, big) for _ in range(400)]
    rec_len = len(encode_replay_record(big))
    for cap in BYTE_CAPS:
        records, used, kept = select_replay_records(
            candidates, max_bytes=cap, mode='uniform', rng=random.Random(cap),
        )
        assert used <= cap
        assert len(kept) < len(candidates)
        assert used + rec_len > cap
        assert sum(len(rec) for rec in records) == used

    rng = random.Random(1)
    facts = []
    for prefix in ('fa', 'fb', 'fc', 'fd'):
        for full, prompt, _answer in build_cl_domain(rng, prefix, 16):
            facts.append((1.0, _weighted_example(full, [len(prompt) - 1], 0.05)))
    mixed = facts + candidates[:80]
    records, used, kept = select_replay_records(mixed, max_bytes=4_000, mode='salience', rng=random.Random(2))
    assert used <= 4_000
    assert len(kept) < len(mixed)
    counts = fact_ids_in_records(records)
    assert set(key[:2] for key in counts).issubset({'fa', 'fb', 'fc', 'fd'})


def test_four_domains_are_disjoint_and_shift_streams_do_not_leak():
    hp = W26BHyperparams(phase1_updates=2, phase2_updates=2, phase3_updates=2, phase4_updates=2, batch_mult=1, eval_assoc_count=2, eval_multihop_count=2, eval_prose_docs=2)
    ds = build_w26b_seed_datasets(11, hp)
    prompts = []
    for domain in ds['domains']:
        assert len(domain) == 16
        prompts.append({row[1] for row in domain})
    assert len(set().union(*prompts)) == 64
    for left in range(4):
        for right in range(left + 1, 4):
            assert prompts[left].isdisjoint(prompts[right])

    forbidden = {
        1: (b'fact:fa', b'fact:fc', b'fact:fd'),
        2: (b'fact:fa', b'fact:fb', b'fact:fd'),
        3: (b'fact:fa', b'fact:fb', b'fact:fc'),
    }
    for phase, bans in forbidden.items():
        for batch in ds['shift_batches'][phase]:
            for inputs, targets, _weights in batch:
                seq = bytes(list(inputs) + [targets[-1]])
                for ban in bans:
                    assert ban not in seq
    for phase in (1, 2, 3):
        for batch in ds['format_batches'][phase]:
            for inputs, targets, _weights in batch:
                seq = bytes(list(inputs) + [targets[-1]])
                assert b'fact:fb' not in seq and b'fact:fc' not in seq and b'fact:fd' not in seq
    eval_prose = set(ds['eval_prose'])
    for batch in ds['acquire_batches']:
        for inputs, targets, _weights in batch:
            seq = bytes(list(inputs) + [targets[-1]])
            assert seq not in eval_prose


def test_seed_split_o_excl_and_dev_selection(tmp_path):
    assert verify_w26b_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_w26b_seed_split(HELD_OUT_SEEDS_W26B, 'held_out') == HELD_OUT_SEEDS_W26B
    with pytest.raises(ValidationError, match='forbidden'):
        verify_w26b_seed_split((26301,), 'dev')
    with pytest.raises(ValidationError, match='exact frozen'):
        verify_w26b_seed_split((26301, 26312, 26323, 26334, 26346), 'held_out')
    marker = tmp_path / 'held.lock'
    assert acquire_held_out_marker(marker) == marker
    with pytest.raises(ValidationError, match='already exists'):
        acquire_held_out_marker(marker)

    picked = select_dev_config((
        DevCandidate('low_lr', 0.40, 0.95, 2.0, 0.20),
        DevCandidate('high_prior', 0.70, 0.91, 1.8, 0.30),
        DevCandidate('better_bpb_but_low_acq', 0.90, 0.50, 1.2, 0.90),
    ))
    assert picked['constraint_met'] is True
    assert picked['selected'] == 'high_prior'
    fallback = select_dev_config((
        DevCandidate('a', 0.20, 0.40, 2.0, 0.10),
        DevCandidate('b', 0.20, 0.40, 1.5, 0.05),
    ))
    assert fallback['constraint_met'] is False
    assert fallback['selected'] == 'b'


def test_holm_families_use_df4_on_five_frozen_seeds():
    families = holm_families()
    assert len(families['versus_zero']) == 10
    assert len(families['within_cap']) == 12
    assert len(families['architecture']) == 1
    assert len(FROZEN_ARMS) == 12
    seeds = list(HELD_OUT_SEEDS_W26B)
    runs = []
    for index, seed in enumerate(seeds):
        for arm_i, (arch, strategy) in enumerate(FROZEN_ARMS):
            cap = strategy_cap(strategy)
            prior = 0.25 + 0.01 * arm_i + 0.001 * index
            runs.append({
                'arm': f'{arch}::{strategy}',
                'arch': arch,
                'strategy': strategy,
                'seed': seed,
                'dim': 48,
                'param_count': 100 + (0 if arch == 'tmt0x3+swa' else 3),
                'byte_ledger': {'bytes_total': cap, 'max_aux_bytes': cap},
                'metrics': {
                    'prior_mean_choice': prior,
                    'd1_ret_choice': prior,
                    'd2_ret_choice': prior,
                    'd3_ret_choice': prior,
                    'd4_acq_choice': 1.0,
                    'p4_live_recall_choice': 0.5,
                    'p4_prose_bpb': 2.0 - 0.01 * arm_i,
                    'bytes_total': float(cap),
                },
            })
    summary = summarize_w26b_benchmark(runs, seeds)
    family = summary['paired_holm']['prior_mean_choice']['versus_zero']
    assert len(family) == 10
    assert family[0]['df'] == 4
    assert 'p_holm' in family[0] and 'holm_ci_low' in family[0]


def test_tiny_suite_matches_updates_and_respects_caps():
    hp = W26BHyperparams(
        base_dim=24,
        swa_window=12,
        swa_heads=2,
        swa_head_dim=4,
        phase1_updates=1,
        phase2_updates=1,
        phase3_updates=1,
        phase4_updates=1,
        batch_mult=1,
        eval_assoc_count=2,
        eval_multihop_count=2,
        eval_prose_docs=1,
        replay_batch_size=2,
        anchor_prose_docs=1,
        anchor_topk=4,
        max_param_spread=0.10,
    )
    configs = build_matched_stack_configs(
        base_dim=hp.base_dim,
        spread=hp.spread,
        swa_window=hp.swa_window,
        swa_heads=hp.swa_heads,
        swa_head_dim=hp.swa_head_dim,
        max_spread=hp.max_param_spread,
    )
    ds = build_w26b_seed_datasets(11, hp)
    strategies = ['online_zero_replay', 'uniform_ce_replay_4kb', 'salience_kl_anchor_4kb']
    rows = run_arch_suite('tmt0x3+swa', configs['tmt0x3+swa'], 11, ds, hp, strategies)
    assert [row['strategy'] for row in rows] == strategies
    for row in rows:
        assert row['opt_step'] == 4
        assert row['train_updates_total'] == 4
        cap = strategy_cap(row['strategy'])
        assert row['byte_ledger']['bytes_total'] <= cap or cap == 0
        if cap:
            assert row['byte_ledger']['bytes_replay'] + row['byte_ledger']['bytes_anchor'] <= cap
            assert row['metrics']['records_evicted'] >= 0
    assert rows[0]['byte_ledger']['bytes_total'] == 0
    assert rows[2]['byte_ledger']['bytes_anchor'] > 0


def test_phase_lr_scale_changes_the_later_phase_update():
    common = dict(
        base_dim=24,
        swa_window=12,
        swa_heads=2,
        swa_head_dim=4,
        phase1_updates=1,
        phase2_updates=1,
        phase3_updates=1,
        phase4_updates=1,
        batch_mult=1,
        eval_assoc_count=1,
        eval_multihop_count=1,
        eval_prose_docs=1,
        replay_batch_size=1,
        anchor_prose_docs=1,
        anchor_topk=2,
        max_param_spread=0.10,
    )
    configs = build_matched_stack_configs(
        base_dim=24, spread=16, swa_window=12, swa_heads=2, swa_head_dim=4, max_spread=0.10,
    )
    losses = []
    for scale in (0.2, 2.0):
        hp = W26BHyperparams(p2_lr_scale=scale, p3_lr_scale=scale, p4_lr_scale=scale, **common)
        ds = build_w26b_seed_datasets(11, hp)
        row = run_arch_suite('tmt0x3+swa', configs['tmt0x3+swa'], 11, ds, hp, ['online_zero_replay'])[0]
        losses.append(row['p4_final_loss'])
    assert losses[0] != losses[1]
