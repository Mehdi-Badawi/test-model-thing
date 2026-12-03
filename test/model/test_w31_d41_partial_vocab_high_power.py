from __future__ import annotations

from pathlib import Path

import pytest

from tmt.runtime.w27_weight_tying_benchmark import W27_HELD_OUT_SEEDS
from tmt.runtime.w29_partial_hybrid_tying_benchmark import W29_HELD_OUT_SEEDS
from tmt.runtime.w30_partial_vocab_split_tying_benchmark import W30_HELD_OUT_SEEDS
from tmt.runtime.w31_d41_partial_vocab_high_power import (
    ARM_ORDER_W31,
    CONFIRMATORY,
    K_BPE,
    K_BYTE_GRID,
    SELECTION_RULE,
    W31_DEV_SEEDS,
    W31_HELD_OUT_SEEDS,
    W31_HOLM_M,
    W31Hyperparams,
    _make_w31_arm_config,
    _prepare_held_out,
    build_arg_parser,
    build_w31_arm_specs,
    normalize_mode,
    plan_sha256,
    resolve_worker_flags,
    run_w31_benchmark,
    select_grad_config,
    select_partial_k_byte,
    summarize_w31_benchmark,
    verify_w31_seed_split,
)
from tmt.util.validation import ValidationError

_ROOT = Path(__file__).resolve().parents[2]
_PREREG = _ROOT / 'docs' / 'w31-d41-partial-vocab-high-power-prereg.md'


def test_seed_cohorts_are_disjoint_and_locked():
    assert W31_DEV_SEEDS == (11, 22, 33)
    assert len(W31_HELD_OUT_SEEDS) == 8
    assert W31_HELD_OUT_SEEDS[0] == 28801
    prior = set(W27_HELD_OUT_SEEDS) | set(W29_HELD_OUT_SEEDS) | set(W30_HELD_OUT_SEEDS)
    assert set(W31_HELD_OUT_SEEDS).isdisjoint(prior)
    assert set(W31_DEV_SEEDS).isdisjoint(set(W31_HELD_OUT_SEEDS))
    assert verify_w31_seed_split(W31_HELD_OUT_SEEDS, 'held_out') == W31_HELD_OUT_SEEDS
    with pytest.raises(ValidationError, match = 'calibration cohort'):
        verify_w31_seed_split((28801, 22, 33), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen'):
        verify_w31_seed_split(W31_DEV_SEEDS, 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'):
        verify_w31_seed_split((11, 22, 11), 'dev')


def test_workers_repeated_and_equals_flags():
    assert resolve_worker_flags(None) == 1
    assert resolve_worker_flags([]) == 1
    parser = build_arg_parser()
    repeated = parser.parse_args(['--mode', 'params', '--workers', '2', '--workers', '2'])
    assert resolve_worker_flags(repeated.workers) == 2
    equals = parser.parse_args(['--mode', 'held-out', '--workers=1', '--output', 'x.json'])
    assert resolve_worker_flags(equals.workers) == 1
    assert normalize_mode('held-out') == 'held_out'
    assert normalize_mode('held_out') == 'held_out'
    disagree = parser.parse_args(['--mode', 'dev', '--workers', '1', '--workers', '2'])
    with pytest.raises(ValidationError, match = 'disagree'):
        resolve_worker_flags(disagree.workers)
    with pytest.raises(ValidationError, match = '1..2'):
        resolve_worker_flags([3])
    with pytest.raises(ValidationError, match = 'boolean'):
        resolve_worker_flags([True])  # type: ignore[list-item]


def test_bpe_prefix_stays_at_32_percent_and_k_byte_zero_is_full_tying():
    specs, _ = build_w31_arm_specs(W31Hyperparams(), enforce_budget = True)
    for arch in ('tmt0', 'tmt0x3+swa'):
        for tying in ('tied_partial_vocab', 'tied_partial_vocab_grad_decoupled'):
            info = specs[f'bpe1025:{arch}:{tying}']
            assert info['requested_prefix'] == K_BPE
            assert info['param_savings_pct'] + 1e-12 >= 0.32
            assert info['tied_vocab_fraction'] + 1e-12 >= 0.75
            assert info['tied_head_mode'] == 'partial_vocab'
            assert info['untied_vocab_prefix'] == 256
    zero = W31Hyperparams(partial_byte_prefix = 0, grad_byte_prefix = 0, grad_alpha = 0.15)
    plain = _make_w31_arm_config(arch = 'tmt0', dim = 48, tying = 'tied_partial_vocab', vocab_regime = 'byte', hp = zero)
    grad = _make_w31_arm_config(
        arch = 'tmt0', dim = 48, tying = 'tied_partial_vocab_grad_decoupled', vocab_regime = 'byte', hp = zero,
    )
    split = _make_w31_arm_config(
        arch = 'tmt0', dim = 48, tying = 'tied_partial_vocab', vocab_regime = 'byte',
        hp = W31Hyperparams(partial_byte_prefix = 32),
    )
    assert plain['tied_head_mode'] == 'plain'
    assert 'untied_vocab_prefix' not in plain
    assert grad['tied_head_mode'] == 'grad_decoupled'
    assert grad['tied_head_alpha'] == 0.15
    assert 'untied_vocab_prefix' not in grad
    assert split['tied_head_mode'] == 'partial_vocab'
    assert split['untied_vocab_prefix'] == 32
    with pytest.raises(ValidationError, match = 'frozen at 256'):
        build_w31_arm_specs(W31Hyperparams(bpe_untied_prefix = 128))


def test_held_out_guards_refuse_existing_output_and_a_second_lock(tmp_path: Path):
    output = tmp_path / 'held.json'
    output.write_text('present', encoding = 'utf-8')
    lock = tmp_path / 'held.lock'
    with pytest.raises(ValidationError, match = 'already exists'):
        run_w31_benchmark(
            mode = 'held_out',
            seeds = W31_HELD_OUT_SEEDS,
            output_path = output,
            lock_path = lock,
            workers = 1,
        )
    assert not lock.exists()

    fresh = tmp_path / 'fresh.json'
    other = W31Hyperparams(
        partial_byte_prefix = 0 if W31Hyperparams().partial_byte_prefix != 0 else 32,
    )
    with pytest.raises(ValidationError, match = 'frozen'):
        _prepare_held_out(
            hp = other,
            output_path = fresh,
            lock_path = lock,
            arms_filter = None,
            enforce_budget = True,
        )
    assert not lock.exists()
    _prepare_held_out(
        hp = W31Hyperparams(),
        output_path = fresh,
        lock_path = lock,
        arms_filter = None,
        enforce_budget = True,
    )
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        _prepare_held_out(
            hp = W31Hyperparams(),
            output_path = fresh,
            lock_path = lock,
            arms_filter = None,
            enforce_budget = True,
        )
    with pytest.raises(ValidationError, match = 'filter'):
        _prepare_held_out(
            hp = W31Hyperparams(),
            output_path = tmp_path / 'other.json',
            lock_path = tmp_path / 'other.lock',
            arms_filter = ARM_ORDER_W31[:1],
            enforce_budget = True,
        )


def _fake_row(arm: str, seed: int, bpb: float, live: float) -> dict:
    vocab, arch, tying = arm.split(':')
    return {
        'arm': arm,
        'seed': seed,
        'vocab_regime': vocab,
        'vocab_size': 1025 if vocab == 'bpe1025' else 257,
        'arch': arch,
        'tying': tying,
        'tie_weights': tying != 'untied',
        'tied_head_mode': None if tying == 'untied' else 'plain',
        'untied_vocab_prefix': None,
        'tied_head_alpha': None,
        'requested_prefix': None,
        'dim': 45,
        'param_breakdown': {'head': 0, 'total': 10},
        'param_count': 10,
        'param_savings_pct': 0.0 if tying == 'untied' else 0.33,
        'train_tokens': 100,
        'train_updates': 320,
        'metrics': {'prose_bpb': bpb, 'live_recall_choice': live},
    }


def test_confirmatory_family_is_four_holm_tests_and_excludes_them_from_exploratory():
    assert len(CONFIRMATORY) == W31_HOLM_M == 4
    seeds = W31_HELD_OUT_SEEDS
    runs = []
    for seed in seeds:
        runs.append(_fake_row('bpe1025:tmt0x3+swa:untied', seed, 1.0, 0.90))
        runs.append(_fake_row('bpe1025:tmt0x3+swa:tied_plain', seed, 1.0, 0.40))
        runs.append(_fake_row('bpe1025:tmt0x3+swa:tied_partial_vocab', seed, 1.0, 0.80))
        runs.append(_fake_row('bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled', seed, 1.0, 0.85))
        runs.append(_fake_row('byte:tmt0:tied_plain', seed, 2.0, 0.5))
        runs.append(_fake_row('byte:tmt0:tied_partial_vocab_grad_decoupled', seed, 1.9, 0.5))
        runs.append(_fake_row('byte:tmt0x3+swa:tied_plain', seed, 2.2, 0.5))
        runs.append(_fake_row('byte:tmt0x3+swa:tied_partial_vocab_grad_decoupled', seed, 2.0, 0.5))
    summary = summarize_w31_benchmark(runs, seeds, arms_order = [row['arm'] for row in runs[:8]])
    assert summary['holm_m'] == 4
    assert len(summary['confirmatory']) == 4
    assert [row['df'] for row in summary['confirmatory']] == [7, 7, 7, 7]
    assert all(row['gate_pass'] for row in summary['confirmatory'])
    assert summary['confirmatory'][0]['recovery'] == pytest.approx(0.90)
    assert summary['confirmatory'][1]['recovery'] == pytest.approx(0.80)
    exploratory_keys = {
        (row['comparison'], row['metric'])
        for rows in summary['exploratory'].values()
        for row in rows
    }
    confirmatory_keys = {(row['comparison'], row['metric']) for row in summary['confirmatory']}
    assert confirmatory_keys.isdisjoint(exploratory_keys)
    assert all(row['p_holm'] is None for rows in summary['exploratory'].values() for row in rows)


def _grid_row(*, k_byte: int, alpha: float | None, recovery: float, deltas: tuple[float, float], savings_ok: bool = True) -> dict:
    return {
        'k_byte': k_byte,
        'alpha': alpha,
        'recovery': recovery,
        'byte_delta_sum': deltas[0] + deltas[1],
        'byte_safe': deltas[0] <= 1e-12 and deltas[1] <= 1e-12,
        'savings_ok': savings_ok,
    }


def test_selection_rule_prefers_joint_byte_safe_recovery():
    partial = [
        _grid_row(k_byte = 0, alpha = None, recovery = 0.8, deltas = (0.0, 0.0)),
        _grid_row(k_byte = 32, alpha = None, recovery = 0.8, deltas = (-0.02, -0.01)),
        _grid_row(k_byte = 64, alpha = None, recovery = 0.8, deltas = (0.10, -0.20)),
    ]
    chosen = select_partial_k_byte(partial)
    assert chosen['k_byte'] == 32
    assert chosen['fallback'] is None

    unsafe = [
        _grid_row(k_byte = 0, alpha = None, recovery = 0.8, deltas = (0.05, 0.01)),
        _grid_row(k_byte = 32, alpha = None, recovery = 0.8, deltas = (0.02, 0.02)),
        _grid_row(k_byte = 64, alpha = None, recovery = 0.8, deltas = (0.20, 0.20)),
    ]
    fallback = select_partial_k_byte(unsafe)
    assert fallback['k_byte'] == 32
    assert fallback['fallback'] == 'no_byte_safe_partial'

    grad = []
    for alpha in (0.15, 0.25, 0.40):
        grad.append(_grid_row(k_byte = 0, alpha = alpha, recovery = 0.40, deltas = (0.0, -0.01)))
        grad.append(_grid_row(k_byte = 32, alpha = alpha, recovery = 0.70, deltas = (-0.01, -0.01)))
        grad.append(_grid_row(
            k_byte = 64,
            alpha = alpha,
            recovery = 0.80 if alpha == 0.15 else 0.70,
            deltas = (-0.05, 0.0),
        ))
    picked = select_grad_config(grad)
    assert picked['alpha'] == 0.15
    assert picked['k_byte'] == 64
    assert picked['n_joint'] == 6
    assert picked['fallback'] is None

    tied = []
    for alpha in (0.15, 0.25, 0.40):
        for k_byte in K_BYTE_GRID:
            tied.append(_grid_row(
                k_byte = k_byte, alpha = alpha, recovery = 0.60, deltas = (-0.01, -0.01),
            ))
    prefer_wave30 = select_grad_config(tied)
    assert prefer_wave30['alpha'] == 0.25
    assert prefer_wave30['k_byte'] == 0


def test_prereg_quotes_the_selection_rule_and_plan_digest_when_published():
    text = _PREREG.read_text(encoding = 'utf-8')
    assert SELECTION_RULE in text
    assert '28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878' in text
    assert plan_sha256() == plan_sha256()
    published = 'Plan SHA-256:** `PENDING`' not in text
    if published:
        start = text.index('Plan SHA-256:** `') + len('Plan SHA-256:** `')
        digest = text[start:start + 64]
        assert digest == plan_sha256()
        for path in (
            'src/tmt/runtime/w31_d41_partial_vocab_high_power.py',
            'scripts/w31_d41_run.py',
            'scripts/w31_d41_report.py',
            'test/model/test_w31_d41_partial_vocab_high_power.py',
        ):
            assert path in text
