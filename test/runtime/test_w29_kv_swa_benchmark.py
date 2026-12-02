from __future__ import annotations

import dataclasses
import json
import random
import re
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.w28_benchmark as w28
import tmt.runtime.w29_kv_swa_benchmark as w29
from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import MAX_SLOTS, MODE_SALIENCE, MODE_STRIDE, MODES, SalienceKVSWABlock
from tmt.runtime import w26_benchmark as w26
from tmt.runtime.i48_benchmark import DEV_SEEDS as WAVE25_DEV
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w29_kv_swa_benchmark import (
    ARM_ORDER,
    ARM_SPECS,
    BASE_ARM,
    COMPARISONS,
    DEV_SEEDS,
    DILATED_ARM,
    HELDOUT_SEEDS,
    SALIENCE_ARMS,
    SALIENCE_MS_ARM,
    SALIENCE_NARROW_ARM,
    STRIDE_ARM,
    Hyperparams,
    acquire_heldout_lock,
    arm_config,
    build_arm_configs,
    estimate_params,
    evaluate_criterion,
    forward_logits,
    run_benchmark,
    summarize,
    train_update,
    verify_seed_split,
)
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]

def test_seed_cohorts_are_fresh_and_disjoint():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (27401, 27412, 27423, 27434, 27445)
    earlier = set(WAVE25_DEV) | set(WAVE25_HELD_OUT) | set(w26.DEV_SEEDS) | set(w26.HELDOUT_SEEDS) | set(w28.DEV_SEEDS) | set(w28.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(earlier - set(DEV_SEEDS))
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS) and len(set(HELDOUT_SEEDS)) == 5

    # no source/test/script/doc file other than the Wave 29 ones may mention a held-out seed as an integer token
    pattern = re.compile(r'(?<![\d.])(' + '|'.join(map(str, HELDOUT_SEEDS)) + r')(?!\d)')
    offenders = []
    for folder in ('src', 'test', 'scripts', 'docs'):
        for path in (REPO / folder).rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.sh', '.md', '.json', '.jsonl'}: continue
            if 'w29' in path.name or 'w29' in path.parent.name: continue
            if pattern.search(path.read_text(encoding = 'utf-8', errors = 'ignore')): offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], f'held-out seeds already used outside Wave 29: {offenders}'

def test_seed_split_guards():
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(ValidationError, match = 'forbidden in dev'):
        verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(HELDOUT_SEEDS[:2], 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(tuple(reversed(HELDOUT_SEEDS)), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(w28.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'):
        verify_seed_split((11, 11), 'dev')
    with pytest.raises(ValidationError):
        verify_seed_split((), 'dev')

def test_heldout_lock_is_single_attempt(tmp_path):
    lock = tmp_path / 'held.lock'
    assert acquire_heldout_lock(lock) == lock
    assert json.loads(lock.read_text())['seeds'] == list(HELDOUT_SEEDS)
    with pytest.raises(ValidationError, match = 'lock already exists'):
        acquire_heldout_lock(lock)

# Synthetic rows (controlled per-arm means + tiny deterministic seed noise)

DEFAULT_MEANS = {'recall': 0.50, 'in_window': 0.60, 'bpb': 0.45}

def fake_rows(seed, arms, hp, means = None):
    means = means or {}
    rng = random.Random(seed)
    rows = []
    for k, arm in enumerate(arms):
        m = {**DEFAULT_MEANS, **means.get(arm, {})}
        beyond = m['recall'](seed) if callable(m['recall']) else m['recall']
        recall = {s: min(1.0, max(0.0, (m['in_window'] if s == 16 else beyond) + 0.004 * rng.random())) for s in hp.eval_spans}
        metrics = {f'recall_span{s}': recall[s] for s in hp.eval_spans}
        metrics.update({f'exact_span{s}': recall[s] for s in hp.eval_spans})
        metrics['recall_in_window'] = recall[16]
        metrics['recall_beyond'] = sum(recall[s] for s in (48, 80, 128)) / 3
        metrics['recall_offlattice'] = sum(recall[s] for s in w29.DIAG_SPANS) / len(w29.DIAG_SPANS)
        metrics['recall_primary'] = sum(recall[s] for s in w29.SPANS) / len(w29.SPANS)
        metrics.update(prose_bpb = m['bpb'] + 0.004 * rng.random(), train_tokens_per_sec = 4000.0 + 50 * k + rng.random(),
                       eval_tokens_per_sec = 1000.0 + rng.random(), train_sec = 1.0, final_loss = 1.0)
        half = {'min': 1.0, 'q25': 3.0, 'median': 10.0, 'q75': 30.0, 'max': 96.0}
        rows.append({
            'arm': arm, 'seed': seed, 'dim': 48, 'block_stack': ['tmt0'] * 4, 'param_count': 42000 + k,
            'train_tokens_total': 1000, 'train_updates_total': 3, 'opt_step': 3, 'metrics': metrics,
            'diagnostics': {'bank_hit_span48': 0.5} if 'kv' in arm else {},
            'halflives_init': {'layers': [], 'pooled': half}, 'halflives_final': {'layers': [], 'pooled': half},
        })
    return rows

def test_heldout_single_attempt_end_to_end_with_stub_worker(tmp_path, monkeypatch):
    hp = Hyperparams()
    calls = []

    def stub(args):
        seed, _, hyper, arms = args
        calls.append(seed)
        return fake_rows(seed, arms, hyper)

    monkeypatch.setattr(w29, '_run_seed_worker', stub)
    out, lock = tmp_path / 'runs' / 'held.json', tmp_path / 'runs' / 'held.lock'

    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert not lock.exists() and not out.exists()

    with pytest.raises(ValidationError, match = 'all arms'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock, arms = ARM_ORDER[:2])
    assert not lock.exists()

    payload = run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == list(HELDOUT_SEEDS)
    assert lock.exists() and out.exists()
    on_disk = json.loads(out.read_text())
    assert on_disk['seeds'] == list(HELDOUT_SEEDS) and on_disk['wave'] == 29
    assert payload['dswa_lags'] == list(w29.SCHEDULES[hp.dswa_schedule]) and payload['kv_variant'] == hp.kv_variant
    holm = payload['summary']['paired_holm']['recall_span128']
    assert len(holm) == len(COMPARISONS)
    assert all(row['df'] == 4 and row['n'] == 5 for row in holm)
    assert set(payload['summary']['paired_holm']) == set(w29.HOLM_METRICS)
    assert payload['summary']['criterion'] is not None and payload['summary']['criterion']['wall_broken'] is False

    calls.clear()
    with pytest.raises(ValidationError, match = 'output artifact already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    out.unlink()
    with pytest.raises(ValidationError, match = 'lock already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == [] and not out.exists()

def test_summarize_holm_and_chance_families():
    hp = Hyperparams()
    runs = [row for seed in DEV_SEEDS for row in fake_rows(seed, ARM_ORDER, hp)]
    summary = summarize(runs, DEV_SEEDS, ARM_ORDER)

    assert set(summary['arms']) == set(ARM_ORDER)
    family = summary['paired_holm']['recall_span48']
    assert [r['comparison'] for r in family] == [f'{a} - {b}' for a, b in COMPARISONS]
    assert all(r['df'] == 2 for r in family)
    adjusted = sorted(family, key = lambda r: r['p_raw'])
    assert all(a['p_holm'] <= b['p_holm'] + 1e-12 for a, b in zip(adjusted, adjusted[1:]))
    assert all(r['p_holm'] >= r['p_raw'] for r in family)
    assert len(summary['vs_chance_holm']['recall_span128']) == len(ARM_ORDER)
    assert len(summary['vs_chance_holm']['recall_span51']) == len(ARM_ORDER)
    assert summary['arms'][SALIENCE_MS_ARM]['diagnostics']['bank_hit_span48']['mean'] == 0.5
    assert summary['arms'][BASE_ARM]['diagnostics'] == {}

def test_five_arms_comparisons_and_wave28_spans():
    assert ARM_ORDER == (
        'tmt0_multiscalex3+swa', 'tmt0_multiscalex3+dilated_swa', 'tmt0_multiscalex3+swa+stride_kv',
        'tmt0_multiscalex3+swa+salience_kv', 'tmt0x3+swa+salience_kv',
    )
    assert all(a in ARM_ORDER and b in ARM_ORDER for a, b in COMPARISONS)
    assert COMPARISONS[:4] == (
        (SALIENCE_MS_ARM, BASE_ARM), (SALIENCE_MS_ARM, STRIDE_ARM), (SALIENCE_NARROW_ARM, BASE_ARM), (SALIENCE_NARROW_ARM, STRIDE_ARM),
    )

    # exactly Wave 28's recall spans, off-lattice diagnostics and training/eval protocol
    assert w29.SPANS == w28.SPANS == (16, 48, 80, 128) and w29.DIAG_SPANS == w28.DIAG_SPANS == (51, 75, 99)
    old, new = dataclasses.asdict(w28.Hyperparams()), dataclasses.asdict(Hyperparams())
    for key, value in old.items():
        if key == 'dswa_schedule': continue
        assert new[key] == value, f'hyperparameter {key} drifted from Wave 28'
    assert new['eval_spans'] == w28.SPANS + w28.DIAG_SPANS and new['swa_window'] == 24 and new['kv_slots'] == MAX_SLOTS == 16

def test_arm_config_wiring():
    hp = Hyperparams()
    base = arm_config(BASE_ARM, 48, hp, (10, 20, 5e-3))
    assert base['block_stack'][-1] == 'swa' and 'kv_mode' not in base and base['spread'] == 96

    dilated = arm_config(DILATED_ARM, 48, hp, (10, 20, 5e-3))
    assert dilated['block_stack'][-1] == 'dilated_swa' and dilated['dswa_lags'] == w29.SCHEDULES['geometric'] and 'swa_window' not in dilated

    stride = arm_config(STRIDE_ARM, 48, hp, (10, 20, 5e-3))
    assert stride['block_stack'][-1] == 'salience_kv' and stride['kv_mode'] == MODES['stride'] and stride['spread'] == 96
    for arm, spread in ((SALIENCE_MS_ARM, 96), (SALIENCE_NARROW_ARM, 4)):
        cfg = arm_config(arm, 48, hp, (10, 20, 5e-3))
        assert cfg['kv_mode'] == MODES[hp.kv_variant] and cfg['spread'] == spread and cfg['kv_slots'] == 16 and cfg['swa_window'] == 24

    for variant in MODES:
        cfg = arm_config(SALIENCE_NARROW_ARM, 48, dataclasses.replace(hp, kv_variant = variant), (10, 20, 5e-3))
        assert cfg['kv_mode'] == MODES[variant]
        assert arm_config(STRIDE_ARM, 48, dataclasses.replace(hp, kv_variant = variant), (10, 20, 5e-3))['kv_mode'] == MODES['stride']

def test_parameter_parity_within_2_percent_at_frozen_defaults_and_for_every_variant():
    for variant in MODES:
        hp = Hyperparams(kv_variant = variant)
        assert hp.max_param_spread == 0.02
        configs = build_arm_configs(hp)
        assert tuple(configs) == ARM_ORDER

        counts = {arm: build_stack_model(configs[arm], model_seed = 1).count() for arm in ARM_ORDER}
        for arm in ARM_ORDER:
            assert estimate_params(configs[arm]) == counts[arm], (variant, arm)
            assert len(configs[arm]['block_stack']) == 4
        assert (max(counts.values()) - min(counts.values())) / min(counts.values()) <= 0.02, (variant, counts)

def test_frozen_default_variant_is_registered():
    assert Hyperparams().kv_variant in MODES
    assert w29.DEFAULT_KV_VARIANT == Hyperparams().kv_variant

# Preregistered criterion

def criterion_for(means, hp = None):
    hp = hp or Hyperparams()
    seeds = HELDOUT_SEEDS
    runs = [row for seed in seeds for row in fake_rows(seed, ARM_ORDER, hp, means)]
    return evaluate_criterion(summarize(runs, seeds, ARM_ORDER))

NOISY = (0.1, -0.1, 0.1, -0.1, 0.0)  # zero-sum per-seed offsets: equal mean, large variance -> never significant

PASSING = {
    SALIENCE_NARROW_ARM: {'recall': 0.80, 'in_window': 0.97, 'bpb': 0.40},
    SALIENCE_MS_ARM: {'recall': 0.52, 'in_window': 0.60, 'bpb': 0.46},
    BASE_ARM: {'recall': 0.50, 'in_window': 0.58, 'bpb': 0.45},
    STRIDE_ARM: {'recall': 0.49, 'in_window': 0.58, 'bpb': 0.45},
    DILATED_ARM: {'recall': 0.50, 'in_window': 0.55, 'bpb': 0.45},
}

def test_criterion_passes_only_when_every_clause_holds():
    result = criterion_for(PASSING)
    narrow = result['arms'][SALIENCE_NARROW_ARM]
    assert narrow['passes'] and all(narrow['checks'].values()) and result['wall_broken'] is True
    assert result['arms'][SALIENCE_MS_ARM]['passes'] is False  # +2 pp is neither >60% nor significant after Holm

@pytest.mark.parametrize('clause,override', [
    ('beyond_above_60', {SALIENCE_NARROW_ARM: {'recall': 0.58, 'in_window': 0.97, 'bpb': 0.40}, BASE_ARM: {'recall': 0.40}, STRIDE_ARM: {'recall': 0.40}}),
    ('in_window_at_least_90', {SALIENCE_NARROW_ARM: {'recall': 0.80, 'in_window': 0.80, 'bpb': 0.40}}),
    ('bpb_not_collapsed', {SALIENCE_NARROW_ARM: {'recall': 0.80, 'in_window': 0.97, 'bpb': 0.60}}),
    ('beats_swa_holm', {BASE_ARM: {'recall': lambda seed: 0.80 + NOISY[HELDOUT_SEEDS.index(seed)]}}),  # same mean as the salience arm
    ('beats_stride_holm', {STRIDE_ARM: {'recall': lambda seed: 0.80 + NOISY[HELDOUT_SEEDS.index(seed)]}}),
])
def test_criterion_fails_when_a_single_clause_fails(clause, override):
    result = criterion_for({**PASSING, **override})
    narrow = result['arms'][SALIENCE_NARROW_ARM]
    assert narrow['checks'][clause] is False and narrow['passes'] is False and result['wall_broken'] is False

def test_criterion_requires_a_positive_difference_and_all_arms():
    worse = {**PASSING, SALIENCE_NARROW_ARM: {'recall': 0.20, 'in_window': 0.97, 'bpb': 0.40}}
    assert criterion_for(worse)['arms'][SALIENCE_NARROW_ARM]['checks']['beats_swa_holm'] is False  # significant but the wrong sign

    hp = Hyperparams()
    runs = [row for seed in DEV_SEEDS for row in fake_rows(seed, ARM_ORDER[:3], hp)]
    assert summarize(runs, DEV_SEEDS, ARM_ORDER[:3])['criterion'] is None

# Training / evaluation wiring

def tiny_hp(**overrides):
    base = dict(
        base_dim = 24, swa_heads = 2, swa_head_dim = 4, updates = 2, batch_mult = 2, train_span_max = 30,
        eval_spans = (16, 48, 51), eval_per_span = 8, eval_prose_docs = 1, eval_prose_sentences = 2,
        prose_train_sentences = 1, max_param_spread = 0.12,
    )
    base.update(overrides)
    return Hyperparams(**base)

def test_tiny_end_to_end_dev_run_writes_artifact(tmp_path):
    out = tmp_path / 'dev.json'
    payload = run_benchmark(mode = 'dev', seeds = (11, 22), output_path = out, hp = tiny_hp(), arms = (BASE_ARM, STRIDE_ARM, SALIENCE_NARROW_ARM))

    on_disk = json.loads(out.read_text())
    assert on_disk['mode'] == 'dev' and on_disk['wave'] == 29
    assert len(payload['runs']) == 6
    for row in payload['runs']:
        assert 0.0 <= row['metrics']['recall_span16'] <= 1.0
        assert row['metrics']['prose_bpb'] > 0.0 and row['train_updates_total'] == 2
        assert ('bank_hit_span48' in row['diagnostics']) == ('kv' in row['arm'])
    assert w29.format_summary_table(payload).count('\n') >= 4

@pytest.mark.parametrize('variant', list(MODES))
def test_training_updates_flow_gradients_into_the_memory_bank_and_stay_finite(variant):
    from tmt.runtime.w26_benchmark import build_seed_datasets

    hp = tiny_hp(updates = 4, kv_variant = variant)
    model = build_stack_model(build_arm_configs(hp, (SALIENCE_NARROW_ARM,))[SALIENCE_NARROW_ARM], model_seed = 4)
    block = model.blocks[-1]
    assert isinstance(block, SalienceKVSWABlock)
    before = mx.array(block.mem_bias), mx.array(block.q_proj.weight)

    losses = [train_update(model, batch, grad_clip = 2.0)[0] for batch in build_seed_datasets(11, hp)['batches']]
    assert all(l == l and abs(l) < 1e6 for l in losses)
    assert float(mx.max(mx.abs(block.q_proj.weight - before[1])).item()) > 0.0
    assert float(mx.max(mx.abs(block.mem_bias - before[0])).item()) > 0.0

def test_forward_logits_defers_to_wave28_without_kv_blocks_and_bank_diagnostics_are_consistent():
    hp = Hyperparams()
    model = build_stack_model(build_arm_configs(hp, (BASE_ARM,))[BASE_ARM], model_seed = 3)
    ids = mx.array([[40, 41, 42, 43, 44, 45, 46, 47]], dtype = mx.int32)
    assert float(mx.max(mx.abs(forward_logits(model, ids) - w28.forward_logits(model, ids))).item()) == 0.0

    from tmt.runtime.w26_benchmark import generate_span_episode

    rng = random.Random(5)
    probes = [generate_span_episode(rng, 48, 4, query = i % 4, value = '1234'[i % 4]) for i in range(6)]
    for variant in ('salience', 'stride'):
        model = build_stack_model(build_arm_configs(tiny_hp(kv_variant = variant), (SALIENCE_NARROW_ARM,))[SALIENCE_NARROW_ARM], model_seed = 4)
        result = w29.evaluate_probes(model, probes, 48)
        assert 0.0 <= result['bank_hit'] <= 1.0 and 0.0 <= result['choice_acc'] <= 1.0

def test_stride_control_cannot_address_content():
    """The stride bank's hit set depends on absolute position only, so two different episodes with the same layout agree."""

    model = build_stack_model(build_arm_configs(tiny_hp(kv_variant = 'stride'), (STRIDE_ARM,))[STRIDE_ARM], model_seed = 4)
    block = model.blocks[-1]
    assert block.mode == MODE_STRIDE
    hidden_a = mx.random.normal((1, 90, block.norm.weight.shape[0]))
    hidden_b = mx.random.normal((1, 90, block.norm.weight.shape[0]))
    answer = mx.array([80], dtype = mx.int32)
    for value_pos in (8, 16, 24, 32, 33, 40):
        a = w29.bank_hits(block, hidden_a, answer, mx.array([value_pos], dtype = mx.int32))
        b = w29.bank_hits(block, hidden_b, answer, mx.array([value_pos], dtype = mx.int32))
        assert bool(a.item()) == bool(b.item())

def test_arm_config_types_are_checkpoint_safe():
    from tmt.runtime.checkpoint import validate_config

    hp = Hyperparams()
    for arm in ARM_ORDER:
        validate_config(arm_config(arm, 48, hp, (10, 20, 5e-3)))

def test_every_mode_constant_is_used_by_exactly_one_arm_family():
    assert {ARM_SPECS[a][2] for a in ARM_ORDER} == {None, 'stride', 'learned'}
    assert SALIENCE_ARMS == (SALIENCE_MS_ARM, SALIENCE_NARROW_ARM) and MODE_SALIENCE == MODES['salience']
