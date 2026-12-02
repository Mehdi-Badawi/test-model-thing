from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

import tmt.runtime.w28_benchmark as w28
from tmt.model.dilated import SCHEDULES, TAP_BUDGET
from tmt.model.hybrid import build_stack_model
from tmt.runtime import w26_benchmark as w26
from tmt.runtime.i48_benchmark import DEV_SEEDS as WAVE25_DEV
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w28_benchmark import (
    ARM_ORDER,
    COMPARISONS,
    DEV_SEEDS,
    DIAG_SPANS,
    HELDOUT_SEEDS,
    SPANS,
    SWA_WINDOW,
    Hyperparams,
    acquire_heldout_lock,
    arm_config,
    build_arm_configs,
    estimate_params,
    run_benchmark,
    summarize,
    verify_seed_split,
)
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]

def test_seed_cohorts_are_fresh_and_disjoint():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (27001, 27012, 27023, 27034, 27045)
    earlier = set(WAVE25_DEV) | set(WAVE25_HELD_OUT) | set(w26.DEV_SEEDS) | set(w26.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(earlier)
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS)
    assert len(set(HELDOUT_SEEDS)) == 5

    # no source/test/script/doc file other than the Wave 28 ones may mention a held-out seed as an integer token
    pattern = re.compile(r'(?<![\d.])(' + '|'.join(map(str, HELDOUT_SEEDS)) + r')(?!\d)')
    offenders = []
    for folder in ('src', 'test', 'scripts', 'docs'):
        for path in (REPO / folder).rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.sh', '.md', '.json', '.jsonl'}: continue
            if 'w28' in path.name or 'w28' in path.parent.name: continue
            if pattern.search(path.read_text(encoding = 'utf-8', errors = 'ignore')): offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], f'held-out seeds already used outside Wave 28: {offenders}'

def test_seed_split_guards():
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(ValidationError, match = 'forbidden in dev'):
        verify_seed_split((11, 27001), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split((27001, 27012), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(tuple(reversed(HELDOUT_SEEDS)), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(w26.HELDOUT_SEEDS, 'held_out')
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

def fake_rows(seed, arms, hp):
    rng = random.Random(seed)
    rows = []
    for k, arm in enumerate(arms):
        metrics = {f'recall_span{s}': 0.25 + 0.1 * rng.random() for s in hp.eval_spans}
        metrics.update({f'exact_span{s}': metrics[f'recall_span{s}'] for s in hp.eval_spans})
        metrics['recall_in_window'] = metrics['recall_span16']
        metrics['recall_beyond'] = sum(metrics[f'recall_span{s}'] for s in (48, 80, 128)) / 3
        metrics['recall_offlattice'] = sum(metrics[f'recall_span{s}'] for s in DIAG_SPANS) / len(DIAG_SPANS)
        metrics['recall_primary'] = sum(metrics[f'recall_span{s}'] for s in SPANS) / len(SPANS)
        metrics.update(prose_bpb = 2.0 + rng.random() + 0.01 * k, train_tokens_per_sec = 4000.0 + 50 * k + rng.random(),
                       eval_tokens_per_sec = 1000.0 + rng.random(), train_sec = 1.0, final_loss = 1.0)
        half = {'min': 1.0, 'q25': 3.0, 'median': 10.0, 'q75': 30.0, 'max': 96.0}
        rows.append({
            'arm': arm, 'seed': seed, 'dim': 48, 'block_stack': ['tmt0'] * 4, 'param_count': 42000 + k,
            'train_tokens_total': 1000, 'train_updates_total': 3, 'opt_step': 3, 'metrics': metrics,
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

    monkeypatch.setattr(w28, '_run_seed_worker', stub)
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
    assert json.loads(out.read_text())['seeds'] == list(HELDOUT_SEEDS)
    assert payload['dswa_lags'] == list(SCHEDULES[hp.dswa_schedule])
    holm = payload['summary']['paired_holm']['recall_span128']
    assert len(holm) == len(COMPARISONS)
    assert all(row['df'] == 4 and row['n'] == 5 for row in holm)
    assert set(payload['summary']['paired_holm']) == set(w28.HOLM_METRICS)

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

def test_five_arms_comparisons_and_spans():
    assert ARM_ORDER == (
        'tmt0', 'tmt0x3+swa', 'tmt0_multiscalex3+swa', 'tmt0x3+dilated_swa', 'tmt0_multiscalex3+dilated_swa',
    )
    assert all(a in ARM_ORDER and b in ARM_ORDER for a, b in COMPARISONS)
    assert COMPARISONS[0] == ('tmt0x3+dilated_swa', 'tmt0x3+swa')  # preregistered primary contrasts first
    assert COMPARISONS[1] == ('tmt0_multiscalex3+dilated_swa', 'tmt0_multiscalex3+swa')

    assert SPANS == (16, 48, 80, 128) and SPANS[0] < SWA_WINDOW < SPANS[1] < SPANS[2] < SPANS[3]
    assert all(s % 2 == 1 for s in DIAG_SPANS) and set(DIAG_SPANS).isdisjoint(SPANS)
    assert Hyperparams().eval_spans == SPANS + DIAG_SPANS

def test_parameter_parity_within_2_percent_at_frozen_defaults():
    hp = Hyperparams()
    assert hp.max_param_spread == 0.02
    configs = build_arm_configs(hp)
    assert tuple(configs) == ARM_ORDER

    counts = {arm: build_stack_model(configs[arm], model_seed = 1).count() for arm in ARM_ORDER}
    for arm in ARM_ORDER:
        assert estimate_params(configs[arm]) == counts[arm], arm
        assert len(configs[arm]['block_stack']) == 4
    assert (max(counts.values()) - min(counts.values())) / min(counts.values()) <= 0.02

    assert configs['tmt0']['spread'] == configs['tmt0x3+swa']['spread'] == configs['tmt0x3+dilated_swa']['spread'] == 4
    assert configs['tmt0_multiscalex3+swa']['spread'] == configs['tmt0_multiscalex3+dilated_swa']['spread'] == 96
    for arm in ('tmt0x3+swa', 'tmt0_multiscalex3+swa'):
        assert configs[arm]['block_stack'][-1] == 'swa' and configs[arm]['swa_window'] == SWA_WINDOW == 24
    for arm in ('tmt0x3+dilated_swa', 'tmt0_multiscalex3+dilated_swa'):
        lags = configs[arm]['dswa_lags']
        assert configs[arm]['block_stack'][-1] == 'dilated_swa'
        assert len(lags) <= TAP_BUDGET == 24 and lags[-1] >= 96 and min(lags) == 0
        assert configs[arm]['swa_heads'] == configs['tmt0x3+swa']['swa_heads'] and configs[arm]['dim'] == configs['tmt0x3+swa']['dim']

def test_frozen_schedule_is_a_registered_24_tap_schedule_reaching_128():
    hp = Hyperparams()
    assert hp.dswa_schedule in SCHEDULES and hp.dswa_schedule != 'dense24'
    lags = SCHEDULES[hp.dswa_schedule]
    assert len(lags) == 24 and lags[-1] >= 128 - 32 and all(l >= 0 for l in lags)

def test_tiny_end_to_end_dev_run_writes_artifact(tmp_path):
    hp = Hyperparams(
        base_dim = 24, swa_heads = 2, swa_head_dim = 4, updates = 2, batch_mult = 2, train_span_max = 30,
        eval_spans = (16, 48, 51), eval_per_span = 8, eval_prose_docs = 1, eval_prose_sentences = 2,
        prose_train_sentences = 1, max_param_spread = 0.12,
    )
    out = tmp_path / 'dev.json'
    arms = ('tmt0', 'tmt0x3+swa', 'tmt0_multiscalex3+dilated_swa')
    payload = run_benchmark(mode = 'dev', seeds = (11, 22), output_path = out, hp = hp, arms = arms)

    on_disk = json.loads(out.read_text())
    assert on_disk['mode'] == 'dev' and on_disk['wave'] == 28
    assert len(payload['runs']) == 6
    for row in payload['runs']:
        assert 0.0 <= row['metrics']['recall_span16'] <= 1.0
        assert row['metrics']['prose_bpb'] > 0.0
        assert row['train_updates_total'] == 2
    assert w28.format_summary_table(payload).count('\n') >= 4

def test_arm_config_types_are_checkpoint_safe():
    from tmt.runtime.checkpoint import validate_config

    hp = Hyperparams()
    for arm in ARM_ORDER:
        validate_config(arm_config(arm, 48, hp, (10, 20, 5e-3)))
