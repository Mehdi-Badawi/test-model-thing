from __future__ import annotations

import json
import random
import re
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.w28_benchmark as w28
import tmt.runtime.w29_kv_swa_benchmark as w29
import tmt.runtime.w30_kv_overload_benchmark as w30
from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv_v2 import OverwriteKVSWABlock
from tmt.runtime import w26_benchmark as w26
from tmt.runtime.i48_benchmark import DEV_SEEDS as WAVE25_DEV
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w30_kv_overload_benchmark import (
    ARM_ORDER,
    COMPARISONS,
    DEV_SEEDS,
    DENSE_ARM,
    HELDOUT_SEEDS,
    KS,
    OVERWRITE_ARM,
    SALIENCE_ARM,
    STRIDE_ARM,
    Hyperparams,
    acquire_heldout_lock,
    arm_config,
    build_arm_configs,
    build_seed_datasets,
    bank_reference,
    estimate_params,
    evaluate_criterion,
    run_benchmark,
    summarize,
    verify_seed_split,
)
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]

def test_seed_cohorts_are_fresh_and_disjoint():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (27901, 27912, 27923, 27934, 27945)
    earlier = (
        set(WAVE25_DEV) | set(WAVE25_HELD_OUT) | set(w26.DEV_SEEDS) | set(w26.HELDOUT_SEEDS) | set(w28.DEV_SEEDS) | set(w28.HELDOUT_SEEDS)
        | set(w29.DEV_SEEDS) | set(w29.HELDOUT_SEEDS)
    )
    assert set(HELDOUT_SEEDS).isdisjoint(earlier - set(DEV_SEEDS))
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS) and len(set(HELDOUT_SEEDS)) == 5

    pattern = re.compile(r'(?<![\d.])(' + '|'.join(map(str, HELDOUT_SEEDS)) + r')(?!\d)')
    offenders = []
    for folder in ('src', 'test', 'scripts', 'docs'):
        for path in (REPO / folder).rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.sh', '.md', '.json', '.jsonl'}: continue
            if 'w30' in path.name or 'w30' in path.parent.name or 'salience_kv_v2' in path.name: continue
            if pattern.search(path.read_text(encoding = 'utf-8', errors = 'ignore')): offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], f'held-out seeds already used outside Wave 30: {offenders}'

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
        verify_seed_split(w29.HELDOUT_SEEDS, 'held_out')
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

# Episode generators

@pytest.mark.parametrize('k', KS)
@pytest.mark.parametrize('span', w30.SPANS)
def test_multibind_episodes_place_the_queried_value_exactly_span_back(k, span):
    rng = random.Random(k * 1000 + span)
    for i in range(40):
        full, prompt, answer, meta = w30.multibind_episode(rng, span, k, query = i, value = w30.ANSWER_CHARS[i % 4])
        pos, end = meta['value_pos'], len(prompt) - 1
        assert end - pos == span and full == prompt + answer.encode()
        assert prompt[pos:pos + 1] == answer.encode() and prompt[pos + 1:pos + 2] == b';' and prompt[pos - 1:pos] == prompt[end:end + 1]
        symbols = [c for c in prompt.decode() if c.isupper()]
        assert len(set(symbols[:-1])) == k and symbols.count(symbols[-1]) == 2  # k distinct definitions, the queried symbol appears once more
        body = prompt.decode()
        assert body.count(';') == k and body.count('?') == 1

@pytest.mark.parametrize('code_prob', [0.0, 0.4])
def test_distractor_spans_are_unambiguous_and_exact_length(monkeypatch, code_prob):
    monkeypatch.setattr(w30, 'CODE_PROB', code_prob)
    rng = random.Random(0)
    for length in (0, 1, 7, 33, 120):
        span = w30.distractor(rng, length)
        assert len(span) == length and not any(c.isdigit() or c.isupper() or c in ';?' for c in span)
    has_code = any(any(snippet in w30.distractor(random.Random(s), 200) for snippet in w30.CODE_SNIPPETS) for s in range(5))
    assert has_code == (code_prob > 0.0)
    assert not any(c.isdigit() or c.isupper() or c in ';?' for snippet in w30.CODE_SNIPPETS for c in snippet)

def test_frozen_distractors_are_prose_only():
    assert w30.CODE_PROB == 0.0  # code-like spans made the task unlearnable at the training budget (docs/w30 prereg)

@pytest.mark.parametrize('span', w30.SPANS)
def test_revision_episodes_bind_latest_and_obsolete_values_at_known_positions(span):
    rng = random.Random(span)
    for i in range(60):
        full, prompt, answer, meta = w30.revision_episode(rng, span, True, w30.ANSWER_CHARS[i % 4])
        pos, old, end = meta['value_pos'], meta['old_pos'], len(prompt) - 1
        assert end - pos == span and prompt[pos:pos + 1] == answer.encode() and meta['old_char'] != answer
        assert prompt[old:old + 1] == meta['old_char'].encode() and old < pos
        assert prompt[pos - 1:pos] == prompt[end:end + 1] == prompt[old - 1:old]  # same symbol defined twice, queried once
        assert prompt.decode().count(';') == w30.REVISION_K + w30.REVISION_R
        assert answer == w30.ANSWER_CHARS[i % 4]

    if span in w30.UNREVISED_SPANS:
        for i in range(60):
            full, prompt, answer, meta = w30.revision_episode(rng, span, False, w30.ANSWER_CHARS[i % 4])
            pos, end = meta['value_pos'], len(prompt) - 1
            assert end - pos == span and prompt[pos:pos + 1] == answer.encode() and meta['old_pos'] == -1
            assert prompt.decode().count(prompt.decode()[end]) == 2  # defined exactly once (never revised)

def test_training_sequences_have_consistent_answer_positions():
    rng = random.Random(3)
    for _ in range(20):
        for seq, answers in (w30.multibind_train(rng, 60, 16, 4), w30.revision_train(rng, 40, 4)):
            assert len(answers) == 4
            for pos in answers: assert seq[pos - 0:pos + 1] != b'' and seq[pos + 1:pos + 2].decode() in w30.ANSWER_CHARS and seq[pos + 2:pos + 3] == b';'

def test_ceiling_matches_the_capacity_argument():
    assert [bank_reference(k) for k in KS] == [1.0, 1.0, 1.0, 16 / 24 + 8 / 24 * 0.25]
    assert abs(bank_reference(24) - 0.75) < 1e-12
    assert w30.classify(0.95) == 'holds' and w30.classify(0.75) == 'degraded' and w30.classify(0.4) == 'saturated'

def test_seed_datasets_are_deterministic_and_balanced():
    hp = tiny_hp()
    a, b = build_seed_datasets(11, hp), build_seed_datasets(11, hp)
    assert a['eval_multibind'][(8, 48)] == b['eval_multibind'][(8, 48)] and a['batches'] == b['batches']
    assert build_seed_datasets(22, hp)['eval_multibind'][(8, 48)] != a['eval_multibind'][(8, 48)]
    answers = [ans for _, _, ans, _ in a['eval_multibind'][(16, 48)]]
    assert {answers.count(c) for c in w30.ANSWER_CHARS} == {len(answers) // 4}
    assert set(a['eval_revision']) == set(hp.eval_spans) and set(a['eval_unrevised']) <= set(w30.UNREVISED_SPANS)

# Arms and parameter parity

def test_four_arms_comparisons_and_holm_family_size():
    assert ARM_ORDER == (
        'tmt0_multiscalex3+swa', 'tmt0_multiscalex3+swa+stride_kv', 'tmt0_multiscalex3+swa+salience_kv', 'tmt0_multiscalex3+swa+salience_kv_overwrite',
    )
    assert len(COMPARISONS) == 6 and len(set(COMPARISONS)) == 6 and all(a in ARM_ORDER and b in ARM_ORDER for a, b in COMPARISONS)
    assert set(w30.HOLM_METRICS) >= {f'recall_K{k}_beyond' for k in KS} | {'rev_latest_beyond', 'rev_obsolete_beyond', 'unrev_beyond', 'prose_bpb', 'probe_tokens_per_sec'}
    assert w30.SPANS == w28.SPANS == (16, 48, 80, 128) and w30.KS == (4, 8, 16, 24)

def test_shared_training_protocol_matches_wave29():
    old, new = w29.Hyperparams(), Hyperparams()
    for key in ('base_dim', 'swa_window', 'swa_heads', 'swa_head_dim', 'kv_slots', 'kv_stride', 'batch_mult', 'train_span_min', 'train_span_max',
                'curriculum_frac', 'train_queries', 'context_loss_weight', 'prose_train_sentences', 'grad_clip', 'eval_prose_docs',
                'eval_prose_sentences', 'max_param_spread'):
        assert getattr(new, key) == getattr(old, key), f'{key} drifted from Wave 29'
    assert new.kv_slots == 16 and new.swa_window == 24 and new.max_param_spread == 0.02

def test_arm_config_wiring():
    hp = Hyperparams()
    dense = arm_config(DENSE_ARM, 48, hp, (10, 20, 5e-3))
    assert dense['block_stack'][-1] == 'swa' and 'kv_mode' not in dense and dense['swa_window'] == 24
    stride = arm_config(STRIDE_ARM, 48, hp, (10, 20, 5e-3))
    assert stride['block_stack'][-1] == 'salience_kv' and stride['kv_mode'] == w30.MODES['stride'] and 'kv_ow_milli' not in stride
    sal = arm_config(SALIENCE_ARM, 48, hp, (10, 20, 5e-3))
    assert sal['block_stack'][-1] == 'salience_kv' and sal['kv_mode'] == w30.MODES['salience'] and sal['kv_slots'] == 16
    ow = arm_config(OVERWRITE_ARM, 48, hp, (10, 20, 5e-3))
    assert ow['block_stack'][-1] == 'salience_kv_ow' and ow['kv_ow_milli'] == hp.kv_ow_milli and ow['spread'] == 96

def test_parameter_parity_within_2_percent_and_estimates_are_exact():
    hp = Hyperparams()
    configs = build_arm_configs(hp)
    assert tuple(configs) == ARM_ORDER
    counts = {arm: build_stack_model(configs[arm], model_seed = 1).count() for arm in ARM_ORDER}
    for arm in ARM_ORDER:
        assert estimate_params(configs[arm]) == counts[arm], arm
        assert len(configs[arm]['block_stack']) == 4
    assert (max(counts.values()) - min(counts.values())) / min(counts.values()) <= 0.02, counts
    assert counts[SALIENCE_ARM] == counts[OVERWRITE_ARM] and configs[SALIENCE_ARM]['dim'] == configs[OVERWRITE_ARM]['dim']  # zero extra parameters

def test_arm_config_types_are_checkpoint_safe():
    from tmt.runtime.checkpoint import validate_config

    for arm in ARM_ORDER: validate_config(arm_config(arm, 48, Hyperparams(), (10, 20, 5e-3)))

# Synthetic rows

def fake_diagnostics(hp):
    diag = {'rev_new_in_bank_beyond': 0.9, 'rev_old_in_bank_beyond': 0.1, 'rev_overwrite_hit_beyond': 0.8}
    for k in KS:
        for s in hp.eval_spans:
            diag.update({f'bank_hit_value_K{k}_span{s}': 0.5, f'bank_hit_any3_K{k}_span{s}': 0.6, f'acc_given_hit_K{k}_span{s}': 0.9, f'acc_given_miss_K{k}_span{s}': 0.3})
    return diag

def fake_rows(seed, arms, hp, means = None):
    """Controlled per-arm means: `means[arm]` overrides `{'beyond': {K: p}, 'inwin': p, 'latest': p, 'obsolete': p, 'unrev': p, 'bpb': x}`."""

    means = means or {}
    rng = random.Random(seed)
    rows = []
    for idx, arm in enumerate(arms):
        m = {'beyond': {k: 0.50 for k in KS}, 'inwin': 0.60, 'latest': 0.40, 'obsolete': 0.40, 'unrev': 0.50, 'bpb': 0.45, **means.get(arm, {})}

        def noise(): return 0.004 * rng.random()

        def val(x): return x(seed) if callable(x) else x

        metrics: dict[str, float] = {}
        for k in KS:
            for s in hp.eval_spans: metrics[f'recall_K{k}_span{s}'] = (m['inwin'] if s < 24 else val(m['beyond'][k])) + noise()
            metrics[f'recall_K{k}_beyond'] = val(m['beyond'][k]) + noise()
            metrics[f'recall_K{k}_inwin'] = m['inwin'] + noise()
        for s in hp.eval_spans: metrics[f'rev_latest_span{s}'], metrics[f'rev_obsolete_span{s}'] = val(m['latest']), val(m['obsolete'])
        metrics.update(
            rev_latest_beyond = val(m['latest']) + noise(), rev_obsolete_beyond = val(m['obsolete']) + noise(), rev_latest_inwin = 0.9,
            unrev_beyond = val(m['unrev']) + noise(), prose_bpb = m['bpb'] + noise(), train_tokens_per_sec = 4000.0 + 50 * idx + rng.random(),
            eval_tokens_per_sec = 300.0 + rng.random(), probe_tokens_per_sec = 9000.0 + rng.random(), train_sec = 1.0, final_loss = 1.0,
        )
        half = {'min': 1.0, 'q25': 3.0, 'median': 10.0, 'q75': 30.0, 'max': 96.0}
        rows.append({
            'arm': arm, 'seed': seed, 'dim': 48, 'block_stack': ['tmt0'] * 4, 'param_count': 42000 + idx,
            'train_tokens_total': 1000, 'train_updates_total': 3, 'opt_step': 3, 'metrics': metrics,
            'diagnostics': fake_diagnostics(hp) if 'kv' in arm else {},
            'halflives_init': {'layers': [], 'pooled': half}, 'halflives_final': {'layers': [], 'pooled': half},
        })
    return rows

def test_heldout_single_attempt_end_to_end_with_stub_worker(tmp_path, monkeypatch):
    hp = Hyperparams()
    calls = []

    def stub(args):
        seed, arm, _, hyper = args
        calls.append((seed, arm))
        return next(row for row in fake_rows(seed, ARM_ORDER, hyper) if row['arm'] == arm)

    monkeypatch.setattr(w30, '_run_job', stub)
    out, lock = tmp_path / 'runs' / 'held.json', tmp_path / 'runs' / 'held.lock'

    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert not lock.exists() and not out.exists()
    with pytest.raises(ValidationError, match = 'all arms'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock, arms = ARM_ORDER[:2])
    assert not lock.exists()

    payload = run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == [(seed, arm) for seed in HELDOUT_SEEDS for arm in ARM_ORDER]
    assert lock.exists() and out.exists()
    on_disk = json.loads(out.read_text())
    assert on_disk['seeds'] == list(HELDOUT_SEEDS) and on_disk['wave'] == 30
    family = payload['summary']['paired_holm']['recall_K24_beyond']
    assert len(family) == 6 == payload['summary']['holm_family_size']
    assert all(row['df'] == 4 and row['n'] == 5 for row in family)
    assert set(payload['summary']['paired_holm']) == set(w30.HOLM_METRICS)
    assert payload['summary']['criterion'] is not None and payload['summary']['criterion']['overwrite_wins'] is False

    calls.clear()
    with pytest.raises(ValidationError, match = 'output artifact already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    out.unlink()
    with pytest.raises(ValidationError, match = 'lock already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == [] and not out.exists()

def test_summarize_requires_identical_budgets_and_builds_holm_and_chance_families():
    hp = Hyperparams()
    runs = [row for seed in DEV_SEEDS for row in fake_rows(seed, ARM_ORDER, hp)]
    summary = summarize(runs, DEV_SEEDS, ARM_ORDER)
    family = summary['paired_holm']['rev_latest_beyond']
    assert [r['comparison'] for r in family] == [f'{a} - {b}' for a, b in COMPARISONS]
    adjusted = sorted(family, key = lambda r: r['p_raw'])
    assert all(a['p_holm'] <= b['p_holm'] + 1e-12 for a, b in zip(adjusted, adjusted[1:])) and all(r['p_holm'] >= r['p_raw'] for r in family)
    assert len(summary['vs_chance_holm']['recall_K16_beyond']) == len(ARM_ORDER)
    assert summary['arms'][SALIENCE_ARM]['diagnostics']['bank_hit_value_K4_span48']['mean'] == 0.5 and summary['arms'][DENSE_ARM]['diagnostics'] == {}

    runs[3]['train_tokens_total'] += 1
    with pytest.raises(ValidationError, match = 'training budget mismatch'):
        summarize(runs, DEV_SEEDS, ARM_ORDER)

# Preregistered criterion

def criterion_for(means, hp = None):
    hp = hp or Hyperparams()
    runs = [row for seed in HELDOUT_SEEDS for row in fake_rows(seed, ARM_ORDER, hp, means)]
    return evaluate_criterion(summarize(runs, HELDOUT_SEEDS, ARM_ORDER))

NOISY = (0.1, -0.1, 0.1, -0.1, 0.0)  # zero-sum per-seed offsets: equal mean, large variance -> never significant

def beyond(**per_k): return {k: per_k.get(f'k{k}', 0.9) for k in KS}

PASSING = {
    OVERWRITE_ARM: {'beyond': beyond(), 'latest': 0.90, 'obsolete': 0.03, 'unrev': 0.90, 'bpb': 0.46},
    SALIENCE_ARM: {'beyond': beyond(), 'latest': 0.50, 'obsolete': 0.45, 'unrev': 0.90, 'bpb': 0.45},
    STRIDE_ARM: {'beyond': beyond(k4 = 0.4, k8 = 0.4, k16 = 0.4, k24 = 0.4), 'latest': 0.30, 'obsolete': 0.30, 'unrev': 0.4, 'bpb': 0.45},
    DENSE_ARM: {'beyond': beyond(k4 = 0.3, k8 = 0.3, k16 = 0.3, k24 = 0.3), 'latest': 0.25, 'obsolete': 0.25, 'unrev': 0.3, 'bpb': 0.45},
}

def test_criterion_passes_only_when_every_clause_holds_and_reports_capacity():
    result = criterion_for(PASSING)
    assert result['overwrite']['passes'] and all(result['overwrite']['checks'].values()) and result['overwrite_wins'] is True
    assert set(result['capacity']) == {f'K{k}' for k in KS}
    k24 = result['capacity']['K24']
    assert k24['bank_reference'] == 0.75 and k24[SALIENCE_ARM]['class'] == 'holds' and abs(k24[SALIENCE_ARM]['of_reference'] - 0.9 / 0.75) < 0.01

@pytest.mark.parametrize('clause,override', [
    ('latest_beats_salience_holm', {SALIENCE_ARM: {'beyond': beyond(), 'latest': lambda s: 0.90 + NOISY[HELDOUT_SEEDS.index(s)], 'obsolete': 0.45, 'unrev': 0.90}}),
    ('obsolete_below_salience_holm', {SALIENCE_ARM: {'beyond': beyond(), 'latest': 0.50, 'obsolete': lambda s: 0.03 + NOISY[HELDOUT_SEEDS.index(s)], 'unrev': 0.90}}),
    ('latest_beats_dense_and_stride_holm', {STRIDE_ARM: {'beyond': beyond(), 'latest': lambda s: 0.90 + NOISY[HELDOUT_SEEDS.index(s)], 'obsolete': 0.30, 'unrev': 0.4}}),
    ('no_collateral_damage', {OVERWRITE_ARM: {'beyond': beyond(), 'latest': 0.90, 'obsolete': 0.03, 'unrev': 0.80, 'bpb': 0.46}}),
    ('no_capacity_regression', {OVERWRITE_ARM: {'beyond': beyond(k16 = 0.80), 'latest': 0.90, 'obsolete': 0.03, 'unrev': 0.90, 'bpb': 0.46}}),
    ('bpb_not_collapsed', {OVERWRITE_ARM: {'beyond': beyond(), 'latest': 0.90, 'obsolete': 0.03, 'unrev': 0.90, 'bpb': 0.70}}),
])
def test_criterion_fails_when_a_single_clause_fails(clause, override):
    result = criterion_for({**PASSING, **override})
    assert result['overwrite']['checks'][clause] is False and result['overwrite_wins'] is False

def test_criterion_requires_the_right_sign_and_all_arms():
    wrong = {**PASSING, OVERWRITE_ARM: {'beyond': beyond(), 'latest': 0.20, 'obsolete': 0.60, 'unrev': 0.9, 'bpb': 0.46}}
    checks = criterion_for(wrong)['overwrite']['checks']
    assert checks['latest_beats_salience_holm'] is False and checks['obsolete_below_salience_holm'] is False

    hp = Hyperparams()
    runs = [row for seed in DEV_SEEDS for row in fake_rows(seed, ARM_ORDER[:3], hp)]
    assert summarize(runs, DEV_SEEDS, ARM_ORDER[:3])['criterion'] is None

# Training / evaluation wiring

def tiny_hp(**overrides):
    base = dict(
        base_dim = 24, swa_heads = 2, swa_head_dim = 4, updates = 2, batch_mult = 2, train_span_max = 30, eval_spans = (16, 48),
        eval_per_cell = 8, eval_chunk = 5, eval_prose_docs = 1, eval_prose_sentences = 2, prose_train_sentences = 1, max_param_spread = 0.12,
    )
    base.update(overrides)
    return Hyperparams(**base)

def test_tiny_end_to_end_dev_run_writes_artifact_with_clean_diagnostics(tmp_path):
    out = tmp_path / 'dev.json'
    payload = run_benchmark(mode = 'dev', seeds = (11, 22), output_path = out, hp = tiny_hp(), arms = (DENSE_ARM, STRIDE_ARM, SALIENCE_ARM, OVERWRITE_ARM))

    on_disk = json.loads(out.read_text())
    assert on_disk['mode'] == 'dev' and on_disk['wave'] == 30 and len(payload['runs']) == 8
    for row in payload['runs']:
        m, d = row['metrics'], row['diagnostics']
        assert 0.0 <= m['recall_K24_span48'] <= 1.0 and m['prose_bpb'] > 0.0 and row['train_updates_total'] == 2
        for name in ('train_tokens_per_sec', 'eval_tokens_per_sec', 'probe_tokens_per_sec'): assert m[name] > 0.0
        assert 0.0 <= m['rev_latest_span48'] + m['rev_obsolete_span48'] <= 1.0  # latest and obsolete are disjoint predictions
        if 'kv' in row['arm']:
            assert 0.0 <= d['bank_hit_value_K8_span48'] <= d['bank_hit_any3_K8_span48'] <= 1.0
            assert 0.0 <= d['rev_overwrite_hit_span48'] <= min(d['rev_new_in_bank_span48'], 1.0 - d['rev_old_in_bank_span48']) + 1e-9
        else: assert d == {}
    assert w30.format_summary_table(payload).count('\n') >= 5

def test_report_script_renders_the_dev_artifact(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location('w30_report', REPO / 'scripts' / 'w30_report.py')
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)

    hp = Hyperparams()
    runs = [row for seed in HELDOUT_SEEDS for row in fake_rows(seed, ARM_ORDER, hp, PASSING)]
    payload = {
        'seeds': list(HELDOUT_SEEDS), 'hyperparams': {**json.loads(json.dumps(hp.__dict__)), 'eval_spans': list(hp.eval_spans)}, 'wall_sec': 1.0, 'workers': 3,
        'summary': summarize(runs, HELDOUT_SEEDS, ARM_ORDER), 'runs': runs,
    }
    text = report.render(payload, True)
    assert 'overwrite_wins' in text and 'Capacity' in text and '#### `recall_K24_beyond`' in text and 'Per-seed' in text

@pytest.mark.parametrize('arm', [STRIDE_ARM, SALIENCE_ARM, OVERWRITE_ARM])
def test_training_updates_flow_gradients_into_the_bank_and_stay_finite(arm):
    hp = tiny_hp(updates = 4)
    model = build_stack_model(build_arm_configs(hp, (arm,))[arm], model_seed = 4)
    block = model.blocks[-1]
    before = mx.array(block.mem_bias), mx.array(block.q_proj.weight)

    losses = [w30.train_update(model, batch, grad_clip = 2.0)[0] for batch in build_seed_datasets(11, hp)['batches']]
    assert all(l == l and abs(l) < 1e6 for l in losses)
    assert float(mx.max(mx.abs(block.q_proj.weight - before[1])).item()) > 0.0
    assert float(mx.max(mx.abs(block.mem_bias - before[0])).item()) > 0.0

def test_forward_logits_dispatches_by_block_and_is_causal_at_model_level():
    hp = tiny_hp()
    ids = mx.array([[40 + (7 * i) % 50 for i in range(130)]], dtype = mx.int32)
    cut = 90
    other = mx.array(ids)
    other[:, cut + 1:] = (other[:, cut + 1:] + 5) % 90 + 33

    base = build_stack_model(build_arm_configs(hp, (DENSE_ARM,))[DENSE_ARM], model_seed = 3)
    assert float(mx.max(mx.abs(w30.forward_logits(base, ids) - w28.forward_logits(base, ids))).item()) == 0.0

    for arm in (SALIENCE_ARM, OVERWRITE_ARM):
        model = build_stack_model(build_arm_configs(hp, (arm,))[arm], model_seed = 3)
        a, b = w30.forward_logits(model, ids)[0], w30.forward_logits(model, other)[0]
        assert float(mx.max(mx.abs(a[:cut + 1] - b[:cut + 1])).item()) == 0.0, arm  # 0.0 future-token causality at model level
        assert float(mx.max(mx.abs(a[cut + 1:] - b[cut + 1:])).item()) > 0.0

        model.reset()
        stepped = mx.stack([model.step(mx.array(int(t)), frozen = True)[1][0] for t in ids[0].tolist()])
        assert float(mx.max(mx.abs(a - stepped)).item()) <= 1e-4, f'{arm}: model-level batched vs step parity'

def test_overwrite_block_is_the_model_block_for_the_overwrite_arm():
    model = build_stack_model(build_arm_configs(tiny_hp(), (OVERWRITE_ARM,))[OVERWRITE_ARM], model_seed = 4)
    assert isinstance(model.blocks[-1], OverwriteKVSWABlock) and model.blocks[-1].threshold == 0.95

def test_score_cell_separates_bank_retrieval_from_other_routes():
    """The Wave 29 'undercount' fix: accuracy conditional on bank hit/miss is reported, so non-bank routes are visible."""

    probes = [(b'', b'', '1', {'old_char': '2'}), (b'', b'', '1', {'old_char': '2'}), (b'', b'', '3', {'old_char': '1'}), (b'', b'', '4', {'old_char': '1'})]
    result = {
        'pred': [0, 1, 2, 0], 'truth': [0, 0, 2, 3],
        'flags': {'value': [True, False, True, False], 'key': [False, True, False, False], 'sep': [False, False, False, True], 'old': [True, False, False, False]},
    }
    cell = w30.score_cell(result, probes, revised = True)
    assert cell['acc'] == 0.5 and cell['obsolete'] == 0.5  # predictions 0,1,2,0 vs obsolete indices 1,1,0,0 match at episodes 1 and 3
    assert cell['bank_hit_value'] == 0.5 and cell['bank_hit_any3'] == 1.0
    assert cell['acc_given_hit'] == 1.0 and cell['acc_given_miss'] == 0.0 and cell['n_hit'] == 2.0 and cell['n_miss'] == 2.0
    assert cell['old_in_bank'] == 0.25 and cell['overwrite_hit'] == 0.25  # latest present & obsolete evicted only for episode 2

def test_frozen_defaults_are_the_dev_calibrated_values():
    hp = Hyperparams()
    assert (hp.lr, hp.updates, hp.batch_mult, hp.kv_ow_milli, hp.k_curriculum, hp.train_ks, hp.revision_frac) == (8e-3, 800, 8, 950, True, KS, 0.25)
    assert hp.eval_per_cell == 128 and hp.eval_spans == w30.SPANS and w30.REVISION_K == 8 and w30.REVISION_R == 4
    assert w30.DEFAULT_OW_MILLI == 950 if hasattr(w30, 'DEFAULT_OW_MILLI') else True

def _load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_score_cell_conditional_accuracy_is_none_when_the_conditioning_set_is_empty():
    probes = [(b'', b'', '1', {'old_char': '2'})] * 2
    all_hit = w30.score_cell({'pred': [0, 1], 'truth': [0, 0], 'flags': {'value': [True, True], 'key': [False] * 2, 'sep': [False] * 2, 'old': [False] * 2}}, probes, revised = False)
    assert all_hit['acc_given_miss'] is None and all_hit['n_miss'] == 0.0 and all_hit['acc_given_hit'] == 0.5 and all_hit['n_hit'] == 2.0
    all_miss = w30.score_cell({'pred': [0, 1], 'truth': [0, 0], 'flags': {'value': [False, False], 'key': [False] * 2, 'sep': [False] * 2, 'old': [False] * 2}}, probes, revised = False)
    assert all_miss['acc_given_hit'] is None and all_miss['acc_given_miss'] == 0.5

def test_summarize_averages_conditional_accuracy_only_over_seeds_with_misses():
    """Four zero-miss seeds and one seed with a single (correct) miss: 1/1 = 100%, not (1 + 0 + 0 + 0 + 0) / 5 or 20%."""

    hp = Hyperparams()
    runs = [row for seed in HELDOUT_SEEDS for row in fake_rows(seed, ARM_ORDER, hp, PASSING)]
    name = 'K4_span48'
    for row in runs:
        if row['arm'] != OVERWRITE_ARM: continue
        single = row['seed'] == HELDOUT_SEEDS[0]
        row['diagnostics'].update({f'acc_given_miss_{name}': 1.0 if single else None, f'n_miss_{name}': 1.0 if single else 0.0,
                                   f'acc_given_hit_{name}': 1.0, f'n_hit_{name}': 127.0 if single else 128.0})
    d = summarize(runs, HELDOUT_SEEDS, ARM_ORDER)['arms'][OVERWRITE_ARM]['diagnostics']
    assert d[f'acc_given_miss_{name}']['mean'] == 1.0 and d[f'acc_given_miss_{name}']['n_total'] == 1 and d[f'acc_given_miss_{name}']['n_seeds_defined'] == 1
    assert d[f'acc_given_hit_{name}']['n_total'] == 127 + 128 * (len(HELDOUT_SEEDS) - 1)

    report = _load_script('w30_report')
    cell = report.cond_acc(d, f'acc_given_miss_{name}', f'n_miss_{name}')
    assert cell == '100.0% (1/1 misses)'
    for row in runs:
        if row['arm'] == OVERWRITE_ARM: row['diagnostics'].update({f'acc_given_miss_{name}': None, f'n_miss_{name}': 0.0})
    d0 = summarize(runs, HELDOUT_SEEDS, ARM_ORDER)['arms'][OVERWRITE_ARM]['diagnostics']
    assert d0[f'acc_given_miss_{name}']['mean'] is None and report.cond_acc(d0, f'acc_given_miss_{name}', f'n_miss_{name}') == 'n/a (0 misses)'

def test_holm_table_omits_the_rank_local_holm_adjusted_ci_and_explains_the_unadjusted_ci():
    report = _load_script('w30_report')
    row = {'arm_a': 'tmt0_multiscalex3+swa+salience_kv', 'arm_b': 'tmt0_multiscalex3+swa+stride_kv', 'mean_diff': 0.4, 'ci95_low': 0.0134, 'ci95_high': 0.8585, 't_stat': 2.9,
           'p_raw': 0.0443, 'p_holm': 0.05618, 'holm_significant': False, 'wins': 4, 'losses': 1, 'ties': 0}
    text = '\n'.join(report.holm_table([row], 100, 'pp', '{:.2f}'))
    assert 'Holm-Adjusted CI' not in text and 'holm_ci' not in text
    assert '| Comparison | Mean Diff (pp) | 95% Paired CI | t | p_raw | p_holm | Sig | W/L/T |' in text
    assert 'unadjusted' in text and 'step-down `p_holm`' in text and '0.05618' in text

@pytest.mark.parametrize('flags', [['--workers', '3', '--workers', '9'], ['--workers=9'], ['--workers', '9', '--workers', '3'], ['--workers=3', '--workers=0'],
                                   ['--workers'], ['--workers', 'x'], ['--workers='], ['--workers=2', '--workers', '5']])
def test_cap_workers_rejects_any_out_of_range_or_invalid_occurrence(flags):
    run = _load_script('w30_kv_overload_run')
    with pytest.raises(SystemExit): run.cap_workers(list(flags))

def test_cap_workers_accepts_valid_forms_and_defaults():
    run = _load_script('w30_kv_overload_run')
    assert run.cap_workers(['--seeds', '1']) == ['--seeds', '1', '--workers', str(run.MAX_WORKERS)]
    assert run.cap_workers(['--workers', '3']) == ['--workers', '3'] and run.cap_workers(['--workers=4', '--workers', '1']) == ['--workers=4', '--workers', '1']

@pytest.mark.parametrize('flags', [['--work=9'], ['--workers', '3', '--work=9'], ['--work', '9'], ['--w=2'], ['--wor', '3'], ['--workers=3', '--worker=9']])
def test_cap_workers_rejects_abbreviated_workers_options(flags):
    run = _load_script('w30_kv_overload_run')
    with pytest.raises(SystemExit): run.cap_workers(list(flags))

@pytest.mark.parametrize('argv', [['--workers', '3', '--work=9'], ['--work=9'], ['--workers=3', '--wor', '9']])
def test_benchmark_parser_has_no_prefix_abbreviation(argv, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc: w30.main(['--mode', 'dev', '--output', str(tmp_path / 'o.json'), *argv])
    assert exc.value.code == 2 and 'unrecognized arguments' in capsys.readouterr().err

@pytest.mark.parametrize('workers', [0, 5, 9, -1])
def test_run_benchmark_rejects_workers_outside_the_cap(workers, tmp_path):
    assert w30.MAX_WORKERS == 4
    with pytest.raises(ValidationError): run_benchmark(mode = 'dev', seeds = DEV_SEEDS, output_path = tmp_path / 'o.json', workers = workers)

def test_zero_hit_conditional_accuracy_is_undefined_and_rendered_as_n_a():
    probes = [(b'', b'', '1', {'old_char': '2'})] * 3
    cell = w30.score_cell({'pred': [0, 1, 2], 'truth': [0, 0, 0], 'flags': {'value': [False] * 3, 'key': [True] * 3, 'sep': [False] * 3, 'old': [False] * 3}}, probes, revised = False)
    assert cell['acc_given_hit'] is None and cell['n_hit'] == 0.0 and cell['n_miss'] == 3.0 and cell['acc_given_miss'] == pytest.approx(1 / 3)
    report = _load_script('w30_report')
    assert report.cond_acc({'acc_given_hit_K4': {'mean': None, 'values': [None]}, 'n_hit_K4': {'values': [0.0]}}, 'acc_given_hit_K4', 'n_hit_K4') == 'n/a (0 hits)'
    assert report.cond_acc({'acc_given_hit_K4': {'mean': 0.0, 'values': [0.0]}, 'n_hit_K4': {'values': [0.0]}}, 'acc_given_hit_K4', 'n_hit_K4') == 'n/a (0 hits)'
    assert report.cond_acc({'acc_given_hit_K4': {'mean': 0.5, 'values': [0.5]}, 'n_hit_K4': {'values': [4.0]}}, 'acc_given_hit_K4', 'n_hit_K4') == '50.0% (2/4 hits)'
