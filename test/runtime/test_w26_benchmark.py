from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest

import tmt.runtime.w26_benchmark as w26
from tmt.model.hybrid import build_stack_model
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w26_benchmark import (
    ARM_ORDER,
    COMPARISONS,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    SPANS,
    SWA_WINDOW,
    Hyperparams,
    acquire_heldout_lock,
    arm_config,
    build_arm_configs,
    build_seed_datasets,
    collect_halflives,
    estimate_params,
    generate_span_episode,
    generate_span_train,
    quantiles,
    run_benchmark,
    span_layout,
    summarize,
    verify_seed_split,
)
from tmt.util.validation import ValidationError

def test_seed_cohorts_and_guards():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (26201, 26212, 26223, 26234, 26245)
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS)
    assert set(WAVE25_HELD_OUT).isdisjoint(HELDOUT_SEEDS)

    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(ValidationError, match = 'forbidden in dev'):
        verify_seed_split((11, 26201), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split((26201, 26212), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(tuple(reversed(HELDOUT_SEEDS)), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split(DEV_SEEDS, 'held_out')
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
        metrics = {f'recall_span{s}': 0.25 + 0.1 * rng.random() + (0.5 if s < SWA_WINDOW and 'swa' in arm else 0.0) for s in hp.eval_spans}
        metrics.update({f'exact_span{s}': metrics[f'recall_span{s}'] for s in hp.eval_spans})
        metrics['recall_in_window'] = metrics['recall_span16']
        metrics['recall_beyond'] = 0.5 * (metrics['recall_span48'] + metrics['recall_span80'])
        metrics.update(prose_bpb = 2.0 + rng.random() + 0.01 * k, train_tokens_per_sec = 4000.0 + 50 * k + rng.random(),
                       eval_tokens_per_sec = 1000.0 + rng.random(), train_sec = 1.0, final_loss = 1.0)
        half = {'min': 1.0, 'q25': 3.0, 'median': 10.0, 'q75': 30.0, 'max': 96.0}
        rows.append({
            'arm': arm, 'seed': seed, 'dim': 56, 'block_stack': ['tmt0'] * 4, 'param_count': 42000 + k,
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

    monkeypatch.setattr(w26, '_run_seed_worker', stub)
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
    holm = payload['summary']['paired_holm']['recall_span16']
    assert len(holm) == len(COMPARISONS)
    assert all(row['df'] == 4 and row['n'] == 5 for row in holm)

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
    family = summary['paired_holm']['recall_span16']
    assert [r['comparison'] for r in family] == [f'{a} - {b}' for a, b in COMPARISONS]
    assert all(r['df'] == 2 for r in family)
    adjusted = sorted(family, key = lambda r: r['p_raw'])
    assert all(a['p_holm'] <= b['p_holm'] + 1e-12 for a, b in zip(adjusted, adjusted[1:]))
    assert all(r['p_holm'] >= r['p_raw'] for r in family)
    assert len(summary['vs_chance_holm']['recall_span80']) == len(ARM_ORDER)

def test_parameter_parity_within_3_percent_at_defaults():
    hp = Hyperparams()
    configs = build_arm_configs(hp)
    assert tuple(configs) == ARM_ORDER

    counts = {arm: build_stack_model(configs[arm], model_seed = 1).count() for arm in ARM_ORDER}
    for arm in ARM_ORDER:
        assert estimate_params(configs[arm]) == counts[arm], arm
        assert len(configs[arm]['block_stack']) == 4
        if 'complex_rot' in configs[arm]['block_stack']: assert configs[arm]['dim'] % 2 == 0
    assert (max(counts.values()) - min(counts.values())) / min(counts.values()) <= 0.03

    assert configs['tmt0']['spread'] == 4 and configs['tmt0_multiscale']['spread'] == 96
    assert configs['tmt0']['dim'] == configs['tmt0_multiscale']['dim'] == hp.base_dim
    for arm in ('tmt0x3+swa', 'tmt0_multiscalex3+swa', 'complex_rotx3+swa'):
        assert configs[arm]['block_stack'][-1] == 'swa' and configs[arm]['swa_window'] == SWA_WINDOW == 24
    assert configs['complex_rotx3+swa']['block_stack'] == ('complex_rot', 'complex_rot', 'complex_rot', 'swa')
    assert configs['complex_rot']['rot_halflife_max'] == 96.0

def test_spans_straddle_the_swa_window():
    assert SPANS == (16, 48, 80)
    assert SPANS[0] < SWA_WINDOW < SPANS[1] < SPANS[2]

@pytest.mark.parametrize('span', [8, 16, 24, 48, 80, 96])
def test_span_layout_places_queried_value_exactly_span_tokens_before_the_query(span):
    rng = random.Random(span)
    for _ in range(200):
        prefix, fill, keys, vals, q = span_layout(rng, span, 4)
        binding = f'{keys[q]}{vals[q]};'
        assert prefix.count(binding) == 1
        value_pos = prefix.index(binding) + 1
        query_pos = len(prefix)  # index of the query-key token (the answer-prediction position)
        assert query_pos - value_pos == span
        assert prefix.endswith('?') and fill >= 0
        assert len(set(keys)) == 4

def test_span_episode_answer_and_training_positions():
    rng = random.Random(1)
    for span in SPANS:
        for i in range(32):
            full, prompt, answer = generate_span_episode(rng, span, 4, query = i // 4, value = '1234'[i % 4])
            assert answer == '1234'[i % 4]
            assert full == prompt + answer.encode()
            assert chr(prompt[-1]) in 'abcdefgh' and chr(prompt[-2]) == '?'

    for span in (8, 40, 96):
        seq, answers = generate_span_train(rng, span, 4, 3)
        assert len(answers) == 3
        text = seq.decode()
        for pos in answers:
            assert chr(seq[pos + 1]) in '1234' and text[pos - 1] == '?'

def test_eval_probes_are_balanced_and_seed_deterministic():
    hp = Hyperparams(updates = 3, batch_mult = 2, eval_per_span = 64, eval_prose_docs = 2)
    a, b, c = build_seed_datasets(26201, hp), build_seed_datasets(26201, hp), build_seed_datasets(26212, hp)

    assert a['batches'] == b['batches'] and a['eval_prose'] == b['eval_prose']
    assert a['eval_assoc'][48] == b['eval_assoc'][48]
    assert a['eval_assoc'][48] != c['eval_assoc'][48]

    for span in SPANS:
        answers = Counter(ans for _, _, ans in a['eval_assoc'][span])
        assert set(answers) == set('1234') and set(answers.values()) == {16}
        keys = Counter(prompt[-1] for _, prompt, _ in a['eval_assoc'][span])
        assert len(keys) >= 4

    def sentences(text: bytes) -> set[str]:
        return {part.strip() for part in text.decode().split('.') if part.strip()}

    train_sentences: set[str] = set()
    for batch in a['batches']:
        for inputs, targets, _ in batch[1::2]:  # prose examples sit at odd positions
            train_sentences |= sentences(bytes(inputs) + bytes([targets[-1]]))
    eval_sentences = set().union(*(sentences(doc) for doc in a['eval_prose']))
    assert train_sentences and eval_sentences
    assert train_sentences.isdisjoint(eval_sentences)
    assert len(a['batches']) == 3 and all(len(batch) == 4 for batch in a['batches'])

def test_quantiles_and_collect_halflives_report_log_spaced_spectra():
    assert quantiles([1.0, 2.0, 3.0, 4.0, 5.0]) == {'min': 1.0, 'q25': 2.0, 'median': 3.0, 'q75': 4.0, 'max': 5.0}

    hp = Hyperparams(base_dim = 56, max_param_spread = 0.05)
    cfgs = build_arm_configs(hp)

    multiscale = collect_halflives(build_stack_model(cfgs['tmt0_multiscale'], model_seed = 1))
    narrow = collect_halflives(build_stack_model(cfgs['tmt0'], model_seed = 1))
    complex_rot = collect_halflives(build_stack_model(cfgs['complex_rotx3+swa'], model_seed = 1))

    assert multiscale['pooled']['min'] == pytest.approx(1.0, rel = 1e-3)
    assert multiscale['pooled']['max'] == pytest.approx(96.0, rel = 1e-2)
    assert narrow['pooled']['max'] == pytest.approx(4.0, rel = 1e-2)
    assert len(multiscale['layers']) == 4 and len(complex_rot['layers']) == 3
    assert complex_rot['pooled']['max'] == pytest.approx(96.0, rel = 1e-3)
    assert all(layer['kind'] == 'complex_rot' for layer in complex_rot['layers'])

def test_tiny_end_to_end_dev_run_writes_artifact(tmp_path):
    hp = Hyperparams(
        base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4, updates = 2, batch_mult = 2,
        train_span_max = 30, eval_spans = (8, 20), eval_per_span = 8, eval_prose_docs = 1, eval_prose_sentences = 2,
        prose_train_sentences = 1, max_param_spread = 0.12,
    )
    out = tmp_path / 'dev.json'
    payload = run_benchmark(mode = 'dev', seeds = (11, 22), output_path = out, hp = hp, arms = ('tmt0', 'tmt0_multiscale', 'complex_rotx3+swa'))

    on_disk = json.loads(out.read_text())
    assert on_disk['mode'] == 'dev' and on_disk['wave'] == 26
    assert len(payload['runs']) == 6
    for row in payload['runs']:
        assert 0.0 <= row['metrics']['recall_span8'] <= 1.0
        assert row['metrics']['prose_bpb'] > 0.0
        assert row['train_updates_total'] == 2
        assert row['halflives_init']['pooled']['max'] >= row['halflives_init']['pooled']['min']
    assert w26.format_summary_table(payload).count('\n') >= 4

def test_arm_config_types_are_checkpoint_safe():
    from tmt.runtime.checkpoint import validate_config

    hp = Hyperparams()
    for arm in ARM_ORDER:
        validate_config(arm_config(arm, 56 if 'complex_rot' not in arm else 54, hp, (10, 20, 5e-3)))
