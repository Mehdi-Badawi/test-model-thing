from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.hybrid import (
    ARM_ORDER,
    HYBRID_ARMS,
    CausalSWABlock,
    build_matched_stack_configs,
    build_stack_model,
    estimate_stack_params,
)
from tmt.model.model import Model
from tmt.runtime.i48_benchmark import (
    ANSWER_CHARS,
    ANSWER_TOKENS,
    DEV_SEEDS,
    HELD_OUT_SEEDS,
    MULTIHOP_BRIDGES,
    BenchmarkHyperparams,
    build_seed_datasets,
    evaluate_assoc_probes,
    evaluate_multihop_probes,
    forward_sequence_logits,
    guard_output_path,
    holm_bonferroni,
    paired_t_summary,
    student_t_critical,
    student_t_two_sided_p,
    verify_seed_split,
)
from tmt.util.validation import ValidationError

HYBRID_ONLY = ('tmt0x3+swa', 'gdnx3+swa', 'cmsx3+swa')

def test_swa_registry_and_fresh_import():
    assert BLOCKS['swa'] is CausalSWABlock
    assert tuple(HYBRID_ARMS.keys()) == ARM_ORDER

    src = Path(__file__).resolve().parents[2] / 'src'
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(src), env.get('PYTHONPATH', '')])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    code = '\n'.join([
        'from tmt.model.hybrid import CausalSWABlock',
        'from tmt.model.blocks import BLOCKS',
        'assert BLOCKS["swa"] is CausalSWABlock',
    ])
    result = subprocess.run([sys.executable, '-c', code], env = env, capture_output = True, text = True)
    assert result.returncode == 0, result.stderr

def test_swa_block_schema_and_causal_masking():
    block = CausalSWABlock(
        {'dim': 8, 'spread': 8, 'swa_window': 6, 'swa_heads': 2, 'swa_head_dim': 4},
        {'vocab': 257},
    )
    block.create_schema()

    assert block.statefields == ('window_x', 'window_filled', 'readout')
    assert block.tracefields == ()
    trainable = {name for name, _ in util.tree_flatten(block.trainable_parameters())}
    assert trainable.isdisjoint(set(block.fields()))
    assert 'rel_bias' in trainable

    # Unfilled window slots must contribute exact 0.0 even if corrupted before masking
    vec0 = mx.array([0.5, -0.25, 0.75, 0.1, -0.6, 0.3, 0.2, -0.4])
    pred_clean, state_clean, aux_clean = block({'enc': vec0, 'x': vec0}, block.probe())
    weights = aux_clean['weights']
    assert mx.all(weights[:, :-1] == 0.0).item()
    assert mx.allclose(weights[:, -1], mx.ones((2,)), atol = 1e-6).item()

    # Put huge values in unfilled prefix slots of window_x (with window_filled still 0.0)
    block.window_x = mx.full((7, 8), 1e4)
    block.window_filled = mx.zeros((7,))
    pred_dirty, _, aux_dirty = block({'enc': vec0, 'x': vec0}, block.probe())
    assert mx.all(aux_dirty['weights'][:, :-1] == 0.0).item()
    assert float(mx.max(mx.abs(pred_clean - pred_dirty)).item()) == 0.0

    # Validation checks
    with pytest.raises(ValidationError, match = 'positive'):
        CausalSWABlock({'dim': 8, 'spread': 8, 'swa_window': 0}, {'vocab': 257})

@pytest.mark.parametrize('arm', ARM_ORDER)
def test_strict_future_token_causality_invariant(arm):
    """Changing any future token past step `t` must produce exact `0.0` delta at steps `<= t`."""

    configs = build_matched_stack_configs(base_dim = 24, swa_window = 12, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs[arm], model_seed = 17)

    seq_a = [ord(c) for c in 'ka=1;kb=2;kc=3;kd=4;calm;?kb=2']
    cutoff = 14  # test prefix <= 14 while mutating every token after cutoff
    seq_b = seq_a[:cutoff + 1] + [((tok + 13) % 90) + 33 for tok in seq_a[cutoff + 1:]]
    assert seq_a[:cutoff + 1] == seq_b[:cutoff + 1]
    assert seq_a[cutoff + 1:] != seq_b[cutoff + 1:]

    # 1) Step-by-step frozen inference causality
    def rollout_step(seq: list[int]) -> list[mx.array]:
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    out_a = rollout_step(seq_a)
    out_b = rollout_step(seq_b)
    for t in range(cutoff + 1):
        delta = float(mx.max(mx.abs(out_a[t] - out_b[t])).item())
        assert delta == 0.0, f'{arm} step-by-step causality violation at t={t}: delta={delta}'

    # 2) Differentiable sequence BPTT unroll causality
    logits_a = forward_sequence_logits(model, seq_a, differentiable = True)
    logits_b = forward_sequence_logits(model, seq_b, differentiable = True)
    mx.eval(logits_a, logits_b)
    prefix_delta = float(mx.max(mx.abs(logits_a[:cutoff + 1] - logits_b[:cutoff + 1])).item())
    assert prefix_delta == 0.0, f'{arm} BPTT causality violation: delta={prefix_delta}'

    # Sanity: post-cutoff tokens DO produce nonzero differences
    future_delta = float(mx.max(mx.abs(logits_a[cutoff + 1:] - logits_b[cutoff + 1:])).item())
    assert future_delta > 0.0

    # 3) Exact parity between BPTT unroll and step-by-step frozen rollout
    stacked_step = mx.stack(out_a, axis = 0)
    parity_delta = float(mx.max(mx.abs(logits_a - stacked_step)).item())
    assert parity_delta <= 1e-5, f'{arm} BPTT vs step parity mismatch: {parity_delta}'

@pytest.mark.parametrize('arm', HYBRID_ONLY)
def test_hybrid_reset_snapshot_restore_and_checkpoint(arm, tmp_path, model_snapshot):
    from tmt.runtime.benchmark import bpb_score, cola_rollout
    from tmt.runtime.checkpoint import load, save

    configs = build_matched_stack_configs(base_dim = 24, swa_window = 8, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs[arm], model_seed = 19)

    for tok_in, tok_tgt in ((65, 66), (66, 67), (67, 68), (68, 69)):
        loss, (logits, _) = model.train_step((tok_in, tok_tgt, False))
        assert logits.shape == (257,)
        assert mx.isfinite(loss).item()

    saved = model.snapshot()
    before = model_snapshot(model)

    # SWA window state is non-zero after steps
    swa_block = model.blocks[-1]
    assert isinstance(swa_block, CausalSWABlock)
    assert float(mx.sum(swa_block.window_filled).item()) == 4.0

    # Mutate state via extra frozen step, then restore exact parity
    model.step(mx.array(90), frozen = True)
    model.evaluate()
    assert model_snapshot(model) != before

    model.restore(saved)
    assert model_snapshot(model) == before

    # bpb_score and cola_rollout preserve model state on restore
    score = bpb_score(model, [b'ABCD'], windows = (1, 2))
    assert score['full']['targets'] == 3
    assert model_snapshot(model) == before

    feat = cola_rollout(model, b'ABC')
    assert feat.shape == (model.config['dim'],)
    model.restore(saved)
    assert model_snapshot(model) == before

    # Checkpoint save & load exact state + next-step parity
    ckpt_path = tmp_path / f'{arm}.safetensors'
    save(ckpt_path, model, model.config, model.tokenizer.mergelist())
    loaded, resolved = load(ckpt_path)
    assert resolved == model.config
    assert model_snapshot(loaded) == before

    loaded.train_step((69, 70, False))
    model.train_step((69, 70, False))
    assert model_snapshot(loaded) == model_snapshot(model)

    # Reset clears all fields and makes rollouts deterministic
    model.reset()
    for layer in model.blocks:
        for name in layer.fields():
            assert mx.all(getattr(layer, name) == 0).item(), (arm, name)
    (first, _, _), _ = model.step(mx.array(65), frozen = True)
    model.reset()
    (again, _, _), _ = model.step(mx.array(65), frozen = True)
    assert mx.array_equal(first, again).item()

@pytest.mark.parametrize('fault', ['nan', 'inf', 'shape', 'dtype', 'nonbinary', 'nonmonotonic'])
def test_swa_runtime_validation_rejects_corrupt_state(fault):
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 6, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs['tmt0x3+swa'], model_seed = 11)
    model.train_step((65, 66, False))

    swa = model.blocks[-1]
    saved = swa.snapshot()

    bad = {**saved}
    if fault == 'nan':
        bad['window_x'] = mx.full(saved['window_x'].shape, float('nan'))
    elif fault == 'inf':
        bad['readout'] = mx.full(saved['readout'].shape, float('inf'))
    elif fault == 'shape':
        bad['window_x'] = mx.zeros((2, 2))
    elif fault == 'dtype':
        bad['window_x'] = saved['window_x'].astype(mx.float16)
    elif fault == 'nonbinary':
        bad['window_filled'] = mx.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0])
    elif fault == 'nonmonotonic':
        bad['window_filled'] = mx.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0])

    with pytest.raises(ValidationError):
        swa.restore(bad)

    # Ensure failed restore did not partially mutate state
    for name in swa.fields():
        assert mx.array_equal(getattr(swa, name), saved[name]).item(), name

def test_swa_receives_window_gradients_in_online_train_step(monkeypatch):
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 6, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs['tmt0x3+swa'], model_seed = 11)

    captured = []
    orig_apply = model.optimizer.apply

    def capture(m, grads):
        captured.append(dict(util.tree_flatten(grads)))
        orig_apply(m, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)

    for a, b in ((65, 66), (66, 67), (67, 68)):
        model.train_step((a, b, False))

    grads = captured[-1]
    for key in (
        'blocks.3.q_proj.weight',
        'blocks.3.k_proj.weight',
        'blocks.3.k_prev_proj.weight',
        'blocks.3.v_proj.weight',
        'blocks.3.out_proj.weight',
        'blocks.3.rel_bias',
    ):
        assert key in grads
        assert mx.all(mx.isfinite(grads[key])).item(), key
        assert mx.any(grads[key] != 0).item(), key

@pytest.mark.parametrize(('base_dim', 'swa_window'), [(32, 24), (48, 32), (56, 48), (64, 64)])
def test_parameter_parity_within_5_percent_across_all_6_arms(base_dim, swa_window):
    configs = build_matched_stack_configs(base_dim = base_dim, swa_window = swa_window, max_spread = 0.05)
    assert tuple(configs.keys()) == ARM_ORDER

    counts = {}
    for arm in ARM_ORDER:
        m = build_stack_model(configs[arm], model_seed = 11)
        est = estimate_stack_params(configs[arm])
        actual = m.count()
        assert est == actual, (arm, est, actual)
        counts[arm] = actual

    min_p = min(counts.values())
    max_p = max(counts.values())
    spread = (max_p - min_p) / float(min_p)
    assert spread <= 0.05, f'parameter spread {spread:.4f} > 0.05: {counts}'

def test_seed_and_attempt_guards(tmp_path):
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELD_OUT_SEEDS, 'held_out') == HELD_OUT_SEEDS

    # Reject held-out seed leakage in dev mode
    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_seed_split((11, 7301), 'dev')

    # Reject dev seeds or wrong cohort in held-out mode
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split((11, 22, 33), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_seed_split((7301, 7312, 7323), 'held_out')

    # Reject duplicate seeds
    with pytest.raises(ValidationError, match = 'duplicate'):
        verify_seed_split((11, 11, 22), 'dev')

    # Single-attempt held-out output guard
    held_file = tmp_path / 'held_out.json'
    assert guard_output_path(held_file, 'held_out') == held_file
    held_file.write_text('{}')
    with pytest.raises(ValidationError, match = 'single-attempt'):
        guard_output_path(held_file, 'held_out')

    # Dev mode allows overwriting scratch artifacts
    assert guard_output_path(held_file, 'dev') == held_file

def test_seed_dataset_determinism_and_balance():
    hp = BenchmarkHyperparams(phase1_updates = 16, phase2_updates = 8, eval_assoc_count = 16, eval_multihop_count = 16)
    d1 = build_seed_datasets(11, hp)
    d2 = build_seed_datasets(11, hp)
    assert d1 == d2

    # Domain A and B must have balanced 4-way answers (exact 25% chance floor)
    for key in ('cl_domain_a', 'cl_domain_b'):
        answers = [row[2] for row in d1[key]]
        for ch in ('1', '2', '3', '4'):
            assert answers.count(ch) == len(answers) // 4

def test_student_t_and_holm_bonferroni_reference():
    # Exact closed-form check for df=4: P(|T_4| >= |t|) = 1 - u*(1 + (1-u^2)/2), u = |t|/sqrt(t^2+4)
    for t_val in (0.5, 1.5, 2.7764451051977987, 4.604094871415897):
        u = t_val / math.sqrt(t_val * t_val + 4.0)
        exact = 1.0 - u * (1.0 + 0.5 * (1.0 - u * u))
        assert student_t_two_sided_p(t_val, 4) == pytest.approx(exact, abs = 1e-10)

    assert student_t_critical(0.05, 4) == pytest.approx(2.7764451051977987, abs = 1e-6)

    r1 = paired_t_summary([0.8, 0.85, 0.82, 0.79, 0.84], [0.25, 0.28, 0.24, 0.26, 0.27])
    r2 = paired_t_summary([0.30, 0.28, 0.26, 0.27, 0.29], [0.26, 0.27, 0.25, 0.28, 0.26])
    annotated = holm_bonferroni([r1, r2])
    assert annotated[0]['holm_rank'] == 1
    assert annotated[0]['p_holm'] == pytest.approx(min(1.0, 2.0 * annotated[0]['p_raw']))
    assert annotated[0]['holm_significant'] is True
    assert annotated[1]['p_holm'] >= annotated[0]['p_holm']

@pytest.mark.parametrize('arm', ('tmt0', 'gdnx3+swa', 'cmsx3+swa'))
def test_batched_eval_matches_step_by_step_frozen_rollout(arm):
    configs = build_matched_stack_configs(base_dim = 24, swa_window = 32, swa_heads = 2, swa_head_dim = 4)
    model = build_stack_model(configs[arm], model_seed = 11)
    hp = BenchmarkHyperparams(phase1_updates = 2, phase2_updates = 2, eval_assoc_count = 8, eval_multihop_count = 8)
    ds = build_seed_datasets(11, hp)

    batched_a = evaluate_assoc_probes(model, ds['eval_assoc'])
    step_a_hits = 0
    for _, prompt, ans in ds['eval_assoc']:
        model.reset()
        logits = None
        for tok in prompt:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
        mx.eval(logits)
        pred = ANSWER_CHARS[max(range(4), key = lambda k: float(logits[ANSWER_TOKENS[k]].item()))]
        step_a_hits += int(pred == ans)
    assert batched_a['choice_hits'] == step_a_hits

    batched_m = evaluate_multihop_probes(model, ds['eval_multihop'])
    bridge_tokens = [ord(b) for b in MULTIHOP_BRIDGES]
    step_m_hits = 0
    for _, prompt, _, ans in ds['eval_multihop']:
        model.reset()
        logits = None
        for tok in prompt:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
        mx.eval(logits)
        pb = MULTIHOP_BRIDGES[max(range(len(MULTIHOP_BRIDGES)), key = lambda k: float(logits[bridge_tokens[k]].item()))]
        _, (logits, _) = model.step(mx.array(ord(pb)), frozen = True)
        mx.eval(logits)
        pred = ANSWER_CHARS[max(range(4), key = lambda k: float(logits[ANSWER_TOKENS[k]].item()))]
        step_m_hits += int(pred == ans)
    assert batched_m['choice_hits'] == step_m_hits
