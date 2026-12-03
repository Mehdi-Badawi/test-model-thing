"""Unit tests for Wave 33 Partner (`D#51 x D#52`) bimodal early-stage `SalienceKV` stabilization."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.i48_benchmark as i48
import tmt.runtime.w26_benchmark as w26_bench
import tmt.runtime.w32_early_kv_bpb_scaling as w32
import tmt.runtime.w33_early_kv_stability as w33
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import SalienceKVSWABlock
from tmt.model.salience_kv import batched_forward as kv_batched_forward


def _mini_hp(**overrides) -> w33.W33Hyperparams:
    base = w33.W33Hyperparams(
        updates = 6,
        batch_mult = 1,
        train_span_min = 8,
        train_span_max = 32,
        train_queries = 2,
        assoc_pairs = 2,
        prose_train_sentences = 1,
        eval_spans = (16, 48, 80),
        eval_per_span = 8,
        eval_prose_docs = 2,
        eval_prose_sentences = 1,
    )
    return replace(base, **overrides)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        'run_w33_early_kv_stability',
        Path(__file__).resolve().parents[2] / 'scripts' / 'run_w33_early_kv_stability.py',
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Cohorts, lock, atomic write, CLI hardening
# ---------------------------------------------------------------------------


def test_seed_split_and_cohort_sha_guards():
    assert w33.HELDOUT_SEEDS == (41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278)
    assert len(w33.HELDOUT_SEEDS) == 8
    assert w33.verify_seed_split(w33.DEV_SEEDS, 'dev') == w33.DEV_SEEDS
    assert w33.verify_seed_split(w33.HELDOUT_SEEDS, 'held_out') == w33.HELDOUT_SEEDS
    assert set(w33.DEV_SEEDS).isdisjoint(set(w33.HELDOUT_SEEDS))
    assert w33.PRIOR_HELDOUT_SEEDS.isdisjoint(set(w33.HELDOUT_SEEDS))
    assert set(w33.W32_HELDOUT_SEEDS).issubset(w33.PRIOR_HELDOUT_SEEDS)
    assert set(w32.W31_HELDOUT_SEEDS).issubset(w33.PRIOR_HELDOUT_SEEDS)
    assert w33.HELDOUT_COHORT_SHA in w33.DEFAULT_HELDOUT_LOCK.name
    assert w33.HELDOUT_COHORT_SHA != w32.HELDOUT_COHORT_SHA

    with pytest.raises(validation.ValidationError):
        w33.verify_seed_split((11, 41201), 'dev')
    with pytest.raises(validation.ValidationError):
        w33.verify_seed_split((11, 33401), 'dev')
    with pytest.raises(validation.ValidationError):
        w33.verify_seed_split(w33.HELDOUT_SEEDS[:5], 'held_out')
    with pytest.raises(validation.ValidationError):
        w33.verify_seed_split(w32.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(validation.ValidationError):
        w33.verify_seed_split((11, 11), 'dev')


def test_heldout_lock_cohort_pin_and_atomic_excl_json_write(tmp_path: Path):
    bad_lock = tmp_path / 'held_out_no_sha.lock'
    with pytest.raises(validation.ValidationError):
        w33.acquire_heldout_lock(bad_lock)
    assert not bad_lock.exists()

    good_lock = tmp_path / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    with pytest.raises(validation.ValidationError):
        w33.acquire_heldout_lock(good_lock, seeds = (11, 22, 33))
    assert not good_lock.exists()

    created = w33.acquire_heldout_lock(good_lock)
    assert created == good_lock and good_lock.exists()
    lock_doc = json.loads(good_lock.read_text(encoding = 'utf-8'))
    assert lock_doc['cohort_sha'] == w33.HELDOUT_COHORT_SHA
    assert lock_doc['seeds'] == list(w33.HELDOUT_SEEDS)
    assert lock_doc['benchmark'] == 'w33_d51_d52_early_kv_stability'

    with pytest.raises(validation.ValidationError):
        w33.acquire_heldout_lock(good_lock)

    out_path = tmp_path / 'held_out.json'
    w33.write_json_excl(out_path, {'ok': True})
    assert json.loads(out_path.read_text(encoding = 'utf-8')) == {'ok': True}
    with pytest.raises(validation.ValidationError):
        w33.write_json_excl(out_path, {'ok': False})

    fresh_lock = tmp_path / f'fresh_{w33.HELDOUT_COHORT_SHA}.lock'
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(
            mode = 'held_out',
            seeds = w33.HELDOUT_SEEDS,
            lock_path = fresh_lock,
            out_path = out_path,
            verbose = False,
        )
    assert not fresh_lock.exists()


def test_canonical_lock_lives_outside_repo_and_is_cohort_pinned():
    lock = w33.DEFAULT_HELDOUT_LOCK
    assert lock.parent == w33.HELDOUT_ARTIFACT_DIR
    assert str(w33.HELDOUT_ARTIFACT_DIR) == '/var/tmp/tmt-w33-d51-d52-early-kv-stab'
    assert w33.HELDOUT_COHORT_SHA in lock.name
    assert w33.resolve_pinned_lock(lock) == lock
    repo_root = Path(__file__).resolve().parents[2]
    assert repo_root not in lock.parents


def test_cli_rejects_noncanonical_lock_with_exit_2_before_any_work(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script()

    class _Reached(Exception):
        pass

    calls: list[Path] = []

    def _fake_run_benchmark(**kwargs):
        calls.append(Path(kwargs['lock_path']))
        raise _Reached

    monkeypatch.setattr(mod, 'run_benchmark', _fake_run_benchmark)

    out = tmp_path / 'held_out.json'
    bad_locks = [
        tmp_path / w33.DEFAULT_HELDOUT_LOCK.name,
        tmp_path / 'other.lock',
        Path(w33.DEFAULT_HELDOUT_LOCK.name),
        w33.DEFAULT_HELDOUT_LOCK.parent / 'held_out_other.lock',
    ]
    for bad in bad_locks:
        rc = mod.main(['held_out', str(out), '--lock', str(bad)])
        assert rc == 2, bad
        assert not bad.exists()
        assert not out.exists()
    assert calls == []
    assert 'canonical' in capsys.readouterr().err

    with pytest.raises(_Reached):
        mod.main(['held_out', str(out)])
    with pytest.raises(_Reached):
        mod.main(['held_out', str(out), '--lock', str(w33.DEFAULT_HELDOUT_LOCK)])
    assert calls == [w33.DEFAULT_HELDOUT_LOCK, w33.DEFAULT_HELDOUT_LOCK]


def test_cli_cyclic_symlink_lock_exits_2_without_traceback(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script()

    def _boom(**kwargs):  # pragma: no cover - must never be reached
        raise AssertionError('benchmark must not run for a cyclic-symlink lock')

    monkeypatch.setattr(mod, 'run_benchmark', _boom)

    a = tmp_path / 'loop_a'
    b = tmp_path / 'loop_b'
    os.symlink(str(b), str(a))
    os.symlink(str(a), str(b))
    out = tmp_path / 'held_out.json'

    # Both the bare cyclic link and a path *through* it must exit 2 cleanly.
    for lock in (a, a / 'held_out.lock'):
        rc = mod.main(['held_out', str(out), '--lock', str(lock)])
        assert rc == 2, lock
    captured = capsys.readouterr()
    assert 'Traceback' not in captured.err and 'Traceback' not in captured.out
    assert 'canonical' in captured.err
    assert not out.exists()

    # The library function raises ValidationError (never a raw RuntimeError/OSError).
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(a)

    # Embedded NUL (ValueError from the OS layer) is also a clean rejection.
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock('bad\x00lock')

    # The simulated 3.13+ flavour (OSError from resolve) is a clean rejection too.
    real_resolve = Path.resolve

    def _raise_oserror(self, *args, **kwargs):
        if self.name == 'elooping.lock':
            raise OSError(40, 'Too many levels of symbolic links')
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', _raise_oserror)
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(tmp_path / 'elooping.lock')


def test_write_json_excl_is_atomic_fsynced_and_no_overwrite(tmp_path: Path, monkeypatch):
    target = tmp_path / 'sub' / 'held_out.json'
    with pytest.raises(TypeError):
        w33.write_json_excl(target, {'bad': object()})
    assert not target.exists()
    assert list(target.parent.iterdir()) == []

    synced: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, 'fsync', lambda fd: (synced.append(fd), real_fsync(fd))[1])
    assert w33.write_json_excl(target, {'ok': 1}) == target
    assert synced, 'fsync was not called before publishing'
    assert json.loads(target.read_text(encoding = 'utf-8')) == {'ok': 1}
    assert [p.name for p in target.parent.iterdir()] == ['held_out.json']

    with pytest.raises(validation.ValidationError):
        w33.write_json_excl(target, {'ok': 2})
    assert json.loads(target.read_text(encoding = 'utf-8')) == {'ok': 1}
    assert [p.name for p in target.parent.iterdir()] == ['held_out.json']


def test_holm_adjust_matches_hand_computed_values():
    assert w33.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert w33.holm_adjust([0.5]) == [0.5]
    assert w33.holm_adjust([0.4, 0.9]) == pytest.approx([0.8, 0.9])


# ---------------------------------------------------------------------------
# Arms, parameters, family sizes
# ---------------------------------------------------------------------------


def test_arm_registry_interventions_only_touch_stage0_training():
    ref = w33.ARM_SPECS[w33.REFERENCE_ARM]
    assert ref == w33.ArmSpec(
        (2, 1, 2, 3), 'local_ce_lnh0_fwd', 1, rear_h0_norm = True, rear_h0_alpha = 0.5
    )
    assert not ref.has_stage0_intervention
    # The reference arm is exactly the Wave 32 best arm.
    assert w32.REGIME_SPECS['pair_lnh0_k4_2123_tau1'] == (
        ref.partition, ref.objective, ref.tau, ref.rear_h0_norm, ref.rear_h0_alpha
    )
    assert len(w33.INTERVENTION_ARMS) == 3
    for name in w33.INTERVENTION_ARMS:
        arm = w33.ARM_SPECS[name]
        assert arm.has_stage0_intervention
        # Same partition / objective / tau / rear residual as the reference: only Stage-0 training differs.
        assert (arm.partition, arm.objective, arm.tau, arm.rear_h0_norm, arm.rear_h0_alpha) == (
            ref.partition, ref.objective, ref.tau, ref.rear_h0_norm, ref.rear_h0_alpha
        )
    # Frozen focused matrix: 6 cells (48 held-out cell-seeds), frozen arms only.
    assert len(w33.FOCUSED_CELL_PAIRS) == 6
    assert {r for _, r in w33.FOCUSED_CELL_PAIRS} == w33.FOCUSED_REGIMES
    assert set(w33.INTERVENTION_ARMS) | {w33.REFERENCE_ARM, 'e2e_k1', 'local_ce_k4_1124_tau1'} == w33.FOCUSED_REGIMES
    assert w33.FOCUSED_REGIMES < set(w33.ARM_SPECS)  # dev-only candidates exist but are not frozen


def test_heldout_rejects_dev_only_candidate_arms_before_locking(tmp_path: Path):
    dev_only = sorted(set(w33.ARM_SPECS) - w33.FOCUSED_REGIMES)
    assert dev_only
    lock = tmp_path / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    pairs = ((w33.BACKBONE_EARLY_KV, dev_only[0]),)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(
            mode = 'held_out',
            seeds = w33.HELDOUT_SEEDS,
            cell_pairs = pairs,
            lock_path = lock,
            verbose = False,
        )
    assert not lock.exists()


def test_parameter_parity_estimated_and_instantiated():
    hp = w33.W33Hyperparams()
    configs = w33.build_backbone_configs(hp)
    instantiated: dict[str, int] = {}
    for backbone, cfg in configs.items():
        model = build_stack_model(cfg, model_seed = 11)
        actual = d51_k._count_trainable_params(model)
        est = w33.estimate_params(cfg)
        assert actual == est, f'{backbone}: actual={actual} != est={est}'
        instantiated[backbone] = actual
    min_p, max_p = min(instantiated.values()), max(instantiated.values())
    assert (max_p - min_p) / float(min_p) <= 0.02
    # Identical to Wave 32 (no new inference parameters in any intervention).
    assert configs == w32.build_backbone_configs(w32.W32Hyperparams())


# ---------------------------------------------------------------------------
# Stage-0 intervention primitives
# ---------------------------------------------------------------------------


def _early_model(seed: int = 5):
    cfg = w33.build_backbone_configs(w33.W33Hyperparams(), backbones = (w33.BACKBONE_EARLY_KV,))[
        w33.BACKBONE_EARLY_KV
    ]
    return cfg, build_stack_model(cfg, model_seed = seed)


def test_salience_forward_is_bit_identical_to_reference_when_controls_off():
    _, model = _early_model()
    blk = model.blocks[0]
    x = model.encoder.embed(mx.array([[((i * 11 + 3) % 250) + 1 for i in range(60)]], dtype = mx.int32))
    ref = kv_batched_forward(blk, x)
    mine = w33.salience_kv_forward(blk, x)
    gate_sg = w33.salience_kv_forward(blk, x, gate_stopgrad = True)
    diff = mx.max(mx.abs(ref - mine))
    diff_sg = mx.max(mx.abs(ref - gate_sg))  # stopping the gate gradient does not change the forward value
    mx.eval(diff, diff_sg)
    assert float(diff.item()) == 0.0
    assert float(diff_sg.item()) == 0.0

    # Exploration noise perturbs only the (stop-gradient) selection: a large noise changes the bank.
    noise = 50.0 * mx.random.gumbel(shape = (1, 60), key = mx.random.key(3))
    noisy = w33.salience_kv_forward(blk, x, select_noise = noise)
    d_noise = mx.max(mx.abs(ref - noisy))
    mx.eval(d_noise)
    assert float(d_noise.item()) > 0.0


def test_gate_warmup_blocks_salience_gradient_and_noise_never_adds_any():
    _, model = _early_model()
    blk = model.blocks[0]
    x = model.encoder.embed(mx.array([[((i * 7 + 1) % 250) + 1 for i in range(64)]], dtype = mx.int32))

    def sal_grad_sq(gate_sg: bool, noise: mx.array | None) -> float:
        def loss(params):
            blk.update(params)
            return mx.sum(w33.salience_kv_forward(blk, x, gate_stopgrad = gate_sg, select_noise = noise) ** 2)

        params = blk.trainable_parameters()
        _, grads = mx.value_and_grad(loss)(params)
        blk.update(params)
        total = mx.array(0.0)
        for name in ('sal_cur', 'sal_prev'):
            total = total + d51_k._grad_sq_norm_mx(grads[name])
        mx.eval(total)
        return float(total.item())

    assert sal_grad_sq(False, None) > 0.0
    assert sal_grad_sq(True, None) == 0.0  # warm-up: scorer cannot be dragged by the gate term
    noise = mx.random.gumbel(shape = (1, 64), key = mx.random.key(9))
    assert sal_grad_sq(False, noise) > 0.0  # noise affects selection only; gate gradient still flows
    assert sal_grad_sq(True, noise) == 0.0


def test_stage0_control_schedule():
    arm = w33.ARM_SPECS['warm_k4_2123_tau1']
    flags = [w33.stage0_control(arm, i, 200)[0] for i in range(200)]
    assert sum(flags) == 50 and all(flags[:50]) and not any(flags[50:])
    assert all(w33.stage0_control(arm, i, 200)[1] == 0.0 for i in range(200))

    arm = w33.ARM_SPECS['warm50_k4_2123_tau1']
    flags = [w33.stage0_control(arm, i, 200)[0] for i in range(200)]
    assert sum(flags) == 100 and all(flags[:100]) and not any(flags[100:])
    assert all(w33.stage0_control(arm, i, 200)[1] == 0.0 for i in range(200))

    arm = w33.ARM_SPECS['warm_explore_k4_2123_tau1']
    flags = [w33.stage0_control(arm, i, 200)[0] for i in range(200)]
    assert sum(flags) == 50 and all(flags[:50])
    scales = [w33.stage0_control(arm, i, 200)[1] for i in range(200)]
    assert scales[0] == pytest.approx(2.0)
    assert all(a >= b for a, b in zip(scales, scales[1:]))
    assert all(s > 0.0 for s in scales[:100]) and all(s == 0.0 for s in scales[100:])

    ref = w33.ARM_SPECS[w33.REFERENCE_ARM]
    assert all(w33.stage0_control(ref, i, 200) == (False, 0.0) for i in range(200))

    # No frozen arm uses the rejected Stage-0 assoc-row up-weighting.
    assert all(w33.ARM_SPECS[r].s0_assoc_mult == 1.0 for r in w33.FOCUSED_REGIMES)


def test_stage0_assoc_mult_schedule_for_dev_only_candidates():
    const = w33.ARM_SPECS['boost_k4_2123_tau1']
    assert all(w33.stage0_assoc_mult(const, i, 200) == 4.0 for i in range(200))
    sched = w33.ARM_SPECS['boostsched_k4_2123_tau1']
    vals = [w33.stage0_assoc_mult(sched, i, 200) for i in range(200)]
    assert vals[0] == pytest.approx(3.0)
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert all(v > 1.0 for v in vals[:100]) and all(v == 1.0 for v in vals[100:])
    ref = w33.ARM_SPECS[w33.REFERENCE_ARM]
    assert all(w33.stage0_assoc_mult(ref, i, 200) == 1.0 for i in range(200))


def test_assoc_row_multiplier_targets_assoc_rows_in_real_batches():
    hp = w33.W33Hyperparams()
    ds = w26_bench.build_seed_datasets(11, hp)
    for step in (0, 50, 199):
        in_ids, _, weights, _ = i48._pad_batch(ds['batches'][step])
        mult = w33.assoc_row_multiplier(weights, 4.0, hp.assoc_row_weight_floor)
        mx.eval(mult)
        vals = [float(v) for v in mult[:, 0].tolist()]
        # `build_seed_datasets` alternates (assoc, prose) examples.
        assert vals == [4.0 if i % 2 == 0 else 1.0 for i in range(len(vals))]
    ident = w33.assoc_row_multiplier(weights, 1.0, hp.assoc_row_weight_floor)
    mx.eval(ident)
    assert [float(v) for v in ident[:, 0].tolist()] == [1.0] * int(ident.shape[0])


# ---------------------------------------------------------------------------
# Trainer fidelity & hard invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('regime', ['local_ce_k4_1124_tau1', w33.REFERENCE_ARM])
def test_trainer_with_interventions_off_reproduces_wave32_exactly(regime: str):
    hp = _mini_hp()
    cfg = w33.build_backbone_configs(hp, backbones = (w33.BACKBONE_EARLY_KV,))[w33.BACKBONE_EARLY_KV]
    ds = w26_bench.build_seed_datasets(11, hp)
    row33 = w33.run_cell(w33.BACKBONE_EARLY_KV, regime, cfg, 11, ds, hp)
    row32 = w32.run_cell(w33.BACKBONE_EARLY_KV, regime, cfg, 11, ds, hp)
    for key in (
        'final_loss', 'prose_bpb', 'recall_span16', 'recall_span48', 'recall_span80',
        'recall_beyond', 'bank_hit_span48', 'stale_boundary_drift_mse', 'grad_norm_var',
    ):
        assert row33[key] == row32[key], key
    assert row33['cross_stage_leak_steps'] == 0
    assert row33['cross_stage_checked_steps'] == hp.updates


@pytest.mark.parametrize('regime', w33.DECOUPLED_REGIMES)
def test_exact_zero_cross_stage_backward_all_decoupled_arms(regime: str):
    hp = w33.W33Hyperparams()
    cfg = w33.build_backbone_configs(hp, backbones = (w33.BACKBONE_EARLY_KV,))[w33.BACKBONE_EARLY_KV]
    model = build_stack_model(cfg, model_seed = 19)
    arm = w33.ARM_SPECS[regime]

    in_ids = mx.array([[((i * 7 + 3) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    tgt_ids = mx.array([[((i * 7 + 4) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    weights = mx.ones((1, 24), dtype = mx.float32)
    max_upstream = w33.verify_zero_cross_stage_gradient(
        model,
        in_ids,
        tgt_ids,
        weights,
        arm.partition,
        rear_h0_alpha = arm.rear_h0_alpha,
        rear_h0_norm = arm.rear_h0_norm,
        rms_norm_eps = hp.rms_norm_eps,
    )
    assert max_upstream == 0.0, f'{regime} leaked cross-stage gradient: {max_upstream}'


@pytest.mark.parametrize('regime', sorted(w33.FOCUSED_REGIMES - {'e2e_k1'}))
def test_interventions_train_with_zero_leaks_on_every_step_and_log_schedule(regime: str):
    hp = _mini_hp(updates = 8)
    backbone = w33.BACKBONE_SWA if regime == 'local_ce_k4_1124_tau1' else w33.BACKBONE_EARLY_KV
    cfg = w33.build_backbone_configs(hp, backbones = (backbone,))[backbone]
    ds = w26_bench.build_seed_datasets(22, hp)
    row = w33.run_cell(backbone, regime, cfg, 22, ds, hp)
    arm = w33.ARM_SPECS[regime]
    assert row['cross_stage_checked_steps'] == hp.updates
    assert row['cross_stage_leak_steps'] == 0
    assert row['cross_stage_grad_max_sq_norm'] == 0.0
    assert row['decoupled_steps'] == hp.updates and row['sync_fraction'] == 0.0
    assert row['stage0_gate_sg_steps'] == int(round(arm.gate_warm_frac * hp.updates))
    expected_noise = sum(1 for i in range(hp.updates) if w33.stage0_control(arm, i, hp.updates)[1] > 0.0)
    assert row['stage0_noise_steps'] == expected_noise
    assert row['train_head_params'] > 0
    assert row['bound'] in (True, False) and row['collapsed'] in (True, False)


@pytest.mark.parametrize('regime', sorted(w33.FOCUSED_REGIMES))
def test_exact_zero_future_token_causality(regime: str):
    hp = w33.W33Hyperparams()
    backbone = w33.BACKBONE_SWA if regime == 'local_ce_k4_1124_tau1' else w33.BACKBONE_EARLY_KV
    cfg = w33.build_backbone_configs(hp, backbones = (backbone,))[backbone]
    model = build_stack_model(cfg, model_seed = 17)
    arm = w33.ARM_SPECS[regime]

    seq_len, cut = 40, 20
    base = [((i * 13 + 5) % 250) + 1 for i in range(seq_len)]
    mut = list(base)
    for i in range(cut, seq_len):
        mut[i] = ((mut[i] + 37) % 250) + 1
    outs = []
    for seq in (base, mut):
        outs.append(
            w33.forward_staged_batched(
                model,
                mx.array([seq], dtype = mx.int32),
                arm.partition,
                detach_boundaries = False,
                rear_h0_alpha = arm.rear_h0_alpha,
                rear_h0_norm = arm.rear_h0_norm,
            )['logits']
        )
    diff = mx.max(mx.abs(outs[0][:, :cut, :] - outs[1][:, :cut, :]))
    mx.eval(diff)
    assert float(diff.item()) == 0.0

    # The Stage-0 training-time controls are causal too (noise and gate-stop never read the future).
    if isinstance(model.blocks[0], SalienceKVSWABlock):
        blk = model.blocks[0]
        xs = [model.encoder.embed(mx.array([s], dtype = mx.int32)) for s in (base, mut)]
        noise = mx.random.gumbel(shape = (1, seq_len), key = mx.random.key(1))
        noise_mut = mx.concatenate([noise[:, :cut], noise[:, cut:] + 7.0], axis = 1)
        y0 = w33.salience_kv_forward(blk, xs[0], gate_stopgrad = True, select_noise = noise)
        y1 = w33.salience_kv_forward(blk, xs[1], gate_stopgrad = True, select_noise = noise_mut)
        d = mx.max(mx.abs(y0[:, :cut, :] - y1[:, :cut, :]))
        mx.eval(d)
        assert float(d.item()) == 0.0


# ---------------------------------------------------------------------------
# End-to-end mini run, statistics and report
# ---------------------------------------------------------------------------


def test_binding_counts_threshold_semantics():
    hp = w33.W33Hyperparams()
    vals = [1.0, 0.95, 0.90, 0.89, 0.5, 0.31, 0.30, 0.25]
    by_cell = {'c': {i: {'recall_beyond': v} for i, v in enumerate(vals)}}
    out = w33.binding_counts(by_cell, 'c', list(range(8)), hp)
    assert out['n_bound'] == 3 and out['n_collapsed'] == 2 and out['n_middle'] == 3
    assert out['n_bound'] + out['n_collapsed'] + out['n_middle'] == out['n'] == 8
    assert out['per_seed_beyond']['0'] == 1.0


def test_mini_end_to_end_smoke_exact_holm_family_sizes_and_report():
    hp = _mini_hp()
    payload = w33.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        cell_pairs = w33.FOCUSED_CELL_PAIRS,
        workers = 1,
        verbose = False,
    )
    summary = payload['summary']
    assert summary['param_spread'] <= 0.02
    assert summary['family_sizes'] == w33.EXPECTED_FAMILY_SIZES

    for fam_name, expected_m in w33.EXPECTED_FAMILY_SIZES.items():
        fam = summary['paired_families'][fam_name]
        for metric in w33.HOLM_METRICS:
            rows = fam[metric]
            assert len(rows) == expected_m, f'{fam_name}[{metric}] len={len(rows)} != {expected_m}'
            for r in rows:
                # BOTH per-metric and pooled-family Holm are published; pooled is never less conservative.
                assert r['p_holm_pooled'] >= r['p_holm'] - 1e-12
                assert 'holm_ci_low' not in r and 'holm_alpha' not in r

    cells = summary['cells']
    for backbone, regime in w33.FOCUSED_CELL_PAIRS:
        c = cells[w33.cell_key(backbone, regime)]
        bd = c['binding']
        assert bd['n'] == 2 and bd['n_bound'] + bd['n_collapsed'] + bd['n_middle'] == 2
        if regime == 'e2e_k1':
            assert c['trainer_lag_impl'] == 'none'
            assert c['cross_stage_grad_max_sq_norm'] is None
        else:
            assert c['metrics']['sync_fraction']['mean'] == pytest.approx(0.0)
            assert c['cross_stage_grad_max_sq_norm'] == 0.0
            # Exact 0.0 verified on 100% of decoupled steps (every step, every seed).
            assert c['cross_stage_checked_steps'] == c['train_updates_total'] > 0
            assert c['cross_stage_leak_steps'] == 0
            assert c['train_head_params'] > 0
        assert c['total_train_params'] == c['params'] + c['train_head_params']
    assert summary['total_train_param_spread'] >= summary['param_spread']

    mod = _load_script()
    md = mod.format_report_markdown(payload)
    assert '95% Paired CI' in md and 'LocalCEHead' in md
    assert 'Family A' in md and 'Family B' in md and 'Family C' in md
    assert 'Binding Reliability' in md and 'p_holm (pooled)' in md
    json.dumps(payload)  # serializable


# ---------------------------------------------------------------------------
# Post-audit hardening (H1, H2, M1, M2)
# ---------------------------------------------------------------------------


def _grads(*leaf_values: float, dtype = mx.float32) -> list[dict]:
    """Two upstream stages + a (never inspected) final stage."""

    ups = [{'w': mx.array([v, 0.0], dtype = dtype)} for v in leaf_values]
    return ups + [{'w': mx.array([123.0], dtype = dtype)}]


def test_gradient_verifier_rejects_nan_and_inf_and_does_not_underflow():
    ok = w33.max_abs_upstream_gradient(_grads(0.0, 0.0), 3)
    assert ok == 0.0
    # Final-stage gradients are legitimately non-zero and must be ignored.
    assert w33.max_abs_upstream_gradient(_grads(0.0, 0.0), 3) == 0.0

    for bad in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(validation.ValidationError):
            w33.max_abs_upstream_gradient(_grads(0.0, bad), 3)
        with pytest.raises(validation.ValidationError):
            w33.max_abs_upstream_gradient(_grads(bad, 0.0), 3)
        # NaN/Inf in the FINAL stage is not an upstream leak and is not inspected here.
        w33.max_abs_upstream_gradient([{'w': mx.array([0.0])}, {'w': mx.array([0.0])}, {'w': mx.array([bad])}], 3)

    # float32 1e-30: g*g underflows to 0.0 (the old sum-of-squares check would call this "clean").
    tiny = mx.array([1e-30], dtype = mx.float32)
    assert float(mx.sum(tiny * tiny).item()) == 0.0
    leaked = w33.max_abs_upstream_gradient(_grads(0.0, 1e-30), 3)
    assert leaked == pytest.approx(1e-30, rel = 1e-6) and leaked != 0.0
    assert w33.max_abs_upstream_gradient(_grads(-2.5, 1.0), 3) == 2.5  # |g|, sign-agnostic

    with pytest.raises(validation.ValidationError):
        w33.max_abs_upstream_gradient(_grads(0.0), 1)


def test_trainer_aborts_on_tiny_leak_and_keeps_legacy_field_alias(monkeypatch):
    hp = _mini_hp(updates = 3)
    cfg = w33.build_backbone_configs(hp, backbones = (w33.BACKBONE_EARLY_KV,))[w33.BACKBONE_EARLY_KV]
    ds = w26_bench.build_seed_datasets(22, hp)

    row = w33.run_cell(w33.BACKBONE_EARLY_KV, w33.REFERENCE_ARM, cfg, 22, ds, hp)
    assert row['cross_stage_grad_max_abs'] == 0.0
    assert row['cross_stage_grad_max_sq_norm'] == row['cross_stage_grad_max_abs']

    monkeypatch.setattr(w33, 'verify_zero_cross_stage_gradient', lambda *a, **k: 1e-30)
    with pytest.raises(validation.ValidationError, match = 'invariant violated'):
        w33.run_cell(w33.BACKBONE_EARLY_KV, w33.REFERENCE_ARM, cfg, 22, ds, hp)


def _canonical_in(tmp_path: Path, monkeypatch) -> Path:
    canon_dir = tmp_path / 'canon'
    canon_dir.mkdir(exist_ok = True)
    canon = canon_dir / f'held_out_{w33.HELDOUT_COHORT_SHA}.lock'
    monkeypatch.setattr(w33, 'DEFAULT_HELDOUT_LOCK', canon)
    return canon


def test_resolve_pinned_lock_rejects_symlink_dotdot_escape_and_cycles(tmp_path: Path, monkeypatch):
    canon = _canonical_in(tmp_path, monkeypatch)
    elsewhere = tmp_path / 'else' / 'deep'
    elsewhere.mkdir(parents = True)
    link = canon.parent / 'link'
    os.symlink(str(elsewhere), str(link))

    # Lexically `canon.parent/link/../<name>` == canon, but the OS resolves it to `else/<name>`.
    sneaky = canon.parent / 'link' / '..' / canon.name
    assert os.path.normpath(str(sneaky)) == os.path.normpath(str(canon))
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(sneaky)
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(str(sneaky))

    # Cyclic symlink, bare and as a path component, never escapes as a raw error.
    a, b = tmp_path / 'ca', tmp_path / 'cb'
    os.symlink(str(b), str(a))
    os.symlink(str(a), str(b))
    for bad in (a, a / canon.name, a / '..' / canon.name):
        with pytest.raises(validation.ValidationError):
            w33.resolve_pinned_lock(bad)

    # The canonical path is accepted; ANY `..` component (even a benign round-trip) is now rejected.
    assert w33.resolve_pinned_lock(canon) == canon
    (canon.parent / 'real_sub').mkdir()
    with pytest.raises(validation.ValidationError):
        w33.resolve_pinned_lock(canon.parent / 'real_sub' / '..' / canon.name)

    # CLI: exits 2 (no traceback) for the symlink/.. escape.
    mod = _load_script()
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w33.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', lambda **k: pytest.fail('benchmark must not run'))
    out = tmp_path / 'held_out.json'
    assert mod.main(['held_out', str(out), '--lock', str(sneaky)]) == 2
    assert not out.exists() and not (elsewhere.parent / canon.name).exists()


def test_exact_equal_requires_identical_types():
    assert w33._exact_equal(200, 200)
    assert not w33._exact_equal(200.0, 200)
    assert not w33._exact_equal(True, 1)
    assert not w33._exact_equal((1, 2), (1.0, 2))
    assert not w33._exact_equal([1, 2], (1, 2))
    assert w33._exact_equal((1, 2.0), (1, 2.0))


def _heldout_kwargs(tmp_path: Path, monkeypatch, **overrides):
    canon = _canonical_in(tmp_path, monkeypatch)
    kwargs = dict(
        mode = 'held_out',
        seeds = w33.HELDOUT_SEEDS,
        hp = w33.W33Hyperparams(),
        cell_pairs = w33.FOCUSED_CELL_PAIRS,
        workers = 1,
        lock_path = canon,
        out_path = tmp_path / 'held_out.json',
        verbose = False,
    )
    kwargs.update(overrides)
    return canon, kwargs


class _Reached(Exception):
    pass


def test_heldout_guards_accept_frozen_call_and_reach_lock(tmp_path: Path, monkeypatch):
    canon, kwargs = _heldout_kwargs(tmp_path, monkeypatch)

    def _acquire(lock_path, *, seeds):
        assert Path(lock_path) == canon and tuple(seeds) == w33.HELDOUT_SEEDS
        raise _Reached

    monkeypatch.setattr(w33, 'acquire_heldout_lock', _acquire)
    with pytest.raises(_Reached):
        w33.run_benchmark(**kwargs)
    for variant in (
        dict(hp = None, seeds = None),
        dict(seeds = list(w33.HELDOUT_SEEDS), cell_pairs = [list(p) for p in w33.FOCUSED_CELL_PAIRS]),
    ):
        _, kw = _heldout_kwargs(tmp_path, monkeypatch, **variant)
        with pytest.raises(_Reached):
            w33.run_benchmark(**kw)


@pytest.mark.parametrize(
    'name',
    [
        'bad_lock', 'hp_updates_float', 'hp_updates_changed', 'hp_grad_clip_int', 'hp_eval_spans_float',
        'hp_subclass', 'seeds_float', 'seeds_bool_mix', 'seeds_subset', 'seeds_reordered', 'seeds_dev',
        'pairs_subset', 'pairs_reordered', 'pairs_dev_only_arm', 'pairs_non_str', 'workers_float',
        'workers_bool', 'workers_zero', 'workers_none', 'out_exists', 'out_dangling_symlink', 'bad_mode',
    ],
)
def test_heldout_direct_python_guards_fire_before_lock_creation(tmp_path: Path, monkeypatch, name: str):
    hp = w33.W33Hyperparams()

    class _SubHp(w33.W33Hyperparams):
        pass

    existing = tmp_path / 'already.json'
    existing.write_text('{}', encoding = 'utf-8')
    dangling = tmp_path / 'dangling.json'
    try:
        os.symlink(str(tmp_path / 'nowhere'), str(dangling))
    except OSError:  # pragma: no cover - symlink-less FS
        dangling = existing
    dev_only = sorted(set(w33.ARM_SPECS) - w33.FOCUSED_REGIMES)[0]
    seeds_mixed = (True,) + tuple(w33.HELDOUT_SEEDS[1:])
    overrides = {
        'bad_lock': {'lock_path': tmp_path / 'other.lock'},
        'hp_updates_float': {'hp': replace(hp, updates = 200.0)},
        'hp_updates_changed': {'hp': replace(hp, updates = 199)},
        'hp_grad_clip_int': {'hp': replace(hp, grad_clip = 2)},
        'hp_eval_spans_float': {'hp': replace(hp, eval_spans = tuple(float(x) for x in hp.eval_spans))},
        'hp_subclass': {'hp': _SubHp()},
        'seeds_float': {'seeds': tuple(float(s) for s in w33.HELDOUT_SEEDS)},
        'seeds_bool_mix': {'seeds': seeds_mixed},
        'seeds_subset': {'seeds': w33.HELDOUT_SEEDS[:7]},
        'seeds_reordered': {'seeds': tuple(reversed(w33.HELDOUT_SEEDS))},
        'seeds_dev': {'seeds': w33.DEV_SEEDS},
        'pairs_subset': {'cell_pairs': w33.FOCUSED_CELL_PAIRS[:5]},
        'pairs_reordered': {'cell_pairs': tuple(reversed(w33.FOCUSED_CELL_PAIRS))},
        'pairs_dev_only_arm': {'cell_pairs': ((w33.BACKBONE_EARLY_KV, dev_only),)},
        'pairs_non_str': {'cell_pairs': ((1, 2),) * 6},
        'workers_float': {'workers': 1.0},
        'workers_bool': {'workers': True},
        'workers_zero': {'workers': 0},
        'workers_none': {'workers': None},
        'out_exists': {'out_path': existing},
        'out_dangling_symlink': {'out_path': dangling},
        'bad_mode': {'mode': 'held-out'},
    }[name]
    canon, kwargs = _heldout_kwargs(tmp_path, monkeypatch, **overrides)

    def _must_not_lock(*a, **k):  # pragma: no cover
        raise AssertionError('lock acquisition reached despite a failing guard')

    monkeypatch.setattr(w33, 'acquire_heldout_lock', _must_not_lock)
    with pytest.raises(validation.ValidationError):
        w33.run_benchmark(**kwargs)
    assert not canon.exists()
    assert not any(canon.parent.iterdir())  # not even the artifact dir contents


def test_json_output_is_strict_rfc8259_with_null_for_inapplicable_fields(tmp_path: Path):
    hp = _mini_hp()
    out = tmp_path / 'dev.json'
    payload = w33.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        cell_pairs = (
            (w33.BACKBONE_SWA, 'local_ce_k4_1124_tau1'),
            (w33.BACKBONE_EARLY_KV, 'e2e_k1'),
            (w33.BACKBONE_EARLY_KV, w33.REFERENCE_ARM),
        ),
        workers = 1,
        out_path = out,
        verbose = False,
    )

    def _no_constants(token: str):
        raise AssertionError(f'non-RFC-8259 token {token!r} in output')

    text = out.read_text(encoding = 'utf-8')
    loaded = json.loads(text, parse_constant = _no_constants)
    assert loaded == json.loads(json.dumps(payload, allow_nan = False))
    e2e = [r for r in loaded['runs'] if r['regime'] == 'e2e_k1'][0]
    swa = [r for r in loaded['runs'] if r['regime'] == 'local_ce_k4_1124_tau1'][0]
    assert e2e['cross_stage_grad_max_sq_norm'] is None and e2e['cross_stage_grad_max_abs'] is None
    assert swa['sal_digit_gap'] is None  # SWA backbone has no SalienceKV block
    assert loaded['summary']['cells'][w33.cell_key(w33.BACKBONE_EARLY_KV, 'e2e_k1')][
        'cross_stage_grad_max_abs'
    ] is None

    # write_json_excl is strict as well, and leaves no file behind on failure.
    for bad in (float('nan'), float('inf')):
        target = tmp_path / 'strict' / 'x.json'
        with pytest.raises(ValueError):
            w33.write_json_excl(target, {'v': bad})
        assert not target.exists() and not list(target.parent.glob('.*'))
    assert w33.json_safe({'a': float('nan'), 'b': [1.0, float('nan')], 'c': (float('nan'),)}) == {
        'a': None, 'b': [1.0, None], 'c': [None],
    }
