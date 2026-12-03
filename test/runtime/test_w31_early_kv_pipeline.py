"""Unit tests for Wave 31 Partner (`D#51 x D#52`) early-stage KV & periodic feedback pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.w26_benchmark as w26_bench
import tmt.runtime.w31_early_kv_pipeline as w31
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model


def _mini_hp(**overrides) -> w31.W31Hyperparams:
    base = w31.W31Hyperparams(
        updates = 8,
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
        periodic_sync_every = 8,
    )
    return replace(base, **overrides)


def test_seed_split_guards():
    assert w31.verify_seed_split(w31.DEV_SEEDS, 'dev') == w31.DEV_SEEDS
    assert w31.verify_seed_split(w31.HELDOUT_SEEDS, 'held_out') == w31.HELDOUT_SEEDS
    assert set(w31.DEV_SEEDS).isdisjoint(set(w31.HELDOUT_SEEDS))
    assert w31.PRIOR_HELDOUT_SEEDS.isdisjoint(set(w31.HELDOUT_SEEDS))
    assert set(w31.W30_HELDOUT_SEEDS).issubset(w31.PRIOR_HELDOUT_SEEDS)

    with pytest.raises(validation.ValidationError):
        w31.verify_seed_split((11, 33201), 'dev')
    with pytest.raises(validation.ValidationError):
        w31.verify_seed_split((11, 28401), 'dev')
    with pytest.raises(validation.ValidationError):
        w31.verify_seed_split((33201, 33212), 'held_out')
    with pytest.raises(validation.ValidationError):
        w31.verify_seed_split((11, 11), 'dev')


def test_heldout_lock_and_atomic_excl_json_write(tmp_path: Path):
    lock_path = tmp_path / 'held_out.lock'
    created = w31.acquire_heldout_lock(lock_path)
    assert created == lock_path and lock_path.exists()
    with pytest.raises(validation.ValidationError):
        w31.acquire_heldout_lock(lock_path)

    out_path = tmp_path / 'held_out.json'
    w31.write_json_excl(out_path, {'ok': True})
    assert json.loads(out_path.read_text(encoding = 'utf-8')) == {'ok': True}
    with pytest.raises(validation.ValidationError):
        w31.write_json_excl(out_path, {'ok': False})

    # Pre-check in run_benchmark refuses before acquiring lock if out_path already exists.
    fresh_lock = tmp_path / 'fresh.lock'
    with pytest.raises(validation.ValidationError):
        w31.run_benchmark(
            mode = 'held_out',
            seeds = w31.HELDOUT_SEEDS,
            lock_path = fresh_lock,
            out_path = out_path,
            verbose = False,
        )
    assert not fresh_lock.exists()


def test_parameter_parity_estimated_and_instantiated():
    hp = w31.W31Hyperparams()
    configs = w31.build_backbone_configs(hp)
    instantiated: dict[str, int] = {}
    for backbone, cfg in configs.items():
        model = build_stack_model(cfg, model_seed = 11)
        actual = d51_k._count_trainable_params(model)
        est = w31.estimate_params(cfg)
        assert actual == est, f'{backbone}: actual={actual} != est={est}'
        instantiated[backbone] = actual

    min_p, max_p = min(instantiated.values()), max(instantiated.values())
    spread = (max_p - min_p) / float(min_p)
    assert spread <= 0.02, f'param spread {spread:.4f} exceeds 2%: {instantiated}'
    # early_stage_kv and rear_salience_kv have identical block multisets -> exact param match
    assert instantiated[w31.BACKBONE_EARLY_KV] == instantiated[w31.BACKBONE_REAR_KV]
    assert w31.kv_bank_mem_bytes(configs[w31.BACKBONE_SWA]) == 0
    assert w31.kv_bank_mem_bytes(configs[w31.BACKBONE_REAR_KV]) > 0
    assert (
        w31.kv_bank_mem_bytes(configs[w31.BACKBONE_EARLY_KV])
        == w31.kv_bank_mem_bytes(configs[w31.BACKBONE_REAR_KV])
    )


@pytest.mark.parametrize('backbone', w31.BACKBONE_ORDER)
@pytest.mark.parametrize('h0_fwd_mode', w31.H0_FWD_MODES)
def test_exact_zero_future_token_causality(backbone: str, h0_fwd_mode: str):
    hp = w31.W31Hyperparams()
    cfg = w31.build_backbone_configs(hp, backbones = (backbone,))[backbone]
    model = build_stack_model(cfg, model_seed = 17)

    seq_len = 40
    cut = 20
    base = [((i * 13 + 5) % 250) + 1 for i in range(seq_len)]
    mut = list(base)
    for i in range(cut, seq_len):
        mut[i] = ((mut[i] + 37) % 250) + 1

    x_base = mx.array([base], dtype = mx.int32)
    x_mut = mx.array([mut], dtype = mx.int32)
    out_base = w31.forward_staged_batched(
        model,
        x_base,
        (1, 1, 2, 4),
        detach_boundaries = False,
        h0_fwd_mode = h0_fwd_mode,
        h0_fwd_alpha = 1.0,
    )['logits']
    out_mut = w31.forward_staged_batched(
        model,
        x_mut,
        (1, 1, 2, 4),
        detach_boundaries = False,
        h0_fwd_mode = h0_fwd_mode,
        h0_fwd_alpha = 1.0,
    )['logits']
    diff = mx.max(mx.abs(out_base[:, :cut, :] - out_mut[:, :cut, :]))
    mx.eval(diff)
    assert float(diff.item()) == 0.0


@pytest.mark.parametrize('h0_fwd_mode', w31.H0_FWD_MODES)
def test_exact_zero_cross_stage_backward_on_decoupled_and_h0_fwd(h0_fwd_mode: str):
    hp = w31.W31Hyperparams()
    cfg = w31.build_backbone_configs(hp, backbones = (w31.BACKBONE_EARLY_KV,))[w31.BACKBONE_EARLY_KV]
    model = build_stack_model(cfg, model_seed = 19)
    partition = (1, 1, 2, 4)

    in_ids = mx.array([[((i * 7 + 3) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    tgt_ids = mx.array([[((i * 7 + 4) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    weights = mx.ones((1, 24), dtype = mx.float32)

    stage_params = d51_k._split_k_stage_params(model, partition)

    def decoupled_final_loss(sp_list):
        model.update(d51_k._merge_k_stage_params(sp_list))
        out = w31.forward_staged_batched(
            model,
            in_ids,
            partition,
            detach_boundaries = True,
            h0_fwd_mode = h0_fwd_mode,
            h0_fwd_alpha = 1.0,
        )
        return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

    _, grads_dec = mx.value_and_grad(decoupled_final_loss)(stage_params)
    # Stages 0, 1, 2 must receive EXACT 0.0 gradient from Stage 3's loss even with h0_fwd active!
    for s in (0, 1, 2):
        gnorm = float(d51_k._grad_sq_norm_mx(grads_dec[s]).item())
        assert gnorm == 0.0, f'h0_fwd_mode={h0_fwd_mode} leaked grad into stage {s}: {gnorm}'
    assert float(d51_k._grad_sq_norm_mx(grads_dec[3]).item()) > 0.0

    # Contrast with synchronous E2E step (detach_boundaries=False): Stage 0 MUST receive nonzero grad.
    def sync_e2e_loss(sp_list):
        model.update(d51_k._merge_k_stage_params(sp_list))
        out = w31.forward_staged_batched(
            model,
            in_ids,
            (len(model.blocks),),
            detach_boundaries = False,
        )
        return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

    _, grads_e2e = mx.value_and_grad(sync_e2e_loss)(stage_params)
    assert float(d51_k._grad_sq_norm_mx(grads_e2e[0]).item()) > 0.0


def test_analytic_memory_and_mixed_periodic_dag_accounting():
    m_e2e = w31.stage_mem_bytes((8,), 4, 64, 30)
    m_dec = w31.stage_mem_bytes((1, 1, 2, 4), 4, 64, 30, has_local_ce = True, h0_fwd_mode = 'none', stale_tau = 1)
    m_skip = w31.stage_mem_bytes(
        (1, 1, 2, 4), 4, 64, 30, has_local_ce = True, h0_fwd_mode = 'skip_anchor', stale_tau = 1
    )
    m_res = w31.stage_mem_bytes(
        (1, 1, 2, 4), 4, 64, 30, has_local_ce = True, h0_fwd_mode = 'rear_residual', stale_tau = 1
    )
    assert max(m_dec) < max(m_e2e)
    assert m_skip == m_dec
    assert m_res[-1] > m_dec[-1] and m_res[-1] < max(m_e2e)

    sim_pure = w31.mixed_periodic_pipeline_metrics((1, 1, 2, 4), total_steps = 200, sync_steps = 0, tau = 1)
    sim_mix = w31.mixed_periodic_pipeline_metrics((1, 1, 2, 4), total_steps = 200, sync_steps = 25, tau = 1)
    assert sim_pure['sim_sync_bubble_c0'] == 0.0
    assert sim_mix['sim_decoupled_sync_bubble_c0'] == 0.0
    # Mixed schedule MUST disclose nonzero sync bubble from the 12.5% periodic E2E flush steps.
    assert sim_mix['sim_sync_bubble_c0'] > 0.0
    assert sim_mix['sim_sync_bubble_c4'] > sim_pure['sim_sync_bubble_c4']
    assert sim_mix['sim_speedup_vs_tau0_c4'] < sim_pure['sim_speedup_vs_tau0_c4']


def test_mini_end_to_end_smoke_and_exact_holm_family_sizes():
    hp = _mini_hp()
    payload = w31.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        cell_pairs = w31.FOCUSED_CELL_PAIRS,
        workers = 1,
        verbose = False,
    )
    summary = payload['summary']
    assert summary['param_spread'] <= 0.02
    assert summary['family_sizes'] == w31.EXPECTED_FAMILY_SIZES

    for fam_name, expected_m in w31.EXPECTED_FAMILY_SIZES.items():
        fam = summary['paired_families'][fam_name]
        for metric in w31.HOLM_METRICS:
            rows = fam[metric]
            assert len(rows) == expected_m, f'{fam_name}[{metric}] len={len(rows)} != {expected_m}'
            for r in rows:
                assert 'holm_ci_low' not in r
                assert 'holm_ci_high' not in r
                assert 'holm_alpha' not in r

    # Verify sync_fraction, memory disclosure, lag impl, and bank hits per regime.
    cells = summary['cells']
    rear_pfb = cells[w31.cell_key(w31.BACKBONE_REAR_KV, 'periodic_fb_k4_1124_tau1')]
    assert rear_pfb['metrics']['sync_fraction']['mean'] == pytest.approx(0.125)
    assert rear_pfb['metrics']['sync_steps']['mean'] == pytest.approx(1.0)
    assert rear_pfb['metrics']['decoupled_steps']['mean'] == pytest.approx(7.0)
    assert (
        rear_pfb['metrics']['decoupled_step_mem_peak_bytes']['mean']
        < rear_pfb['metrics']['sync_step_mem_peak_bytes']['mean']
    )
    assert (
        rear_pfb['metrics']['stage_mem_peak_bytes']['mean']
        == rear_pfb['metrics']['sync_step_mem_peak_bytes']['mean']
    )
    assert rear_pfb['trainer_lag_impl'] == 'lagged_weight_recomputation'
    assert rear_pfb['sim_schedule_kind'] == 'analytic_discrete_event_dag'
    assert 'bank_hit_span48' in rear_pfb['metrics']

    early_h0 = cells[w31.cell_key(w31.BACKBONE_EARLY_KV, 'h0_fwd_k4_1124_tau1')]
    assert early_h0['metrics']['sync_fraction']['mean'] == pytest.approx(0.0)
    assert early_h0['trainer_lag_impl'] == 'lagged_weight_recomputation'
    assert 'bank_hit_span48' in early_h0['metrics']

    e2e_cell = cells[w31.cell_key(w31.BACKBONE_SWA, 'e2e_k1')]
    assert e2e_cell['trainer_lag_impl'] == 'none'
    assert 'bank_hit_span48' not in e2e_cell['metrics']

    # Verify CLI report formatter renders cleanly on the payload (including ci95_low/ci95_high).
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'run_w31_early_kv_pipeline',
        Path(__file__).resolve().parents[2] / 'scripts' / 'run_w31_early_kv_pipeline.py',
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = mod.format_report_markdown(payload)
    assert '95% Paired CI' in md
    assert 'Family A' in md and 'Family B' in md and 'Family C' in md


def _load_cli():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'run_w31_early_kv_pipeline_cli',
        Path(__file__).resolve().parents[2] / 'scripts' / 'run_w31_early_kv_pipeline.py',
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_heldout_rejects_noncanonical_lock_override(tmp_path: Path, capsys, monkeypatch):
    cli = _load_cli()
    assert cli.resolve_heldout_lock(None) == cli.CANONICAL_HELDOUT_LOCK
    assert cli.resolve_heldout_lock(cli.CANONICAL_HELDOUT_LOCK) == cli.CANONICAL_HELDOUT_LOCK

    custom = tmp_path / 'custom.lock'
    with pytest.raises(validation.ValidationError):
        cli.resolve_heldout_lock(custom)
    with pytest.raises(validation.ValidationError):
        cli.resolve_heldout_lock(Path('custom.lock'))

    # Fail closed: run_benchmark must never be reached and no lock/output may be created.
    def _boom(**_kwargs):
        raise AssertionError('run_benchmark must not run with a non-canonical --lock')

    monkeypatch.setattr(cli, 'run_benchmark', _boom)
    out = tmp_path / 'held_out.json'
    rc = cli.main(['held_out', str(out), '--lock', str(custom)])
    assert rc == 2
    assert 'canonical' in capsys.readouterr().err
    assert not custom.exists() and not out.exists()


def test_cli_heldout_cyclic_lock_symlink_exits_2(tmp_path: Path, capsys, monkeypatch):
    cli = _load_cli()
    a, b = tmp_path / 'a.lock', tmp_path / 'b.lock'
    a.symlink_to(b)
    b.symlink_to(a)

    def _boom(**_kwargs):
        raise AssertionError('run_benchmark must not run with a cyclic --lock')

    monkeypatch.setattr(cli, 'run_benchmark', _boom)
    out = tmp_path / 'held_out.json'
    rc = cli.main(['held_out', str(out), '--lock', str(a)])
    assert rc == 2
    assert 'error' in capsys.readouterr().err
    assert not out.exists()


def test_cli_atomic_json_publish_leaves_no_partial_or_temp_file(tmp_path: Path):
    cli = _load_cli()
    out = tmp_path / 'nested' / 'held_out.json'
    cli.write_json_atomic_excl(out, {'ok': True})
    assert json.loads(out.read_text(encoding = 'utf-8')) == {'ok': True}
    assert [p.name for p in out.parent.iterdir()] == ['held_out.json']

    with pytest.raises(validation.ValidationError):
        cli.write_json_atomic_excl(out, {'ok': False})
    assert json.loads(out.read_text(encoding = 'utf-8')) == {'ok': True}
    assert [p.name for p in out.parent.iterdir()] == ['held_out.json']

    # A serialization failure must not leave a partial final file or a stray temp file.
    bad = tmp_path / 'bad.json'
    with pytest.raises(TypeError):
        cli.write_json_atomic_excl(bad, {'x': object()})
    assert not bad.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith('.tmp')]
