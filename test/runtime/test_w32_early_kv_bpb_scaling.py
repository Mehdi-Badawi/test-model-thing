"""Unit tests for Wave 32 Partner (`D#51 x D#52`) zero-cross-stage-gradient prose BPB scaling."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.w32_early_kv_bpb_scaling as w32
import tmt.util.validation as validation
from tmt.model.hybrid import build_stack_model


def _mini_hp(**overrides) -> w32.W32Hyperparams:
    base = w32.W32Hyperparams(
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


def test_seed_split_and_cohort_sha_guards():
    assert len(w32.HELDOUT_SEEDS) == 8
    assert w32.verify_seed_split(w32.DEV_SEEDS, 'dev') == w32.DEV_SEEDS
    assert w32.verify_seed_split(w32.HELDOUT_SEEDS, 'held_out') == w32.HELDOUT_SEEDS
    assert set(w32.DEV_SEEDS).isdisjoint(set(w32.HELDOUT_SEEDS))
    assert w32.PRIOR_HELDOUT_SEEDS.isdisjoint(set(w32.HELDOUT_SEEDS))
    assert set(w32.W31_HELDOUT_SEEDS).issubset(w32.PRIOR_HELDOUT_SEEDS)
    assert w32.HELDOUT_COHORT_SHA in w32.DEFAULT_HELDOUT_LOCK.name

    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split((11, 33401), 'dev')
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split((11, 33201), 'dev')
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split(w32.HELDOUT_SEEDS[:5], 'held_out')
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split((11, 11), 'dev')


def test_heldout_lock_cohort_pin_and_atomic_excl_json_write(tmp_path: Path):
    # Reject lock path missing canonical cohort_sha
    bad_lock = tmp_path / 'held_out_no_sha.lock'
    with pytest.raises(validation.ValidationError):
        w32.acquire_heldout_lock(bad_lock)
    assert not bad_lock.exists()

    # Reject wrong seed cohort
    good_lock = tmp_path / f'held_out_{w32.HELDOUT_COHORT_SHA}.lock'
    with pytest.raises(validation.ValidationError):
        w32.acquire_heldout_lock(good_lock, seeds = (11, 22, 33))
    assert not good_lock.exists()

    # Acquire once with O_EXCL, reject second attempt
    created = w32.acquire_heldout_lock(good_lock)
    assert created == good_lock and good_lock.exists()
    lock_doc = json.loads(good_lock.read_text(encoding = 'utf-8'))
    assert lock_doc['cohort_sha'] == w32.HELDOUT_COHORT_SHA
    assert lock_doc['seeds'] == list(w32.HELDOUT_SEEDS)

    with pytest.raises(validation.ValidationError):
        w32.acquire_heldout_lock(good_lock)

    # Atomic O_EXCL JSON write & pre-check before lock acquisition
    out_path = tmp_path / 'held_out.json'
    w32.write_json_excl(out_path, {'ok': True})
    assert json.loads(out_path.read_text(encoding = 'utf-8')) == {'ok': True}
    with pytest.raises(validation.ValidationError):
        w32.write_json_excl(out_path, {'ok': False})

    fresh_lock = tmp_path / f'fresh_{w32.HELDOUT_COHORT_SHA}.lock'
    with pytest.raises(validation.ValidationError):
        w32.run_benchmark(
            mode = 'held_out',
            seeds = w32.HELDOUT_SEEDS,
            lock_path = fresh_lock,
            out_path = out_path,
            verbose = False,
        )
    assert not fresh_lock.exists()


def _load_script():
    spec = importlib.util.spec_from_file_location(
        'run_w32_early_kv_bpb_scaling',
        Path(__file__).resolve().parents[2] / 'scripts' / 'run_w32_early_kv_bpb_scaling.py',
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_canonical_lock_lives_outside_repo_and_is_cohort_pinned():
    lock = w32.DEFAULT_HELDOUT_LOCK
    assert lock.parent == w32.HELDOUT_ARTIFACT_DIR
    assert w32.HELDOUT_COHORT_SHA in lock.name
    assert w32.resolve_pinned_lock(lock) == lock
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
    # Same cohort_sha in the filename but a non-canonical directory, a bare name, and a bad name.
    bad_locks = [
        tmp_path / w32.DEFAULT_HELDOUT_LOCK.name,
        tmp_path / 'other.lock',
        Path(w32.DEFAULT_HELDOUT_LOCK.name),
        w32.DEFAULT_HELDOUT_LOCK.parent / 'held_out_other.lock',
    ]
    for bad in bad_locks:
        rc = mod.main(['held_out', str(out), '--lock', str(bad)])
        assert rc == 2, bad
        assert not bad.exists()
        assert not out.exists()
    assert calls == []
    assert 'canonical' in capsys.readouterr().err

    # Default and explicit canonical lock reach the benchmark with the canonical path.
    with pytest.raises(_Reached):
        mod.main(['held_out', str(out)])
    with pytest.raises(_Reached):
        mod.main(['held_out', str(out), '--lock', str(w32.DEFAULT_HELDOUT_LOCK)])
    assert calls == [w32.DEFAULT_HELDOUT_LOCK, w32.DEFAULT_HELDOUT_LOCK]


def test_write_json_excl_is_atomic_fsynced_and_no_overwrite(tmp_path: Path, monkeypatch):
    # Failed serialization leaves neither a target nor a temp file.
    target = tmp_path / 'sub' / 'held_out.json'
    with pytest.raises(TypeError):
        w32.write_json_excl(target, {'bad': object()})
    assert not target.exists()
    assert list(target.parent.iterdir()) == []

    # Successful publish fsyncs and leaves exactly the target.
    synced: list[int] = []
    real_fsync = w32.os.fsync
    monkeypatch.setattr(w32.os, 'fsync', lambda fd: (synced.append(fd), real_fsync(fd))[1])
    assert w32.write_json_excl(target, {'ok': 1}) == target
    assert synced, 'fsync was not called before publishing'
    assert json.loads(target.read_text(encoding = 'utf-8')) == {'ok': 1}
    assert [p.name for p in target.parent.iterdir()] == ['held_out.json']

    # Existing target is never overwritten and no temp file is left behind.
    with pytest.raises(validation.ValidationError):
        w32.write_json_excl(target, {'ok': 2})
    assert json.loads(target.read_text(encoding = 'utf-8')) == {'ok': 1}
    assert [p.name for p in target.parent.iterdir()] == ['held_out.json']


def test_holm_adjust_matches_hand_computed_values():
    assert w32.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert w32.holm_adjust([0.5]) == [0.5]
    assert w32.holm_adjust([0.4, 0.9]) == pytest.approx([0.8, 0.9])


def test_parameter_parity_estimated_and_instantiated():
    hp = w32.W32Hyperparams()
    configs = w32.build_backbone_configs(hp)
    instantiated: dict[str, int] = {}
    for backbone, cfg in configs.items():
        model = build_stack_model(cfg, model_seed = 11)
        actual = d51_k._count_trainable_params(model)
        est = w32.estimate_params(cfg)
        assert actual == est, f'{backbone}: actual={actual} != est={est}'
        instantiated[backbone] = actual

    min_p, max_p = min(instantiated.values()), max(instantiated.values())
    spread = (max_p - min_p) / float(min_p)
    assert spread <= 0.02, f'param spread {spread:.4f} exceeds 2%: {instantiated}'
    assert w32.kv_bank_mem_bytes(configs[w32.BACKBONE_SWA]) == 0
    assert w32.kv_bank_mem_bytes(configs[w32.BACKBONE_EARLY_KV]) > 0


@pytest.mark.parametrize('backbone,regime', w32.FOCUSED_CELL_PAIRS)
def test_exact_zero_future_token_causality(backbone: str, regime: str):
    hp = w32.W32Hyperparams()
    cfg = w32.build_backbone_configs(hp, backbones = (backbone,))[backbone]
    model = build_stack_model(cfg, model_seed = 17)
    partition, _, _, rear_h0_norm, rear_h0_alpha = w32.REGIME_SPECS[regime]

    seq_len = 40
    cut = 20
    base = [((i * 13 + 5) % 250) + 1 for i in range(seq_len)]
    mut = list(base)
    for i in range(cut, seq_len):
        mut[i] = ((mut[i] + 37) % 250) + 1

    x_base = mx.array([base], dtype = mx.int32)
    x_mut = mx.array([mut], dtype = mx.int32)
    out_base = w32.forward_staged_batched(
        model,
        x_base,
        partition,
        detach_boundaries = False,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
    )['logits']
    out_mut = w32.forward_staged_batched(
        model,
        x_mut,
        partition,
        detach_boundaries = False,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
    )['logits']
    diff = mx.max(mx.abs(out_base[:, :cut, :] - out_mut[:, :cut, :]))
    mx.eval(diff)
    assert float(diff.item()) == 0.0


@pytest.mark.parametrize('regime', w32.DECOUPLED_REGIMES)
def test_exact_zero_cross_stage_backward_all_decoupled_regimes(regime: str):
    hp = w32.W32Hyperparams()
    cfg = w32.build_backbone_configs(hp, backbones = (w32.BACKBONE_EARLY_KV,))[w32.BACKBONE_EARLY_KV]
    model = build_stack_model(cfg, model_seed = 19)
    partition, _, _, rear_h0_norm, rear_h0_alpha = w32.REGIME_SPECS[regime]

    in_ids = mx.array([[((i * 7 + 3) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    tgt_ids = mx.array([[((i * 7 + 4) % 250) + 1 for i in range(24)]], dtype = mx.int32)
    weights = mx.ones((1, 24), dtype = mx.float32)

    max_upstream = w32.verify_zero_cross_stage_gradient(
        model,
        in_ids,
        tgt_ids,
        weights,
        partition,
        rear_h0_alpha = rear_h0_alpha,
        rear_h0_norm = rear_h0_norm,
        rms_norm_eps = hp.rms_norm_eps,
    )
    assert max_upstream == 0.0, f'{regime} leaked cross-stage gradient: {max_upstream}'

    # Contrast with E2E (detach_boundaries=False): Stage 0 MUST receive nonzero grad.
    stage_params = d51_k._split_k_stage_params(model, partition)

    def _e2e_loss(sp_list):
        model.update(d51_k._merge_k_stage_params(sp_list))
        out = w32.forward_staged_batched(
            model,
            in_ids,
            partition,
            detach_boundaries = False,
            rear_h0_alpha = rear_h0_alpha,
            rear_h0_norm = rear_h0_norm,
        )
        return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

    _, grads_e2e = mx.value_and_grad(_e2e_loss)(stage_params)
    assert float(d51_k._grad_sq_norm_mx(grads_e2e[0]).item()) > 0.0


def test_analytic_stage_memory_ordering():
    m_e2e = w32.stage_mem_bytes((8,), 4, 64, 30)
    m_1124 = w32.stage_mem_bytes((1, 1, 2, 4), 4, 64, 30, has_local_ce = True, stale_tau = 1)
    m_2114 = w32.stage_mem_bytes((2, 1, 1, 4), 4, 64, 30, has_local_ce = True, stale_tau = 1)
    m_2114_ln = w32.stage_mem_bytes(
        (2, 1, 1, 4), 4, 64, 30, has_local_ce = True, has_rear_h0_residual = True, stale_tau = 1
    )
    m_2123_ln = w32.stage_mem_bytes(
        (2, 1, 2, 3), 4, 64, 30, has_local_ce = True, has_rear_h0_residual = True, stale_tau = 1
    )
    assert max(m_2114) == max(m_1124) < max(m_e2e)
    assert max(m_2123_ln) == max(m_1124) < max(m_2114_ln) < max(m_e2e)


def test_mini_end_to_end_smoke_and_exact_holm_family_sizes():
    hp = _mini_hp()
    payload = w32.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        cell_pairs = w32.FOCUSED_CELL_PAIRS,
        workers = 1,
        verbose = False,
    )
    summary = payload['summary']
    assert summary['param_spread'] <= 0.02
    assert summary['family_sizes'] == w32.EXPECTED_FAMILY_SIZES

    for fam_name, expected_m in w32.EXPECTED_FAMILY_SIZES.items():
        fam = summary['paired_families'][fam_name]
        for metric in w32.HOLM_METRICS:
            rows = fam[metric]
            assert len(rows) == expected_m, f'{fam_name}[{metric}] len={len(rows)} != {expected_m}'
            for r in rows:
                assert r['p_holm_pooled'] >= r['p_holm'] - 1e-12
                assert 'holm_ci_low' not in r
                assert 'holm_ci_high' not in r
                assert 'holm_alpha' not in r

    cells = summary['cells']
    for backbone, regime in w32.FOCUSED_CELL_PAIRS:
        ck = w32.cell_key(backbone, regime)
        c = cells[ck]
        if regime == 'e2e_k1':
            assert c['metrics']['sync_fraction']['mean'] == pytest.approx(1.0)
            assert c['trainer_lag_impl'] == 'none'
            assert c['cross_stage_grad_max_sq_norm'] is None
        else:
            assert c['metrics']['sync_fraction']['mean'] == pytest.approx(0.0)
            assert c['trainer_lag_impl'] == 'lagged_weight_recomputation'
            assert c['cross_stage_grad_max_sq_norm'] == 0.0
            assert c['sim_schedule_kind'] == 'analytic_discrete_event_dag'
            # Exact 0.0 verified on 100% of decoupled steps (every step, every seed).
            assert c['cross_stage_checked_steps'] == c['train_updates_total'] > 0
            assert c['cross_stage_leak_steps'] == 0
            assert c['train_head_params'] > 0
        assert c['total_train_params'] == c['params'] + c['train_head_params']
    assert summary['total_train_param_spread'] >= summary['param_spread']

    mod = _load_script()
    md = mod.format_report_markdown(payload)
    assert '95% Paired CI' in md
    assert 'LocalCEHead' in md
    assert 'Family A' in md and 'Family B' in md and 'Family C' in md


# ---------------------------------------------------------------------------
# Post-audit guardrail tests (M1, M2, L1, L3)
# ---------------------------------------------------------------------------


def test_upstream_grad_verifier_rejects_nonfinite_and_detects_tiny_float32():
    zeros = {'a': mx.zeros((3, 4), dtype = mx.float32), 'b': [mx.zeros((2,), dtype = mx.float32)]}
    assert w32._max_abs_upstream_grad([zeros]) == 0.0

    # NaN must raise (a `>` comparison would silently ignore it), wherever it sits.
    with pytest.raises(validation.ValidationError):
        w32._max_abs_upstream_grad([{'a': mx.array([0.0, float('nan')], dtype = mx.float32)}])
    with pytest.raises(validation.ValidationError):
        w32._max_abs_upstream_grad([zeros, {'a': mx.array([float('inf'), 0.0], dtype = mx.float32)}])
    with pytest.raises(validation.ValidationError):
        w32._max_abs_upstream_grad([{'a': mx.array([-float('inf')], dtype = mx.float32)}])

    # float32(1e-30) squares to 0.0 in float32; the elementwise check must still see a leak.
    tiny = {'a': mx.array([0.0, 1e-30, 0.0], dtype = mx.float32)}
    assert w32._max_abs_upstream_grad([zeros, tiny]) > 0.0


def test_run_benchmark_held_out_rejects_nonfrozen_inputs_before_any_lock(tmp_path: Path, monkeypatch):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    alt = tmp_path / 'alt' / w32.DEFAULT_HELDOUT_LOCK.name

    # 1) alternate lock path
    with pytest.raises(validation.ValidationError):
        w32.run_benchmark(mode = 'held_out', lock_path = alt, verbose = False)
    # 2) modified hyperparameters (canonical lock path, so only `hp` can be the reason)
    with pytest.raises(validation.ValidationError, match = 'W32Hyperparams'):
        w32.run_benchmark(mode = 'held_out', hp = _mini_hp(), lock_path = canon, verbose = False)
    # 3) partial cell pairs
    with pytest.raises(validation.ValidationError, match = 'FOCUSED_CELL_PAIRS'):
        w32.run_benchmark(
            mode = 'held_out',
            cell_pairs = w32.FOCUSED_CELL_PAIRS[:2],
            lock_path = canon,
            verbose = False,
        )
    assert not alt.exists() and not alt.parent.exists()
    assert not canon.exists() and not canon.parent.exists()


@pytest.mark.parametrize(
    'override',
    [{'updates': 200.0}, {'updates': True}, {'lr': 1}, {'base_dim': 32.0}, {'eval_spans': list(w32.SPANS)}],
)
def test_run_benchmark_held_out_rejects_equal_but_wrong_typed_hp_before_any_lock(
    tmp_path: Path, monkeypatch, override
):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    bad_hp = w32.W32Hyperparams(**override)
    with pytest.raises(validation.ValidationError, match = 'W32Hyperparams'):
        w32.run_benchmark(mode = 'held_out', hp = bad_hp, lock_path = canon, verbose = False)
    assert not canon.exists() and not canon.parent.exists()


def _count_acquire(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = w32.acquire_heldout_lock

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(w32, 'acquire_heldout_lock', spy)
    return calls


@pytest.mark.parametrize(
    'bad_seeds',
    [
        (33401.0,) + tuple(w32.HELDOUT_SEEDS[1:]),
        (33401.5,) + tuple(w32.HELDOUT_SEEDS[1:]),
        ('33401',) + tuple(w32.HELDOUT_SEEDS[1:]),
        (True,) + tuple(w32.HELDOUT_SEEDS[1:]),
        ('bad',) + tuple(w32.HELDOUT_SEEDS[1:]),
        '33401',
        b'33401',
        [float(s) for s in w32.HELDOUT_SEEDS],
    ],
)
def test_run_benchmark_held_out_rejects_non_exact_int_seeds_before_any_lock(
    tmp_path: Path, monkeypatch, bad_seeds
):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    calls = _count_acquire(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w32.run_benchmark(mode = 'held_out', seeds = bad_seeds, lock_path = canon, verbose = False)
    assert len(calls) == 0
    assert not canon.exists() and not canon.parent.exists()
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split(bad_seeds, 'held_out')
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split(bad_seeds, 'dev')


@pytest.mark.parametrize(
    'bad_pairs',
    [
        [(1, 'a')],
        [('a', 2.0)],
        'ab',
        [('a',)],
    ],
)
def test_run_benchmark_held_out_rejects_non_str_cell_pairs_before_any_lock(
    tmp_path: Path, monkeypatch, bad_pairs
):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    calls = _count_acquire(monkeypatch)
    with pytest.raises(validation.ValidationError):
        w32.run_benchmark(mode = 'held_out', cell_pairs = bad_pairs, lock_path = canon, verbose = False)
    assert len(calls) == 0
    assert not canon.exists() and not canon.parent.exists()


@pytest.mark.parametrize(
    'override',
    [{'eval_spans': (16.0, 48.0, 80.0)}, {'eval_spans': (16, 48, True)}, {'eval_spans': [16, 48, 80]}],
)
def test_run_benchmark_held_out_rejects_nested_wrong_typed_hp_before_any_lock(
    tmp_path: Path, monkeypatch, override
):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    calls = _count_acquire(monkeypatch)
    with pytest.raises(validation.ValidationError, match = 'W32Hyperparams'):
        w32.run_benchmark(
            mode = 'held_out',
            hp = w32.W32Hyperparams(**override),
            lock_path = canon,
            verbose = False,
        )
    assert len(calls) == 0
    assert not canon.exists() and not canon.parent.exists()


def test_exact_typed_equal_recursion():
    f = w32._exact_typed_equal
    assert f((16, 48), (16, 48))
    assert not f((16.0, 48), (16, 48))
    assert not f((16, True), (16, 1))
    assert not f([16, 48], (16, 48))
    assert not f({'a': 1.0}, {'a': 1})
    assert f({'a': (1, 2)}, {'a': (1, 2)})
    assert not f(float('nan'), float('nan'))


def test_run_benchmark_held_out_rejects_non_int_workers_before_any_lock(
    tmp_path: Path, monkeypatch
):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    for workers in (1.0, True):
        with pytest.raises(validation.ValidationError, match = 'workers'):
            w32.run_benchmark(
                mode = 'held_out', workers = workers, lock_path = canon, verbose = False
            )
    assert not canon.exists() and not canon.parent.exists()


def test_resolve_pinned_lock_cyclic_symlink_and_symlink_dotdot(tmp_path: Path, monkeypatch):
    canon_dir = tmp_path / 'canon'
    canon_dir.mkdir()
    canon = canon_dir / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    assert w32.resolve_pinned_lock(canon) == canon

    # Cyclic symlink -> ValidationError, not RuntimeError/OSError.
    a, b = tmp_path / 'a', tmp_path / 'b'
    try:
        a.symlink_to(b)
        b.symlink_to(a)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(a)

    # `<canonical dir>/link/../<name>` is lexically canonical but really lives elsewhere.
    deep = tmp_path / 'elsewhere' / 'deep'
    deep.mkdir(parents = True)
    (canon_dir / 'link').symlink_to(deep)
    tricky = canon_dir / 'link' / '..' / canon.name
    assert os.path.normpath(os.path.abspath(tricky)) == os.path.normpath(os.path.abspath(canon))
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(tricky)
    assert not (tmp_path / 'elsewhere' / canon.name).exists()


def test_json_outputs_are_strict_rfc8259(tmp_path: Path):
    target = tmp_path / 'nan.json'
    with pytest.raises(ValueError):
        w32.write_json_excl(target, {'x': float('nan')})
    assert not target.exists()
    assert not list(tmp_path.glob('.nan.json.*'))

    hp = _mini_hp()
    payload = w32.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        cell_pairs = w32.FOCUSED_CELL_PAIRS,
        workers = 1,
        out_path = tmp_path / 'dev.json',
        verbose = False,
    )
    e2e_runs = [r for r in payload['runs'] if r['regime'] == 'e2e_k1']
    assert e2e_runs and all(r['cross_stage_grad_max_sq_norm'] is None for r in e2e_runs)
    text = (tmp_path / 'dev.json').read_text(encoding = 'utf-8')
    assert 'NaN' not in text and 'Infinity' not in text
    json.loads(text, parse_constant = lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_wlt_legend_in_report(tmp_path: Path):
    mod = _load_script()
    assert '0/8/0' in mod.WLT_LEGEND and 'negative' in mod.WLT_LEGEND


# ---------------------------------------------------------------------------
# Re-audit 3 regressions (Note 4): snapshots, out_path/lock collisions, pinned-lock symlinks
# ---------------------------------------------------------------------------


class _Stop(Exception):
    pass


class _FlakyList(list):
    """Valid on the first iteration, then drops everything (mutates after validation)."""

    def __init__(self, items):
        super().__init__(items)
        self._iters = 0

    def __iter__(self):
        self._iters += 1
        return iter(list(super().__iter__()) if self._iters == 1 else [])

    def __len__(self):
        return super().__len__() if self._iters == 0 else 0


class _FlakyTuple(tuple):
    def __iter__(self):
        return iter(())


def _canon_patch(tmp_path: Path, monkeypatch) -> Path:
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    return canon


def test_run_benchmark_rejects_cell_pairs_subclasses_before_any_lock(tmp_path: Path, monkeypatch):
    canon = _canon_patch(tmp_path, monkeypatch)
    calls = _count_acquire(monkeypatch)
    inner_sub = type('_P', (tuple,), {})
    bad_inputs = [
        _FlakyList(w32.FOCUSED_CELL_PAIRS),
        _FlakyTuple(w32.FOCUSED_CELL_PAIRS),
        [inner_sub(p) for p in w32.FOCUSED_CELL_PAIRS],
    ]
    for bad in bad_inputs:
        with pytest.raises(validation.ValidationError):
            w32.run_benchmark(mode = 'held_out', cell_pairs = bad, lock_path = canon, verbose = False)
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


def test_run_benchmark_dispatches_from_single_immutable_cell_pairs_snapshot(tmp_path: Path, monkeypatch):
    # Dev mode: a mutating list subclass is materialized ONCE; jobs come from that snapshot.
    pairs = _FlakyList(w32.FOCUSED_CELL_PAIRS[:2])
    jobs: list[tuple] = []

    def _fake_worker(job):
        jobs.append(job)
        if len(jobs) == 4:
            raise _Stop
        return {}

    monkeypatch.setattr(w32, '_cell_worker', _fake_worker)
    with pytest.raises(_Stop):
        w32.run_benchmark(
            mode = 'dev', seeds = (11, 22), hp = _mini_hp(), cell_pairs = pairs, workers = 1, verbose = False
        )
    assert [(j[1], j[2]) for j in jobs] == [tuple(p) for p in w32.FOCUSED_CELL_PAIRS[:2]] * 2


def test_run_benchmark_held_out_snapshots_exact_list_pairs_and_uses_returned_canonical_lock(
    tmp_path: Path, monkeypatch
):
    canon = _canon_patch(tmp_path, monkeypatch)
    other = tmp_path / 'returned' / canon.name
    seen: list[Path] = []
    monkeypatch.setattr(w32, 'resolve_pinned_lock', lambda lock: other)

    def _spy(lock, **kwargs):
        seen.append(lock)
        raise _Stop

    monkeypatch.setattr(w32, 'acquire_heldout_lock', _spy)
    list_pairs = [list(p) for p in w32.FOCUSED_CELL_PAIRS]  # exact list of exact lists is fine
    with pytest.raises(_Stop):
        w32.run_benchmark(
            mode = 'held_out', cell_pairs = list_pairs, lock_path = str(canon), verbose = False
        )
    assert seen == [other]  # the RETURNED canonical lock, never the caller spelling


def test_out_path_colliding_with_lock_is_rejected_before_any_lock(tmp_path: Path, monkeypatch):
    canon = _canon_patch(tmp_path, monkeypatch)
    calls = _count_acquire(monkeypatch)
    colliding = [
        canon,  # equal (nonexistent)
        canon / 'child.json',  # descendant
        canon / 'a' / 'b.json',  # deeper descendant
        canon.parent,  # parent (nonexistent)
        canon.parent.parent / 'canon',  # lexical alias of the parent
        tmp_path / 'canon' / '.' / canon.name,  # non-normalized spelling of the lock
        tmp_path / 'canon' / 'sub' / '..' / canon.name,  # `..` spelling of the lock
    ]
    for out in colliding:
        with pytest.raises(validation.ValidationError, match = 'collides'):
            w32.run_benchmark(
                mode = 'held_out', lock_path = canon, out_path = out, verbose = False
            )
    try:
        (tmp_path / 'dangling_to_lock').symlink_to(canon)
        (tmp_path / 'dangling_to_child').symlink_to(canon / 'child.json')
        (tmp_path / 'dangling_to_parent').symlink_to(canon.parent)
        (tmp_path / 'chain').symlink_to(tmp_path / 'dangling_to_lock')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    for name in ('dangling_to_lock', 'dangling_to_child', 'dangling_to_parent', 'chain'):
        assert not (tmp_path / name).exists()  # dangling: Path.exists() alone would not catch these
        with pytest.raises(validation.ValidationError, match = 'collides'):
            w32.run_benchmark(
                mode = 'held_out', lock_path = canon, out_path = tmp_path / name, verbose = False
            )
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()
    assert not list(tmp_path.glob('.*.tmp'))


def test_out_path_collision_helper_allows_unrelated_paths(tmp_path: Path, monkeypatch):
    canon = _canon_patch(tmp_path, monkeypatch)
    w32._reject_out_path_lock_collision(tmp_path / 'out' / 'held_out.json', canon)
    w32._reject_out_path_lock_collision(tmp_path / 'canon_sibling' / 'x.json', canon)
    w32._reject_out_path_lock_collision(tmp_path / 'canon' / 'other.json', canon)


def test_cli_exits_2_for_out_path_colliding_with_lock_without_creating_lock(
    tmp_path: Path, monkeypatch, capsys
):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    for out in (canon, canon / 'x.json', canon.parent):
        rc = mod.main(['held_out', str(out), '--lock', str(canon)])
        assert rc == 2, out
    assert 'collides' in capsys.readouterr().err
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


def test_resolve_pinned_lock_rejects_dotdot_and_symlink_components(tmp_path: Path, monkeypatch):
    canon_dir = tmp_path / 'canon'
    canon_dir.mkdir()
    canon = canon_dir / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)

    # `canon / '..' / canon.parent.name / name` normalizes to the canonical path but has `..`.
    dotdot = canon_dir / '..' / canon_dir.name / canon.name
    assert os.path.normpath(dotdot) == os.path.normpath(canon)
    with pytest.raises(validation.ValidationError, match = r"\.\."):
        w32.resolve_pinned_lock(dotdot)
    with pytest.raises(validation.ValidationError, match = r"\.\."):
        w32.resolve_pinned_lock(str(canon) + '/../' + canon.name)

    # Dangling symlink as the lock itself.
    try:
        canon.symlink_to(tmp_path / 'nowhere')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    with pytest.raises(validation.ValidationError, match = 'symlink'):
        w32.resolve_pinned_lock(canon)
    canon.unlink()

    # Symlink cycle as a component.
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.symlink_to(b)
    b.symlink_to(a)
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(a / canon.name)

    # Canonical spelled through a symlinked ancestor: lexically equal to itself, still rejected.
    real = tmp_path / 'real'
    real.mkdir()
    (tmp_path / 'link').symlink_to(real)
    linked = tmp_path / 'link' / canon.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', linked)
    with pytest.raises(validation.ValidationError, match = 'symlink'):
        w32.resolve_pinned_lock(linked)
    assert not (real / canon.name).exists()


def test_resolve_pinned_lock_eloop_from_lstat_is_validation_error(tmp_path: Path, monkeypatch):
    import errno

    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)

    def _eloop(path, *a, **k):
        raise OSError(errno.ELOOP, 'Too many levels of symbolic links')

    monkeypatch.setattr(w32.os, 'lstat', _eloop)
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(canon)


def test_verify_seed_split_snapshots_before_validating_and_rejects_subclasses():
    class _MutList(list):
        def __iter__(self):
            return iter(w32.DEV_SEEDS if getattr(self, '_n', 0) == 0 and not setattr(self, '_n', 1) else [1.5])

    class _Tup(tuple):
        pass

    class _Int(int):
        pass

    for bad in (_MutList(w32.DEV_SEEDS), _Tup(w32.DEV_SEEDS), range(11, 13)):
        for mode in ('dev', 'held_out'):
            with pytest.raises(validation.ValidationError):
                w32.verify_seed_split(bad, mode)
    with pytest.raises(validation.ValidationError):
        w32.verify_seed_split((_Int(11), 22), 'dev')

    seeds = [11, 22]
    got = w32.verify_seed_split(seeds, 'dev')
    assert type(got) is tuple and got == (11, 22)
    seeds.append(33)
    seeds[0] = 99
    assert got == (11, 22)  # an immutable snapshot, independent of later caller mutation
    held = list(w32.HELDOUT_SEEDS)
    assert w32.verify_seed_split(held, 'held_out') == w32.HELDOUT_SEEDS


# ---------------------------------------------------------------------------
# Re-audit 4 regressions (Note 5): snapshot-first validation, out_path preflight, ENOTDIR lock
# ---------------------------------------------------------------------------


class _StrSub(str):
    pass


def test_cell_pairs_elements_are_validated_on_the_snapshot_not_caller_lists(tmp_path: Path, monkeypatch):
    canon = _canon_patch(tmp_path, monkeypatch)
    calls = _count_acquire(monkeypatch)
    real_require = validation.require

    # (a) A caller list is mutated (equal str subclass swapped in) while the pre-snapshot type guard
    # runs: the snapshot taken afterwards holds the subclass, so exact-str validation on it rejects.
    pairs = [list(p) for p in w32.FOCUSED_CELL_PAIRS]

    def _swap_before_snapshot(cond, msg):
        if 'exact tuple/list pairs' in msg:
            for p in pairs:
                p[0] = _StrSub(p[0])
        return real_require(cond, msg)

    monkeypatch.setattr(w32.validation, 'require', _swap_before_snapshot)
    with pytest.raises(validation.ValidationError, match = r'\(str, str\)'):
        w32.run_benchmark(mode = 'held_out', cell_pairs = pairs, lock_path = canon, verbose = False)
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()

    # (b) Mutation AFTER the snapshot is taken cannot affect the validated, frozen pairs.
    pairs2 = [list(p) for p in w32.FOCUSED_CELL_PAIRS]
    seen: list[Path] = []

    def _swap_after_snapshot(cond, msg):
        if 'exact frozen seeds' in msg:
            for p in pairs2:
                p[0] = 'tampered'
        return real_require(cond, msg)

    def _spy(lock, **kwargs):
        seen.append(lock)
        raise _Stop

    monkeypatch.setattr(w32.validation, 'require', _swap_after_snapshot)
    monkeypatch.setattr(w32, 'acquire_heldout_lock', _spy)
    with pytest.raises(_Stop):
        w32.run_benchmark(mode = 'held_out', cell_pairs = pairs2, lock_path = canon, verbose = False)
    assert seen == [canon]

    # (c) Wrong-length / str-subclass / non-sequence inner pairs are rejected outright.
    monkeypatch.setattr(w32.validation, 'require', real_require)
    for bad in (
        [list(p) + ['x'] for p in w32.FOCUSED_CELL_PAIRS],
        [[_StrSub(p[0]), p[1]] for p in w32.FOCUSED_CELL_PAIRS],
        ['ab' for _ in w32.FOCUSED_CELL_PAIRS],
    ):
        with pytest.raises(validation.ValidationError):
            w32.run_benchmark(mode = 'held_out', cell_pairs = bad, lock_path = canon, verbose = False)


def test_out_path_existing_entry_dotdot_symlink_and_enotdir_rejected_before_lock(
    tmp_path: Path, monkeypatch
):
    canon = _canon_patch(tmp_path, monkeypatch)
    calls = _count_acquire(monkeypatch)
    (tmp_path / 'unrelated.txt').write_text('x')
    (tmp_path / 'afile').write_text('x')
    real_dir = tmp_path / 'realdir'
    real_dir.mkdir()
    try:
        (tmp_path / 'dangling_out').symlink_to(tmp_path / 'nowhere' / 'target.json')
        (tmp_path / 'to_file').symlink_to(tmp_path / 'unrelated.txt')
        (tmp_path / 'linkdir').symlink_to(real_dir)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    bad_outs = {
        'dangling symlink to unrelated target': tmp_path / 'dangling_out',
        'symlink to existing file': tmp_path / 'to_file',
        'existing regular file': tmp_path / 'unrelated.txt',
        '<lock>/../output.json': canon / '..' / 'output.json',
        'dotdot elsewhere': tmp_path / 'realdir' / '..' / 'o.json',
        'symlink prefix dir': tmp_path / 'linkdir' / 'o.json',
        'ENOTDIR ancestor': tmp_path / 'afile' / 'sub' / 'o.json',
        'ENOTDIR direct child': tmp_path / 'afile' / 'o.json',
    }
    assert not (tmp_path / 'dangling_out').exists()  # Path.exists() alone would let this through
    for label, out in bad_outs.items():
        with pytest.raises(validation.ValidationError):
            w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = out, verbose = False)
        assert calls == [], label
    assert not canon.exists() and not canon.parent.exists()
    assert not list(real_dir.iterdir()) and not list(tmp_path.glob('.*.tmp'))
    assert not (tmp_path / 'nowhere').exists()
    # Unrelated fresh path stays acceptable to the preflight.
    w32._reject_unsafe_out_path(tmp_path / 'fresh' / 'held_out.json')
    w32._reject_out_path_lock_collision(tmp_path / 'fresh' / 'held_out.json', canon)


def test_cli_exits_2_for_unsafe_out_paths_without_creating_lock(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    (tmp_path / 'afile').write_text('x')
    try:
        (tmp_path / 'dangling_out').symlink_to(tmp_path / 'elsewhere.json')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    for out in (
        tmp_path / 'dangling_out',
        canon / '..' / 'output.json',
        tmp_path / 'afile' / 'sub' / 'o.json',
    ):
        assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2, out
    assert capsys.readouterr().err.count('error:') == 3
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


def test_resolve_pinned_lock_enotdir_ancestor_is_rejected_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    blocker = tmp_path / 'blocker'
    blocker.write_text('not a directory')
    canon = blocker / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(canon)
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(str(canon))
    # Directly below the file ancestor too.
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', blocker / w32.DEFAULT_HELDOUT_LOCK.name)
    with pytest.raises(validation.ValidationError):
        w32.resolve_pinned_lock(blocker / w32.DEFAULT_HELDOUT_LOCK.name)
    # CLI: exit 2 before any work.
    mod = _load_script()
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    assert mod.main(['held_out', str(tmp_path / 'o.json'), '--lock', str(canon)]) == 2
    assert 'error:' in capsys.readouterr().err
    assert calls == [] and blocker.read_text() == 'not a directory'
    # Only ENOENT is "missing": a fully nonexistent canonical spelling still resolves.
    fresh = tmp_path / 'fresh' / 'canon' / canon.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', fresh)
    assert w32.resolve_pinned_lock(fresh) == fresh


# ---------------------------------------------------------------------------
# Re-audit 5 regressions (Note 6): 255-byte leaf temp name, full-prefix lstat scan, single immutable
# Path conversion, identity container checks
# ---------------------------------------------------------------------------


def test_write_json_excl_publishes_valid_255_byte_basename(tmp_path: Path):
    leaf = ('a' * 250) + '.json'
    assert len(leaf) == 255
    out = tmp_path / 'long' / leaf
    published = w32.write_json_excl(out, {'ok': True})
    assert published == out
    assert json.loads(out.read_text(encoding = 'utf-8')) == {'ok': True}
    assert [p.name for p in out.parent.iterdir()] == [leaf]  # temp removed
    with pytest.raises(validation.ValidationError):
        w32.write_json_excl(out, {'ok': False})
    # The preflight accepts the valid 255-byte leaf (nonexistent) and then rejects it once present.
    fresh = tmp_path / 'fresh' / leaf
    w32._reject_unsafe_out_path(fresh)
    with pytest.raises(validation.ValidationError, match = 'already exists'):
        w32._reject_unsafe_out_path(out)


def test_reject_unsafe_out_path_scans_every_prefix_after_enoent(tmp_path: Path, monkeypatch):
    import errno

    seen: list[str] = []
    real = os.lstat
    target = tmp_path / 'missing' / 'deeper' / 'o.json'

    def fake(p, *a, **k):
        seen.append(str(p))
        if str(p) == str(target.parent):
            raise OSError(errno.ELOOP, 'loop')  # non-ENOENT error below a missing directory
        return real(p, *a, **k)

    monkeypatch.setattr(os, 'lstat', fake)
    with pytest.raises(validation.ValidationError, match = 'cannot be inspected'):
        w32._reject_unsafe_out_path(target)
    assert str(tmp_path / 'missing') in seen and str(target.parent) in seen
    # No early stop: all prefixes through the leaf are inspected when everything is merely missing.
    seen.clear()
    monkeypatch.setattr(os, 'lstat', lambda p, *a, **k: (seen.append(str(p)), real(p, *a, **k))[1])
    w32._reject_unsafe_out_path(target)
    assert seen[-1] == str(target) and str(target.parent) in seen


def test_overlong_or_empty_out_path_rejected_before_lock_api_and_cli(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    long_name = 'a' * 256
    bad = [
        tmp_path / 'missing' / long_name / 'o.json',  # overlong middle component under a missing parent
        tmp_path / 'missing' / long_name,  # overlong leaf under a missing parent
        tmp_path / long_name,  # overlong leaf under an existing parent
        tmp_path / ('é' * 128),  # 256 bytes UTF-8, 128 characters
        Path('/'),  # empty basename
    ]
    for out in bad:
        with pytest.raises(validation.ValidationError):
            w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = out, verbose = False)
        with pytest.raises(validation.ValidationError):
            w32.write_json_excl(out, {'ok': True})
        assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2, out
    assert capsys.readouterr().err.count('error:') == len(bad)
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()
    assert not (tmp_path / 'missing').exists()


def test_stateful_path_subclass_out_path_is_rejected_and_cannot_redirect(tmp_path: Path, monkeypatch):
    canon = _canon_patch(tmp_path, monkeypatch)
    calls = _count_acquire(monkeypatch)
    good = tmp_path / 'good.json'
    evil = tmp_path / 'evil.json'

    class StatefulPath(type(Path())):
        n = 0

        def __fspath__(self):
            StatefulPath.n += 1
            return str(good if StatefulPath.n == 1 else evil)

    sp = StatefulPath(good)
    for fn in (
        lambda: w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = sp, verbose = False),
        lambda: w32.write_json_excl(sp, {'ok': True}),
        lambda: w32._reject_unsafe_out_path(sp),
        lambda: w32._reject_out_path_lock_collision(sp, canon),
    ):
        with pytest.raises(validation.ValidationError, match = 'exact str or plain Path'):
            fn()

    class StrSub(str):
        pass

    with pytest.raises(validation.ValidationError, match = 'exact str or plain Path'):
        w32.write_json_excl(StrSub(str(good)), {'ok': True})  # type: ignore[arg-type]
    assert calls == [] and not good.exists() and not evil.exists()
    assert not canon.exists() and not canon.parent.exists()
    # The validated value is a fresh plain Path, equal to the input for exact types.
    plain = w32._plain_out_path(str(good))
    assert type(plain) is type(Path()) and plain == good


def test_container_subclass_with_metaclass_eq_is_rejected_before_any_lock(tmp_path: Path, monkeypatch):
    canon = tmp_path / 'canon' / w32.DEFAULT_HELDOUT_LOCK.name
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    calls = _count_acquire(monkeypatch)

    class LyingMeta(type):
        def __eq__(cls, other):
            return True

        def __hash__(cls):
            return id(cls)

    class LyingTuple(tuple, metaclass = LyingMeta):
        pass

    class LyingList(list, metaclass = LyingMeta):
        pass

    seeds = LyingTuple(w32.HELDOUT_SEEDS)
    pairs = tuple(w32.FOCUSED_CELL_PAIRS)
    for kwargs in (
        {'seeds': seeds},
        {'seeds': LyingList(w32.HELDOUT_SEEDS)},
        {'cell_pairs': LyingTuple(pairs)},
        {'cell_pairs': LyingList(pairs)},
        {'cell_pairs': [LyingTuple(p) for p in pairs]},
        {'cell_pairs': [LyingList(p) for p in pairs]},
    ):
        with pytest.raises(validation.ValidationError):
            w32.run_benchmark(mode = 'held_out', lock_path = canon, verbose = False, **kwargs)
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


# ---------------------------------------------------------------------------
# Re-audit 6 hardening (Note 7): fixed-width temp basename, PATH_MAX sibling pre-lock check, surrogate
# paths, run_benchmark -> write_json_excl object identity
# ---------------------------------------------------------------------------


def _path_of_exact_bytes(base: Path, total: int) -> Path:
    """Nonexistent path under `base` of exactly `total` bytes, every component <= 200 bytes, leaf 'o'."""

    cur = str(base)
    i = 0
    while len(cur) + 3 + 200 < total - 3:
        cur += '/' + ('d%03d' % i).ljust(200, 'x')
        i += 1
    pad = total - len(cur) - 3  # "/" + pad chars + "/o"
    assert 0 < pad < 255
    cur += '/' + 'p'.ljust(pad, 'p')
    cur += '/o'
    assert len(os.fsencode(cur)) == total
    return Path(cur)


def test_write_json_excl_uses_fixed_width_hex_temp_basename(tmp_path: Path, monkeypatch):
    import re

    seen: list[str] = []
    real_open = os.open

    def spy(p, *a, **k):
        seen.append(os.path.basename(str(p)))
        return real_open(p, *a, **k)

    monkeypatch.setattr(os, 'open', spy)
    for name in ('a.json', 'b' * 200 + '.json'):
        w32.write_json_excl(tmp_path / 'fixed' / name, {'ok': True})
    assert len(seen) == 2
    for base in seen:
        assert re.fullmatch(r'\.w32tmp\.[0-9a-f]{16}', base), base
        assert len(base.encode()) == 24  # '.w32tmp.' (8) + 16 hex, independent of pid/time/out_path
    assert len(w32._sibling_probe(tmp_path / 'x.json').name) == 24


def test_out_path_whose_sibling_temp_exceeds_path_max_is_rejected_before_lock_api_and_cli(
    tmp_path: Path, monkeypatch, capsys
):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    out = _path_of_exact_bytes(tmp_path, 4095)
    assert len(os.fsencode(str(out))) == 4095 <= w32._PATH_MAX
    assert len(os.fsencode(str(w32._sibling_probe(out)))) > w32._PATH_MAX
    for fn in (
        lambda: w32._plain_out_path(out),
        lambda: w32._reject_unsafe_out_path(out),
        lambda: w32.write_json_excl(out, {'ok': True}),
        lambda: w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = out, verbose = False),
    ):
        with pytest.raises(validation.ValidationError, match = 'PATH_MAX'):
            fn()
    assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2
    assert capsys.readouterr().err.count('error:') == 1
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()
    assert list(tmp_path.iterdir()) == []  # no lock, directory or temp file created
    # A path whose sibling still fits (<= 4095) is accepted by the byte check.
    ok = _path_of_exact_bytes(tmp_path, 4095 - 30)
    assert w32._plain_out_path(ok) == ok


def test_sibling_probe_enametoolong_lstat_is_rejected_before_lock(tmp_path: Path, monkeypatch, capsys):
    import errno

    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    out = tmp_path / 'sub' / 'o.json'
    real = os.lstat

    def fake(p, *a, **k):
        if os.path.basename(str(p)).startswith('.w32tmp.'):
            raise OSError(errno.ENAMETOOLONG, 'name too long')
        return real(p, *a, **k)

    monkeypatch.setattr(os, 'lstat', fake)
    with pytest.raises(validation.ValidationError, match = 'sibling temp'):
        w32._reject_unsafe_out_path(out)
    with pytest.raises(validation.ValidationError, match = 'sibling temp'):
        w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = out, verbose = False)
    assert mod.main(['held_out', str(out), '--lock', str(canon)]) == 2
    assert 'error:' in capsys.readouterr().err
    assert calls == []
    monkeypatch.setattr(os, 'lstat', real)
    assert not canon.exists() and not canon.parent.exists() and not out.parent.exists()


@pytest.mark.parametrize('bad', [Path('\ud800'), '\ud800', 'a/\ud800', Path('a') / '\ud800' / 'b.json'])
def test_unpaired_surrogate_out_path_and_lock_path_raise_validation_error(tmp_path: Path, monkeypatch, bad):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    for fn in (
        lambda: w32._plain_out_path(bad),
        lambda: w32._reject_unsafe_out_path(bad),
        lambda: w32._reject_out_path_lock_collision(bad, canon),
        lambda: w32.write_json_excl(bad, {'ok': True}),  # type: ignore[arg-type]
        lambda: w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = bad, verbose = False),
        lambda: w32.resolve_pinned_lock(bad),
        lambda: w32.run_benchmark(mode = 'held_out', lock_path = bad, verbose = False),
    ):
        with pytest.raises(validation.ValidationError):
            fn()
    assert mod.main(['held_out', str(tmp_path / 'o.json'), '--lock', str(bad)]) == 2
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


@pytest.mark.parametrize('ch', ['\ud800', '\udc80', '\udcff', '\udfff'])
def test_every_surrogate_incl_surrogateescape_range_rejected_preflight_resolver_cli(
    tmp_path: Path, monkeypatch, capsys, ch
):
    mod = _load_script()
    canon = _canon_patch(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, 'resolve_pinned_lock', w32.resolve_pinned_lock)
    monkeypatch.setattr(mod, 'run_benchmark', w32.run_benchmark)
    calls = _count_acquire(monkeypatch)
    for bad in (ch, 'a/' + ch, 'a/' + ch + 'b.json', Path('a') / ch / 'b.json'):
        for fn in (
            lambda: w32._byte_len(str(bad), 'x'),
            lambda: w32._reject_unsafe_out_path(bad),
            lambda: w32._reject_out_path_lock_collision(bad, canon),
            lambda: w32.write_json_excl(bad, {'ok': True}),
            lambda: w32.resolve_pinned_lock(bad),
            lambda: w32.run_benchmark(mode = 'held_out', lock_path = bad, verbose = False),
        ):
            with pytest.raises(validation.ValidationError):
                fn()
        assert mod.main(['held_out', str(tmp_path / 'o.json'), '--lock', str(bad)]) == 2
        assert mod.main(['held_out', str(bad), '--lock', str(canon)]) == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert calls == []
    assert not canon.exists() and not canon.parent.exists()


@pytest.mark.parametrize('leafless', [Path('.'), Path('/'), '.', '/'])
def test_leafless_out_path_raises_validation_error_not_value_error(leafless):
    with pytest.raises(validation.ValidationError):
        w32._reject_unsafe_out_path(leafless)
    with pytest.raises(validation.ValidationError):
        w32.write_json_excl(leafless, {'ok': True})  # type: ignore[arg-type]


def test_write_json_excl_temp_collision_never_unlinks_preexisting_file(tmp_path: Path, monkeypatch):
    target = tmp_path / 'out.json'
    monkeypatch.setattr(w32.secrets, 'token_hex', lambda n: '0123456789abcdef')
    victim = tmp_path / ('.w32tmp.' + '0123456789abcdef')
    victim.write_text('precious')
    unlinked: list[str] = []
    real_unlink = os.unlink
    monkeypatch.setattr(os, 'unlink', lambda p, *a, **k: (unlinked.append(str(p)), real_unlink(p, *a, **k))[1])
    # Real O_EXCL collision on the pre-existing sibling.
    with pytest.raises(FileExistsError):
        w32.write_json_excl(target, {'ok': True})
    assert unlinked == [] and victim.read_text() == 'precious' and not target.exists()

    # Mocked os.open raising FileExistsError for the temp path.
    def boom(path, *a, **k):
        raise FileExistsError(17, 'exists', path)

    monkeypatch.setattr(os, 'open', boom)
    with pytest.raises(FileExistsError):
        w32.write_json_excl(target, {'ok': True})
    assert unlinked == [] and victim.read_text() == 'precious' and not target.exists()


def test_resolve_pinned_lock_path_max_component_and_scan_limits(tmp_path: Path, monkeypatch):
    import errno

    long_lock = _path_of_exact_bytes(tmp_path, 4096)  # one byte over usable PATH_MAX
    with pytest.raises(validation.ValidationError, match = 'PATH_MAX'):
        w32.resolve_pinned_lock(long_lock)
    with pytest.raises(validation.ValidationError, match = 'ENAMETOOLONG'):
        w32.resolve_pinned_lock(tmp_path / ('c' * 256) / 'l.lock')
    # A missing prefix must not stop the lstat scan: non-ENOENT below it is still rejected.
    canon = tmp_path / 'missing' / 'deeper' / 'l.lock'
    monkeypatch.setattr(w32, 'DEFAULT_HELDOUT_LOCK', canon)
    real = os.lstat

    def fake(p, *a, **k):
        if str(p) == str(canon.parent):
            raise OSError(errno.ELOOP, 'loop')
        return real(p, *a, **k)

    monkeypatch.setattr(os, 'lstat', fake)
    with pytest.raises(validation.ValidationError, match = 'cannot be inspected'):
        w32.resolve_pinned_lock(canon)


def test_run_benchmark_passes_the_single_validated_out_path_object_to_write_json_excl(
    tmp_path: Path, monkeypatch
):
    canon = _canon_patch(tmp_path, monkeypatch)
    validated: list[Path] = []
    real_plain = w32._plain_out_path

    def spy_plain(p):
        r = real_plain(p)
        validated.append(r)
        return r

    captured: list[Path] = []
    monkeypatch.setattr(w32, '_plain_out_path', spy_plain)
    monkeypatch.setattr(w32, 'acquire_heldout_lock', lambda *a, **k: None)
    monkeypatch.setattr(w32, 'build_backbone_configs', lambda hp, backbones: {b: {} for b in backbones})
    monkeypatch.setattr(w32, '_cell_worker', lambda job: {})
    monkeypatch.setattr(w32, 'summarize_results', lambda *a, **k: {})
    monkeypatch.setattr(w32, 'write_json_excl', lambda p, payload: captured.append(p) or p)
    out = tmp_path / 'handoff' / 'o.json'
    w32.run_benchmark(mode = 'held_out', lock_path = canon, out_path = out, verbose = False)
    assert len(captured) == 1
    # run_benchmark's own (first) conversion is the exact object handed to the publisher.
    assert validated and captured[0] is validated[0]
    assert captured[0] is not out and captured[0] == out and type(captured[0]) is type(Path())
