from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

import tmt.runtime.w28_benchmark as w28
import tmt.runtime.w29_kv_swa_benchmark as w29
import tmt.runtime.w31_d47_zk_bound_benchmark as w31
from tmt.runtime import w26_benchmark as w26
from tmt.runtime.i48_benchmark import DEV_SEEDS as WAVE25_DEV
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w31_d47_zk_bound_benchmark import (
    ATTACKS,
    BACKBONES,
    CONTENT_ATTACKS,
    DEV_SEEDS,
    DIMS,
    EQUIVOCATION,
    HELDOUT_SEEDS,
    MECH_ORDER,
    POISON_ATTACKS,
    Cell,
    Hyperparams,
    StepRef,
    acquire_heldout_lock,
    client_batch,
    commitment,
    dequantize,
    freivalds_scores,
    guard_output,
    poison,
    quantize,
    run_benchmark,
    run_cell,
    step_arithmetic,
    summarize,
    tree_hash,
    verify_seed_split,
    verifier_arithmetic,
    wilson,
    witness_freivalds_macs,
)
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]
TINY = Hyperparams(rounds = 2, batch_seqs = 2, eval_docs = 2, eval_sentences = 1, micro_reps = 1)

def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Seeds, locks, guards

def test_seed_cohorts_are_fresh_and_disjoint():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (28701, 28712, 28723, 28734, 28745)
    earlier = set(WAVE25_DEV) | set(WAVE25_HELD_OUT) | set(w26.DEV_SEEDS) | set(w26.HELDOUT_SEEDS) | set(w28.DEV_SEEDS) | set(w28.HELDOUT_SEEDS) | set(w29.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(earlier - set(DEV_SEEDS))
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS)

    pattern = re.compile(r'(?<![\d.])(' + '|'.join(map(str, HELDOUT_SEEDS)) + r')(?!\d)')
    offenders = []
    for folder in ('src', 'test', 'scripts', 'docs'):
        for path in (REPO / folder).rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.sh', '.md', '.json', '.jsonl'}: continue
            if 'w31' in path.name or 'w31' in path.parent.name: continue
            if pattern.search(path.read_text(encoding = 'utf-8', errors = 'ignore')): offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], f'held-out seeds already used outside Wave 31: {offenders}'

def test_seed_split_guards():
    assert verify_seed_split(DEV_SEEDS, 'dev') == DEV_SEEDS
    assert verify_seed_split(HELDOUT_SEEDS, 'held_out') == HELDOUT_SEEDS
    with pytest.raises(ValidationError, match = 'forbidden in dev'): verify_seed_split((11, HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'): verify_seed_split(HELDOUT_SEEDS[:2], 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'): verify_seed_split(tuple(reversed(HELDOUT_SEEDS)), 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'): verify_seed_split(w29.HELDOUT_SEEDS, 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'): verify_seed_split((11, 11), 'dev')
    with pytest.raises(ValidationError): verify_seed_split((), 'dev')

def test_heldout_lock_is_single_attempt_and_out_guard_refuses_existing(tmp_path):
    lock = tmp_path / 'held.lock'
    assert acquire_heldout_lock(lock) == lock
    assert json.loads(lock.read_text())['seeds'] == list(HELDOUT_SEEDS)
    with pytest.raises(ValidationError, match = 'lock already exists'): acquire_heldout_lock(lock)

    out = tmp_path / 'artifact.json'
    assert guard_output(out) == out
    out.write_text('{}')
    with pytest.raises(FileExistsError, match = 'refusing to overwrite'): guard_output(out)

def test_run_benchmark_refuses_existing_output_before_taking_the_lock(tmp_path):
    out, lock = tmp_path / 'held.json', tmp_path / 'held.lock'
    out.write_text('{}')
    with pytest.raises(FileExistsError):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, lock_path = lock)
    assert not lock.exists()
    assert json.loads(out.read_text()) == {}

def test_heldout_requires_all_backbones_and_dims(tmp_path):
    lock = tmp_path / 'x.lock'
    with pytest.raises(ValidationError, match = 'all backbones and dims'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = tmp_path / 'x.json', lock_path = lock, dims = (64,))
    assert not lock.exists()

# Fixed point step reference, parity, commitments

@pytest.mark.parametrize('backbone', BACKBONES)
def test_replica_parity_zero_integer_drift(backbone):
    a, b = StepRef(backbone, 16, 11, TINY), StepRef(backbone, 16, 11, TINY)
    packed = StepRef.pack(client_batch(11, 0, 0, TINY))
    ia = quantize(a.loss_and_grad(a.init, packed)[1])
    ib = quantize(b.loss_and_grad(b.init, packed)[1])
    assert tree_hash(ia) == tree_hash(ib)
    assert all(x.dtype == mx.int64 for x in ia)
    assert all(bool(mx.all(x == y).item()) for x, y in zip(ia, ib))

def test_quantize_is_exact_fixed_point_with_bounded_roundtrip():
    g = [mx.array([0.5, -0.25, 1e-3, 123.456, 0.0], dtype = mx.float32)]
    q = quantize(g)
    assert q[0].tolist()[:2] == [524288, -262144]
    back = dequantize(q)[0]
    assert float(mx.max(mx.abs(back - g[0])).item()) <= 0.5 / w31.SCALE + 1e-5

def test_commitments_bind_weights_batch_and_gradient():
    ref = StepRef('tmt0', 16, 11, TINY)
    batch = client_batch(11, 0, 0, TINY)
    packed = StepRef.pack(batch)
    ints = quantize(ref.loss_and_grad(ref.init, packed)[1])
    wh, bh, gh = tree_hash(ref.init), w31.batch_hash(batch), tree_hash(ints)
    base = commitment(wh, bh, gh)
    assert base == commitment(wh, bh, gh)
    assert commitment(tree_hash([x + 1e-6 for x in ref.init]), bh, gh) != base
    assert commitment(wh, w31.batch_hash(client_batch(11, 1, 0, TINY)), gh) != base
    tampered = [ints[0] + 1] + list(ints[1:])
    assert commitment(wh, bh, tree_hash(tampered)) != base
    assert len(base) == 64

# Byzantine payloads

@pytest.mark.parametrize('backbone', BACKBONES)
def test_attack_geometry(backbone):
    ref = StepRef(backbone, 16, 11, TINY)
    ints = quantize(ref.loss_and_grad(ref.init, StepRef.pack(client_batch(11, 0, 0, TINY)))[1])
    honest = dequantize(ints)

    def cos_norm(payload):
        other = dequantize(payload)
        dot = sum(float(mx.sum(a * b).item()) for a, b in zip(honest, other))
        na = math.sqrt(sum(float(mx.sum(a * a).item()) for a in honest))
        nb = math.sqrt(sum(float(mx.sum(b * b).item()) for b in other))
        return dot / (na * nb), nb / na

    c, n = cos_norm(poison('sign_flip', ints))
    assert c == pytest.approx(-1.0, abs = 1e-6) and n == pytest.approx(1.0, abs = 1e-6)
    assert [bool(mx.all(p == 10 * i).item()) for p, i in zip(poison('scale_10x', ints), ints)] == [True] * len(ints)
    c, n = cos_norm(poison('stealth_poison_0.2x', ints))
    assert n == pytest.approx(1.0, abs = 1e-5)  # norm screens pass
    assert 0.45 < c < 0.75  # 20% of the energy flipped -> cosine ~ 0.6
    assert tree_hash(poison(EQUIVOCATION, ints)) == tree_hash(poison('sign_flip', ints))
    assert tree_hash(poison('benign', ints)) == tree_hash(ints)
    with pytest.raises(ValidationError): poison('nope', ints)

# Projection (Freivalds-style) check

@pytest.mark.parametrize('backbone', BACKBONES)
def test_jvp_projection_matches_gradient_and_separates_poison(backbone):
    ref = StepRef(backbone, 16, 11, TINY)
    packed = StepRef.pack(client_batch(11, 0, 0, TINY))
    ints = quantize(ref.loss_and_grad(ref.init, packed)[1])
    honest = freivalds_scores(ref, ref.init, packed, dequantize(ints), 'c' * 64, 0, 4)
    assert max(honest) < 1e-3
    for attack in CONTENT_ATTACKS:
        scores = freivalds_scores(ref, ref.init, packed, dequantize(poison(attack, ints)), 'c' * 64, 0, 4)
        assert max(scores) > 100 * max(honest), attack  # the projections separate every poison from the honest noise floor

def test_fiat_shamir_prefix_property():
    ref = StepRef('tmt0', 16, 11, TINY)
    short = w31.fiat_shamir_tangents('ab' * 32, ref.shapes, 0, 4)
    long = w31.fiat_shamir_tangents('ab' * 32, ref.shapes, 0, 16)
    other = w31.fiat_shamir_tangents('cd' * 32, ref.shapes, 0, 4)
    assert all(bool(mx.all(s == l[:4]).item()) for s, l in zip(short, long))
    assert not all(bool(mx.all(s == o).item()) for s, o in zip(short, other))

def test_audit_coin_and_wilson_calibration():
    p = 0.25
    hits = sum(w31.audit_coin(1, 'tmt0-64', 'spotcheck_p0.25', 'sign_flip', r, c, p) for r in range(2000) for c in range(3))
    assert abs(hits / 6000 - p) < 0.03
    lo, hi = wilson(hits, 6000)
    assert lo <= p <= hi
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0

# Arithmetization accountant

def test_step_arithmetic_hand_derived_tiny_case():
    row = step_arithmetic('tmt0', 2, 1, vocab = 3, layers = 1)
    assert (row['mult'], row['lookup'], row['rescale']) == (87, 22, 72)  # derived by hand in the docstring gate model
    assert row['constraints'] == 181 == row['witness_scalars'] and row['witness_bytes'] == 8 * 181
    assert row['forward_matmul_macs'] == 4 + 6

def test_step_arithmetic_invariants_and_scaling_exponent():
    for backbone in BACKBONES:
        rows = [step_arithmetic(backbone, d, 126) for d in DIMS]
        for r in rows:
            assert r['constraints'] == r['mult'] + r['lookup'] + r['rescale']
            assert r['backward_mult'] > r['forward_mult'] > 0
        assert [r['constraints'] for r in rows] == sorted(r['constraints'] for r in rows)
        exponent = w31.loglog_slope(DIMS, [r['constraints'] for r in rows])
        assert w31.EXPONENT_BAND[0] < exponent < w31.EXPONENT_BAND[1]
        macs = w31.loglog_slope(DIMS, [r['forward_matmul_macs'] for r in rows])
        assert 1.0 < macs < 2.0
    assert step_arithmetic('tmt0', 64, 126)['closed_form_params'] == 2 * 257 * 64 + 257 + 2 * (64 * 64 + 3 * 64)
    # linear in tokens
    assert step_arithmetic('gdn', 64, 252)['constraints'] > 1.9 * step_arithmetic('gdn', 64, 126)['constraints']

def test_verifier_arithmetic_projection_is_not_cheaper_than_reexecution_but_witness_variant_is():
    step = step_arithmetic('tmt0', 256, 126)
    ref = StepRef('tmt0', 16, 11, TINY)
    v4, v16 = verifier_arithmetic(step, 264449, 4), verifier_arithmetic(step, 264449, 16)
    assert v4['jvp_projection_mult'] > v4['reexecute_mult']
    assert v16['jvp_projection_mult'] > v4['jvp_projection_mult']
    assert witness_freivalds_macs('tmt0', 256, 126, 4) < step['mult'] / 5
    assert witness_freivalds_macs('tmt0', 256, 126, 16) == 4 * witness_freivalds_macs('tmt0', 256, 126, 4)
    assert ref.param_count > 0

# Federated scenario logic (tiny but real models)

@pytest.fixture(scope = 'module')
def tiny_cells():
    return {b: run_cell((11, b, 16, TINY)) for b in BACKBONES}

def by(cell, mechanism, attack):
    return next(s for s in cell['scenarios'] if s['mechanism'] == mechanism and s['attack'] == attack)

@pytest.mark.parametrize('backbone', BACKBONES)
def test_mechanism_semantics_on_real_models(tiny_cells, backbone):
    cell = tiny_cells[backbone]
    rounds = TINY.rounds
    assert cell['parity']['mismatches'] == 0 and cell['parity']['checks'] > 0
    for mech in MECH_ORDER:
        s = by(cell, mech, 'benign')
        assert s['attacker_rounds'] == 0 and s['honest_rejected'] == 0  # no false rejection of honest gradients
        assert s['final_bpb'] == pytest.approx(by(cell, 'unverified_mean', 'benign')['final_bpb'])  # accepting everything == baseline

    for attack in POISON_ATTACKS:
        assert by(cell, 'unverified_mean', attack)['attacker_rejected'] == 0
        for mech in ('full_backprop_zk_bound', 'freivalds_k4', 'freivalds_k16'):
            s = by(cell, mech, attack)
            assert s['attacker_rejected'] == rounds and s['honest_rejected'] == 0, (mech, attack)
        for mech in MECH_ORDER[1:]:  # every commitment-bearing mechanism catches post-commit equivocation
            if attack == EQUIVOCATION: assert by(cell, mech, attack)['attacker_rejected'] == rounds, mech

    for attack in CONTENT_ATTACKS:  # a consistent poison is invisible to hash commitments
        assert by(cell, 'commit_only', attack)['attacker_rejected'] == 0
        assert by(cell, 'commit_only', attack)['final_bpb'] == pytest.approx(by(cell, 'unverified_mean', attack)['final_bpb'])
        # perfect detection recovers the "attacker excluded" trajectory
        assert by(cell, 'full_backprop_zk_bound', attack)['final_bpb'] == pytest.approx(by(cell, 'full_backprop_zk_bound', 'sign_flip')['final_bpb'])

@pytest.mark.parametrize('backbone', BACKBONES)
def test_cost_ordering_and_artifact_fields(tiny_cells, backbone):
    cell = tiny_cells[backbone]
    r = cell['overhead_ratio']
    assert r['unverified_mean'] == 1.0
    assert 1.0 < r['commit_only'] < r['full_backprop_zk_bound']
    assert r['spotcheck_p0.10'] < r['spotcheck_p0.25'] < r['spotcheck_p0.50']
    assert r['freivalds_k4'] < r['freivalds_k16']
    assert cell['arithmetic']['constraints'] > 0 and cell['timings']['freivalds_k16_sec'] > cell['timings']['freivalds_k4_sec'] > 0
    assert cell['freivalds_scores_honest_max'] < w31.Hyperparams().freivalds_tol / 10
    assert json.loads(json.dumps(cell))['seed'] == 11  # JSON serialisable with no NaN

def test_spotcheck_trajectories_share_the_state_cache():
    cell = Cell(11, 'tmt0', 16, TINY)
    cell.run_scenario('unverified_mean', 'benign')
    n = len(cell.honest_cache)
    cell.run_scenario('full_backprop_zk_bound', 'benign')
    assert len(cell.honest_cache) == n  # identical states are not recomputed

# Summary, Holm, criteria, fail-closed validation

def synthetic_cells(seeds = (11, 22, 33, 44, 55), dims = (64, 128, 256), tamper = None):
    base = {b: run_cell((11, b, 16, TINY)) for b in BACKBONES} if not hasattr(synthetic_cells, 'base') else synthetic_cells.base
    synthetic_cells.base = base
    cells = []
    for seed in seeds:
        for backbone in BACKBONES:
            for dim in dims:
                cell = copy.deepcopy(base[backbone])
                cell.update(seed = seed, dim = dim, param_count = 2 * 257 * dim + 2 * dim * dim)
                cell['arithmetic'] = step_arithmetic(backbone, dim, cell['timings']['tokens'])
                cell['verifier_arithmetic'] = {
                    f'k{k}': {**verifier_arithmetic(cell['arithmetic'], cell['param_count'], k), 'witness_freivalds_macs': witness_freivalds_macs(backbone, dim, cell['timings']['tokens'], k)}
                    for k in (4, 16)
                }
                for s in cell['scenarios']: s['final_bpb'] += 1e-3 * (seed % 7) * (MECH_ORDER.index(s['mechanism']) + 1)  # seed-varying, mechanism-varying
                cells.append(cell)
    if tamper: tamper(cells)
    return cells

def test_summary_holm_df4_and_criteria(tiny_cells):
    cells = synthetic_cells()
    summary = summarize(cells, (11, 22, 33, 44, 55))
    assert set(summary['paired_holm']) == set(w31.HOLM_METRICS)
    for rows in summary['paired_holm'].values():
        assert len(rows) == len(w31.COMPARISONS) and all(r['df'] == 4 for r in rows)
        assert all(0.0 <= r['p_holm'] <= 1.0 for r in rows)
    detect = {r['comparison']: r for r in summary['paired_holm']['detect_rate']}
    assert detect['full_backprop_zk_bound - unverified_mean']['mean_diff'] == pytest.approx(1.0)
    assert summary['criteria']['K1_zk_complete_and_sound'] is True
    assert summary['criteria']['K2_replica_parity_zero_drift']['mismatches'] == 0
    assert summary['criteria']['K6_projection_vs_reexecution']['end_to_end_projection_is_not_cheaper'] is True
    for b in BACKBONES: assert w31.EXPONENT_BAND[0] <= summary['scaling'][b]['exponents']['constraints'] <= w31.EXPONENT_BAND[1]
    assert w31.find_violations(cells, summary) == []

def test_violations_fail_closed_report(tiny_cells):
    def drift(cells): cells[0]['parity']['mismatches'] = 3

    def miss(cells):
        for c in cells:
            for s in c['scenarios']:
                if s['mechanism'] == 'full_backprop_zk_bound' and s['attack'] == 'sign_flip': s['attacker_rejected'] = 0

    def false_reject(cells): by(cells[0], 'freivalds_k4', 'sign_flip')['honest_rejected'] = 1

    for tamper, needle in ((drift, 'parity drift'), (miss, 'missed sign_flip'), (false_reject, 'false rejection by freivalds_k4')):
        cells = synthetic_cells(tamper = tamper)
        summary = summarize(cells, (11, 22, 33, 44, 55))
        violations = w31.find_violations(cells, summary)
        assert any(needle in v for v in violations), (needle, violations)

    report = load_script('w31_d47_report')
    clean = {'violations': [], 'summary': summarize(synthetic_cells(), (11, 22, 33, 44, 55)), 'cells': synthetic_cells(), 'hyperparams': {'rounds': 2}, 'mode': 'held_out', 'seeds': [11, 22, 33, 44, 55], 'wall_sec': 1.0, 'workers': 1, 'mechanisms': {}, 'fixed_bits': 20}
    dirty = {**clean, 'violations': ['replica parity drift']}
    with pytest.raises(SystemExit, match = 'fail-closed'): report.render(dirty, False)
    with pytest.raises(SystemExit, match = 'fail-closed'): report.validate({**clean, 'summary': {}})
    assert report.validate(clean) is None

def test_end_to_end_with_stub_worker(tmp_path, monkeypatch, tiny_cells):
    calls = []

    def stub(job):
        seed, backbone, dim, hp = job
        calls.append((seed, backbone, dim))
        cell = copy.deepcopy(tiny_cells[backbone])
        cell.update(seed = seed, dim = dim, param_count = 2 * 257 * dim + 2 * dim * dim)
        cell['arithmetic'] = step_arithmetic(backbone, dim, cell['timings']['tokens'])
        cell['verifier_arithmetic'] = {
            f'k{k}': {**verifier_arithmetic(cell['arithmetic'], cell['param_count'], k), 'witness_freivalds_macs': witness_freivalds_macs(backbone, dim, cell['timings']['tokens'], k)}
            for k in (4, 16)
        }
        for s in cell['scenarios']: s['final_bpb'] += 1e-3 * (seed % 5) * (MECH_ORDER.index(s['mechanism']) + 1)
        return cell

    monkeypatch.setattr(w31, 'run_cell', stub)
    out, lock = tmp_path / 'runs' / 'held.json', tmp_path / 'runs' / 'held.lock'
    payload = run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, lock_path = lock)
    assert len(calls) == len(HELDOUT_SEEDS) * len(BACKBONES) * len(DIMS)
    assert lock.exists() and out.exists()
    on_disk = json.loads(out.read_text())
    assert on_disk['seeds'] == list(HELDOUT_SEEDS) and on_disk['wave'] == 31 and on_disk['violations'] == []
    assert payload['summary']['criteria']['all_primary'] in (True, False)

    with pytest.raises(FileExistsError): run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, lock_path = lock)
    out2 = tmp_path / 'runs' / 'again.json'
    with pytest.raises(ValidationError, match = 'lock already exists'): run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out2, lock_path = lock)
    assert not out2.exists()

    report = load_script('w31_d47_report')
    text = report.render(on_disk, True)
    assert 'full_backprop_zk_bound' in text and 'Holm' in text and 'constraint' in text.lower()

def test_launcher_caps_workers_and_digest_script_lists_new_files():
    launcher = load_script('w31_d47_run')
    assert launcher.cap_workers([]) == ['--workers', '4']
    assert launcher.cap_workers(['--workers', '2']) == ['--workers', '2']
    with pytest.raises(SystemExit): launcher.cap_workers(['--workers', '5'])
    digests = (REPO / 'scripts' / 'w31_d47_digests.sh').read_text()
    for needed in ('w31_d47_zk_bound_benchmark.py', 'test_w31_d47_zk_bound_benchmark.py', 'w31_d47_run.py', 'w31_d47_report.py', 'w31-d47-zk-bound-vs-spotcheck-prereg.md'):
        assert needed in digests
