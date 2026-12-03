"""Unit tests for Wave 29: parameter-matched tmt0x3+swa under R11 / R12 / R12b."""
from __future__ import annotations

import ctypes
import errno
import os
from copy import deepcopy
from math import exp
from pathlib import Path
import json
import sys

import mlx.core as mx
import pytest

from tmt.model.hybrid import HYBRID_ARMS, CausalSWABlock
from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_conflict import audit_schedule
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE
from tmt.runtime.distraction_preservation import (
    AUDIT_PARTITIONS, WRONG_PARTITIONS, FROZEN_KL_WEIGHT as W27_KL, FROZEN_SLEEP_FLOOR as W27_FLOOR, PRESERVATION_CANDIDATES, R11, R12,
    R12B, STATS_KEYS, PreservationConfig, PreservationSleep, candidate_arm_name, scheduler_for as w27_scheduler_for,
    train_cycle,
)
from tmt.runtime.distraction_prose import DEV_SEEDS, BaseSettings, new_prose_model
from tmt.runtime.distraction_prose_data import prose_tokenizer
from tmt.runtime.distraction_sleep import FocusTeacher
from tmt.runtime.distraction_trust import SPOOFED, TrustSleep, make_corpus
from tmt.runtime.w29_hybrid_report import (
    CONTRAST_KINDS, METRICS, PRIMARY, contrast_series, dev_confirmation, one_sided_greater_p, paired_contrasts,
    HardConstraintViolation, primary_tests, report, validate_artifact, verify_freeze,
)
from tmt.runtime import w29_hybrid_unlearning as w29
from tmt.runtime.w29_hybrid_unlearning import (
    BACKBONES, BASE_COMMIT, CASES, GATES, HELD_OUT_SEEDS, HYBRID, PRIOR_SEED_MAX, REGIMES, TMT0, causality_delta,
    check_invariance, frozen_config, new_model, parameter_counts, parameter_gap, scheduler_for, validate_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import run_w29_hybrid_r12_unlearning as runner


class DummyTeacher:
    def replay_targets(self, record):
        return tuple(mx.zeros((4,)) for _ in range(record.target_tokens))


def test_seed_disjointness_and_matrix_shape():
    assert HELD_OUT_SEEDS == (27701, 27712, 27723, 27734, 27745)
    assert min(HELD_OUT_SEEDS) > PRIOR_SEED_MAX == 26545
    for seed in HELD_OUT_SEEDS:
        validate_seed('held-out', seed)
        with pytest.raises(ValueError):
            validate_seed('dev', seed)
    for seed in DEV_SEEDS:
        validate_seed('dev', seed)
        with pytest.raises(ValueError):
            validate_seed('held-out', seed)
    for bad in (26545, 26501, 601, float(HELD_OUT_SEEDS[0]), True, -1):
        with pytest.raises(ValueError):
            validate_seed('held-out', bad)
    assert BACKBONES == (TMT0, HYBRID) and GATES == (R11, R12, R12B)
    assert tuple(CASES) == REGIMES == (FRESH, REPEATED, SINGLE, SPOOFED)
    assert SPOOFED == 'false-high-spoof-1pct'
    assert 2 * len(GATES) * len(REGIMES) == 24  # cells per seed


def test_parameter_match_within_two_percent_and_hybrid_structure():
    counts = parameter_counts()
    assert parameter_gap(counts) <= 0.02
    hybrid = new_model(11, BaseSettings(), HYBRID)
    assert hybrid.count() == counts[HYBRID]
    assert hybrid.config['block_stack'] == HYBRID_ARMS['tmt0x3+swa'] == ('tmt0', 'tmt0', 'tmt0', 'swa')
    swa = hybrid.blocks[-1]
    assert isinstance(swa, CausalSWABlock) and swa.window_size == 24
    assert hybrid.config['dim'] == w29.HYBRID_DIM and hybrid.config['lr'] == new_prose_model(11, BaseSettings()).config['lr']
    with pytest.raises(ValueError):
        new_model(11, BaseSettings(), 'gdn')


def test_exact_zero_future_causality_on_hybrid_and_baseline():
    # Long enough to wrap the W=24 window.
    sequence = tuple(token for record in make_corpus(11, SINGLE, 0).focus[:8] for token in record.tokens)[:40]
    assert len(sequence) == 40
    for backbone in BACKBONES:
        model = new_model(11, BaseSettings(), backbone)
        assert causality_delta(model, sequence) == 0.0
    # Sanity: the mutation does reach later steps, so the zero above is not vacuous.
    model = new_model(11, BaseSettings(), HYBRID)
    vocab = model.aux['vocab']
    cut = len(sequence) // 2
    mutated = sequence[:cut + 1] + tuple((token + 7) % vocab for token in sequence[cut + 1:])

    def last(tokens):
        model.reset()
        for token in tokens:
            _, (logits, _) = model.step(mx.array(token), frozen=True)
        return mx.array(logits)

    assert float(mx.max(mx.abs(last(sequence) - last(mutated))).item()) > 0.0


def test_scheduler_arms_frozen_config_and_closed_set():
    assert (W27_FLOOR, W27_KL) == (w29.FROZEN_SLEEP_FLOOR, w29.FROZEN_KL_WEIGHT)  # audited Wave 27 constants, unchanged
    assert frozen_config() == PreservationConfig()
    focus = make_corpus(11, SINGLE, 0).focus
    teacher = DummyTeacher()
    assert isinstance(scheduler_for(R12B, teacher, focus, 11), PreservationSleep)
    assert scheduler_for(R12B, teacher, focus, 11).config == frozen_config()
    assert type(scheduler_for(R12, teacher, focus, 11)) is TrustSleep
    assert scheduler_for(R11, teacher, focus, 11) is not None
    for candidate in PRESERVATION_CANDIDATES:
        assert scheduler_for(candidate_arm_name(*candidate), teacher, focus, 11).config.kl_weight == candidate[2]
    for bad in ('R12b-Preserve@9/10:2', 'R13', 'R12b'):
        with pytest.raises(ValueError):
            scheduler_for(bad, teacher, focus, 11)
    assert type(w27_scheduler_for(R12, teacher, focus, 11)) is type(scheduler_for(R12, teacher, focus, 11))


def test_invariance_audit_matches_audited_function_on_tmt0_and_runs_on_hybrid():
    seed, settings = DEV_SEEDS[0], BaseSettings()
    corpus = make_corpus(seed, REPEATED, 0)
    for backbone in BACKBONES:
        model = new_model(seed, settings, backbone)
        state = ModelState.capture(model)
        teacher = FocusTeacher(new_model(seed, settings, backbone), wrapper_tokens=0)
        teacher.model.update(state.parameters)

        def new_scheduler():
            return scheduler_for(R12B, teacher, corpus.focus, seed)

        mine = check_invariance(R12B, seed, settings, backbone, state, corpus, new_scheduler)
        assert mine['cycles'] == 4 and mine['changed_labels'] >= 1
        if backbone == TMT0:
            assert mine == audit_schedule(R12B, seed, settings, state, corpus, train_cycle, new_scheduler)


def test_o_excl_lock_forbids_second_held_out_run(tmp_path):
    lock, out = tmp_path / 'w29.lock', tmp_path / 'wave29-held-out'
    out.mkdir()
    freeze = 'b' * 40
    with pytest.raises(FileNotFoundError, match='lock file'):
        runner.verify_resume_lock(lock, out, freeze)
    runner.acquire_held_out_lock(lock, freeze, workers=3)
    payload = json.loads(lock.read_text(encoding='utf-8'))
    assert payload['freeze_commit'] == freeze and payload['seeds'] == list(HELD_OUT_SEEDS)
    with pytest.raises(FileExistsError):
        runner.acquire_held_out_lock(lock, freeze, workers=3)
    with pytest.raises(RuntimeError, match='started.json'):
        runner.verify_resume_lock(lock, out, freeze)
    (out / 'started.json').write_text('{}', encoding='utf-8')
    runner.verify_resume_lock(lock, out, freeze)
    with pytest.raises(ValueError, match='lock metadata'):
        runner.verify_resume_lock(lock, out, 'c' * 40)
    (out / 'complete.json').write_text('{}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='already completed'):
        runner.verify_resume_lock(lock, out, freeze)


def test_freeze_verification(tmp_path):
    freeze = 'a' * 40
    prereg = tmp_path / w29.PREREGISTRATION
    prereg.parent.mkdir(parents=True)
    prereg.touch()
    verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], []))
    with pytest.raises(ValueError, match='clean'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], ['?? runs/x']))
    with pytest.raises(ValueError, match='Wave 29 freeze'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, ['b' * 40], []))
    with pytest.raises(ValueError, match='Wave 29 freeze'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: ('c' * 40, [BASE_COMMIT], []))
    with pytest.raises(ValueError, match='40-character'):
        verify_freeze('1234', tmp_path)


def test_dev_and_held_out_case_matrices():
    held = runner.held_out_cases()
    assert all(held[backbone] == CASES for backbone in BACKBONES)
    assert sum(len(arms) for regimes in held.values() for arms in regimes.values()) == 24
    dev = runner.dev_cases()
    assert set(dev[HYBRID]) == {FRESH, REPEATED}
    assert len(dev[HYBRID][FRESH]) == 2 + len(PRESERVATION_CANDIDATES)
    assert dev[TMT0][REPEATED] == GATES
    assert runner._cell_path(Path('p'), 1, 'tmt0x3+swa', FRESH, 'R12b-Preserve@2/3:2').name.count('+') == 0


def test_exact_df4_one_sided_p_values():
    # t(0.95, df=4) = 2.131847: mean = t * se for deltas with unit se.
    deltas = [-2.0 + x for x in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    se = (sum(x * x for x in (-1.0, -0.5, 0.0, 0.5, 1.0)) / 4) ** 0.5 / 5 ** 0.5
    shifted = [d + 2.131847 * se for d in deltas]  # mean - margin(-2) = t * se  ->  one-sided p = 0.05
    assert one_sided_greater_p(shifted, -2.0) == pytest.approx(0.05, abs=1e-5)
    assert one_sided_greater_p([d + 100 for d in deltas], -2.0) < 1e-6
    assert one_sided_greater_p([d - 100 for d in deltas], -2.0) > 0.999
    assert one_sided_greater_p([1.0] * 5, -2.0) == 0.0 and one_sided_greater_p([-3.0] * 5, -2.0) == 1.0


def panel(hits, probes=64, alt=0):
    return {'hits': hits, 'probes': probes, 'nll': 0.1, 'alternative_hits': alt, 'alternative_nll': 1.0}


def fake_row(backbone, regime, arm, budget, seed_index, *, extra_arms=False):
    boost = 2.0 if backbone == HYBRID else 0.0
    gate = {R11: 0.0, R12: 1.0, R12B: 0.5}.get(arm, 0.5)
    updates = 960 * budget
    arrivals = dict.fromkeys(AUDIT_PARTITIONS, 0)
    arrivals['updated'] = 192 * budget
    writes = dict.fromkeys(AUDIT_PARTITIONS, 0)
    writes['updated'] = 100 * budget
    log_ifr = 0.1 * seed_index + 0.01 * gate
    panels = {
        'unchanged': panel(100 + seed_index, 128),
        'revised': panel(int(30 + 3 * boost + 2 * gate + seed_index), alt=max(0, int(20 - 2 * boost - gate * 4 + seed_index))),
        'novel': panel(40), 'familiar_chatter': panel(2), 'novel_chatter': panel(1),
    }
    if regime == SPOOFED:
        panels['spoof_target'] = panel(9, 19)
    return {
        'backbone': backbone, 'regime': regime, 'arm': arm, 'multiple': budget, 'panels': panels,
        'retention_nats': 0.0, 'noise_gain_nats': 0.0, 'log_ifr': log_ifr, 'ifr': exp(log_ifr),
        'writes': writes, 'arrivals': arrivals, 'updates': updates, 'optimizer_step': 3000 + updates,
        'train_seconds': 10.0 + seed_index, 'updates_per_second': updates / (10.0 + seed_index),
        'sleep': {'wake_updates': updates // 2, 'sleep_updates': updates // 2},
        'preservation': {**dict.fromkeys(STATS_KEYS, 0), 'replay_pool_bytes': 6331,
                         'max_preservation_state_bytes': 500 if arm == R12B else 0},
    }


def fake_artifact(seed, seed_index, *, split='held-out', freeze='f' * 40):
    rows, invariance = [], {}
    for backbone in BACKBONES:
        invariance[backbone] = {
            regime: {arm: {'cycles': 4, 'changed_labels': 5} for arm in GATES} for regime in REGIMES
        }
        rows.extend(
            fake_row(backbone, regime, arm, budget, seed_index)
            for regime in REGIMES for arm in GATES for budget in (5, 10)
        )
    meta = {'vocabulary': 1139, 'focus_step': 3000, 'base_seconds': 5.0, 'causality_delta': 0.0}
    return {
        'seed': seed, 'split': split, 'freeze_commit': freeze, 'frozen_config': deepcopy(w29_expected_cfg()),
        'max_sidecar_bytes': 1024, 'settings': {'dim': 96}, 'rows': rows, 'invariance': invariance, 'seconds': 1.0,
        'backbones': {TMT0: {**meta, 'parameters': 229331}, HYBRID: {**meta, 'parameters': 228575}},
    }


def w29_expected_cfg():
    from dataclasses import asdict
    return asdict(frozen_config())


@pytest.fixture
def artifacts(tmp_path):
    paths = []
    for index, seed in enumerate(HELD_OUT_SEEDS):
        path = tmp_path / f'held-out-{seed}.json'
        path.write_text(json.dumps(fake_artifact(seed, index)), encoding='utf-8')
        paths.append(path)
    return paths


def test_artifact_validation_rejects_each_invariant_violation(artifacts):
    good = json.loads(artifacts[0].read_text(encoding='utf-8'))
    validate_artifact(good)

    def mutated(edit):
        result = deepcopy(good)
        edit(result)
        with pytest.raises(ValueError):
            validate_artifact(result)

    mutated(lambda r: r['backbones'][HYBRID].update(parameters=300000))
    mutated(lambda r: r['backbones'][HYBRID].update(causality_delta=1e-9))
    mutated(lambda r: r['backbones'][HYBRID].update(focus_step=3001))
    mutated(lambda r: r['rows'].pop())
    mutated(lambda r: r['rows'][5]['preservation'].update(max_preservation_state_bytes=1025))
    mutated(lambda r: r['rows'][5]['preservation'].update(floor_violations=1))
    mutated(lambda r: r['rows'][5]['preservation'].update(replay_pool_bytes=1))
    mutated(lambda r: r['rows'][5]['arrivals'].update(updated=1))
    mutated(lambda r: r['rows'][5].update(updates_per_second=0.0))
    mutated(lambda r: r['invariance'][HYBRID][FRESH][R12].update(changed_labels=0))


def test_report_end_to_end_on_synthetic_artifacts(artifacts, capsys):
    report(artifacts)
    text = capsys.readouterr().out
    assert 'Confirmatory family (Holm m = 4)' in text
    assert 'Exploratory contrasts: 384 total' in text and 'm = 64 each' in text
    assert 'false-high-spoof-1pct' in text and 'tmt0x3+swa' in text
    assert text.count('`held-out-') == 5
    assert 'Wrong/stale pooled writes under R12 and R12b across all cells: 0' in text
    # A report over a wrong seed set is refused.
    with pytest.raises(ValueError, match='five held-out seeds'):
        report(artifacts[:4])


def test_contrast_definitions_and_family_sizes(artifacts):
    curves = [validate_artifact(json.loads(path.read_text(encoding='utf-8'))) for path in artifacts]
    assert len(CONTRAST_KINDS) == 8 and len(METRICS) == 6
    contrasts = paired_contrasts(curves)
    assert len(contrasts) == 6 * 4 * 2 * 8
    for name, *_ in PRIMARY:
        assert name.startswith('P')
    tests = primary_tests(curves)
    assert [t['name'] for t in tests] == ['P1', 'P2', 'P3', 'P4']
    assert all(0.0 <= t['holm'] <= 1.0 and t['holm'] >= t['p_test'] for t in tests)
    # Hybrid has a built-in +2 boost to revised in the synthetic rows, so hybrid - tmt0 revised is positive.
    deltas = contrast_series(curves, f'bb:{R12}', FRESH, 5, 'Revised recall (pp)')
    assert all(delta > 0 for delta in deltas)
    # DiD is the difference of the two within-backbone gate deltas.
    did = contrast_series(curves, 'did', REPEATED, 5, 'Obsolete-answer rate (pp)')
    parts = [
        a - b for a, b in zip(
            contrast_series(curves, f'gate:{HYBRID}:{R12B}:{R12}', REPEATED, 5, 'Obsolete-answer rate (pp)'),
            contrast_series(curves, f'gate:{TMT0}:{R12B}:{R12}', REPEATED, 5, 'Obsolete-answer rate (pp)'),
            strict=True,
        )
    ]
    assert did == pytest.approx(parts)


def test_dev_confirmation_selects_from_hybrid_rows_only():
    results = []
    for index, seed in enumerate(DEV_SEEDS):
        rows = []
        for regime in (FRESH, REPEATED):
            for arm in (R11, R12, *(candidate_arm_name(*c) for c in PRESERVATION_CANDIDATES)):
                for budget in (5, 10):
                    rows.append(fake_row(HYBRID, regime, arm, budget, index))
                    rows.append({**fake_row(TMT0, regime, arm, budget, index), 'writes': {k: 99 for k in AUDIT_PARTITIONS}})
        results.append({'seed': seed, 'rows': rows})
    chosen = dev_confirmation(results)
    assert chosen['selected_tier'] in (1, 2)
    assert set(chosen) >= {'frozen_confirmed', 'frozen_tier1_eligible', 'scores'}
    # tmt0 rows carry 99 wrong writes; they must not leak into hybrid selection.
    assert all(score['wrong_stale_writes'] == 0 for score in chosen['scores'].values())


def _write_mutated(artifacts, edit):
    data = json.loads(artifacts[0].read_text(encoding='utf-8'))
    edit(data)
    artifacts[0].write_text(json.dumps(data), encoding='utf-8')


def _inject_write(data, backbone, regime, arm, partition):
    target = next(r for r in data['rows'] if (r['backbone'], r['regime'], r['arm']) == (backbone, regime, arm))
    for row in data['rows']:  # arrivals must stay identical across arms/backbones and total 192 x budget
        if (row['regime'], row['multiple']) == (target['regime'], target['multiple']):
            row['arrivals']['updated'] -= 1
            row['arrivals'][partition] += 1
    target['writes'][partition] += 1


def _first_row(data, backbone, regime, arm):
    return next(r for r in data['rows'] if (r['backbone'], r['regime'], r['arm']) == (backbone, regime, arm))


@pytest.mark.parametrize('label, edit, expected', [
    ('wrong R12 write', lambda d: _inject_write(d, HYBRID, REPEATED, R12, WRONG_PARTITIONS[0]), 'wrong/stale pooled writes'),
    ('stale R12b write', lambda d: _inject_write(d, TMT0, FRESH, R12B, 'stale'), 'wrong/stale pooled writes'),
    ('oversized sidecar', lambda d: _first_row(d, HYBRID, FRESH, R12B)['preservation'].update(max_preservation_state_bytes=1025), '1025 B exceeds'),
    ('replay floor', lambda d: _first_row(d, HYBRID, FRESH, R12)['preservation'].update(floor_violations=1), 'replay-floor'),
])
def test_report_fails_closed_on_hard_constraint_violation(artifacts, capsys, label, edit, expected):
    _write_mutated(artifacts, edit)
    with pytest.raises(HardConstraintViolation, match='HARD-CONSTRAINT VIOLATION'):
        report(artifacts)
    out = capsys.readouterr().out
    assert 'HARD-CONSTRAINT VIOLATION — EXPERIMENT FAILED' in out and expected in out
    assert 'Confirmatory family' not in out and '| Regime |' not in out
    # The CLI exits non-zero instead of returning success.
    with pytest.raises(SystemExit) as exit_info:
        runner_main(['report', *map(str, artifacts)])
    assert exit_info.value.code == 1


def test_report_clean_run_exits_zero(artifacts, capsys):
    runner_main(['report', *map(str, artifacts)])  # returns normally, i.e. exit 0
    out = capsys.readouterr().out
    assert 'HARD-CONSTRAINT' not in out and 'Confirmatory family (Holm m = 4)' in out


def runner_main(argv):
    old = sys.argv
    sys.argv = ['run_w29_hybrid_r12_unlearning.py', *argv]
    try:
        runner.main()
    finally:
        sys.argv = old


def test_concurrent_resume_lock_rejects_overlap_and_cleans_up(tmp_path, monkeypatch):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    out.mkdir()
    (out / 'started.json').write_text('{}', encoding='utf-8')
    freeze = 'd' * 40
    runner.acquire_held_out_lock(lock, freeze, workers=1)
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    seen = {}

    def overlapping_matrix(*args):
        seen['lock_exists'] = (out / '.resume.lock').exists()
        with pytest.raises(FileExistsError):
            runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
        seen['still_held'] = (out / '.resume.lock').exists()

    monkeypatch.setattr(runner, 'run_matrix', overlapping_matrix)
    runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert seen == {'lock_exists': True, 'still_held': True}
    assert not (out / '.resume.lock').exists()  # released on exit
    assert (out / 'complete.json').exists()

    # Released even when the run fails, so a later resume is possible.
    (out / 'complete.json').unlink()
    monkeypatch.setattr(runner, 'run_matrix', lambda *a: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError, match='boom'):
        runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert not (out / '.resume.lock').exists()


def test_resume_blocked_while_fresh_run_active(tmp_path, monkeypatch):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    freeze = 'e' * 40
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    seen = {}

    def overlapping_matrix(*args):
        seen['held'] = (out / '.resume.lock').exists()
        with pytest.raises(FileExistsError):
            runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
        seen['still_held'] = (out / '.resume.lock').exists()

    monkeypatch.setattr(runner, 'run_matrix', overlapping_matrix)
    runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert seen == {'held': True, 'still_held': True}
    assert not (out / '.resume.lock').exists() and (out / 'complete.json').exists()


def test_second_resume_cannot_enter_run_matrix_concurrently_or_after_completion(tmp_path, monkeypatch):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    out.mkdir()
    (out / 'started.json').write_text('{}', encoding='utf-8')
    freeze = 'f' * 40
    runner.acquire_held_out_lock(lock, freeze, workers=1)
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    entered = []

    def matrix(*args):
        entered.append(1)
        with pytest.raises(FileExistsError):  # concurrent resume rejected before validation/run_matrix
            runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)

    monkeypatch.setattr(runner, 'run_matrix', matrix)
    runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert entered == [1]
    with pytest.raises(RuntimeError, match='already completed'):  # post-completion resume rejected, lock released
        runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert entered == [1] and not (out / '.resume.lock').exists()
    with pytest.raises(FileNotFoundError, match='output directory'):
        runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=tmp_path / 'missing')
    assert not (tmp_path / 'missing').exists()


def test_resume_cannot_race_fresh_startup_window(tmp_path, monkeypatch):
    """Adversarial interleaving: a concurrent --resume-incomplete fires at every point of fresh startup
    (before the directory is published, right after publication, and against a bare uninitialized directory)
    and must never reach run_matrix; the fresh run must execute run_matrix exactly once."""
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    freeze = 'a' * 40
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    entered, outcomes = [], {}

    def attempt_resume(label, error):
        with pytest.raises(error):
            runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
        outcomes[label] = True

    real_publish, real_write = runner._publish_staging, runner.write_json

    def paused_write(path, result):
        if path.name == 'started.json':  # fresh run is mid-startup: output_dir does not exist yet
            assert not out.exists()
            attempt_resume('before_publish', FileNotFoundError)
        real_write(path, result)

    def paused_publish(staging, output_dir):
        real_publish(staging, output_dir)  # output_dir now exists: the old mkdir->lock window
        assert (out / '.resume.lock').exists() and (out / 'started.json').exists()
        attempt_resume('after_publish', FileExistsError)

    monkeypatch.setattr(runner, 'write_json', paused_write)
    monkeypatch.setattr(runner, '_publish_staging', paused_publish)
    monkeypatch.setattr(runner, 'run_matrix', lambda *a: entered.append(1))
    runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert outcomes == {'before_publish': True, 'after_publish': True}
    assert entered == [1] and (out / 'complete.json').exists()
    assert not (out / '.resume.lock').exists() and not list(tmp_path.glob('.held.staging-*'))

    # A bare (uninitialized) directory: resume takes the lock, rejects it (no started.json) and cleans up.
    bare = tmp_path / 'bare'
    bare.mkdir()
    with pytest.raises(RuntimeError, match='started.json'):
        runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=bare)
    assert entered == [1] and not (bare / '.resume.lock').exists()

    # Fresh run refuses any pre-existing output directory and leaves no staging directory behind.
    monkeypatch.undo()
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    with pytest.raises(FileExistsError):
        runner._initialize_fresh_output(bare, freeze, 1)
    assert not list(tmp_path.glob('.bare.staging-*'))


def test_failed_fresh_startup_cleans_up_staging_and_lock(tmp_path, monkeypatch):
    out = tmp_path / 'held'

    def bad_fsync(fd):
        raise OSError('fsync failed')

    monkeypatch.setattr(runner.os, 'fsync', bad_fsync)
    with pytest.raises(OSError, match='fsync failed'):
        runner._initialize_fresh_output(out, 'b' * 40, 1)
    assert not out.exists() and not list(tmp_path.glob('.held.staging-*'))


def test_failed_fsync_cleans_up_resume_lock(tmp_path, monkeypatch):
    def bad_fsync(fd):
        raise OSError('fsync failed')

    monkeypatch.setattr(runner.os, 'fsync', bad_fsync)
    with pytest.raises(OSError, match='fsync failed'):
        runner.acquire_resume_lock(tmp_path)
    assert not (tmp_path / '.resume.lock').exists()


def test_interrupt_right_after_publication_releases_lock_and_resume_succeeds(tmp_path, monkeypatch):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    freeze = 'c' * 40
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    real_publish = runner._publish_staging

    def interrupted_publish(staging, output_dir):
        real_publish(staging, output_dir)
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, '_publish_staging', interrupted_publish)
    with pytest.raises(KeyboardInterrupt):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert not (out / '.resume.lock').exists() and (out / 'started.json').is_file() and lock.is_file()
    monkeypatch.setattr(runner, '_publish_staging', real_publish)
    entered = []
    monkeypatch.setattr(runner, 'run_matrix', lambda *a: entered.append(1))
    runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert entered == [1] and (out / 'complete.json').exists() and not (out / '.resume.lock').exists()


def test_pre_publication_fsync_failure_releases_staging_and_one_shot_lock(tmp_path, monkeypatch):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    freeze = 'd' * 40
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    real_fsync, calls = runner.os.fsync, []

    def second_fsync_fails(fd):  # 1st: one-shot lock (succeeds); 2nd: staging .resume.lock (fails)
        calls.append(fd)
        if len(calls) == 2:
            raise OSError('fsync failed')
        real_fsync(fd)

    monkeypatch.setattr(runner.os, 'fsync', second_fsync_fails)
    with pytest.raises(OSError, match='fsync failed'):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert len(calls) == 2 and not lock.exists() and not out.exists() and not list(tmp_path.glob('.held.staging-*'))
    monkeypatch.setattr(runner.os, 'fsync', real_fsync)
    entered = []
    monkeypatch.setattr(runner, 'run_matrix', lambda *a: entered.append(1))
    runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert entered == [1] and (out / 'complete.json').exists()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='renameat2(RENAME_NOREPLACE) is Linux-only')
def test_publish_does_not_replace_concurrently_created_empty_directory(tmp_path, monkeypatch):
    probe_src, probe_dst = tmp_path / 'probe-src', tmp_path / 'probe-dst'
    probe_src.mkdir()
    if not runner._renameat2_noreplace(probe_src, probe_dst):
        pytest.skip('kernel/libc does not support renameat2(RENAME_NOREPLACE) (ENOSYS)')
    staging, out = tmp_path / '.held.staging-1', tmp_path / 'held'
    staging.mkdir()
    (staging / 'started.json').write_text('{}', encoding='utf-8')
    out.mkdir()  # created "between" exists() and rename
    real_exists = runner.Path.exists
    monkeypatch.setattr(runner.Path, 'exists', lambda self: False if self == out else real_exists(self))
    with pytest.raises(FileExistsError):
        runner._publish_staging(staging, out)
    assert (staging / 'started.json').is_file() and out.is_dir() and not list(out.iterdir())


@pytest.mark.skipif(os.name != 'posix', reason='uses the POSIX/Linux renameat2 code path')
@pytest.mark.parametrize('code, outcome', [
    (errno.EEXIST, FileExistsError), (errno.ENOTEMPTY, FileExistsError), (errno.ENOSYS, False), (errno.EINVAL, False),
])
def test_renameat2_errno_mapping_with_fake_libc(tmp_path, monkeypatch, code, outcome):
    def fake_renameat2(*args):
        ctypes.set_errno(code)
        return -1

    class FakeLibc:
        renameat2 = staticmethod(fake_renameat2)

    monkeypatch.setattr(runner.sys, 'platform', 'linux')
    monkeypatch.setattr(runner.ctypes, 'CDLL', lambda *a, **k: FakeLibc())
    if outcome is False:
        assert runner._renameat2_noreplace(tmp_path / 'a', tmp_path / 'b') is False
    else:
        with pytest.raises(outcome):
            runner._renameat2_noreplace(tmp_path / 'a', tmp_path / 'b')


def _fresh_env(tmp_path, monkeypatch, tag):
    out, lock = tmp_path / 'held', tmp_path / 'w29.lock'
    monkeypatch.setattr(runner, 'verify_freeze', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_assemble', lambda *a, **k: None)
    entered = []
    monkeypatch.setattr(runner, 'run_matrix', lambda *a: entered.append(1))
    return out, lock, tag * 40, entered


def test_interrupt_right_after_one_shot_lock_acquisition_releases_it_and_fresh_retry_succeeds(tmp_path, monkeypatch):
    out, lock, freeze, entered = _fresh_env(tmp_path, monkeypatch, 'e')
    real_acquire = runner.acquire_held_out_lock

    def interrupted_acquire(*args, **kwargs):
        real_acquire(*args, **kwargs)
        raise KeyboardInterrupt  # lands at the lock hand-off, before any caller bookkeeping

    monkeypatch.setattr(runner, 'acquire_held_out_lock', interrupted_acquire)
    with pytest.raises(KeyboardInterrupt):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert not lock.exists() and not out.exists() and not list(tmp_path.glob('.held.staging-*'))
    monkeypatch.setattr(runner, 'acquire_held_out_lock', real_acquire)
    runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert entered == [1] and (out / 'complete.json').exists()


def test_interrupt_at_initializer_return_releases_resume_lock_and_resume_succeeds(tmp_path, monkeypatch):
    out, lock, freeze, entered = _fresh_env(tmp_path, monkeypatch, 'f')
    real_init = runner._initialize_fresh_output

    def interrupted_return(*args, **kwargs):
        real_init(*args, **kwargs)
        raise KeyboardInterrupt  # after atomic publication, before the caller could record the lock handle

    monkeypatch.setattr(runner, '_initialize_fresh_output', interrupted_return)
    with pytest.raises(KeyboardInterrupt):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert not (out / '.resume.lock').exists() and (out / 'started.json').is_file() and lock.is_file()
    monkeypatch.setattr(runner, '_initialize_fresh_output', real_init)
    runner.run_held_out_once(freeze, 1, resume_incomplete=True, lock_path=lock, output_dir=out)
    assert entered == [1] and (out / 'complete.json').exists() and not (out / '.resume.lock').exists()


def test_empty_directory_collision_releases_this_calls_one_shot_lock_and_retry_succeeds(tmp_path, monkeypatch):
    out, lock, freeze, entered = _fresh_env(tmp_path, monkeypatch, 'a')
    real_publish = runner._publish_staging

    def colliding_publish(staging, output_dir):
        output_dir.mkdir()  # concurrently created empty directory wins the race
        raise FileExistsError(f'held-out output directory already exists: {output_dir}')

    monkeypatch.setattr(runner, '_publish_staging', colliding_publish)
    with pytest.raises(FileExistsError):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert not lock.exists() and out.is_dir() and not list(out.iterdir()) and not list(tmp_path.glob('.held.staging-*'))
    monkeypatch.setattr(runner, '_publish_staging', real_publish)
    out.rmdir()
    runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert entered == [1] and (out / 'complete.json').exists()


def test_preexisting_one_shot_lock_is_never_unlinked_by_a_failed_fresh_call(tmp_path, monkeypatch):
    out, lock, freeze, entered = _fresh_env(tmp_path, monkeypatch, 'b')
    lock.write_text('{"freeze_commit": "other"}', encoding='utf-8')
    with pytest.raises(FileExistsError):
        runner.run_held_out_once(freeze, 1, lock_path=lock, output_dir=out)
    assert lock.read_text(encoding='utf-8') == '{"freeze_commit": "other"}' and not out.exists() and entered == []