"""Unit tests for Wave 27 R12b unchanged-fact preservation, causality, byte cap, O_EXCL lock, and reporting."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import product
import json
from math import exp
from pathlib import Path
import sys

import mlx.core as mx
import pytest

from tmt.runtime import distraction_preservation as pres
from tmt.runtime.distraction_benchmark import ModelState
from tmt.runtime.distraction_conflict import BUDGETS, audit_schedule, batches, observations
from tmt.runtime.distraction_conflict_data import FRESH, REPEATED, SINGLE
from tmt.runtime.distraction_preservation import (
    ARMS, AUDIT_PARTITIONS, BASE_COMMIT, CALIBRATION_REGIMES, CASES, FROZEN_BALANCED,
    FROZEN_KL_WEIGHT, FROZEN_SLEEP_FLOOR, FROZEN_WAKE_FLOOR, FROZEN_WAKE_KL, HELD_OUT_SEEDS,
    MAX_JUMP, MAX_PRESERVATION_STATE_BYTES, MINIMUM_SUPPORT, PRESERVATION_CANDIDATES,
    PRIOR_SEED_MAX, R11, R12, R12B, R12B_FLOOR, SPOOF_EDIT, SPOOFED, STATS_KEYS, UNSIGNED,
    UNSIGNED_EDIT, UNSIGNED_SUPPORT, PreservationConfig, PreservationSleep, candidate_arm_name,
    make_corpus, preservation_snapshot, scheduler_for, serialized_focus_bytes, train_cycle,
    validate_seed, zero_preservation_stats,
)
from tmt.runtime.distraction_preservation_report import (
    COMPARISONS, PREREGISTRATION, TARGETS, paired_contrasts, report, select_preservation, verify_freeze,
)
from tmt.runtime.distraction_prose import DEV_SEEDS, BaseSettings, new_prose_model
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_rev_control_report import holm
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, KL_WEIGHT, FocusTeacher, WeightedCE, train_record

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import run_w27_r12_preservation as runner


class DummyTeacher:
    def replay_targets(self, record):
        return tuple(mx.zeros((4,)) for _ in range(record.target_tokens))


def test_seed_disjointness_and_freeze_verification(tmp_path):
    assert HELD_OUT_SEEDS == (26501, 26512, 26523, 26534, 26545)
    for seed in HELD_OUT_SEEDS:
        validate_seed('held-out', seed)
        with pytest.raises(ValueError):
            validate_seed('dev', seed)
    for seed in DEV_SEEDS:
        validate_seed('dev', seed)
        with pytest.raises(ValueError):
            validate_seed('held-out', seed)
    for bad in (601, 6201, 7101, 7145, PRIOR_SEED_MAX, float(HELD_OUT_SEEDS[0]), True, -1):
        with pytest.raises(ValueError):
            validate_seed('held-out', bad)
    with pytest.raises(ValueError):
        validate_seed('test', HELD_OUT_SEEDS[0])

    freeze = 'a' * 40
    prereg = tmp_path / PREREGISTRATION
    prereg.parent.mkdir(parents=True)
    prereg.touch()
    verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], []))
    with pytest.raises(ValueError, match='clean'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], ['?? runs/x']))
    with pytest.raises(ValueError, match='Wave 27 freeze'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, ['b' * 40], []))
    with pytest.raises(ValueError, match='40-character'):
        verify_freeze('1234', tmp_path)


def test_o_excl_lock_forbids_second_held_out_run(tmp_path):
    lock_path = tmp_path / 'held_out_w27_r12_preservation.lock'
    out_dir = tmp_path / 'wave27-held-out'
    out_dir.mkdir()
    freeze = 'b' * 40
    with pytest.raises(FileNotFoundError, match='lock file'):
        runner.verify_resume_lock(lock_path, out_dir, freeze)
    runner.acquire_held_out_lock(lock_path, freeze, workers=3)
    payload = json.loads(lock_path.read_text(encoding='utf-8'))
    assert payload['freeze_commit'] == freeze
    assert payload['seeds'] == list(HELD_OUT_SEEDS)
    assert payload['workers'] == 3
    with pytest.raises(FileExistsError):
        runner.acquire_held_out_lock(lock_path, freeze, workers=3)
    # Resume allowed ONLY for exact same freeze while complete.json is absent.
    runner.verify_resume_lock(lock_path, out_dir, freeze)
    with pytest.raises(ValueError, match='lock metadata'):
        runner.verify_resume_lock(lock_path, out_dir, 'c' * 40)
    (out_dir / 'complete.json').write_text('{}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='already completed'):
        runner.verify_resume_lock(lock_path, out_dir, freeze)


def test_weighted_ce_configurable_kl_weight_and_reset(model_init):
    model = model_init()
    loss = WeightedCE(model.config, model.aux)
    logits = mx.array([0.4, 1.2, -0.3, 0.1])
    teacher = mx.log(mx.softmax(mx.array([0.1, 0.8, 0.2, -0.1])))
    fields = {'output': logits, 'target': mx.array(1)}
    base = float(loss.loss(fields, {}).item())
    loss.teacher_log_probs = teacher
    kl1 = float(loss.loss(fields, {}).item()) - base
    loss.kl_weight = 3.0
    kl3 = float(loss.loss(fields, {}).item()) - base
    assert kl3 == pytest.approx(3.0 * kl1, rel=1e-5)

    record = prose_record(FOCUS, 'Alderbank', 'viable')
    small = new_prose_model(11, BaseSettings(dim=16))
    targets = FocusTeacher(new_prose_model(11, BaseSettings(dim=16)), wrapper_tokens=0).replay_targets(record)
    paid = train_record(small, record, teacher_log_probs=targets, kl_weight=2.5)
    assert paid == record.target_tokens
    assert small.loss.teacher_log_probs is None
    assert small.loss.kl_weight == KL_WEIGHT
    with pytest.raises(ValueError, match='kl_weight'):
        train_record(small, record, kl_weight=-0.5)


def test_config_validation_and_closed_arm_set():
    assert ARMS == (R11, R12, R12B_FLOOR, R12B)
    for bad in (
        dict(sleep_floor_num=-1, sleep_floor_den=3),
        dict(sleep_floor_num=4, sleep_floor_den=3),
        dict(sleep_floor_num=1, sleep_floor_den=0),
        dict(kl_weight=-1.0),
    ):
        with pytest.raises(ValueError):
            PreservationConfig(**bad)
    focus = (prose_record(FOCUS, 'Alderbank', 'viable'),)
    for arm in ARMS:
        assert scheduler_for(arm, DummyTeacher(), focus, 11) is not None
    for cand in PRESERVATION_CANDIDATES:
        arm = candidate_arm_name(*cand)
        sched = scheduler_for(arm, DummyTeacher(), focus, 11)
        assert isinstance(sched, PreservationSleep)
        assert (sched.config.sleep_floor_num, sched.config.sleep_floor_den, sched.config.kl_weight) == cand
    for bad_arm in ('R12b', f'{R12B}@9/10:2', f'{R12B}@bad', f'{R12B}@2/3:99'):
        with pytest.raises(ValueError):
            scheduler_for(bad_arm, DummyTeacher(), focus, 11)


def test_replay_floor_accounting_balanced_coverage_and_byte_cap(monkeypatch):
    seed = DEV_SEEDS[0]
    corpus = make_corpus(seed, SINGLE, 0)
    calls = []

    def fake_train(model, record, weight=1.0, *, teacher_log_probs=None, suppress=None, kl_weight=KL_WEIGHT):
        calls.append((record, teacher_log_probs is not None, suppress, kl_weight))
        return record.target_tokens

    monkeypatch.setattr(pres, 'train_record', fake_train)
    monkeypatch.setattr(pres.wave25, 'train_record', fake_train)
    from tmt.runtime import distraction_sleep
    monkeypatch.setattr(distraction_sleep, 'train_record', fake_train)

    r11 = scheduler_for(R11, DummyTeacher(), corpus.focus, seed)
    r12 = scheduler_for(R12, DummyTeacher(), corpus.focus, seed)
    r12b = scheduler_for(R12B, DummyTeacher(), corpus.focus, seed)
    assert isinstance(r12b, PreservationSleep)

    pool_bytes = serialized_focus_bytes(corpus.focus)
    assert preservation_snapshot(r11, corpus.focus)['replay_pool_bytes'] == pool_bytes
    assert preservation_snapshot(r12, corpus.focus)['replay_pool_bytes'] == pool_bytes
    assert preservation_snapshot(r12b, corpus.focus)['replay_pool_bytes'] == pool_bytes

    unchanged_prompts = {record.prompt for record in corpus.focus[:128]}
    seen_unchanged_kl_5x = set()

    for cycle, (slots, revisions) in enumerate(batches(corpus), 1):
        obs = observations(slots, revisions)
        calls.clear()
        plan_r12, wake_12, sleep_12 = r12.train_cycle(None, obs)
        calls.clear()
        plan_b, wake_b, sleep_b = r12b.train_cycle(None, obs)
        assert wake_b == sleep_b == wake_12 == sleep_12 == sum(slot.incoming.target_tokens for slot in slots) // 2
        # Dedicated RNG preserves identical wake/recent incoming writes to R12.
        assert plan_b.wake == plan_r12.wake
        assert plan_b.recent == plan_r12.recent
        # Exact per-cycle unchanged floor check.
        req_sleep = PreservationConfig.required_unchanged(
            len(plan_b.focus), r12b.config.sleep_floor_num, r12b.config.sleep_floor_den,
        )
        unsup_sleep = sum(record.prompt not in r12b.gate.superseded for record in plan_b.focus)
        assert unsup_sleep >= req_sleep
        # Wake backfill is 100% unsuperseded (wake_floor = 1/1).
        assert all(record.prompt not in r12b.gate.superseded for record in plan_b.wake_focus)
        # No obsolete answer for any superseded prompt is ever replayed.
        for record, has_kl, _, kw in calls:
            if record.prompt in r12b.gate.superseded:
                old_ans, new_ans = r12b.gate.superseded[record.prompt]
                assert record.answer == new_ans and record.answer != old_ans
                assert not has_kl
            if has_kl and cycle <= 40 and record.prompt in unchanged_prompts:
                seen_unchanged_kl_5x.add(record.prompt)
                assert kw == r12b.config.kl_weight
        assert r12b.preservation_state_bytes() <= MAX_PRESERVATION_STATE_BYTES

    assert r12b.stats['floor_violations'] == 0
    assert r12b.stats['wake_superseded_replays'] == 0
    assert r12b.stats['max_preservation_state_bytes'] <= MAX_PRESERVATION_STATE_BYTES
    assert r12b.stats['replaced_replays'] > 0
    assert r12b.stats['wake_kl_replays'] > 0
    assert r12b.stats['sleep_kl_replays'] > 0
    # Balanced coverage guarantees every single unchanged prompt gets >= 1 KL-anchored replay by 5x!
    assert seen_unchanged_kl_5x == unchanged_prompts

    # Byte-cap guard raises when state exceeds MAX_PRESERVATION_STATE_BYTES.
    r12b.unsup_queue.extend(range(1000))
    with pytest.raises(RuntimeError, match='serialized byte cap'):
        r12b.verify_state_cap()


@pytest.mark.parametrize('regime', (FRESH, SINGLE, SPOOFED, UNSIGNED))
def test_preservation_causality_and_partition_label_invariance(regime):
    seed = DEV_SEEDS[0]
    corpus = make_corpus(seed, regime, 0)
    settings = BaseSettings(dim=16)
    model = new_prose_model(seed, settings)
    train_record(model, corpus.focus[0])
    snapshot = ModelState.capture(model)
    teacher = FocusTeacher(new_prose_model(seed, settings), wrapper_tokens=0)
    teacher.model.update(snapshot.parameters)

    for arm in (R12B_FLOOR, R12B):
        audit = audit_schedule(
            arm, seed, settings, snapshot, corpus,
            train_cycle, lambda arm=arm: scheduler_for(arm, teacher, corpus.focus, seed),
        )
        assert audit['cycles'] == 4 and audit['changed_labels'] > 0

    # Strict future non-leakage check: corrupting all cycles after cycle 3 leaves cycles 1..3 identical.
    cycles_a = list(batches(corpus))
    corrupted_stream = list(corpus.stream)
    for i in range(3 * CYCLE_RECORDS, 6 * CYCLE_RECORDS):
        corrupted_stream[i] = replace(corrupted_stream[i], incoming=corpus.focus[0], partition='noise')
    cycles_b = list(batches(replace(corpus, stream=tuple(corrupted_stream))))
    sched_a = scheduler_for(R12B, DummyTeacher(), corpus.focus, seed)
    sched_b = scheduler_for(R12B, DummyTeacher(), corpus.focus, seed)
    for idx in range(3):
        obs_a = observations(*cycles_a[idx])
        obs_b = observations(*cycles_b[idx])
        plan_a, _, _ = sched_a.draw_plan(sched_a.gate.select(obs_a), gate_wake=True)
        plan_b, _, _ = sched_b.draw_plan(sched_b.gate.select(obs_b), gate_wake=True)
        assert plan_a == plan_b
        assert sched_a.gate.superseded == sched_b.gate.superseded
        assert list(sched_a.unsup_queue) == list(sched_b.unsup_queue)
        assert list(sched_a.sup_queue) == list(sched_b.sup_queue)


def test_dev_selection_rule_enforces_2pp_preservation_and_2pct_obsolete():
    def row(regime, arm, budget, unchanged, obsolete_hits, wrong=0, writes_edit=20):
        return {
            'regime': regime,
            'arm': arm,
            'multiple': budget,
            'panels': {
                'unchanged': {'hits': unchanged, 'probes': 128, 'alternative_hits': 0},
                'revised': {'hits': 64 - obsolete_hits, 'probes': 64, 'alternative_hits': obsolete_hits},
            },
            'writes': Counter({
                'updated': writes_edit, 'novel_update': 20, 'noise': wrong,
                'familiar_noise': 0, 'stale': 0, SPOOF_EDIT: 10, UNSIGNED_EDIT: 0, 'spoof_cohort_wrong': 0,
            }),
        }

    def make_dev_seed(spec):
        rows = []
        for budget in BUDGETS:
            rows.append(row(SINGLE, R11, budget, 110, 35))
            rows.append(row(SINGLE, R12, budget, 95, 2))
            for cand in PRESERVATION_CANDIDATES:
                arm = candidate_arm_name(*cand)
                unch5, unch10, obs5, obs10, wrong = spec[cand]
                rows.append(row(SINGLE, arm, budget, unch5 if budget == 5 else unch10, obs5 if budget == 5 else obs10, wrong))
        return {'seed': 11, 'rows': rows}

    # Only (2,3,3.0) meets Tier 1 (<=2pp dip at both 5x/10x AND <=2% 10x obsolete = 1/64 = 1.56%).
    spec = {
        (1, 2, 2.0): (105, 110, 10, 1, 0),  # 5x dip = -3.9pp (fails)
        (1, 2, 3.0): (112, 112, 12, 2, 0),  # 10x obs = 3.12% (fails Tier 1)
        (2, 3, 1.0): (111, 111, 10, 1, 1),  # wrong write = 1 (fails)
        (2, 3, 2.0): (112, 112, 12, 2, 0),  # 10x obs = 3.12% (fails Tier 1)
        (2, 3, 3.0): (115, 114, 15, 1, 0),  # Tier 1 winner!
    }
    chosen = select_preservation([make_dev_seed(spec)] * 3, regimes=(SINGLE,))
    assert chosen['selected_tier'] == 1
    assert chosen['selected_params'] == {'sleep_floor': [2, 3], 'kl_weight': 3.0}

    # If no candidate meets 2% cap, falls back to Tier 2 (lowest 10x obsolete among <=2pp dip).
    spec[(2, 3, 3.0)] = (115, 114, 15, 3, 0)
    spec[(2, 3, 2.0)] = (112, 112, 12, 2, 0)
    chosen2 = select_preservation([make_dev_seed(spec)] * 3, regimes=(SINGLE,))
    assert chosen2['selected_tier'] == 2
    assert chosen2['selected_params'] == {'sleep_floor': [2, 3], 'kl_weight': 2.0}


def synthetic_result(seed: int, shift: int) -> dict:
    focus_step = 15360
    rows, invariance = [], {}
    focus = tuple(prose_record(FOCUS, 'Alderbank', 'viable') for _ in range(1))
    base_pres = zero_preservation_stats(focus)
    for regime, arm_index in product(CASES, range(len(ARMS))):
        arm = ARMS[arm_index]
        invariance.setdefault(regime, {})[arm] = {'cycles': 4, 'changed_labels': 3}
        for budget in BUDGETS:
            arrivals = dict.fromkeys(AUDIT_PARTITIONS, 3)
            arrivals['novel_update'] = 192 * budget - 3 * (len(AUDIT_PARTITIONS) - 1)
            panels = {
                name: {'hits': 40 + arm_index + shift, 'probes': 64, 'nll': 1.0,
                       'alternative_hits': max(0, 10 - 2 * arm_index), 'alternative_nll': 2.0}
                for name in ('revised', 'novel', 'familiar_chatter', 'novel_chatter')
            }
            panels['unchanged'] = {**panels['revised'], 'probes': 128, 'hits': 100 + arm_index + shift}
            if regime == UNSIGNED:
                panels['unsigned_target'] = {'hits': arm_index, 'probes': 16, 'nll': 1.0, 'alternative_hits': 0, 'alternative_nll': 2.0}
            if regime == SPOOFED:
                panels['spoof_target'] = {'hits': arm_index, 'probes': 19, 'nll': 1.0, 'alternative_hits': 0, 'alternative_nll': 2.0}
            log_ifr = -0.1 + 0.02 * arm_index - 0.005 * shift
            train_seconds = 10.0 + 0.2 * arm_index + 0.05 * shift
            updates = 960 * budget
            pres_row = dict(base_pres)
            if arm != R11:
                pres_row['replaced_replays'] = 10 * arm_index
                pres_row['max_preservation_state_bytes'] = 512 if arm in (R12B_FLOOR, R12B) else 0
            rows.append({
                'regime': regime,
                'arm': arm,
                'multiple': budget,
                'log_ifr': log_ifr,
                'ifr': exp(log_ifr),
                'updates': updates,
                'optimizer_step': focus_step + updates,
                'train_seconds': train_seconds,
                'updates_per_second': updates / train_seconds,
                'arrivals': arrivals,
                'writes': {part: min(count, arm_index + shift) for part, count in arrivals.items()},
                'sleep': {'wake_updates': 480 * budget, 'sleep_updates': 480 * budget},
                'panels': panels,
                'preservation': pres_row,
            })
    return {
        'seed': seed,
        'split': 'held-out',
        'freeze_commit': 'c' * 40,
        'minimum_support': MINIMUM_SUPPORT,
        'max_jump': MAX_JUMP,
        'unsigned_support': UNSIGNED_SUPPORT,
        'frozen_config': {
            'sleep_floor_num': FROZEN_SLEEP_FLOOR[0],
            'sleep_floor_den': FROZEN_SLEEP_FLOOR[1],
            'wake_floor_num': FROZEN_WAKE_FLOOR[0],
            'wake_floor_den': FROZEN_WAKE_FLOOR[1],
            'wake_kl': FROZEN_WAKE_KL,
            'kl_weight': FROZEN_KL_WEIGHT,
            'balanced': FROZEN_BALANCED,
        },
        'max_preservation_state_bytes': MAX_PRESERVATION_STATE_BYTES,
        'settings': {'dim': 96},
        'focus_step': focus_step,
        'rows': rows,
        'invariance': invariance,
    }


def test_per_family_holm_and_end_to_end_report_with_zero_counters(tmp_path, capsys):
    paths = []
    curves = []
    for index, seed in enumerate(HELD_OUT_SEEDS):
        payload = synthetic_result(seed, index)
        path = tmp_path / f'held-out-{seed}.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        paths.append(path)
        curves.append({(r['regime'], r['arm'], r['multiple']): r for r in payload['rows']})

    contrasts = paired_contrasts(curves)
    expected_total = len(COMPARISONS) * len(BUDGETS) * (len(CASES) * 6 + len(TARGETS) * 2)
    assert len(contrasts) == expected_total
    # Verify Holm-Bonferroni is strictly computed within each metric family.
    by_family = {}
    for row in contrasts:
        by_family.setdefault(row[3], []).append(row)
    for family, family_rows in by_family.items():
        expected_adj = holm([r[-2] for r in family_rows])
        assert [r[-1] for r in family_rows] == pytest.approx(expected_adj)

    # Report handles zero counters (R11, R12b-FloorOnly wake_kl=0) cleanly without KeyError.
    report(paths)
    output = capsys.readouterr().out
    assert 'Freeze commit `' + 'c' * 40 in output
    assert 'Holm-Bonferroni adjusted within each metric family' in output
    assert output.count(f'| {R12B} |') >= len(CASES) * len(BUDGETS)
    assert 'Held-out SHA-256' in output

    # Rejects duplicate/wrong seed set.
    with pytest.raises(ValueError, match='five held-out'):
        report(paths[:-1] + [paths[0]])


def test_validate_artifact_rejects_floor_byte_cap_and_throughput_violations():
    from tmt.runtime.distraction_preservation_report import validate_artifact

    valid = synthetic_result(HELD_OUT_SEEDS[0], 0)
    validate_artifact(valid)

    bad_floor = synthetic_result(HELD_OUT_SEEDS[0], 0)
    bad_floor['rows'][-1]['preservation']['floor_violations'] = 1
    with pytest.raises(ValueError, match='floor invariant'):
        validate_artifact(bad_floor)

    bad_bytes = synthetic_result(HELD_OUT_SEEDS[0], 0)
    bad_bytes['rows'][-1]['preservation']['max_preservation_state_bytes'] = MAX_PRESERVATION_STATE_BYTES + 1
    with pytest.raises(ValueError, match='byte cap'):
        validate_artifact(bad_bytes)

    bad_pool = synthetic_result(HELD_OUT_SEEDS[0], 0)
    bad_pool['rows'][-1]['preservation']['replay_pool_bytes'] += 8
    with pytest.raises(ValueError, match='replay pool byte budget'):
        validate_artifact(bad_pool)

    bad_tps = synthetic_result(HELD_OUT_SEEDS[0], 0)
    bad_tps['rows'][-1]['updates_per_second'] = 0.0
    with pytest.raises(ValueError, match='throughput'):
        validate_artifact(bad_tps)


def test_fencing_and_re_advancing_keeps_superseded_queue_bounded():
    from tmt.runtime.distraction_revision import Observation

    old = prose_record(FOCUS, 'Alderbank', 'viable')
    v1 = prose_record(FOCUS, 'Alderbank', 'feasible')
    conflict = prose_record(FOCUS, 'Alderbank', 'resilient')
    v2 = prose_record(FOCUS, 'Alderbank', 'reliable')
    other = prose_record(FOCUS, 'Birchbay', 'secure')
    sched = PreservationSleep(DummyTeacher(), (old, other), seed=11)
    sched.gate.select((Observation(v1, 1), Observation(v1, 1)))
    sched._sync_superseded()
    assert sched.seen_superseded == {0}
    assert list(sched.sup_queue) == [0]
    # Quorum conflict at revision 1 fences the key and removes it from superseded + sup_queue.
    sched.gate.select((Observation(conflict, 1), Observation(conflict, 1)))
    sched._sync_superseded()
    assert sched.seen_superseded == set()
    assert list(sched.sup_queue) == []
    # Re-advancing at revision 2 re-enqueues without duplicates.
    sched.gate.select((Observation(v2, 2), Observation(v2, 2)))
    sched._sync_superseded()
    assert sched.seen_superseded == {0}
    assert list(sched.sup_queue) == [0]
    assert sched.preservation_state_bytes() <= MAX_PRESERVATION_STATE_BYTES


def test_preservation_gate_zero_wrong_stale_and_100pct_genuine_writes_across_all_regimes(monkeypatch):
    from tmt.runtime import distraction_sleep
    from tmt.runtime.distraction_preservation import REGIMES, WRONG_PARTITIONS

    fake_train = lambda model, record, weight=1.0, **kwargs: record.target_tokens
    monkeypatch.setattr(pres, 'train_record', fake_train)
    monkeypatch.setattr(pres.wave25, 'train_record', fake_train)
    monkeypatch.setattr(distraction_sleep, 'train_record', fake_train)

    seed = DEV_SEEDS[0]
    for regime in REGIMES:
        corpus = make_corpus(seed, regime, 0)
        r12 = scheduler_for(R12, DummyTeacher(), corpus.focus, seed)
        r12b = scheduler_for(R12B, DummyTeacher(), corpus.focus, seed)
        writes_12, writes_b = Counter(), Counter()
        arrivals = Counter()
        for slots, revisions in batches(corpus):
            obs = observations(slots, revisions)
            p12, w12, s12 = r12.train_cycle(None, obs)
            pb, wb, sb = r12b.train_cycle(None, obs)
            assert wb == sb == w12 == s12 == 60
            assert pb.wake == p12.wake and pb.recent == p12.recent
            arrivals.update(slot.partition for slot in slots)
            writes_12.update(slots[i].partition for i in set(p12.wake).union(p12.recent))
            writes_b.update(slots[i].partition for i in set(pb.wake).union(pb.recent))
        assert writes_b == writes_12
        for bad_part in (*WRONG_PARTITIONS, 'stale'):
            assert writes_b[bad_part] == 0
        for gen_part in ('updated', 'novel_update', SPOOF_EDIT, UNSIGNED_EDIT):
            assert writes_b[gen_part] == arrivals[gen_part]
        assert r12b.stats['floor_violations'] == 0
        assert r12b.stats['max_preservation_state_bytes'] <= MAX_PRESERVATION_STATE_BYTES



