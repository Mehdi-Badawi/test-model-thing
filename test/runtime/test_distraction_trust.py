from collections import Counter
from itertools import product

import mlx.core as mx
import pytest

from tmt.runtime import distraction_trust
from tmt.runtime.distraction_benchmark import prefill
from tmt.runtime.distraction_conflict import BUDGETS, batches, observations
from tmt.runtime.distraction_conflict_data import FRESH
from tmt.runtime.distraction_gate import R8_SETTINGS
from tmt.runtime.distraction_prose import DEV_SEEDS, BaseSettings, new_prose_model
from tmt.runtime.distraction_prose_data import FOCUS, prose_record
from tmt.runtime.distraction_revision import Observation
from tmt.runtime.distraction_sleep import CYCLE_RECORDS, WeightedCE, train_record
from tmt.runtime.distraction_trust import (
    ABLATION_WEIGHT, ARMS, BASE_COMMIT, CASES, HELD_OUT_SEEDS, JUMP2_EDIT, JUMP5_EDIT, JUMPS, MAX_JUMP, MINIMUM_SUPPORT, PRIOR_SEED_MAX,
    SUPPRESS_CANDIDATES, SUPPRESS_WEIGHT, TRUST, UNSIGNED_SUPPORT, TrustGate, TrustSleep, calibrate, make_corpus,
    scheduler_for, validate_seed,
)
from tmt.runtime.distraction_trust_report import (
    COMPARISONS, PREREGISTRATION, TARGETS, paired_contrasts, select_suppression, verify_freeze,
)


def focus_pair():
    old = prose_record(FOCUS, 'Alderbank', 'viable')
    return old, lambda value: prose_record(FOCUS, 'Alderbank', value)


def gate(old, **settings):
    return TrustGate((old,), MINIMUM_SUPPORT, **{'max_jump': MAX_JUMP, 'unsigned_support': UNSIGNED_SUPPORT, **settings})


def test_seed_guards_and_dev_only_calibration():
    for seed in HELD_OUT_SEEDS:
        validate_seed('held-out', seed)
        with pytest.raises(ValueError):
            validate_seed('dev', seed)
    for seed in (*DEV_SEEDS, 601, 6201, PRIOR_SEED_MAX, float(HELD_OUT_SEEDS[0]), True):
        with pytest.raises(ValueError):
            validate_seed('held-out', seed)
    with pytest.raises(ValueError):
        validate_seed('test', HELD_OUT_SEEDS[0])
    with pytest.raises(ValueError, match='development'):
        calibrate((*DEV_SEEDS, HELD_OUT_SEEDS[0]))
    assert calibrate()['selected'] == {
        'minimum_support': MINIMUM_SUPPORT, 'max_jump': MAX_JUMP, 'unsigned_support': UNSIGNED_SUPPORT,
    }


def test_single_false_high_mark_neither_moves_the_head_nor_blocks_the_genuine_revision():
    old, record = focus_pair()
    genuine = record('feasible')
    spoof = Observation(record('resilient'), 1_000_000)
    verified = (Observation(genuine, 1), Observation(genuine, 1))
    trust = gate(old)
    assert trust.select((spoof, *verified)) == (1, 2)
    assert trust.heads[old.prompt] == (1, genuine.answer)
    # The unbounded R11 head would now be (1_000_000, resilient) and fence every genuine copy.
    assert trust.superseded[old.prompt] == (old.answer, genuine.answer)


def test_corroborated_forgery_beyond_the_horizon_is_ignored_and_expired_marks_leave_no_trace():
    old, record = focus_pair()
    forged = Observation(record('resilient'), MAX_JUMP + 1)
    trust = gate(old)
    assert trust.select((forged, forged)) == ()
    assert trust.heads[old.prompt] == (0, old.answer)
    filler = Observation(prose_record(FOCUS, 'Birchbay', 'secure'), None)
    for _ in range(R8_SETTINGS.window_arrivals):
        trust.observe(filler)
    assert not trust.support


@pytest.mark.parametrize('jump', (1, 2, 5, MAX_JUMP))
def test_legitimate_jumps_within_the_horizon_are_admitted(jump):
    old, record = focus_pair()
    genuine = record('feasible')
    trust = gate(old)
    assert trust.select((Observation(genuine, jump), Observation(genuine, jump))) == (0, 1)
    assert trust.heads[old.prompt] == (jump, genuine.answer)


def test_heads_only_advance_and_same_revision_quorum_conflicts_fence_the_key():
    old, record = focus_pair()
    first, other = record('feasible'), record('resilient')
    trust = gate(old)
    trust.select((Observation(first, 3), Observation(first, 3)))
    # A stale revision with quorum cannot pull the head back, and a verified echo of the old answer is not a write.
    assert trust.select((Observation(old, 0), Observation(old, 0))) == ()
    assert trust.heads[old.prompt] == (3, first.answer)
    assert trust.select((Observation(other, 3), Observation(other, 3))) == ()
    assert trust.heads[old.prompt] == (3, None)
    assert old.prompt not in trust.superseded


def test_unsigned_text_needs_corroboration_and_a_verified_contest_and_never_overrides_a_verified_head():
    old, record = focus_pair()
    new, wrong = record('feasible'), record('resilient')
    echo = Observation(old, 0)
    pair = (Observation(new, None), Observation(new, None))
    assert gate(old).select((*pair, echo)) == (0, 1)
    assert gate(old, unsigned_support=0).select((*pair, echo)) == ()
    assert gate(old).select(pair) == ()  # no verified channel contest for this key
    assert gate(old).select((Observation(new, None), echo)) == ()  # no corroboration
    assert gate(old).select((*pair, Observation(wrong, None), Observation(wrong, None), echo)) == ()  # ambiguous
    assert gate(old).select((Observation(old, None), Observation(old, None), echo)) == ()  # old answer is no revision
    verified = gate(old)
    verified.select((Observation(new, 1), Observation(new, 1)))
    assert verified.select((Observation(wrong, None), Observation(wrong, None))) == ()
    unseen = Observation(prose_record(FOCUS, 'Birchbay', 'secure'), None)
    assert gate(old).select((unseen, unseen)) == ()  # unsigned text cannot revise a key outside the focus


def test_jump_corpus_changes_only_edit_metadata_and_partitions():
    seed = DEV_SEEDS[0]
    clean = make_corpus(seed, FRESH, 0)
    jumped = make_corpus(seed, JUMPS, 0)
    assert [slot.incoming for slot in clean.stream] == [slot.incoming for slot in jumped.stream]
    assert clean.panels['revised'] == jumped.panels['revised']
    sizes = {name: len(jumped.panels[name]) for name in ('jump2_target', 'jump5_target')}
    assert all(size >= 20 for size in sizes.values())
    changed = Counter()
    for slot, original, revision in zip(jumped.stream, clean.revisions, jumped.revisions, strict=True):
        assert (slot.partition in (JUMP2_EDIT, JUMP5_EDIT)) == (revision != original)
        if revision != original:
            assert (original, revision) == (1, 2 if slot.partition == JUMP2_EDIT else 5)
            changed[slot.partition] += 1
    assert set(changed) == {JUMP2_EDIT, JUMP5_EDIT}
    prompts = {
        partition: {prose_record(FOCUS, fact.entity, fact.value).prompt for fact in jumped.panels[name]}
        for name, partition in (('jump2_target', JUMP2_EDIT), ('jump5_target', JUMP5_EDIT))
    }
    for slot in jumped.stream:
        for partition, cohort in prompts.items():
            if slot.partition == partition:
                assert slot.incoming.prompt in cohort
    assert not prompts[JUMP2_EDIT] & prompts[JUMP5_EDIT]


def test_trust_gate_beats_the_bounded_rule_on_jumps_and_never_admits_wrong_or_stale_rows_on_dev_seeds():
    seed = DEV_SEEDS[1]
    for regime in CASES:
        corpus = make_corpus(seed, regime, 0)
        trust = TrustGate(corpus.focus, MINIMUM_SUPPORT, max_jump=MAX_JUMP, unsigned_support=UNSIGNED_SUPPORT)
        admitted = Counter()
        for slots, revisions in batches(corpus):
            admitted.update(slots[index].partition for index in trust.select(observations(slots, revisions)))
        assert not {name for name in admitted if name in ('noise', 'familiar_noise', 'stale', 'spoof_cohort_wrong')}
        if regime == JUMPS:
            assert admitted[JUMP2_EDIT] and admitted[JUMP5_EDIT]


class Teacher:
    def replay_targets(self, record):
        return 'teacher'


def test_unlearning_replaces_superseded_replays_suppresses_the_obsolete_token_and_keeps_the_budget(monkeypatch):
    seed = DEV_SEEDS[0]
    corpus = make_corpus(seed, FRESH, 0)
    calls = []

    def fake_train(model, record, weight=1.0, *, teacher_log_probs=None, suppress=None):
        calls.append((record, teacher_log_probs, suppress))
        return record.target_tokens

    monkeypatch.setattr(distraction_trust, 'train_record', fake_train)
    focus_answers = {record.prompt: record.answer for record in corpus.focus}
    schedulers = {arm: scheduler_for(arm, Teacher(), corpus.focus, seed) for arm in ('R12-GateOnly', TRUST)}
    gate_only, trust = schedulers['R12-GateOnly'], schedulers[TRUST]
    replaced = 0
    for slots, revisions in batches(corpus):
        batch = observations(slots, revisions)
        for scheduler in schedulers.values():
            calls.clear()
            plan, wake, sleep = scheduler.train_cycle(None, batch)
            assert wake == sleep == sum(record.target_tokens for record, *_ in calls) // 2
            assert wake + sleep == sum(slot.incoming.target_tokens for slot in slots)
            suppressed = [(record, extra) for record, teacher, extra in calls if extra]
            if scheduler is gate_only:
                assert not suppressed
                continue
            for record, (token, weight) in suppressed:
                old, new = scheduler.gate.superseded[record.prompt]
                assert (record.answer, (token,), weight) == (new, old, SUPPRESS_WEIGHT)
                assert focus_answers[record.prompt] == old
            for record, teacher, extra in calls:
                if teacher is not None:
                    assert extra is None and record.prompt not in scheduler.gate.superseded
            replaced += sum(1 for record, teacher, extra in calls if extra and teacher is None)
    assert replaced > 0 and trust.stats['replaced_replays'] + trust.stats['suppressed_incoming'] > 0
    assert not gate_only.stats


def test_suppression_loss_matches_the_unlikelihood_formula_and_leaves_ordinary_steps_unchanged(model_init):
    model = model_init()
    loss = WeightedCE(model.config, model.aux)
    logits = mx.array([0.5, 1.5, -0.5, 0.0])
    fields = {'output': logits, 'target': mx.array(1)}
    base = float(loss.loss(fields, {}).item())
    loss.suppress_weight = 2.0
    assert float(loss.loss(fields, {}).item()) == pytest.approx(base)
    loss.suppress_token = 0
    probability = float(mx.softmax(logits)[0].item())
    expected = base + 2.0 * -mx.log(mx.array(1.0 - probability + 1e-6)).item()
    assert float(loss.loss(fields, {}).item()) == pytest.approx(expected, rel=1e-5)


def test_suppressed_training_pays_the_same_optimizer_steps_and_lowers_the_obsolete_probability():
    def new_model():
        return new_prose_model(11, BaseSettings(dim=16))

    old = prose_record(FOCUS, 'Alderbank', 'viable')
    new = prose_record(FOCUS, 'Alderbank', 'feasible')
    plain, suppressed = new_model(), new_model()
    token = old.answer[0]
    for _ in range(3):
        train_record(plain, new)
        paid = train_record(suppressed, new, suppress=(token, 4.0))
    assert paid == new.target_tokens
    assert int(plain.optimizer.opt.step.item()) == int(suppressed.optimizer.opt.step.item())
    assert suppressed.loss.suppress_token is None

    def obsolete_probability(model):
        model.reset()
        return float(mx.softmax(prefill(model, old.prompt))[token].item())

    assert obsolete_probability(suppressed) < obsolete_probability(plain)
    with pytest.raises(ValueError, match='teacher'):
        train_record(plain, new, teacher_log_probs=(), suppress=(token, 1.0))


def test_arms_and_candidates_are_closed():
    assert ARMS == ('R8-RevAware', 'R11', 'R11-Bounded', 'R12-GateOnly', 'R12-TrustUnlearn', 'R12-Suppress')
    assert {SUPPRESS_WEIGHT, ABLATION_WEIGHT} <= set(SUPPRESS_CANDIDATES) and SUPPRESS_WEIGHT < ABLATION_WEIGHT
    assert all(scheduler_for(f'{TRUST}@{weight}', Teacher(), (prose_record(FOCUS, 'Alderbank', 'viable'),), 11)
               for weight in SUPPRESS_CANDIDATES)
    for arm in ('R12', f'{TRUST}@3.0', f'{TRUST}@'):
        with pytest.raises(ValueError):
            scheduler_for(arm, Teacher(), (prose_record(FOCUS, 'Alderbank', 'viable'),), 11)
    assert isinstance(scheduler_for(TRUST, Teacher(), (prose_record(FOCUS, 'Alderbank', 'viable'),), 11), TrustSleep)
    assert CYCLE_RECORDS == 24


def fake_row(regime, shift):
    panels = {name: {'hits': 10 + shift, 'probes': 128, 'alternative_hits': 40 - shift}
              for name in ('unchanged', 'revised', 'novel', 'familiar_chatter', 'novel_chatter')}
    for name in ('unsigned_target', 'spoof_target', 'jump2_target', 'jump5_target'):
        panels[name] = {'hits': shift, 'probes': 16, 'alternative_hits': 0}
    writes = Counter({part: shift for part in distraction_trust.AUDIT_PARTITIONS})
    return {'panels': panels, 'ifr': 0.5 + shift / 100, 'writes': writes}


def test_preregistered_contrast_family_has_a_fixed_size_and_holm_ready_p_values():
    curves = []
    for seed_shift in range(5):
        curves.append({
            (regime, arm, budget): fake_row(regime, shift + seed_shift)
            for regime, budget in product(CASES, BUDGETS) for shift, arm in enumerate(ARMS)
        })
    contrasts = paired_contrasts(curves)
    assert len(contrasts) == len(COMPARISONS) * len(BUDGETS) * (len(CASES) * 5 + len(TARGETS) * 2)
    assert len(contrasts) == 492
    assert all(0 <= row[-1] <= 1 for row in contrasts)


def test_suppression_selection_requires_zero_bad_writes_and_bounded_unchanged_loss():
    def row(arm, unchanged, obsolete, wrong=0):
        return {
            'regime': FRESH, 'arm': arm, 'multiple': BUDGETS[-1],
            'panels': {'unchanged': {'hits': unchanged, 'probes': 128, 'alternative_hits': 0},
                       'revised': {'hits': 0, 'probes': 64, 'alternative_hits': obsolete}},
            'writes': Counter({'noise': wrong, 'familiar_noise': 0, 'spoof_cohort_wrong': 0, 'stale': 0}),
        }

    def result(candidates):
        rows = [row('R8-RevAware', 127, 60), row('R11', 120, 60)]
        rows += [row(f'{TRUST}@{weight}', *candidates[weight]) for weight in SUPPRESS_CANDIDATES]
        return {'rows': rows}

    # weight: (unchanged hits, obsolete hits, wrong writes)
    candidates = {0.0: (120, 40, 0), 0.5: (119, 30, 0), 1.0: (118, 20, 0), 2.0: (110, 10, 0)}
    chosen = select_suppression([result(candidates)] * 3, regimes=(FRESH,))
    assert chosen['selected'] == 1.0
    candidates[1.0] = (118, 20, 1)
    assert select_suppression([result(candidates)] * 3, regimes=(FRESH,))['selected'] == 0.5
    candidates = {weight: (100, 5, 0) for weight in SUPPRESS_CANDIDATES}
    assert select_suppression([result(candidates)] * 3, regimes=(FRESH,))['selected'] is None


def test_freeze_verification_requires_the_wave_24_report_as_direct_parent(tmp_path):
    freeze = 'a' * 40
    prereg = tmp_path / PREREGISTRATION
    prereg.parent.mkdir()
    prereg.touch()
    verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], []))
    with pytest.raises(ValueError, match='clean'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, [BASE_COMMIT], ['?? src/new.py']))
    with pytest.raises(ValueError, match='preregistered'):
        verify_freeze(freeze, tmp_path, snapshot=lambda _: (freeze, ['b' * 40], []))
    with pytest.raises(ValueError, match='40-character'):
        verify_freeze('abc', tmp_path)


def synthetic_result(seed, shift):
    from math import exp
    from tmt.runtime.distraction_trust import AUDIT_PARTITIONS, MULTI

    focus_step = 15360
    rows, invariance = [], {}
    for regime, arm_index in product(CASES, range(len(ARMS))):
        arm = ARMS[arm_index]
        invariance.setdefault(regime, {})[arm] = {'cycles': 4, 'changed_labels': 3}
        for budget in BUDGETS:
            arrivals = dict.fromkeys(AUDIT_PARTITIONS, 3)
            arrivals['novel_update'] = 192 * budget - 3 * (len(AUDIT_PARTITIONS) - 1)
            panels = {name: {'hits': 40 + arm_index + shift, 'probes': 64, 'nll': 1.0,
                             'alternative_hits': 10 - arm_index, 'alternative_nll': 2.0}
                      for name in ('revised', 'novel', 'familiar_chatter', 'novel_chatter')}
            panels['unchanged'] = {**panels['revised'], 'probes': 128, 'hits': 100 + shift}
            panels['unsigned_target'] = {'hits': arm_index, 'probes': 16, 'nll': 1.0, 'alternative_hits': 0, 'alternative_nll': 2.0}
            panels['spoof_target'] = {**panels['unsigned_target'], 'probes': 19}
            panels['jump2_target'] = {**panels['unsigned_target'], 'probes': 21}
            panels['jump5_target'] = {**panels['unsigned_target'], 'probes': 21}
            if regime == MULTI:
                del panels['unsigned_target'], panels['spoof_target'], panels['jump2_target'], panels['jump5_target']
            if regime == JUMPS:
                del panels['unsigned_target'], panels['spoof_target']
            log_ifr = -0.1 * arm_index - 0.01 * shift
            row = {
                'regime': regime, 'arm': arm, 'multiple': budget, 'log_ifr': log_ifr, 'ifr': exp(log_ifr),
                'updates': 960 * budget, 'optimizer_step': focus_step + 960 * budget, 'arrivals': arrivals,
                'writes': {part: min(count, arm_index + shift) for part, count in arrivals.items()},
                'sleep': {'wake_updates': 480 * budget, 'sleep_updates': 480 * budget}, 'panels': panels,
            }
            if arm in ('R12-GateOnly', 'R12-TrustUnlearn', 'R12-Suppress'):
                row['unlearning'] = {'replaced_replays': 5 * arm_index, 'suppressed_incoming': 3, 'suppressed_steps': 8}
            rows.append(row)
    return {
        'seed': seed, 'split': 'held-out', 'freeze_commit': 'c' * 40, 'minimum_support': MINIMUM_SUPPORT,
        'max_jump': MAX_JUMP, 'unsigned_support': UNSIGNED_SUPPORT, 'suppress_weight': SUPPRESS_WEIGHT,
        'ablation_weight': ABLATION_WEIGHT, 'settings': {'dim': 96}, 'focus_step': focus_step,
        'rows': rows, 'invariance': invariance,
    }


def test_report_runs_end_to_end_on_complete_artifacts_and_rejects_incomplete_ones(tmp_path, capsys):
    import json
    from tmt.runtime.distraction_trust_report import report

    paths = []
    for index, seed in enumerate(HELD_OUT_SEEDS):
        path = tmp_path / f'held-out-{seed}.json'
        path.write_text(json.dumps(synthetic_result(seed, index)), encoding='utf-8')
        paths.append(path)
    report(paths)
    output = capsys.readouterr().out
    assert 'Freeze commit `' + 'c' * 40 in output
    assert '492 preregistered contrasts' in output
    assert output.count('| R12-TrustUnlearn |') >= len(CASES) * len(BUDGETS)
    assert '| +2 |' in output and '| +5 |' in output and 'Held-out SHA-256' in output
    with pytest.raises(ValueError, match='five held-out'):
        report(paths[:-1] + [paths[0]])
    broken = synthetic_result(HELD_OUT_SEEDS[0], 0)
    broken['rows'].pop()
    paths[0].write_text(json.dumps(broken), encoding='utf-8')
    with pytest.raises(ValueError, match='missing'):
        report(paths)
