from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils as mxu
import pytest

import tmt.runtime.w28_benchmark as w28
import tmt.runtime.w29_kv_swa_benchmark as w29
import tmt.runtime.w30_salience_kv_cl as w30
from tmt.model.hybrid import build_stack_model
from tmt.model.salience_kv import SalienceKVSWABlock
from tmt.runtime import w26_benchmark as w26
from tmt.runtime.i48_benchmark import DEV_SEEDS as WAVE25_DEV
from tmt.runtime.i48_benchmark import HELD_OUT_SEEDS as WAVE25_HELD_OUT
from tmt.runtime.w30_salience_kv_cl import (
    ARM_ORDER,
    ARM_SPECS,
    BYTE_CAP,
    COMPARISONS,
    DEV_SEEDS,
    DOMAINS,
    HELDOUT_SEEDS,
    Hyperparams,
    Record,
    ReplayBuffer,
    acquire_heldout_lock,
    anchor_bytes,
    anchor_position_list,
    attach_anchors,
    build_configs,
    build_domain_data,
    evaluate_criterion,
    freeze_scorer,
    planned_bytes,
    run_benchmark,
    summarize,
    train_step,
    verify_seed_split,
    zero_frozen_grads,
)
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]
SAL_ARM = ARM_ORDER[2]  # salience_kv :: online_zero_replay

def tiny_hp(**overrides):
    base = dict(
        base_dim = 24, swa_heads = 2, swa_head_dim = 4, updates_first = 2, updates_later = 2, batch_mult = 2, train_span_max = 30,
        eval_spans = (16, 48), eval_per_span = 8, eval_prose_docs = 1, eval_prose_sentences = 2, prose_train_sentences = 1,
        max_param_spread = 0.12, replay_batch = 2, gate_probe_n = 4,
    )
    base.update(overrides)
    return Hyperparams(**base)

# Seeds, locks, structure

def test_seed_cohorts_are_fresh_and_disjoint():
    assert DEV_SEEDS == (11, 22, 33)
    assert HELDOUT_SEEDS == (28101, 28112, 28123, 28134, 28145)
    earlier = set(WAVE25_DEV) | set(WAVE25_HELD_OUT) | set(w26.DEV_SEEDS) | set(w26.HELDOUT_SEEDS) | set(w28.DEV_SEEDS) | set(w28.HELDOUT_SEEDS) | set(w29.HELDOUT_SEEDS)
    assert set(HELDOUT_SEEDS).isdisjoint(earlier - set(DEV_SEEDS))
    assert set(DEV_SEEDS).isdisjoint(HELDOUT_SEEDS) and len(set(HELDOUT_SEEDS)) == 5

    # no source/test/script/doc file outside Wave 30 may mention a held-out seed as an integer token
    pattern = re.compile(r'(?<![\d.])(' + '|'.join(map(str, HELDOUT_SEEDS)) + r')(?!\d)')
    offenders = []
    for folder in ('src', 'test', 'scripts', 'docs'):
        for path in (REPO / folder).rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.sh', '.md', '.json', '.jsonl'}: continue
            if 'w30' in path.name or 'w30' in path.parent.name: continue
            if pattern.search(path.read_text(encoding = 'utf-8', errors = 'ignore')): offenders.append(str(path.relative_to(REPO)))
    assert offenders == [], f'held-out seeds already used outside Wave 30: {offenders}'

def test_seed_split_guards_disjoint_dev_vs_heldout_cohorts():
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

def test_heldout_lock_is_single_attempt_o_excl(tmp_path):
    lock = tmp_path / 'held.lock'
    assert acquire_heldout_lock(lock) == lock
    assert json.loads(lock.read_text())['seeds'] == list(HELDOUT_SEEDS)
    with pytest.raises(ValidationError, match = 'lock already exists'):
        acquire_heldout_lock(lock)

def test_six_arm_matrix_and_comparisons():
    assert len(ARM_ORDER) == 6 and len(set(ARM_ORDER)) == 6
    assert ARM_ORDER == (
        'tmt0_multiscalex3+swa :: online_zero_replay',
        'tmt0_multiscalex3+swa :: uniform_ce_replay_25kb',
        'tmt0_multiscalex3+swa+salience_kv :: online_zero_replay',
        'tmt0_multiscalex3+swa+salience_kv :: uniform_ce_replay_25kb',
        'tmt0_multiscalex3+swa+salience_kv :: salience_gate_kl_anchor_25kb',
        'tmt0_multiscalex3+swa+salience_kv :: frozen_gate_replay_25kb',
    )
    assert all(a in ARM_ORDER and b in ARM_ORDER and a != b for a, b in COMPARISONS)
    assert {m for m, _ in ARM_SPECS.values()} == {w30.BASE_MODEL, w30.SALIENCE_MODEL}

def test_parameter_parity_within_2_percent_at_frozen_defaults():
    hp = Hyperparams()
    assert hp.max_param_spread == 0.02 and hp.replay_cap == BYTE_CAP == 25_000
    configs = build_configs(hp)
    counts = {arm: build_stack_model(configs[ARM_SPECS[arm][0]], model_seed = 1).count() for arm in ARM_ORDER}
    for arm in ARM_ORDER: assert w30.arm_param_counts(configs)[arm] == counts[arm]
    assert (max(counts.values()) - min(counts.values())) / min(counts.values()) <= 0.02, counts

# Domains: disjoint keys, balanced probes, exact spans, no position/key shortcuts

def test_domains_are_disjoint_and_probes_are_balanced():
    keysets = [set(d.keys) for d in DOMAINS]
    assert len(DOMAINS) == 4
    assert all(len(k) == 4 for k in keysets) and set().union(*keysets) == set(k for ks in keysets for k in ks) and sum(map(len, keysets)) == 16
    assert all(keysets[i].isdisjoint(keysets[j]) for i in range(4) for j in range(i + 1, 4))
    # every symbol role (keys, values, separators, query marker) is pairwise disjoint across ALL domains: no token can collide with another role
    roles = [s for dom in DOMAINS for s in (*dom.keys, *dom.values, dom.sep)] + ['?']
    assert len(roles) == len(set(roles)) == 4 * 9 + 1
    prose = {c for dom in DOMAINS for w in (*dom.filler, *dom.adjs, *dom.nouns, *dom.verbs, *dom.places) for c in w}
    assert prose.isdisjoint(set(roles) - {' '}), 'filler/prose letters must not collide with key/value/separator symbols'

    hp = Hyperparams(eval_per_span = 96)
    for d, dom in enumerate(DOMAINS):
        data = build_domain_data(11, d, hp)
        other_keys = set().union(*[set(x.keys) for i, x in enumerate(DOMAINS) if i != d])
        for span in hp.eval_spans:
            probes = data['eval_assoc'][span]
            assert len(probes) == 96
            answers = [a for _, _, a in probes]
            assert {c: answers.count(c) for c in dom.values} == {c: 24 for c in dom.values}  # answer marginal uniform
            by_key: dict[str, list[str]] = {}
            for _, prompt, answer in probes:
                text = prompt.decode()
                assert text[-1] in dom.keys and not (set(text) & other_keys)  # only this domain's keys
                by_key.setdefault(text[-1], []).append(answer)
            for key, vals in by_key.items(): assert len(vals) == 24 and all(vals.count(c) == 6 for c in dom.values), (d, span, key)  # key says nothing about the answer
            # queried value sits exactly `span` tokens before the answer position; full = prompt + answer
            for full, prompt, answer in probes:
                assert full == prompt + answer.encode() and prompt[len(prompt) - 1 - span] == answer.encode()[0]
            # random lead-in => values land on every absolute-position residue (no fixed stride lattice)
            assert len({(len(p) - 1 - span) % 8 for _, p, _ in probes}) >= 6

def test_prose_train_and_eval_sentences_are_disjoint():
    for dom in DOMAINS:
        rng = random.Random(3)
        train = {s for _ in range(300) for s in generate_sentences(dom, 'train', rng)}
        evald = {s for _ in range(300) for s in generate_sentences(dom, 'eval', rng)}
        assert train and evald and train.isdisjoint(evald)

def generate_sentences(dom, split, rng):
    return w30.generate_prose(rng, dom, split, 2).decode().strip().replace('. ', '.\n').split('\n')

def test_domain_data_deterministic_and_seed_specific():
    hp = tiny_hp()
    a, b, c = build_domain_data(11, 1, hp), build_domain_data(11, 1, hp), build_domain_data(22, 1, hp)
    assert a['assoc'] == b['assoc'] and a['eval_assoc'] == b['eval_assoc'] and a['assoc'] != c['assoc']
    assert len(a['assoc']) == hp.updates_later and len(build_domain_data(11, 0, hp)['assoc']) == hp.updates_first

# Causality (0.0 future-token influence)

def test_zero_future_token_causality_both_model_families():
    hp = tiny_hp()
    configs = build_configs(hp)
    rng = random.Random(5)
    base = [rng.randrange(33, 120) for _ in range(70)]
    changed = base[:50] + [rng.randrange(33, 120) for _ in range(20)]
    for model_arm in (w30.BASE_MODEL, w30.SALIENCE_MODEL):
        model = build_stack_model(configs[model_arm], model_seed = 4)
        a = w29.forward_logits(model, mx.array([base], dtype = mx.int32))
        b = w29.forward_logits(model, mx.array([changed], dtype = mx.int32))
        assert float(mx.max(mx.abs(a[:, :50] - b[:, :50])).item()) == 0.0, model_arm
        assert float(mx.max(mx.abs(a[:, 50:] - b[:, 50:])).item()) > 0.0

# Byte budget

def test_record_byte_accounting_formula():
    rec = Record(0, 'assoc', b'x' * 100, (10, 20, 30))
    assert rec.nbytes() == 8 + 100 + 2 * 3
    assert Record(0, 'prose', b'y' * 40, ()).nbytes() == 8 + 40
    positions = anchor_position_list(99, (10, 20, 30), 6)
    assert len(positions) == 6 and {10, 20, 30} <= set(positions) and positions == tuple(sorted(set(positions)))
    assert anchor_bytes(99, 6, 4) == 2 + 99 + 6 * 4 * 3

def test_budget_enforcement_rejects_overflow_and_charges_anchors():
    buf = ReplayBuffer(cap = 300)
    buf.add(Record(0, 'assoc', b'a' * 100, (5,)))  # 8 + 100 + 2 = 110
    buf.add(Record(0, 'assoc', b'a' * 100, (5,)))  # 220
    assert buf.bytes_used() == 220
    with pytest.raises(ValidationError, match = 'replay budget exceeded'):
        buf.add(Record(0, 'assoc', b'a' * 100, (5,)))  # 330 > 300
    assert buf.bytes_used() == 220  # rejected record not stored

    # an anchor's bytes count against the same cap: a record that fits alone is rejected once its anchor is attached
    anchored = Record(1, 'assoc', b'a' * 60, (5,), anchor = w30.Anchor([0] * 59, 1.0, [[1, 2, 3, 4]] * 6, [[0, 1, 2, 3]] * 6))
    assert anchored.nbytes() == 8 + 60 + 2 + (2 + 59 + 6 * 4 * 3)
    assert 220 + (8 + 60 + 2) <= 300 < 220 + anchored.nbytes()
    with pytest.raises(ValidationError, match = 'replay budget exceeded'):
        buf.add(anchored)

def test_fill_and_trim_respect_uniform_domain_shares_and_global_cap():
    hp = tiny_hp()
    for with_anchor in (False, True):
        buf = ReplayBuffer(BYTE_CAP)
        for d in range(3):
            data = build_domain_data(11, d, hp)
            cands = w30.candidate_records(d, data, random.Random(d), hp)
            buf.trim_to_share(d + 1)
            chosen = w30.fill_domain_share(buf, d, cands, d + 1, hp, with_anchor)
            for rec in chosen:
                rec.anchor = w30.Anchor([0] * (len(rec.seq) - 1), 1.0, [[0] * hp.anchor_topk] * len(anchor_position_list(len(rec.seq) - 1, rec.answers, hp.anchor_positions)),
                                        [[0] * hp.anchor_topk] * len(anchor_position_list(len(rec.seq) - 1, rec.answers, hp.anchor_positions))) if with_anchor else None
                assert rec.nbytes() == planned_bytes(rec.seq, rec.answers, hp, with_anchor)  # planned size == serialized size
                buf.add(rec)
            assert all(buf.bytes_used(k) <= BYTE_CAP // (d + 1) for k in range(d + 1))
            assert buf.bytes_used() <= BYTE_CAP
    # anchors shrink the number of stored records under the same cap
    full = Hyperparams()
    cands = w30.candidate_records(0, build_domain_data(11, 0, full), random.Random(0), full)
    plain = w30.fill_domain_share(ReplayBuffer(BYTE_CAP), 0, cands, 1, full, False)
    anch = w30.fill_domain_share(ReplayBuffer(BYTE_CAP), 0, cands, 1, full, True)
    assert sum(planned_bytes(r.seq, r.answers, full, False) for r in plain) <= BYTE_CAP
    assert sum(planned_bytes(r.seq, r.answers, full, True) for r in anch) <= BYTE_CAP
    assert 0 < len(anch) < len(plain)

def test_run_benchmark_rejects_cap_above_budget(tmp_path):
    with pytest.raises(ValidationError, match = 'exceeds'):
        run_benchmark(mode = 'dev', seeds = (11,), output_path = tmp_path / 'x.json', hp = tiny_hp(replay_cap = BYTE_CAP + 1), arms = (SAL_ARM,))

# Frozen scorer

def test_frozen_scorer_gradient_zeroing_and_no_parameter_motion():
    hp = tiny_hp()
    configs = build_configs(hp)
    model = build_stack_model(configs[w30.SALIENCE_MODEL], model_seed = 4)
    block = model.blocks[-1]
    assert isinstance(block, SalienceKVSWABlock)

    # defensive gradient mask zeroes scorer grads and leaves the rest untouched
    grads = mxu.tree_map(lambda p: mx.ones_like(p), model.trainable_parameters())
    masked = dict(mxu.tree_flatten(zero_frozen_grads(grads)))
    for key, value in masked.items():
        scorer = any(f'.{m}.' in f'.{key}.' for m in w30.SCORER_MODULES)
        assert float(mx.max(mx.abs(value)).item()) == (0.0 if scorer else 1.0), key

    freeze_scorer(model)
    names = [k for k, _ in mxu.tree_flatten(model.trainable_parameters())]
    assert not any(f'.{m}.' in f'.{k}.' for k in names for m in w30.SCORER_MODULES) and any('q_proj' in k for k in names)
    before = {k: mx.array(v) for k, v in mxu.tree_flatten(block.parameters()) if 'sal_' in k}
    assert before

    data = build_domain_data(11, 0, hp)
    model.optimizer = w30.stage_optimizer(model, 4, 5e-3)
    for u in range(4):
        ex = [w30._weighted_example(s, a, 0.05) for s, a in data['assoc'][u % 2]] + [w30._weighted_example(doc, (), 1.0) for doc in data['prose'][u % 2]]
        train_step(model, ex, [], hp, use_anchor = False, frozen = True)
    after = {k: v for k, v in mxu.tree_flatten(block.parameters()) if 'sal_' in k}
    for k, v in before.items(): assert float(mx.max(mx.abs(after[k] - v)).item()) == 0.0, k  # AdamW weight decay cannot move a frozen module
    assert float(mx.max(mx.abs(block.q_proj.weight)).item()) > 0.0

def test_unfrozen_scorer_does_move():
    hp = tiny_hp()
    model = build_stack_model(build_configs(hp)[w30.SALIENCE_MODEL], model_seed = 4)
    block = model.blocks[-1]
    before = mx.array(block.sal_prev.weight)
    data = build_domain_data(11, 0, hp)
    model.optimizer = w30.stage_optimizer(model, 4, 5e-3)
    for u in range(3):
        ex = [w30._weighted_example(s, a, 0.05) for s, a in data['assoc'][u % 2]]
        train_step(model, ex, [], hp, use_anchor = False, frozen = False)
    assert float(mx.max(mx.abs(block.sal_prev.weight - before)).item()) > 0.0

# Anchors

def test_anchors_roundtrip_and_anchored_step_is_finite():
    hp = tiny_hp()
    model = build_stack_model(build_configs(hp)[w30.SALIENCE_MODEL], model_seed = 4)
    data = build_domain_data(11, 0, hp)
    cands = w30.candidate_records(0, data, random.Random(1), hp)[:6]
    attach_anchors(model, cands, hp)
    for rec in cands:
        n_in = len(rec.seq) - 1
        assert rec.anchor is not None and len(rec.anchor.gate_q) == n_in
        assert rec.anchor.nbytes() == anchor_bytes(n_in, len(anchor_position_list(n_in, rec.answers, hp.anchor_positions)), hp.anchor_topk)
        assert rec.nbytes() == planned_bytes(rec.seq, rec.answers, hp, True)
        assert all(0 <= q <= 127 for row in rec.anchor.out_q for q in row) and all(row[0] == 0 for row in rec.anchor.out_q)  # top-1 is the reference

    # teacher = the same model, so right after anchoring the gate term is tiny (only int8 quantization error)
    ex = [w30.weighted(r, hp) for r in cands]
    model.optimizer = w30.stage_optimizer(model, 4, 5e-3)
    loss, _ = train_step(model, ex, list(enumerate(cands)), hp, use_anchor = True, frozen = False)
    assert math.isfinite(loss)

def test_anchor_loss_pulls_gate_toward_teacher():
    hp = tiny_hp(lambda_gate = 5.0, lambda_kl = 0.0)
    model = build_stack_model(build_configs(hp)[w30.SALIENCE_MODEL], model_seed = 4)
    data = build_domain_data(11, 0, hp)
    cands = [r for r in w30.candidate_records(0, data, random.Random(1), hp) if r.kind == 'assoc'][:4]
    attach_anchors(model, cands, hp)

    block = w30.salience_block(model)
    block.sal_cur.weight = block.sal_cur.weight + 2.0 * mx.random.normal(block.sal_cur.weight.shape)  # perturb the scorer away from the teacher (a constant shift is cancelled by LayerNorm)
    mx.eval(block.parameters())

    def gate_error() -> float:
        ids = mx.array([list(r.seq[:-1]) + [0] * (max(len(x.seq) for x in cands) - len(r.seq)) for r in cands], dtype = mx.int32)
        cap: list = []
        w29.forward_logits(model, ids, cap)
        g = w30.block_gate(cap[-1][0], cap[-1][1])
        err = 0.0
        for b, r in enumerate(cands):
            err += sum((float(g[b, t].item()) - q * r.anchor.gate_scale) ** 2 for t, q in enumerate(r.anchor.gate_q))
        return err

    e0 = gate_error()
    model.optimizer = w30.stage_optimizer(model, 40, 5e-3)
    ex = [w30.weighted(r, hp) for r in cands]
    for _ in range(25): train_step(model, ex, list(enumerate(cands)), hp, use_anchor = True, frozen = False)
    assert gate_error() < e0

# Metrics helpers

def test_gate_drift_metrics():
    ref_vec, ref_scores = [1.0, 0.0, 2.0], [0.1 * i for i in range(50)]
    same = w30.gate_drift(ref_vec, ref_vec, ref_scores, ref_scores)
    assert same['weight_cosine'] == pytest.approx(1.0) and same['weight_rel_l2'] == 0.0 and same['gate_rank_drift'] == pytest.approx(0.0) and same['gate_w1_shift'] == 0.0
    flipped = w30.gate_drift(ref_vec, [-1.0, 0.0, -2.0], ref_scores, list(reversed(ref_scores)))
    assert flipped['weight_cosine'] == pytest.approx(-1.0) and flipped['gate_rank_drift'] == pytest.approx(2.0)

# Synthetic rows for statistics / criterion / report

def fake_stage_rows(seed, arms, hp, means = None):
    means = means or {}
    rng = random.Random(seed)
    rows = []
    for k, arm in enumerate(arms):
        m = {'prior_beyond': 0.50, 'cur_beyond': 0.80, 'prior_bpb': 0.45, 'forgetting': 0.20, 'cur_r16': 0.97, 'prior_r16': 0.9, 'bytes': 24_000, **means.get(arm, {})}
        pb = m['prior_beyond'](seed) if callable(m['prior_beyond']) else m['prior_beyond']
        j = lambda: 0.004 * rng.random()  # noqa: E731
        metrics = {
            'prior_r16': m['prior_r16'] + j(), 'prior_r48': pb + j(), 'prior_r80': pb + j(), 'prior_r128': pb + j(), 'prior_beyond': pb + j(),
            'd1_r16': 0.9 + j(), 'd1_beyond': pb + j(), 'cur_r16': m['cur_r16'] + j(), 'cur_r48': m['cur_beyond'], 'cur_r80': m['cur_beyond'], 'cur_r128': m['cur_beyond'],
            'cur_beyond': m['cur_beyond'] + j(), 'forgetting_beyond': m['forgetting'] + j(), 'forgetting_r16': 0.0, 'd1_forgetting_beyond': m['forgetting'],
            'prior_bpb': m['prior_bpb'] + j(), 'd1_bpb': 0.4, 'cur_bpb': 0.4 + j(),
            'prior_bank_hit_beyond': 0.9 if 'salience' in arm else float('nan'), 'cur_bank_hit_beyond': 0.9 if 'salience' in arm else float('nan'),
            'gate_weight_cosine': 0.8 if 'salience' in arm else float('nan'), 'gate_weight_rel_l2': 0.5, 'gate_rank_corr': 0.7, 'gate_rank_drift': 0.3, 'gate_w1_shift': 0.2, 'gate_mean_shift': 0.1,
            'replay_bytes_used': float(m['bytes']) if 'replay' in arm or '25kb' in arm else 0.0, 'replay_records': 80.0, 'replay_unique_records': 80.0, 'replay_answer_facts': 200.0,
            'replay_anchor_bytes': 0.0, 'replay_bytes_peak': float(m['bytes']) if '25kb' in arm else 0.0,
            'train_tokens_per_sec': 4000.0 + 50 * k + rng.random(), 'eval_tokens_per_sec': 1000.0 + rng.random(), 'train_sec': 1.0, 'final_loss': 1.0,
        }
        rows.append({'arm': arm, 'seed': seed, 'model_arm': ARM_SPECS[arm][0], 'policy': ARM_SPECS[arm][1], 'dim': 48, 'block_stack': ['tmt0'] * 4,
                     'param_count': 42000 + k, 'is_salience': 'salience' in arm, 'train_tokens_total': 1000, 'metrics': metrics, 'stages': []})
    return rows

def test_heldout_single_attempt_end_to_end_with_stub_worker(tmp_path, monkeypatch):
    hp = Hyperparams()
    calls = []

    def stub(args):
        seed, _, hyper, arms = args
        calls.append(seed)
        return fake_stage_rows(seed, arms, hyper)

    monkeypatch.setattr(w30, '_run_seed_worker', stub)
    out, lock = tmp_path / 'runs' / 'held.json', tmp_path / 'runs' / 'held.lock'

    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        run_benchmark(mode = 'held_out', seeds = DEV_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert not lock.exists() and not out.exists()
    with pytest.raises(ValidationError, match = 'all arms'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock, arms = ARM_ORDER[:2])
    assert not lock.exists()

    payload = run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == list(HELDOUT_SEEDS) and lock.exists() and out.exists()
    on_disk = json.loads(out.read_text())
    assert on_disk['seeds'] == list(HELDOUT_SEEDS) and on_disk['wave'] == 30 and on_disk['mode'] == 'held_out'
    holm = payload['summary']['paired_holm']['prior_beyond']
    assert len(holm) == len(COMPARISONS) and all(r['df'] == 4 and r['n'] == 5 for r in holm)
    assert set(payload['summary']['paired_holm']) == set(w30.HOLM_METRICS)
    assert payload['summary']['criterion'] is not None

    calls.clear()
    with pytest.raises(ValidationError, match = 'output artifact already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    out.unlink()
    with pytest.raises(ValidationError, match = 'lock already exists'):
        run_benchmark(mode = 'held_out', seeds = HELDOUT_SEEDS, output_path = out, hp = hp, lock_path = lock)
    assert calls == [] and not out.exists()

def summary_for(means, seeds = HELDOUT_SEEDS):
    runs = [row for seed in seeds for row in fake_stage_rows(seed, ARM_ORDER, Hyperparams(), means)]
    return summarize(runs, seeds, ARM_ORDER)

def test_summarize_holm_chance_and_paired_t_structure():
    s = summary_for({}, DEV_SEEDS)
    assert set(s['arms']) == set(ARM_ORDER) and s['param_spread'] > 0
    family = s['paired_holm']['prior_beyond']
    assert [r['comparison'] for r in family] == [f'{a} - {b}' for a, b in COMPARISONS]
    assert all(r['df'] == 2 for r in family)
    adjusted = sorted(family, key = lambda r: r['p_raw'])
    assert all(a['p_holm'] <= b['p_holm'] + 1e-12 for a, b in zip(adjusted, adjusted[1:])) and all(r['p_holm'] >= r['p_raw'] for r in family)
    assert len(s['vs_chance_holm']['prior_beyond']) == 6 and len(s['forgetting_vs_zero_holm']) == 6

def test_summary_survives_nan_metrics_of_dense_arms():
    s = summary_for({}, DEV_SEEDS)
    dense = s['arms'][ARM_ORDER[0]]['metrics']['gate_weight_cosine']
    assert math.isnan(dense['mean'])
    assert s['arms'][SAL_ARM]['metrics']['gate_weight_cosine']['mean'] == pytest.approx(0.8)

NOISY = (0.1, -0.1, 0.1, -0.1, 0.0)  # zero-sum per-seed offsets: equal mean, large variance -> never significant

PASSING = {
    ARM_ORDER[2]: {'prior_beyond': 0.30, 'forgetting': 0.45},
    ARM_ORDER[3]: {'prior_beyond': 0.55, 'cur_beyond': 0.85, 'forgetting': 0.20, 'prior_bpb': 0.45},
    ARM_ORDER[4]: {'prior_beyond': 0.80, 'cur_beyond': 0.80, 'forgetting': 0.05, 'prior_bpb': 0.45},
    ARM_ORDER[5]: {'prior_beyond': 0.75, 'cur_beyond': 0.50, 'forgetting': 0.05, 'prior_bpb': 0.46},
}

def test_criterion_pass_and_each_clause_can_fail():
    result = evaluate_criterion(summary_for(PASSING))
    assert result['forgetting']['confirmed'] is True
    anchor, frozen = result['arms'][ARM_ORDER[4]], result['arms'][ARM_ORDER[5]]
    assert anchor['passes'] and all(anchor['checks'].values()) and result['protects'] is True
    assert frozen['checks']['plasticity_beyond_not_blocked'] is False and frozen['passes'] is False  # 50% vs 85% - 10 pp

    cases = {
        'prior_beyond_above_60': {ARM_ORDER[3]: {'prior_beyond': 0.30, 'cur_beyond': 0.85}, ARM_ORDER[4]: {'prior_beyond': 0.55, 'cur_beyond': 0.80}},
        'plasticity_in_window_at_least_90': {ARM_ORDER[4]: {**PASSING[ARM_ORDER[4]], 'cur_r16': 0.8}},
        'prior_bpb_not_collapsed': {ARM_ORDER[4]: {**PASSING[ARM_ORDER[4]], 'prior_bpb': 0.80}},
        'bytes_within_cap': {ARM_ORDER[4]: {**PASSING[ARM_ORDER[4]], 'bytes': 25_001}},
        'prior_beyond_beats_uniform_holm': {ARM_ORDER[3]: {**PASSING[ARM_ORDER[3]], 'prior_beyond': lambda seed: 0.80 + NOISY[HELDOUT_SEEDS.index(seed)]}},
    }
    for clause, override in cases.items():
        r = evaluate_criterion(summary_for({**PASSING, **override}))
        assert r['arms'][ARM_ORDER[4]]['checks'][clause] is False and r['arms'][ARM_ORDER[4]]['passes'] is False, clause

def test_criterion_requires_all_arms_and_a_real_forgetting_effect():
    runs = [row for seed in DEV_SEEDS for row in fake_stage_rows(seed, ARM_ORDER[:3], Hyperparams())]
    assert summarize(runs, DEV_SEEDS, ARM_ORDER[:3])['criterion'] is None
    weak = evaluate_criterion(summary_for({**PASSING, ARM_ORDER[2]: {'prior_beyond': 0.30, 'forgetting': 0.03}}))
    assert weak['forgetting']['confirmed'] is False

# Report generator consistency

def test_report_generator_matches_summary_and_has_no_holm_ci_column(tmp_path):
    sys.path.insert(0, str(REPO / 'scripts'))
    import w30_salience_kv_cl_report as report

    s = summary_for(PASSING)
    payload = {'summary': s, 'hyperparams': Hyperparams().__dict__, 'seeds': list(HELDOUT_SEEDS), 'wall_sec': 1.0, 'workers': 3,
               'runs': [row for seed in HELDOUT_SEEDS for row in fake_stage_rows(seed, ARM_ORDER, Hyperparams(), PASSING)]}
    text = report.render(payload, True)
    assert 'Holm-Adjusted CI' not in text and 'holm_ci' not in text and '95% Paired CI' in text and 'p_holm' in text and 'Sig' in text
    assert '#### Parameter parity' in text and 'Protection achieved' in text and 'Forgetting confirmed' in text
    prior = s['arms'][ARM_ORDER[4]]['metrics']['prior_beyond']
    assert f"{prior['mean'] * 100:.2f}" in text  # table cell equals the summarized mean
    row = s['paired_holm']['prior_beyond'][3]
    assert f"{row['p_holm']:.5f}" in text or '<0.00001' in text
    assert text.count('Per-seed') == 1
    path = tmp_path / 'a.json'
    path.write_text(json.dumps(payload))
    assert report.render(json.loads(path.read_text()), False).startswith('#### Parameter parity')

def test_run_script_caps_workers():
    sys.path.insert(0, str(REPO / 'scripts'))
    import w30_salience_kv_cl_run as run

    assert run.cap_workers([]) == ['--workers', '3'] and run.cap_workers(['--workers', '2']) == ['--workers', '2']
    with pytest.raises(SystemExit): run.cap_workers(['--workers', '4'])

def test_run_script_rejects_repeated_abbreviated_and_over_cap_workers():
    sys.path.insert(0, str(REPO / 'scripts'))
    import w30_salience_kv_cl_run as run

    assert run.cap_workers(['--workers=2']) == ['--workers', '2'] and run.cap_workers(['--work', '3', '--lr', '0.1']) == ['--lr', '0.1', '--workers', '3']
    for flags in (['--workers', '2', '--workers=5'], ['--workers', '2', '--work=5'], ['--wor=1', '--workers', '1'], ['--w', '2', '--workers', '2'],
                  ['--work=5'], ['--workers=4'], ['--workers=0'], ['--workers=x'], ['--workers']):
        with pytest.raises(SystemExit): run.cap_workers(flags)

def test_report_survives_single_arm_dev_summary():
    sys.path.insert(0, str(REPO / 'scripts'))
    import w30_salience_kv_cl_report as report

    arms = (SAL_ARM,)
    runs = [row for seed in DEV_SEEDS for row in fake_stage_rows(seed, arms, Hyperparams(), {})]
    s = summarize(runs, DEV_SEEDS, arms)
    payload = {'summary': s, 'hyperparams': Hyperparams().__dict__, 'seeds': list(DEV_SEEDS), 'wall_sec': 1.0, 'workers': 1, 'runs': runs}
    text = report.render(payload, True)  # previously IndexError on rows[0] of an empty paired family
    assert text.startswith('#### Parameter parity') and 'Criterion not evaluated' in text and 'paired Student-t' not in text
# Tiny real end-to-end (every arm, both stages of freezing / anchoring / replay)

def test_tiny_real_run_all_six_arms_respects_budget_and_records_everything(tmp_path):
    hp = tiny_hp()
    out = tmp_path / 'dev.json'
    payload = run_benchmark(mode = 'dev', seeds = (11, 22), output_path = out, hp = hp)
    assert json.loads(out.read_text())['wave'] == 30 and len(payload['runs']) == 12
    for row in payload['runs']:
        m = row['metrics']
        assert len(row['stages']) == 4 and all(len(st['domains']) == 4 for st in row['stages'])
        assert 0.0 <= m['prior_r16'] <= 1.0 and m['prior_bpb'] > 0.0 and m['replay_bytes_peak'] <= BYTE_CAP
        policy = row['policy']
        if policy == w30.POLICY_ZERO: assert m['replay_bytes_used'] == 0.0
        else: assert 0.0 < m['replay_bytes_used'] <= BYTE_CAP
        assert (m['replay_anchor_bytes'] > 0.0) == (policy == w30.POLICY_ANCHOR)
        assert row['is_salience'] == ('salience' in row['model_arm'])
        assert (m['prior_bank_hit_beyond'] == m['prior_bank_hit_beyond']) == row['is_salience']  # bank-hit only for salience arms
        if row['is_salience']: assert row['stages'][-1]['gate_drift'] is not None
        if policy == w30.POLICY_FROZEN:
            assert row['stages'][-1]['gate_drift']['weight_cosine'] == pytest.approx(1.0, abs = 1e-6)  # frozen scorer: zero drift
    assert w30.format_summary_table(payload).count('\n') >= 7
