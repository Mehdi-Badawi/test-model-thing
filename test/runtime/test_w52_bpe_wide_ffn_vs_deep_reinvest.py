"""Model and evidence contracts for the frozen Wave 52 protocol."""

from dataclasses import asdict
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from tmt.model import w52_bpe_wide_ffn_vs_deep_reinvest as model
from tmt.runtime import w52_bpe_wide_ffn_vs_deep_reinvest as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
CONTROL_SHA = 'b' * 64
DEV_SHA = 'c' * 64


@pytest.fixture(scope='module')
def parity():
    return bench.parity_report()


@pytest.mark.parametrize('arm', model.ARMS)
def test_causality_and_streaming_boundary(arm, parity):
    entry = parity[arm]
    assert entry['future_influence'] == entry['float64_init'] == entry['float64_noise'] == 0.0
    assert entry['float32_init'] <= 1e-5
    assert entry['float32_noise'] <= 1e-3


@pytest.mark.parametrize('arm', model.ARMS)
@pytest.mark.parametrize('length', [1, 18, 177], ids=['single', 'even', 'episode'])
def test_query_only_training_path_matches_full_sequence(arm, length):
    mx.random.seed(11)
    net = model.TokenModel(arm)
    tokens = mx.random.randint(0, model.VOCAB, (2, length))

    def scored(network, *, last):
        hidden = network.features(tokens, last=last)[:, -1]
        return mx.sum(network.decode(hidden)[:, mx.array(list(bench.VALUES))])

    full, full_grad = nn.value_and_grad(net, lambda m: scored(m, last=False))(net)
    tail, tail_grad = nn.value_and_grad(net, lambda m: scored(m, last=True))(net)
    assert mx.allclose(full, tail, atol=1e-6).item()
    left, right = dict(tree_flatten(full_grad)), dict(tree_flatten(tail_grad))
    assert left.keys() == right.keys()
    assert all(mx.allclose(left[key], right[key], rtol=1e-5, atol=1e-6).item() for key in left)


@pytest.mark.parametrize('arm', model.ARMS)
def test_exact_trainable_counts_and_state_budget(arm):
    net = model.TokenModel(arm)
    total, body = model.REGISTERED_COUNTS[arm]
    assert model.parameter_count(net) == total
    assert model.parameter_count(net, backbone_only=True) == body
    prior, states, bank = net.initial_state()
    assert bench._state_budget(arm) == (bench._array_bytes(bank), bench._array_bytes((prior, states)))
    assert total - body == model.non_backbone_count(arm)


def test_two_width_arms_spend_on_distinct_projections():
    base = model.TokenModel(model.RESHEAD_BASE).blocks[0]
    ffn = model.TokenModel(model.WIDE_FFN).blocks[0]
    gdn = model.TokenModel(model.WIDE_GDN).blocks[0]
    assert ffn.q_proj.weight.shape == base.q_proj.weight.shape
    assert ffn.ffn.weight.shape == (497, model.DIM)
    assert gdn.q_proj.weight.shape == (245, model.DIM)
    assert gdn.ffn.weight.shape == base.ffn.weight.shape
    deep = model.TokenModel(model.DEEP)
    assert len(deep.blocks) == 3
    for block in deep.blocks:
        assert isinstance(block.norm, nn.RMSNorm)
        assert mx.all(block.out_proj.weight == 0).item()
        assert mx.all(block.ffn_out.weight == 0).item()
        assert block.residual_scale() == 1 / math.sqrt(3)
    totals, backbones = zip(*model.REGISTERED_COUNTS.values(), strict=True)
    assert model.gates_from_counts(totals, backbones) == {
        'matched_total_spread': 95 / 30992, 'head_params_saved_reshead': 14224,
    }


def test_heldout_queue_groups_slowest_arms_and_balances_projected_load():
    queue = bench._execution_order(bench.HELDOUT_SEEDS, held_out=True)
    assert queue[:8] == [(seed, model.WIDE_GDN) for seed in bench.HELDOUT_SEEDS]
    assert queue[8:16] == [(seed, model.DEEP) for seed in bench.HELDOUT_SEEDS]
    assert len(set(queue)) == 48
    seconds = dict(zip(model.ARMS, (40, 39, 37, 105, 50, 294), strict=True))
    assert bench.schedule_seconds(seconds) == 4 * sum(seconds.values())


@pytest.mark.parametrize('arm', model.BANK_ARMS)
def test_joint_loss_has_no_teacher_and_updates_soft_writes(arm):
    mx.random.seed(11)
    net = model.TokenModel(arm)
    probes = [bench.episode(random.Random(seed), 80, seed, True)[0] for seed in range(4)]
    recall, answers = mx.array(probes), mx.arange(4)
    prose = mx.array([[256, 365, 28, 114, 477, 321, 705]])
    choices = mx.array(list(bench.VALUES))
    assert list(inspect.signature(model.training_loss).parameters) == ['model', 'recall', 'targets', 'prose', 'choices']
    loss, grads = nn.value_and_grad(net, model.training_loss)(net, recall, answers, prose, choices)
    assert math.isfinite(loss.item())
    for key in ('k', 'k_prev', 'sal_cur', 'sal_prev', 'v'):
        assert mx.any(grads['attention'][key]['weight'] != 0).item()
    anchors = net.attention._anchors
    assert mx.allclose(anchors @ anchors.T, mx.eye(model.SLOTS), atol=1e-7).item()
    assert '_anchors' not in dict(tree_flatten(net.attention.trainable_parameters()))


@pytest.mark.parametrize('arm', (model.PURE_UNTIED, model.SOFT_UNTIED))
def test_untied_starts_as_embedding_copy_with_independent_gradient(arm):
    net = model.TokenModel(arm)
    assert mx.array_equal(net.head.weight, net.embedding.weight).item()
    logits = lambda m: mx.sum(m.decode(mx.ones((1, model.DIM))))
    _, grads = nn.value_and_grad(net, logits)(net)
    assert mx.any(grads['head']['weight']).item()
    assert not mx.any(grads['embedding']['weight']).item()


@pytest.mark.parametrize('arm', model.ARMS[2:])
def test_reshead_gradient_reaches_embedding_and_zero_factor_first(arm):
    net = model.TokenModel(arm)
    hidden = mx.arange(model.DIM)[None, :] / model.DIM
    expected = net.embedding.as_linear(model.rms_norm(hidden))
    assert mx.array_equal(net.decode(hidden), expected).item()
    _, grads = nn.value_and_grad(net, lambda m: mx.sum(m.decode(hidden)))(net)
    assert mx.any(grads['embedding']['weight']).item()
    assert mx.any(grads['res_v']).item()
    assert not mx.any(grads['res_u']).item()


def test_real_bpe_refit_and_train_dev_disjoint():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    bench._check_disjoint(dev, train)
    tokenizer = bench.Tokenizer(bench.fit_bpe(bench._paragraphs(train)))
    assert len(tokenizer.pieces) == 1025
    assert tokenizer.pieces[256] == b''
    assert tokenizer.sha256() == '7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0'
    assert bench.verify_reserved_tokens(tokenizer)
    raw = 'A:W élan P;Z?'.encode()
    assert tokenizer.decode(tokenizer.encode(raw)) == raw


def test_overlap_filter_removes_train_dev_and_cross_document_overlap(monkeypatch):
    train = {'train': ('A repeated training sentence.',)}
    dev = {'dev': ('A repeated dev sentence.',)}
    held = {'one': ('A repeated training sentence. Remove this.', 'Scoring record one.'),
            'two': ('A repeated dev sentence.', 'Scoring record one. Remove this too.', 'Scoring record two.')}
    monkeypatch.setattr(bench, '_read_prose', lambda *args, **kwargs: held)
    assert bench._heldout_prose(FREEZE, train, dev) == (
        {'one': ('Scoring record one.',), 'two': ('Scoring record two.',)}, 3,
    )


def test_probe_delimiters_and_revision_are_in_the_input_only():
    seq, _, _, _, stale = bench.episode(random.Random(11), 128, 0, True)
    assert len(seq) == 177 and seq[-2] == ord('?')
    assert seq[176 - 128] == bench.VALUES[0] and stale in (1, 2, 3)
    bindings = [(key, delim, val) for key, delim, val in zip(seq, seq[1:], seq[2:])
                if key in bench.KEYS and delim in (ord(':'), ord(';')) and val in bench.VALUES]
    assert len(bindings) == 18
    assert all(delim == ord(':') for key, delim, _ in bindings if key == seq[-1])
    assert len({key for key, delim, _ in bindings if delim == ord(';')}) == 12


def counts(hits=32, latest=64):
    return {**{str(lag): bench._count(hits, 128) for lag in bench.LAGS},
            'overwrite_latest': bench._count(latest, 256),
            'overwrite_stale': bench._count(0, 256), 'overwrite_pair': bench._count(latest, 256)}


def journal_row(arm, seed, baseline):
    params, backbone = model.REGISTERED_COUNTS[arm]
    attention, recurrent = bench._state_budget(arm)
    slots = model.SLOTS if arm in model.BANK_ARMS else 0
    return {
        'status': 'complete', 'mode': 'held_out', 'freeze': FREEZE, 'seed': seed, 'arm': arm,
        'params': params, 'backbone_params': backbone, 'counts': counts(), 'untrained': counts(),
        'bank': {'capacity': slots, 'used': slots},
        'reader': {'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
        'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attention, 'recurrent_peak_bytes': recurrent},
        'prose': {'bytes': baseline['bytes'], 'nll_nats': 50.0},
        'baselines': baseline, 'train_seconds': 2.0, 'wall_seconds': 4.0, 'last_loss': 1.0,
    }


@pytest.mark.parametrize('hits, latest', [(0, 1), (128, 255), (80, 63), (63, 253)])
def test_revision_correct_count_polytope_rejects_impossible_counts(hits, latest):
    with pytest.raises(ValidationError, match='revised hits violate lag count bounds'):
        bench._validate_counts(counts(hits, latest), 128)


@pytest.mark.parametrize('hits, latest', [(0, 0), (128, 256), (80, 64), (63, 252)])
def test_revision_correct_count_polytope_accepts_edges(hits, latest):
    bench._validate_counts(counts(hits, latest), 128)


@pytest.fixture
def evidence(monkeypatch, tmp_path):
    train = {'train': ('The training paragraph has enough prose for the tokenizer fixture.',)}
    dev = {'dev': ('A different development paragraph.',)}
    held = {'held-a': ('A held-out scoring sentence.',), 'held-b': ('Another held-out sample.',)}
    # A synthetic merge history keeps tests isolated from held-out text and from repository state.
    merges = [(97, 97), *((token, 97) for token in range(257, 1024))]
    tokenizer = bench.Tokenizer(merges)
    training, scoring = map(bench._paragraphs, (train, held))
    baseline = bench._baseline_prose(training, scoring)
    pin = {'freeze': FREEZE, 'pid': os.getpid(), 'seeds': list(bench.HELDOUT_SEEDS),
           'controls_sha256': CONTROL_SHA, 'dev_sha256': DEV_SHA}
    monkeypatch.setattr(bench, 'OUTPUT', tmp_path / 'result.json')
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'result.rows.jsonl')
    monkeypatch.setattr(bench, 'recover_freeze', lambda: pin)
    monkeypatch.setattr(bench, 'verify_commit', lambda value: None)
    monkeypatch.setattr(bench, '_git', lambda *args: f'Controls LF SHA-256 `{CONTROL_SHA}`\nDev LF SHA-256 `{DEV_SHA}`')
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: merges if records == training else pytest.fail('wrong refit split'))
    monkeypatch.setattr(bench, '_read_prose', lambda split, **kwargs: {'train': train, 'dev': dev, 'held_out': held}[split])
    rows = [journal_row(arm, seed, baseline) for seed in bench.HELDOUT_SEEDS for arm in model.ARMS]
    summary = bench.summarize(rows, bench.HELDOUT_SEEDS, bench.SETTINGS,
                              held_out=True, expected_bytes=baseline['bytes'], freeze=FREEZE)
    payload = bench._build_payload(
        'held_out', FREEZE, 2, bench.HELDOUT_SEEDS, bench.SETTINGS, 100.0,
        rows, summary, baseline, b'', train, held, scoring, 0, CONTROL_SHA, DEV_SHA,
        bench._bpe_info(tokenizer, train, scoring),
    )
    metadata = {key: value for key, value in payload.items() if key not in ('rows', 'summary', 'journal_sha256')}

    def publish():
        raw = b''.join(bench._json(row) for row in [*rows, {'run_metadata': metadata}])
        bench.JOURNAL.write_bytes(raw)
        bench.OUTPUT.write_bytes(bench._json(dict(metadata, rows=rows, summary=summary,
                                                  journal_sha256=hashlib.sha256(raw).hexdigest())))

    publish()
    return rows, metadata, publish


def test_audit_of_consistent_complete_evidence(evidence):
    rows, _ = bench.audit_journal(evidence=True)
    assert len(rows) == 48


def test_independent_audit_rebuilds_canonical_bytes(evidence, capsys):
    audit = runpy.run_path(str(bench.REPO / bench.FREEZE_FILES[2]))
    audit['_audit_exact_payload']()
    assert 'Byte-for-byte reconstruction SHA-256' in capsys.readouterr().out


@pytest.mark.parametrize('field', [
    ('training_prose_sha256',), ('scoring_prose_sha256',), ('scoring_prose_records',),
    ('overlapping_scoring_records_excluded',), ('training_documents', 'train', 'sha256'),
    ('scoring_documents', 'held-a', 'bytes'), ('scoring_documents', 'held-b', 'records'),
    ('bpe', 'vocab'), ('bpe', 'merges'), ('bpe', 'merges_sha256'),
    ('bpe', 'fit_documents'), ('bpe', 'scoring_tokens'), ('bpe', 'scoring_bytes'),
])
def test_audit_pins_each_corpus_and_bpe_field(evidence, field):
    _, metadata, publish = evidence
    node = metadata
    for key in field[:-1]:
        node = node[key]
    node[field[-1]] = None
    publish()
    with pytest.raises(bench.JournalError, match='corpus and tokenizer metadata differ'):
        bench.audit_journal(evidence=True)


@pytest.mark.parametrize('field, value', [
    ('params', True), ('backbone_params', True), ('params', 10**400), ('backbone_params', 10**400),
    ('params', 31088), ('backbone_params', 1335),
])
def test_parameters_are_pinned_before_numeric_operations(evidence, field, value):
    rows, _, publish = evidence
    rows[0][field] = value
    publish()
    with pytest.raises(bench.JournalError, match='parameter counts'):
        bench.audit_journal()


@pytest.mark.parametrize('field', [
    ('train_seconds',), ('wall_seconds',), ('last_loss',), ('stream', 'seconds'), ('prose', 'nll_nats'),
])
@pytest.mark.parametrize('value', [10**308, 10**400, math.ulp(0.0), -math.ulp(0.0), -1.0, True])
def test_journal_bounds_precede_arithmetic(evidence, field, value):
    rows, _, publish = evidence
    node = rows[0] if len(field) == 1 else rows[0][field[0]]
    node[field[-1]] = value
    publish()
    with pytest.raises(bench.JournalError, match='loss or timing|prose totals|streaming counts'):
        bench.audit_journal()


@pytest.mark.parametrize('value', [10**6, 10**6 + 1])
def test_prose_nll_ceiling_even_with_large_byte_budget(value):
    baseline = {'bytes': 100_000, 'unigram_nll_nats': 250_000, 'bigram_nll_nats': 220_000,
                'ubits': 250_000 / math.log(2)}
    row = journal_row(model.PURE_UNTIED, bench.HELDOUT_SEEDS[0], baseline)
    row['prose']['nll_nats'] = value
    with pytest.raises(ValidationError, match='prose totals'):
        bench._validate_row(row, bench.SETTINGS, mode='held_out', freeze=FREEZE, expected_bytes=baseline['bytes'])


@pytest.mark.parametrize('raw', [
    b'{"x":NaN}\n', b'{"x":Infinity}\n', b'{"x":0,"x":1}\n', b'[]\n',
    b'{"x":' + b'[' * 5000 + b'0' + b']' * 5000 + b'}\n',
])
def test_malformed_and_deep_json_become_journal_errors(raw):
    with pytest.raises(bench.JournalError):
        bench.read_journal(raw)


@pytest.mark.parametrize('mask', [0o177, 0o277])
def test_lock_root_and_publish_with_restrictive_umask_unprivileged(mask):
    # Prepare a reachable parent before changing the umask and before dropping privileges.
    with tempfile.TemporaryDirectory(prefix='w52-permissions-') as name:
        parent = Path(name)
        root = parent / 'locked'
        if os.geteuid() == 0:
            os.chown(parent, 65534, 65534)
        subprocess.run([sys.executable, '-c', '''
import os
from pathlib import Path
import stat
import sys
from tmt.runtime import w52_bpe_wide_ffn_vs_deep_reinvest as b

root = Path(sys.argv[1])
if os.geteuid() == 0:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
assert os.geteuid() != 0
os.umask(int(sys.argv[2]))
b.ensure_root(root, create=True)
lock = root / 'once.lock'
b.acquire_lock(lock, 'a' * 40, 'b' * 64, 'c' * 64)
b.write_json_excl(root / 'out.json', {'ok': True})
assert stat.S_IMODE(root.stat().st_mode) == 0o700
assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in root.iterdir())
try:
    b.acquire_lock(lock, 'd' * 40, 'b' * 64, 'c' * 64)
except FileExistsError:
    pass
else:
    raise AssertionError('second lock attempt succeeded')
''', str(root), str(mask)], check=True)


def test_existing_artifact_root_is_never_repaired(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    root.chmod(0o770)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(root, create=True)
    assert root.stat().st_mode & 0o777 == 0o770


def test_independent_df7_tail_matches_registered_function():
    audit = runpy.run_path(str(bench.REPO / bench.FREEZE_FILES[2]))
    for t in (0.0, 0.01, 0.25, 1.0, 1.5, 2.0, 2.365, 4.0, 12.0, 100.0):
        expected = audit['student_t_two_sided_p'](t, 7)
        assert abs(audit['_quadrature_t_tail'](t, 7) - expected) < 1e-13
