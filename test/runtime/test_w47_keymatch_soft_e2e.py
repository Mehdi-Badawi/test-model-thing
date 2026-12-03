"""Protocol and model regression tests for Wave 47."""

from concurrent.futures import Future
from copy import deepcopy
from collections import Counter
import errno
import hashlib
import json
import math
import random
import runpy

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.w47_keymatch_soft_e2e import (
    ARMS, BANK_ARMS, SLOTS, SUPERVISED, ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime import w47_keymatch_soft_e2e as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('sigma', (0.0, 0.5), ids=('init', 'perturbed'))
def test_future_causality_and_streaming_parity(arm, sigma):
    mx.random.seed(11)
    model = ByteModel(arm)
    if sigma:
        params = tree_flatten(model.trainable_parameters())
        assert not any(name.rsplit('.', 1)[-1] in {'states', 'memory', 'readout', 'decaytrace', 'embedids'}
                       for name, _ in params)
        perturbed = [(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]
        model.update(tree_unflatten(perturbed))
    seq, *_ = bench.episode(random.Random(89), 128, 2, True)
    tokens = mx.array(seq)
    expected = model(tokens[None, :])[0]
    for pivot in (1, 31, 32, 63, 128, len(seq) - 1):
        changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % 256])
        actual = model(changed[None, :])[0]
        assert mx.max(mx.abs(actual[:pivot] - expected[:pivot])).item() == 0.0

    state = model.initial_state()
    logits = []
    for token in tokens:
        output, state = model.step(token, state)
        mx.eval(output, state)
        logits.append(output)
    assert mx.max(mx.abs(mx.stack(logits) - expected)).item() < 1e-5


def test_backbone_and_total_parameter_parity():
    models = list(map(ByteModel, ARMS))
    for backbone_only in (False, True):
        counts = [parameter_count(model, backbone_only=backbone_only) for model in models]
        assert enforce_spread(counts) < 0.02
        assert len(set(counts[2:])) == 3
    with pytest.raises(ValidationError, match='spread'):
        enforce_spread([100] * 5 + [103])


def test_keymatch_replaces_live_match_and_uses_low_mass_slot_for_novel_key():
    from tmt.model.w47_keymatch_soft_e2e import KEY_DIM, _keymatch_step

    key = mx.eye(KEY_DIM)[0]
    revised = mx.concatenate([key, key, mx.ones((1,))])
    bank = mx.zeros((SLOTS, 2 * KEY_DIM + 1))
    bank[3] = mx.concatenate([0.8 * key, -0.8 * key, mx.array([0.8])])
    logits, gate, erase = mx.zeros((SLOTS,)), mx.array(0.9), mx.array(0.7)
    matched = _keymatch_step(bank, key, revised, logits, gate, erase)
    assert matched[3, KEY_DIM].item() > 0.6
    assert mx.max(matched[:, -1]).item() <= 1.0

    novel = mx.eye(KEY_DIM)[1]
    content = mx.concatenate([novel, novel, mx.ones((1,))])
    updated = _keymatch_step(bank, novel, content, logits, gate, erase)
    assert updated[0, KEY_DIM + 1].item() > 10 * updated[3, KEY_DIM + 1].item()


@pytest.mark.parametrize('matching', (False, True), ids=('erase', 'keymatch'))
def test_cpu_scan_and_reverse_pass_match_mlx_recurrence(matching):
    from tmt.model.w47_keymatch_soft_e2e import KEY_DIM, _erase_scan, _keymatch_scan, _keymatch_step, _unit, _write_terms

    mx.random.seed(734)
    keys = _unit(mx.random.normal((2, 9, KEY_DIM)))
    keys = mx.concatenate([keys[:, :5], keys[:, :4]], axis=1)
    contents = mx.concatenate([keys, mx.random.normal(keys.shape), mx.ones((2, 9, 1))], axis=-1)
    inputs = (keys, contents, mx.random.normal((2, 9, SLOTS)),
              mx.sigmoid(mx.random.normal((2, 9))), mx.sigmoid(mx.random.normal((2, 9))))

    def reference(*offers):
        state = mx.zeros((2, SLOTS, 2 * KEY_DIM + 1))
        states = []
        for index in range(9):
            key, content, logits, gate, erase = (offer[:, index] for offer in offers)
            if matching:
                state = _keymatch_step(state, key, content, logits, gate, erase)
            else:
                keep, add = _write_terms(content, mx.softmax(logits, axis=-1), gate, erase)
                state = keep * state + add
            states.append(state)
        return mx.stack(states, axis=1) + 0.0 * offers[0].sum()

    scan = _keymatch_scan if matching else _erase_scan
    expected = reference(*inputs)
    actual = scan(*inputs)
    assert mx.allclose(actual, expected, atol=5e-6, rtol=1e-5).item()
    cotangent = mx.random.normal(expected.shape)
    _, actual_vjp = mx.vjp(scan, inputs, (cotangent,))
    _, expected_vjp = mx.vjp(reference, inputs, (cotangent,))
    for actual_grad, expected_grad in zip(actual_vjp, expected_vjp, strict=True):
        assert mx.allclose(actual_grad, expected_grad, atol=2e-5, rtol=4e-5).item()


@pytest.mark.parametrize('arm', ARMS)
def test_supervision_is_restricted_to_registered_arms(arm):
    mx.random.seed(44)
    model = ByteModel(arm)
    recall, supports, address, latest, _ = bench.episode(random.Random(17), 48, 1, True)
    recall, labels, choices = mx.array([recall]), mx.array([1]), mx.array(list(bench.VALUES))
    prose = mx.array([list(b'a short test')])
    e2e = nn.losses.cross_entropy(model(recall)[:, -1, choices], labels, reduction='mean')
    e2e += 2.5 * nn.losses.cross_entropy(model(prose[:, :-1]), prose[:, 1:], reduction='mean')
    if arm in SUPERVISED:
        loss = training_loss(model, recall, labels, prose, choices, mx.array([supports]),
                             mx.array([address]), mx.array([latest]))
        assert loss.item() > e2e.item()
    else:
        assert training_loss(model, recall, labels, prose, choices, None, None, None).item() == e2e.item()


@pytest.mark.parametrize('lag', (12, 16, 20, 40, 48, 56, 72, 80, 88, 120, 128, 136))
@pytest.mark.parametrize('overwrite', (False, True))
def test_episode_overload_and_revision_semantics(lag, overwrite):
    rng = random.Random(lag)
    for answer in range(4):
        tokens, supports, address, latest, stale = bench.episode(rng, lag, answer, overwrite)
        query = tokens[-1]
        assert len(tokens) == 177 and tokens[-2] == bench.QUERY_MARKER and query in bench.KEYS
        assert len(supports) == 18 and len(set(supports)) == 18
        assert len(latest) == 4 and set(latest) <= set(supports)
        bound = {pos for pos in range(2, len(tokens) - 2)
                 if tokens[pos - 2] in bench.KEYS and tokens[pos - 1] in (bench.TARGET_MARKER, bench.DECOY_MARKER)
                 and tokens[pos] in bench.VALUES}
        assert bound == set(supports)
        assert {tokens[pos - 2] for pos in supports} == set(bench.KEYS)
        assert sum(byte in bench.VALUES for byte in tokens) - len(bound) == 12
        assert len(bound) + 12 == 30 > SLOTS
        targets = [pos for pos in supports if tokens[pos - 1] == bench.TARGET_MARKER]
        decoys = [pos for pos in supports if tokens[pos - 1] == bench.DECOY_MARKER]
        assert len(targets) == 6 and len(decoys) == 12
        multiplicity = Counter(tokens[pos - 2] for pos in targets)
        assert sorted(multiplicity.values()) == [1, 1, 2, 2]
        assert set(multiplicity).isdisjoint(tokens[pos - 2] for pos in decoys)
        assert supports[address] == len(tokens) - 1 - lag
        assert tokens[supports[address]] == bench.VALUES[answer]
        earlier = sorted(set(targets) - set(latest))
        assert len(earlier) == 2 and max(earlier) < min(latest)
        for pos in earlier:
            current = next(i for i in latest if tokens[i - 2] == tokens[pos - 2])
            assert tokens[current] != tokens[pos]
        query_stale = [bench.VALUES.index(tokens[pos]) for pos in earlier if tokens[pos - 2] == query]
        assert query_stale == ([stale] if overwrite else []) and (stale >= 0) == overwrite


def test_target_and_decoy_roles_are_symmetric_over_a_to_p():
    draws = 8192
    targets = Counter()
    decoys = Counter()
    for seed in range(draws):
        tokens, supports, _, latest, _ = bench.episode(random.Random(seed), 80, seed % 4, bool(seed % 2))
        targets.update(tokens[pos - 2] for pos in latest)
        decoys.update(tokens[pos - 2] for pos in supports if tokens[pos - 1] == bench.DECOY_MARKER)
    for letter in bench.KEYS:
        assert targets[letter] + decoys[letter] == draws
        assert abs(targets[letter] / draws - 0.25) < 0.02
        assert abs(decoys[letter] / draws - 0.75) < 0.02


def test_eval_balances_answers_and_revisions():
    for _, tokens, labels, stale in bench._evaluation_batches(11, 128):
        assert len(tokens) == 128
        assert all(mx.sum((labels == value) & ((stale >= 0) == revised)).item() == 16
                   for value in range(4) for revised in (False, True))


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(ByteModel(arm), ('One predictable passage. ' * 17,))
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == (SLOTS if arm in BANK_ARMS else 0)


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, ('short',))


def test_real_corpus_is_document_and_paragraph_disjoint():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    bench._check_disjoint(dev, train)
    assert all(records for records in (*train.values(), *dev.values()))
    assert len(bench.PROSE_SOURCES['held_out']) >= 2
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())
    baseline = bench._baseline_prose(bench._paragraphs(train), bench._paragraphs(dev))
    assert 0 < baseline['bigram_nll_nats'] < baseline['unigram_nll_nats']
    assert baseline['bytes'] == sum(len(p.encode()) for p in bench._paragraphs(dev))


@pytest.mark.parametrize('records, message', [
    ({'docs/a.md': ('Unrelated content.',)}, 'source document'),
    ({'docs/b.md': ('Identical first. Different second.',)}, 'paragraph or sentence'),
    ({'docs/b.md': ('Prefix. IDENTICAL FIRST. Unique second.',)}, 'paragraph or sentence'),
    ({'docs/b.md': ('Opening with identical first. original second. and a suffix.',)}, 'paragraph or sentence'),
])
def test_disjointness_rejects_document_and_byte_collisions(records, message):
    with pytest.raises(ValidationError, match=message):
        bench._check_disjoint(records, {'docs/a.md': ('Identical first. Original second.',)})


def test_heldout_prose_guard_precedes_git(monkeypatch):
    monkeypatch.setattr(bench, 'recover_freeze', lambda: {'freeze': FREEZE, 'pid': bench.os.getpid() + 1})
    monkeypatch.setattr(bench, '_git', lambda *args: pytest.fail('read before lock'))
    with pytest.raises(ValidationError, match='requires the acquired'):
        bench._read_prose('held_out', freeze=FREEZE)


@pytest.mark.parametrize('defect, message', [
    (None, None), ('format', 'full SHA'), ('parent', 'direct child'),
    ('extra', 'five registered additions'), ('dirty', 'checkout must be clean'),
])
def test_verify_freeze(monkeypatch, defect, message):
    answers = {
        'rev-list': f'{FREEZE} {bench.BASE}',
        'diff': '\n'.join(f'A\t{path}' for path in bench.FREEZE_FILES),
        'status': '',
    }
    if defect == 'parent':
        answers['rev-list'] += ' unexpected-parent'
    if defect == 'extra':
        answers['diff'] += '\nM\tREADME.md'
    if defect == 'dirty':
        answers['status'] = '?? unregistered'
    monkeypatch.setattr(bench, '_git', lambda command, *args: answers[command])
    if message is None:
        bench.verify_freeze(FREEZE)
    else:
        with pytest.raises(ValidationError, match=message):
            bench.verify_freeze('a' if defect == 'format' else FREEZE)


def test_git_discovery_uses_path(monkeypatch):
    monkeypatch.setattr(bench.shutil, 'which', lambda name: None)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        bench._git('status')


@pytest.mark.parametrize('bad', ('/raw/../test', '/a//b', 'relative', '/bad\ud800', '/' + 'é' * 2100))
def test_raw_path_validation_before_path_construction(monkeypatch, bad):
    if bad == '/raw/../test' or bad == '/a//b' or bad == 'relative':
        with pytest.raises(ValidationError):
            bench._raw_path(bad)
        return
    monkeypatch.setattr(bench, 'Path', lambda *args: pytest.fail('constructed a Path from invalid raw input'))
    with pytest.raises(ValidationError):
        bench._raw_path(bad)


def test_artifact_root_security(monkeypatch, tmp_path):
    root = tmp_path / 'artifact'
    root.mkdir()
    root.chmod(0o755)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(root)
    tmp_path.chmod(0o775)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.ensure_root(tmp_path, create=True)
    tmp_path.chmod(0o700)
    monkeypatch.setattr(bench.os, 'geteuid', lambda: tmp_path.stat().st_uid + 1)
    with pytest.raises(ValidationError, match='effective user'):
        bench.ensure_root(tmp_path)


def test_journal_checks_root_at_publication(monkeypatch, tmp_path):
    tmp_path.chmod(0o770)
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'held_out.rows.jsonl')
    with pytest.raises(ValidationError, match='mode 0700'):
        bench._open_journal()
    assert not bench.JOURNAL.exists()


def test_exclusive_stage_keeps_existing_file(tmp_path):
    stage, output = tmp_path / '.stage', tmp_path / 'published.json'
    stage.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        bench.publish(output, stage, b'new')
    assert stage.read_bytes() == b'existing' and not output.exists()


def test_preflight_rejects_symlink_components(tmp_path):
    target = tmp_path / 'real'
    target.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValidationError, match='symlink'):
        bench.preflight_output(str(alias / 'out.json'))


@pytest.mark.parametrize('directory', (False, True))
def test_fsync_eio_propagates(monkeypatch, tmp_path, directory):
    stage, output = tmp_path / '.stage', tmp_path / 'published.json'
    original_fsync = bench.os.fsync

    def fail_sync(fd):
        if bench.stat.S_ISDIR(bench.os.fstat(fd).st_mode) == directory:
            raise OSError(errno.EIO, 'injected sync failure')
        original_fsync(fd)

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.publish(output, stage, b'new')
    assert error.value.errno == errno.EIO
    assert not stage.exists() and output.exists() == directory


def test_lock_sync_failure_propagates_and_consumes_lock(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w47.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w47.lock'
    original_fsync = bench.os.fsync
    synced = []

    def record_sync(fd):
        synced.append(bench.stat.S_ISDIR(bench.os.fstat(fd).st_mode))
        original_fsync(fd)

    monkeypatch.setattr(bench.os, 'fsync', record_sync)
    bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.stat.S_IMODE(lock.stat().st_mode) == 0o600
    assert synced == [False, True]


def test_lock_refuses_a_symlink(tmp_path):
    target = tmp_path / 'outside'
    lock = tmp_path / 'held_out_w47.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def _mock_counts(right):
    width = bench.SETTINGS.per_lag
    counts = {str(lag): bench._count(right, width) for lag in bench.LAGS}
    counts.update({name: bench._count(hit, 2 * width) for name, hit in
                   zip(bench.OVERWRITE_METRICS, (2 * right, width // 2, max(width, 2 * right)), strict=True)})
    return counts


def test_untrained_rejects_a_single_bad_lag(monkeypatch):
    counts = _mock_counts(32)
    counts['128'] = bench._count(58, 128)
    monkeypatch.setattr(bench, '_recall', lambda *args: counts)
    with pytest.raises(ValidationError, match='45%'):
        bench._control(None, 22, ARMS[0], 128)
    with pytest.raises(ValidationError, match='untrained control'):
        bench._validate_counts(counts, 128, control=True)


def _controls():
    rows = [{'mode': mode, 'seed': seed, 'arm': arm, 'untrained': _mock_counts(32)}
            for mode, seeds in (('dev', bench.DEV_SEEDS), ('held_out', bench.HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    return {'rows': rows, 'max_rate': 0.25}


@pytest.mark.parametrize('defect', ('missing', 'duplicate', 'threshold'))
def test_control_evidence_requires_every_cell(defect):
    payload = _controls()
    if defect == 'missing':
        payload['rows'].pop()
    elif defect == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    else:
        payload['rows'][-1]['untrained']['16'] = bench._count(58, 128)
    with pytest.raises(ValidationError, match='78|duplicate|untrained'):
        bench._control_cells(payload)


def test_dev_gates_use_mean_and_require_strict_bigram_gain():
    rows = [{'arm': arm, 'seed': 11, 'counts': _mock_counts(32), 'wall_seconds': 75} for arm in ARMS]
    rows[0]['counts'] = _mock_counts(100)
    for lag, hits in zip(bench.GATE_LAGS, (76, 83, 91), strict=True):
        rows[2]['counts'][str(lag)] = bench._count(hits, 128)
    base = {'bytes': 1, 'unigram_nll_nats': 5 * math.log(2), 'bigram_nll_nats': 4 * math.log(2)}
    summary = {'arms': {arm: {'prose_bpb': 3.99} for arm in ARMS}}
    gates = bench.dev_gates(rows, summary, base)
    assert gates['trained_recall_pass'] and gates['prose_pass'] and gates['budget_pass']
    summary['arms'][ARMS[-1]]['prose_bpb'] = 4.0
    assert not bench.dev_gates(rows, summary, base)['prose_pass']
    rows[2]['counts'] = _mock_counts(32)
    assert not bench.dev_gates(rows, summary, base)['trained_recall_pass']
    rows[0]['seed'] = 22
    with pytest.raises(ValidationError, match='seed 11'):
        bench.dev_gates(rows, summary, base)


def _pin_mock_corpus(monkeypatch, train, scoring):
    monkeypatch.setattr(bench, 'HELDOUT_CORPUS_METADATA', {
        'training_prose_sha256': hashlib.sha256(bench._corpus_bytes(bench._paragraphs(train))).hexdigest(),
        'scoring_prose_sha256': hashlib.sha256(bench._corpus_bytes(bench._paragraphs(scoring))).hexdigest(),
        'scoring_prose_records': len(bench._paragraphs(scoring)),
        'overlapping_scoring_records_excluded': 0,
    })
    monkeypatch.setattr(bench, 'HELDOUT_MANIFEST_DIGESTS', {
        field: hashlib.sha256(bench._json(bench._corpus_manifest(documents))).hexdigest()
        for field, documents in (('training_documents', train), ('scoring_documents', scoring))
    })


@pytest.mark.parametrize('field,path,value', [
    ('wall_seconds', (), 'GARBAGE'),
    ('wall_seconds', (), True),
    ('wall_seconds', (), 1),
    ('wall_seconds', (), 0.0),
    ('wall_seconds', (), -1.0),
    ('scoring_prose_records', (), -5),
    ('scoring_prose_records', (), 2),
    ('scoring_prose_records', (), True),
    ('training_prose_sha256', (), 'GARBAGE'),
    ('training_prose_sha256', (), '0' * 64),
    ('scoring_prose_sha256', (), '0' * 64),
    ('training_documents', (), {}),
    ('training_documents', ('train.md', 'records'), 1.0),
    ('training_documents', ('train.md', 'records'), -5),
    ('training_documents', ('train.md', 'bytes'), 12),
    ('scoring_documents', ('score.md', 'records'), 2),
    ('scoring_documents', ('score.md', 'sha256'), '0' * 64),
    ('overlapping_scoring_records_excluded', (), 1),
])
def test_audit_rejects_forged_corpus_metadata(monkeypatch, forbid_call, field, path, value):
    train = {'train.md': ('synthetic training record',)}
    scoring = {'score.md': ('synthetic scoring record',)}
    _pin_mock_corpus(monkeypatch, train, scoring)
    pin = {'freeze': FREEZE, 'controls_sha256': 'b' * 64, 'dev_sha256': 'c' * 64}
    payload = bench._build_payload('held_out', FREEZE, 3, bench.HELDOUT_SEEDS, bench.SETTINGS,
                                   1.0, [], {}, {}, b'{}\n', train, scoring, bench._paragraphs(scoring),
                                   0, pin['controls_sha256'], pin['dev_sha256'])
    metadata = {name: item for name, item in payload.items() if name not in ('rows', 'summary', 'journal_sha256')}
    bench._validate_corpus_metadata(metadata)
    if path:
        doc, key = path
        metadata[field][doc][key] = value
    else:
        metadata[field] = value
    raw = b'{}\n' + bench._json({'run_metadata': metadata})
    monkeypatch.setattr(bench, 'recover_freeze', lambda: pin)
    monkeypatch.setattr(bench, '_read_journal_file', lambda: raw)
    monkeypatch.setattr(bench, '_validate_baseline', forbid_call)
    with pytest.raises(bench.JournalError, match=field):
        bench.audit_journal()


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path):
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w47.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}
    _pin_mock_corpus(monkeypatch, documents['train'], documents['held_out'])

    def read_prose(split, *, freeze=None):
        if split == 'held_out':
            assert bench.recover_freeze()['freeze'] == freeze == FREEZE
        else:
            assert not bench.LOCK.exists()
        return documents[split]

    def mock_cell(job):
        seed, arm, settings, _, corpus, control = job
        model = ByteModel(arm)
        attn, recurrent = bench._state_budget(arm)
        capacity = SLOTS if arm in BANK_ARMS else 0
        size = sum(len(record.encode()) for record in corpus)
        return {'seed': seed, 'arm': arm, 'params': parameter_count(model),
                'backbone_params': parameter_count(model, backbone_only=True),
                'counts': _mock_counts(86 if seed == 11 else 64 + seed % 7), 'untrained': control,
                'prose': {'nll_nats': 2.0 * size, 'bytes': size},
                'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn,
                           'recurrent_peak_bytes': recurrent},
                'bank': {'capacity': capacity, 'used': capacity}, 'reader': {'kind': bench.READER_KINDS[arm]},
                'last_loss': 1.0, 'train_seconds': 70.0, 'wall_seconds': 75.0}

    class InlinePool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, job):
            future = Future()
            future.set_result(function(job))
            return future

    monkeypatch.setattr(bench, '_read_prose', read_prose)
    monkeypatch.setattr(bench, '_verify_heldout_baseline', lambda baseline: None)
    monkeypatch.setattr(bench, '_run_arm', mock_cell)
    monkeypatch.setattr(bench, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(bench, 'verify_freeze', lambda freeze: None)
    monkeypatch.setattr(bench.os, 'nice', lambda delta: 10)
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 3, str(dev), controls=str(controls))
    assert result['dev_gates']['trained_recall_pass'] and result['dev_gates']['prose_pass']
    dev_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    monkeypatch.setattr(bench, '_git', lambda *args: f'Controls LF SHA-256 `{control_sha}`\nDev LF SHA-256 `{dev_sha}`')
    kwargs = dict(controls=str(controls), dev_artifact=str(dev), lock=str(bench.LOCK), freeze=FREEZE)
    root.mkdir(mode=0o770)
    root.chmod(0o770)
    with pytest.raises(ValidationError, match='mode 0700'):
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    assert not bench.LOCK.exists()
    root.chmod(0o700)
    with pytest.raises(ValidationError, match='freeze pins'):
        bench.run('held_out', 3, str(bench.OUTPUT), **{**kwargs, 'dev_artifact': str(controls)})
    assert not bench.LOCK.exists()
    too_slow = json.loads(bench._json(result))
    for row in too_slow['rows']:
        row['wall_seconds'] *= 2
    too_slow['dev_gates'] = bench.dev_gates(too_slow['rows'], too_slow['summary'], too_slow['baselines'])
    assert too_slow['dev_gates']['trained_recall_pass'] and too_slow['dev_gates']['prose_pass']
    assert not too_slow['dev_gates']['budget_pass']
    cells = bench._control_cells(_controls())
    with pytest.raises(ValidationError, match='runtime budget'):
        bench._verify_dev_evidence(too_slow, cells, control_sha, bench.SETTINGS)
    assert not bench.LOCK.exists()

    result = bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 60 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 40
    assert len(result['summary']['families']['prose']) == 5
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w47_keymatch_soft_e2e.py'))
    assert bench._json(launcher['independent_summary'](ordered)) == bench._json(published['summary'])
    audit = launcher['_audit_exact_payload']
    monkeypatch.setitem(audit.__globals__, 'JOURNAL', bench.JOURNAL)
    monkeypatch.setitem(audit.__globals__, 'OUTPUT', bench.OUTPUT)
    audit()
    changed_output = deepcopy(published)
    changed_output['summary']['arms'][ARMS[0]]['prose_bpb'] += 1
    bench.OUTPUT.write_bytes(bench._json(changed_output))
    with pytest.raises(ValidationError, match='payload differs'):
        bench.audit_journal(evidence=True)
    bench.OUTPUT.write_bytes(bench._json(published))
    with pytest.raises(FileExistsError):
        bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    with pytest.raises(FileExistsError):
        bench.acquire_lock(bench.LOCK, FREEZE, control_sha, dev_sha)
    forged = deepcopy(journal)
    forged[0]['freeze'] = 'b' * 40
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(ValidationError, match='freeze'):
        bench.audit_journal()
    forged = deepcopy(journal)
    forged[0]['stream']['attention_peak_bytes'] += 1
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(ValidationError, match='state byte counts'):
        bench.audit_journal()
    for offset in (0.0, 1, 10**100):
        forged = deepcopy(journal)
        for field in ('params', 'backbone_params'):
            forged[0][field] += offset
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
        with pytest.raises(bench.JournalError, match='invalid journal parameter counts'):
            bench.audit_journal()
    forged = deepcopy(journal)
    for row in forged:
        row.update(params=15213, backbone_params=2572)
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
    with pytest.raises(bench.JournalError, match='invalid journal parameter counts'):
        bench.audit_journal()
    for nll in (1e300, bench.MAX_PROSE_NLL_NATS):
        forged = deepcopy(journal)
        forged[0]['prose']['nll_nats'] = nll
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
        with pytest.raises(bench.JournalError, match='invalid journal prose totals'):
            bench.audit_journal()
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal[:-1], metadata]))
    with pytest.raises(ValidationError, match='missing or duplicating'):
        bench.audit_journal()


@pytest.mark.parametrize('raw', (b'{"x": 1, "x": 2}\n', b'{"x":NaN}\n', b'{}', b'\xff\n', b'[]\n'))
def test_malformed_journal_is_rejected(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('reader,message', [
    ('read_journal', 'valid finite JSON lines'),
    ('recover_freeze', 'cannot read the execution lock'),
    ('_read_artifact', 'invalid evidence artifact'),
])
def test_deep_json_raises_journal_error(monkeypatch, tmp_path, reader, message):
    depth = 200_000
    raw = b'{"nested":' + b'[' * depth + b'0' + b']' * depth + b'}\n'
    lock = tmp_path / 'held' / 'held_out_w47.lock'
    lock.parent.mkdir(mode=0o700)
    lock.write_bytes(raw)
    artifact = tmp_path / 'artifact.json'
    artifact.write_bytes(raw)
    monkeypatch.setattr(bench, 'ROOT', lock.parent)
    monkeypatch.setattr(bench, 'LOCK', lock)

    with pytest.raises(bench.JournalError, match=message):
        if reader == 'read_journal':
            bench.read_journal(raw)
        elif reader == 'recover_freeze':
            bench.recover_freeze()
        else:
            bench._read_artifact(str(artifact))


def test_inplace_replaces_matching_admitted_key_and_retains_unrelated_keys():
    from tmt.model.w47_keymatch_soft_e2e import KEY_DIM, _inplace_admit, _inplace_sequence

    # Eight unrelated existing keys, then a higher-ranked A revision.
    # A is the highest-ranked original, so append would preserve stale A.
    keys = [*[list(row) for row in mx.eye(KEY_DIM).tolist()[:8]], [1.0] + [0.0] * 9,
            [0.0] * 9 + [1.0], [0.0] * 10]
    k = mx.array([keys])
    v = mx.broadcast_to(mx.arange(len(keys))[None, :, None], k.shape)
    ranks = mx.array([[8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 0.0, 0.0]])
    _, values, _, positions = _inplace_sequence(k, v, ranks)
    assert positions[0, 8].tolist() == list(range(8))
    assert positions[0, 9].tolist() == list(range(1, 9))
    assert positions[0, 10].tolist() == list(range(1, 9))
    assert values[0, 9, -1, 0].item() == 8
    assert _inplace_admit(list(range(8)), 8, keys, ranks[0].tolist(), range(len(keys))) == [8, *range(1, 8)]


@pytest.mark.parametrize('arm', bench.SOFT_ARMS)
def test_soft_loss_backpropagates_into_write_and_address_projections_without_teachers(arm):
    mx.random.seed(11)
    model = ByteModel(arm)
    recall, *_ = bench.episode(random.Random(21), 128, 2, True)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([2]), mx.array([list(b'a short byte stream')]),
        mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    for field in ('q', 'k', 'k_prev', 'v', 'sal_cur', 'sal_prev'):
        gradient = gradients['attention'][field]['weight']
        assert mx.all(mx.isfinite(gradient)).item()
        assert mx.max(mx.abs(gradient)).item() > 0
    assert abs(gradients['attention']['log_temperature'].item()) > 0
    if arm in (bench.ERASE, bench.KEYMATCH):
        assert abs(gradients['attention']['erase_offset'].item()) > 0


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w47.lock')
    bench.acquire_lock(bench.LOCK, FREEZE, 'a' * 64, 'b' * 64)
    assert bench.recover_freeze()['freeze'] == FREEZE
    pin = bench.recover_freeze()
    pin[field] = 'A' * width
    bench.LOCK.write_bytes(bench._json(pin))
    with pytest.raises(bench.JournalError, match='invalid execution lock'):
        bench.recover_freeze()


@pytest.mark.parametrize('freeze,controls,dev', [('A' * 40, 'a' * 64, 'b' * 64),
                                                  (FREEZE, 'A' * 64, 'b' * 64),
                                                  (FREEZE, 'a' * 64, 'B' * 64)])
def test_build_payload_rejects_noncanonical_hashes(freeze, controls, dev):
    with pytest.raises(ValidationError, match='payload (freeze|SHA-256)'):
        bench._build_payload('held_out', freeze, 3, bench.HELDOUT_SEEDS, bench.SETTINGS,
                             1.0, [], {}, {}, b'{}\n', {}, {}, (), 0, controls, dev)


def test_unreadable_journal_raises_journal_error(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, 'JOURNAL', tmp_path / 'missing.jsonl')
    with pytest.raises(bench.JournalError, match='cannot read the held-out journal'):
        bench._read_journal_file()


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf'), 20])
def test_prose_baseline_rejects_invalid_unigram_bit_total(bad):
    with pytest.raises(ValidationError, match='prose baselines'):
        bench._validate_baseline({'bytes': 7, 'unigram_nll_nats': 12, 'bigram_nll_nats': 11, 'ubits': bad})

def test_stabilized_anchors_are_fixed_orthonormal_and_temperature_is_learned():
    attention = ByteModel(bench.ORTHO).attention
    anchors = attention._anchors
    assert anchors.shape == (SLOTS, 10)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(SLOTS))).item() < 1e-6
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)


@pytest.mark.parametrize('teacher', ('supports', 'address_targets', 'latest'))
def test_stabilized_arm_refuses_teacher_inputs(teacher):
    with pytest.raises(ValidationError, match='label-free arm received a teacher'):
        training_loss(ByteModel(bench.ORTHO), None, None, None, None, **{teacher: mx.array([0])})
