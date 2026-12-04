"""Protocol and model regression tests for Wave 50."""

from concurrent.futures import Future
from copy import deepcopy
from collections import Counter
import errno
import hashlib
import json
import math
import random
import runpy
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model.w50_allcolon_convergence_slots import (
    ARMS, CAPACITY, SLOTS, SUPERVISED, ByteModel, enforce_spread, parameter_count, training_loss,
)
from tmt.runtime import w50_allcolon_convergence_slots as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40


@pytest.mark.parametrize('seed', bench.DEV_SEEDS)
@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('sigma', (0.0, 0.5), ids=('init', 'perturbed'))
def test_future_causality_and_streaming_parity(arm, sigma, seed):
    mx.random.seed(seed)
    model = ByteModel(arm)
    if sigma:
        params = tree_flatten(model.trainable_parameters())
        perturbed = [(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]
        model.update(tree_unflatten(perturbed))
    seq, *_ = bench.episode(random.Random(seed), 128, 2, True)
    tokens = mx.array(seq)
    expected = model(tokens[None, :])[0]
    assert expected.dtype == mx.float32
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
    actual = mx.stack(logits)
    assert actual.dtype == mx.float32
    error = mx.max(mx.abs(actual - expected)).item()
    if sigma == 0:
        assert error < 1e-5
    else:
        scale = max(mx.max(mx.abs(actual)).item(), mx.max(mx.abs(expected)).item())
        assert error <= 1e-5 + 2e-6 * scale


def test_backbone_and_total_parameter_parity():
    models = list(map(ByteModel, ARMS))
    backbone = [parameter_count(model, backbone_only=True) for model in models]
    totals = [parameter_count(model) for model in models]
    assert backbone == [2572, 2545, 2594, 2595, 2595, 2594]
    assert totals == [15213, 15186, 15235, 15236, 15236, 15235]
    assert tuple(bench._model_counts(arm) for arm in ARMS) == tuple(zip(totals, backbone, strict=True))
    assert 'score_scale' in ByteModel(bench.GLOBAL).attention.trainable_parameters()
    assert enforce_spread(backbone) <= 0.02
    assert enforce_spread(totals) <= 0.02
    with pytest.raises(ValidationError, match='spread'):
        enforce_spread([100] * 5 + [103])


@pytest.mark.parametrize('arm', ARMS)
def test_supervision_is_restricted_to_registered_arms(arm):
    mx.random.seed(44)
    model = ByteModel(arm)
    recall, supports, address, latest, _ = bench.episode(random.Random(17), 48, 1, True)
    recall, labels, choices = mx.array([recall]), mx.array([1]), mx.array(list(bench.VALUES))
    prose = mx.array([list(b'a short test')])
    e2e = 3.0 * nn.losses.cross_entropy(model(recall)[:, -1, choices], labels, reduction='mean')
    e2e += 2.5 * nn.losses.cross_entropy(model(prose[:, :-1]), prose[:, 1:], reduction='mean')
    if arm in SUPERVISED:
        loss = training_loss(model, recall, labels, prose, choices, mx.array([supports]),
                             mx.array([address]), mx.array([latest]))
        assert loss.item() > e2e.item()
    else:
        if arm in bench.SOFT_ARMS:
            _, (_, _, _, score, route) = model(recall, projections=True)
            rates = model.attention.soft_rates(route, score).tolist()[0]
            imbalance = sum((sum(slot) / len(slot) - 1 / len(rates[0])) ** 2 for slot in zip(*rates, strict=True))
            e2e += 0.05 * imbalance
        assert training_loss(model, recall, labels, prose, choices, None, None, None).item() == e2e.item()


@pytest.mark.parametrize('lag', (12, 16, 20, 40, 48, 56, 72, 80, 88, 120, 128, 136))
@pytest.mark.parametrize('overwrite', (False, True))
def test_episode_overload_and_revision_semantics(lag, overwrite):
    rng = random.Random(lag)
    for answer in range(4):
        tokens, supports, address, latest, stale = bench.episode(rng, lag, answer, overwrite)
        query = tokens[-1]
        assert len(tokens) == 177 and tokens[-2] == bench.QUERY_MARKER and query in bench.KEYS
        assert len(supports) == len(set(supports)) == 12
        assert len(latest) == len(set(latest)) == 8 and set(latest) <= set(supports)
        assert tokens.count(bench.BINDING_MARKER) == 12 and ord(';') not in tokens
        bound = {pos for pos in range(2, len(tokens) - 2)
                 if tokens[pos - 2] in bench.KEYS and tokens[pos - 1] == bench.BINDING_MARKER
                 and tokens[pos] in bench.VALUES}
        assert bound == set(supports)
        assert {tokens[pos - 2] for pos in latest} == set(bench.KEYS)
        assert sum(byte in bench.VALUES for byte in tokens) == 24
        multiplicity = Counter(tokens[pos - 2] for pos in supports)
        assert sorted(multiplicity.values()) == [1] * 4 + [2] * 4
        assert supports[address] == len(tokens) - 1 - lag
        assert tokens[supports[address] - 2] == query
        assert tokens[supports[address]] == bench.VALUES[answer]
        earlier = set(supports) - set(latest)
        for pos in earlier:
            current = next(i for i in latest if tokens[i - 2] == tokens[pos - 2])
            assert pos < current and tokens[current] != tokens[pos]
        query_stale = [bench.VALUES.index(tokens[pos]) for pos in earlier if tokens[pos - 2] == query]
        assert query_stale == ([stale] if overwrite else []) and (stale >= 0) == overwrite


def test_eval_balances_keys_answers_and_revisions_jointly():
    expected = {(key, value, revised): 2 for key in bench.KEYS
                for value in range(4) for revised in (False, True)}
    for _, tokens, labels, stale in bench._evaluation_batches(11, 128):
        actual = Counter((key, label, old >= 0)
                         for key, label, old in zip(tokens[:, -1].tolist(), labels.tolist(), stale.tolist(), strict=True))
        assert actual == expected


@pytest.mark.parametrize('revised', (False, True))
def test_label_free_generation_returns_identical_tokens_without_teachers(revised):
    arguments = 48, 2, revised
    expected, *_ = bench.episode(random.Random(33), *arguments)
    tokens = bench.episode(random.Random(33), *arguments, tokens_only=True)
    assert tokens == expected


@pytest.mark.parametrize('arm', ARMS)
def test_zero_initial_carry_buffers_stay_frozen_across_training(arm):
    mx.random.seed(31)
    model = ByteModel(arm)
    optimizer = optim.Adam(learning_rate=0.003)
    episode, supports, address, latest, _ = bench.episode(random.Random(19), 48, 2, True)
    inputs = (mx.array([episode]), mx.array([2]), mx.array([list(b'a short prose test')]),
              mx.array(list(bench.VALUES)))
    if arm in SUPERVISED:
        inputs += tuple(map(mx.array, ([supports], [address], [latest])))
    head_before = model.head.weight
    loss_and_grad = nn.value_and_grad(model, training_loss)
    for _ in range(3):
        loss, grads = loss_and_grad(model, *inputs)
        gradient_names = dict(tree_flatten(grads))
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        for index, block in enumerate(model.blocks):
            for field in block.fields():
                assert f'blocks.{index}.{field}' not in gradient_names
                assert mx.all(getattr(block, field) == 0).item()
        assert all(mx.all(carry == 0).item() for carry in model.initial_state()[1])
    assert mx.any(head_before != model.head.weight).item()


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(ByteModel(arm), ('One predictable passage. ' * 17,))
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == CAPACITY[arm]
    assert stream['attention_peak_bytes'] == dict(zip(ARMS, (0, 20580, 888, 768, 1536, 888), strict=True))[arm]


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
    lock = tmp_path / 'held_out_w50.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w50.lock'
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
    lock = tmp_path / 'held_out_w50.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def _mock_counts(right):
    width = bench.SETTINGS.per_lag
    counts = {str(lag): bench._count(right, width) for lag in bench.LAGS}
    for name, hit in zip(bench.OVERWRITE_METRICS, (right // 2, min(16, 64 - right // 2), max(32, right // 2)),
                         strict=True):
        counts.update({f'{lag}/{name}': bench._count(hit, width // 2) for lag in bench.LAGS})
        counts[name] = bench._count(len(bench.LAGS) * hit, len(bench.LAGS) * width // 2)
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
    rows = [{'mode': 'dev', 'seed': seed, 'arm': arm, 'untrained': _mock_counts(32)}
            for seed in bench.DEV_SEEDS for arm in ARMS]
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
    with pytest.raises(ValidationError, match='18|duplicate|untrained'):
        bench._control_cells(payload)


def test_dev_gates_use_mean_and_require_strict_bigram_gain():
    hits = {bench.INPLACE: 64, bench.ORTHO8: 104, bench.ORTHO16: 90}
    rows = [{'arm': arm, 'seed': 11, 'counts': _mock_counts(hits.get(arm, 32)), 'wall_seconds': 70}
            for arm in ARMS]
    base = {'bytes': 1, 'unigram_nll_nats': 5 * math.log(2), 'bigram_nll_nats': 4 * math.log(2)}
    summary = {'arms': {arm: {'prose_bpb': 3.99} for arm in ARMS}}
    gates = bench.dev_gates(rows, summary, base)
    assert gates['trained_recall_pass'] and gates['prose_pass'] and gates['budget_pass']
    rows[-1]['counts'] = _mock_counts(63)
    assert not bench.dev_gates(rows, summary, base)['trained_recall_pass']
    rows[-1]['counts'] = _mock_counts(64)
    assert gates['s16_recall'] == 90 / 128
    summary['arms'][ARMS[-1]]['prose_bpb'] = 4.0
    assert not bench.dev_gates(rows, summary, base)['prose_pass']
    rows[0]['seed'] = 22
    with pytest.raises(ValidationError, match='seed 11'):
        bench.dev_gates(rows, summary, base)


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path):
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w50.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}

    def read_prose(split, *, freeze=None, audit=False):
        if split == 'held_out':
            assert bench.recover_freeze()['freeze'] == freeze == FREEZE
        return documents[split]

    def mock_cell(job):
        seed, arm, settings, _, corpus, control = job
        model = ByteModel(arm)
        attn, recurrent = bench._state_budget(arm)
        capacity = CAPACITY[arm]
        size = sum(len(record.encode()) for record in corpus)
        return {'seed': seed, 'arm': arm, 'params': parameter_count(model),
                'backbone_params': parameter_count(model, backbone_only=True),
                'counts': _mock_counts(104 if seed in bench.DEV_SEEDS else 64 + seed % 7),
                'untrained': control if control is not None else _mock_counts(32),
                'prose': {'nll_nats': 2.0 * size, 'bytes': size},
                'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn,
                           'recurrent_peak_bytes': recurrent},
                'bank': {'capacity': capacity, 'used': capacity}, 'reader': {'kind': bench.READER_KINDS[arm]},
                'last_loss': 1.0, 'train_seconds': 65.0, 'wall_seconds': 70.0}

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
    clock = iter((0.0, 1000.0, 1500.0, 2000.0, 3200.0))
    monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter=lambda: next(clock)))
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 3, str(dev), controls=str(controls))
    assert result['dev_gates']['trained_recall_pass'] and result['dev_gates']['prose_pass']
    dev_sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    stability = tmp_path / 'stability.json'
    bench.run('stability', 3, str(stability), controls=str(controls))
    stability_sha = hashlib.sha256(stability.read_bytes()).hexdigest()
    stability_result = json.loads(stability.read_bytes())
    cells = bench._control_cells(_controls())
    rates, mean = bench._verify_stability_evidence(stability_result, result, cells, control_sha, bench.SETTINGS)
    assert rates == dict.fromkeys(bench.DEV_SEEDS, 104 / 128) and mean == 104 / 128
    with monkeypatch.context() as strict:
        strict.setattr(bench, 'ALLOW_BIMODAL_STABILITY', False)
        for hits in ((51, 128), (74, 70)):
            bad = deepcopy(stability_result)
            for row, hit in zip(bad['rows'], hits, strict=True):
                row['counts'] = _mock_counts(hit)
            with pytest.raises(ValidationError, match='stability gate failed'):
                bench._verify_stability_evidence(bad, result, cells, control_sha, bench.SETTINGS)
    bimodal = deepcopy(stability_result)
    bimodal['rows'][0]['counts'] = _mock_counts(51)
    bimodal['rows'][1]['counts'] = _mock_counts(128)
    with monkeypatch.context() as amended:
        amended.setattr(bench, 'ALLOW_BIMODAL_STABILITY', True)
        rates, mean = bench._verify_stability_evidence(bimodal, result, cells, control_sha, bench.SETTINGS)
        assert rates[22] < 0.40 and mean >= 0.65
    pins = (f'Controls LF SHA-256 `{control_sha}`\nDev LF SHA-256 `{dev_sha}`\n'
            f'Stability LF SHA-256 `{stability_sha}`')
    monkeypatch.setattr(bench, '_git', lambda *args: pins)
    kwargs = dict(controls=str(controls), dev_artifact=str(dev), stability_artifact=str(stability),
                  lock=str(bench.LOCK), freeze=FREEZE)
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
        row['wall_seconds'] *= 3
    too_slow['dev_gates'] = bench.dev_gates(too_slow['rows'], too_slow['summary'], too_slow['baselines'])
    assert too_slow['dev_gates']['trained_recall_pass'] and too_slow['dev_gates']['prose_pass']
    assert not too_slow['dev_gates']['budget_pass']
    with pytest.raises(ValidationError, match='runtime budget'):
        bench._verify_dev_evidence(too_slow, cells, control_sha, bench.SETTINGS)
    assert not bench.LOCK.exists()

    result = bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 48 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 96
    assert len(result['summary']['families']['prose']) == 12
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w50_allcolon_convergence_slots.py'))
    assert bench._json(launcher['independent_summary'](ordered)) == bench._json(published['summary'])
    audit = launcher['_audit_exact_payload']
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
    for offset, message in ((0.0, 'invalid journal parameter'), (1, 'invalid journal parameter')):
        forged = deepcopy(journal)
        for field in ('params', 'backbone_params'):
            forged[0][field] += offset
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*forged, metadata]))
        with pytest.raises(ValidationError, match=message):
            bench.audit_journal()
    for field, value in (
        ('wall_seconds', -1), ('wall_seconds', 0), ('wall_seconds', 5e-324), ('wall_seconds', 1),
        ('scoring_prose_records', metadata['run_metadata']['scoring_prose_records'] + 1),
        ('scoring_prose_sha256', '0' * 64), ('training_prose_sha256', '1' * 64),
        ('scoring_documents', {}), ('training_documents', {}),
    ):
        forged_metadata = deepcopy(metadata)
        forged_metadata['run_metadata'][field] = value
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal, forged_metadata]))
        with pytest.raises(ValidationError, match='wall_seconds|corpus SHAs or record counts'):
            bench.audit_journal()
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal[:-1], metadata]))
    with pytest.raises(ValidationError, match='missing or duplicating'):
        bench.audit_journal()


@pytest.mark.parametrize('raw', (b'{"x": 1, "x": 2}\n', b'{"x":NaN}\n', b'{}', b'\xff\n', b'[]\n'))
def test_malformed_journal_is_rejected(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


def test_inplace_replaces_matching_admitted_key_and_retains_unrelated_keys():
    from tmt.model.w50_allcolon_convergence_slots import KEY_DIM, _inplace_admit, _inplace_sequence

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


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w50.lock')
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

@pytest.mark.parametrize('arm,width', ((bench.ORTHO8, 10), (bench.ORTHO16, 16)))
def test_stabilized_anchors_are_fixed_orthonormal_and_temperature_is_learned(arm, width):
    attention = ByteModel(arm).attention
    anchors = attention._anchors
    assert anchors.shape == (CAPACITY[arm], width)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(CAPACITY[arm]))).item() < 1e-6
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)


@pytest.mark.parametrize('teacher', ('supports', 'address_targets', 'latest'))
@pytest.mark.parametrize('arm', ARMS[:-1])
def test_label_free_arm_refuses_teacher_inputs(arm, teacher):
    with pytest.raises(ValidationError, match='label-free arm received a teacher'):
        training_loss(ByteModel(arm), None, None, None, None, **{teacher: mx.array([0])})


@pytest.mark.parametrize('raw', (
    b'{}\n' * (bench.MAX_JOURNAL_ROWS + 1),
    b'{"x": "' + b'a' * (16 * 1024) + b'"}\n',
    b'{"x": ' + b'[' * 2000 + b'0' + b']' * 2000 + b'}\n',
    b'{"x": 1e99999}\n',
    b'{"x": ' + b'9' * 4500 + b'}\n',
    b'{"x": 214748364700}\n',
))
def test_journal_rejects_oversized_or_deep_records(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('error', (OverflowError, RecursionError, ValueError))
def test_journal_wraps_decoder_error(monkeypatch, error):
    def overflow(*args, **kwargs):
        raise error('injected decoder failure')

    monkeypatch.setattr(bench.json, 'loads', overflow)
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(b'{}\n')


def test_journal_file_read_is_bounded(monkeypatch, tmp_path):
    path = tmp_path / 'oversized.jsonl'
    with path.open('wb') as stream:
        stream.truncate(bench.MAX_JOURNAL_BYTES + 1)
    monkeypatch.setattr(bench, 'JOURNAL', path)
    with pytest.raises(bench.JournalError, match='byte bounds'):
        bench._read_journal_file()


@pytest.mark.parametrize('decoder_input', (b'{"x":' + b'[' * 2000 + b']' * 2000 + b'}\n',
                                           b'{"x":' + b'9' * 4500 + b'}\n'))
@pytest.mark.parametrize('reader', ('lock', 'artifact'))
def test_other_evidence_readers_wrap_malformed_json(monkeypatch, tmp_path, decoder_input, reader):
    root = tmp_path / 'held'
    root.mkdir(mode=0o700)
    lock = root / 'held_out_w50.lock'
    monkeypatch.setattr(bench, 'ROOT', root)
    monkeypatch.setattr(bench, 'LOCK', lock)
    path = lock if reader == 'lock' else tmp_path / 'evidence.json'
    path.write_bytes(decoder_input)
    path.chmod(0o600)
    with pytest.raises(bench.JournalError, match='execution lock|evidence artifact'):
        if reader == 'lock':
            bench.recover_freeze()
        else:
            bench._read_artifact(str(path))


@pytest.mark.parametrize('field,hits', (
    ('16', 110), ('16/overwrite_latest', 19), ('16/overwrite_stale', 63),
    ('16/overwrite_pair', 7), ('overwrite_latest', 65), ('overwrite_stale', 65),
    ('overwrite_pair', 130),
))
def test_overwrite_invariants(field, hits):
    counts = _mock_counts(32)
    counts[field] = bench._count(hits, counts[field]['total'])
    with pytest.raises(ValidationError, match='inconsistent .*overwrite counts'):
        bench._validate_counts(counts, 128)


@pytest.mark.parametrize('field,value,reason', (
    ('params', 15_235, 'parameter counts'), ('backbone_params', 10**400, 'parameter counts'),
    ('params', True, 'parameter counts'), ('params', 15213.0, 'parameter counts'),
    ('seconds', 5e-324, 'streaming counts'), ('bytes', 10**400, 'prose totals'),
    ('seconds', 0, 'streaming counts'), ('seconds', float('inf'), 'streaming counts'),
    ('seconds', bench.sys.float_info.min, 'streaming throughput'),
    ('seconds', float('nan'), 'streaming counts'), ('nll_nats', -1, 'prose totals'),
    ('nll_nats', 64_001, 'prose totals'), ('nll_nats', float('inf'), 'prose totals'),
    ('nll_nats', 1_000_000, 'prose totals'),
))
def test_validate_row_rejects_forged_metrics(field, value, reason):
    counts = _mock_counts(32)
    row = {
        'status': 'complete', 'mode': 'dev', 'freeze': None, 'arm': bench.PURE, 'seed': 11,
        'params': 15213, 'backbone_params': 2572, 'bank': {'capacity': 0, 'used': 0},
        'reader': {'kind': 'none'}, 'counts': counts, 'untrained': counts,
        'prose': {'bytes': 64, 'nll_nats': 100.0},
        'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': 0, 'recurrent_peak_bytes': 384},
        'train_seconds': 3.0, 'wall_seconds': 5.0, 'last_loss': 2.0,
        'baselines': {'bytes': 64, 'unigram_nll_nats': 130, 'bigram_nll_nats': 110, 'ubits': 130 / math.log(2)},
    }

    def validate():
        bench._validate_row(row, bench.SETTINGS, mode='dev', freeze=None, expected_bytes=64)

    validate()
    target = row['stream'] if field == 'seconds' else row['prose'] if field in {'bytes', 'nll_nats'} else row
    target[field] = value
    with pytest.raises(ValidationError, match=reason):
        validate()


@pytest.mark.parametrize('mask', (0o177, 0o277))
def test_artifact_permissions_under_restrictive_umask(tmp_path, mask):
    parent = tmp_path / 'private'
    parent.mkdir(mode=0o700)
    output = parent / 'evidence.json'
    previous = bench.os.umask(mask)
    try:
        bench.write_json_excl(output, {'complete': True})
    finally:
        bench.os.umask(previous)
    expected = 0o600 & ~mask
    assert bench.stat.S_IMODE(output.stat().st_mode) == expected
