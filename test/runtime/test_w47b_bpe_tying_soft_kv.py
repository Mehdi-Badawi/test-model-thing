"""Protocol and model regression tests for Wave 47B."""

from concurrent.futures import Future
from copy import deepcopy
from collections import Counter
import errno
import functools
import hashlib
import inspect
import json
import math
import random
import runpy

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from tmt.model import w47b_bpe_tying_soft_kv as model_module
from tmt.model.w47b_bpe_tying_soft_kv import (
    ARMS, BANK_ARMS, BLOCK_PLAN, DIM, KEY_DIM, MERGES, SLOTS, STOP, VOCAB,
    TokenModel, gates_from_counts, non_backbone_count, parameter_count, parameter_gates, training_loss,
)
from tmt.runtime import w47b_bpe_tying_soft_kv as bench
from tmt.util.validation import ValidationError


FREEZE = 'a' * 40
PURE_UNTIED, PURE_DECOUPLED, SOFT_UNTIED, SOFT_FULL, SOFT_DECOUPLED, SOFT_REINVESTED = ARMS


def fake_merges():
    """A valid, deterministic merge list that never touches a reserved byte."""
    pairs = [(a, b) for a in range(97, 123) for b in range(97, 123)]
    pairs += [(a, 128) for a in range(129, 129 + MERGES)]
    return tuple(pairs[:MERGES])


@functools.lru_cache(maxsize=1)
def real_tokenizer():
    return bench.Tokenizer(bench.fit_bpe(bench._paragraphs(bench._read_prose('train'))))


def perturb(model, sigma):
    params = tree_flatten(model.trainable_parameters())
    model.update(tree_unflatten([(name, value + sigma * mx.random.normal(value.shape)) for name, value in params]))


# Model contracts --------------------------------------------------------------------------

# Registered parity gate: streaming and sequence logits differ by less than 1e-5. Float64 removes rounding,
# so it proves the two paths compute the same function. Float32 at sigma 0.5 only bounds rounding drift,
# because 0.995-retention recurrences amplify one-ulp differences across 177 steps.
PARITY = {(mx.float32, 0.0): 1e-5, (mx.float64, 0.0): 1e-5, (mx.float64, 0.5): 1e-5, (mx.float32, 0.5): 1e-4}


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('dtype, sigma', list(PARITY), ids=lambda value: str(value).replace('mlx.core.', ''))
def test_future_causality_and_streaming_parity(arm, dtype, sigma):
    mx.random.seed(11)
    model = TokenModel(arm)
    if sigma:
        perturb(model, sigma)
    if dtype == mx.float64:
        model.set_dtype(mx.float64, lambda current: current == mx.float32)
    seq, *_ = bench.episode(random.Random(89), 128, 2, True)
    # Mix registered episode tokens with merged tokens so the full 1025-token table is exercised.
    tokens = mx.array(seq[:120] + [300 + 11 * index % 700 for index in range(len(seq) - 120)])
    expected = model(tokens[None, :])[0]
    assert expected.dtype == dtype
    for pivot in (1, 31, 32, 63, 128, len(seq) - 1):
        changed = mx.concatenate([tokens[:pivot], (tokens[pivot:] + 71) % VOCAB])
        actual = model(changed[None, :])[0]
        assert mx.max(mx.abs(actual[:pivot] - expected[:pivot])).item() == 0.0

    state = model.initial_state()
    logits = []
    for token in tokens:
        output, state = model.step(token, state)
        mx.eval(output, state)
        logits.append(output)
    assert mx.max(mx.abs(mx.stack(logits) - expected)).item() < PARITY[dtype, sigma]


def test_backbone_and_total_parameter_gates():
    models = list(map(TokenModel, ARMS))
    gates = parameter_gates(models)
    assert gates['matched_backbone_spread'] <= 0.02
    assert gates['untied_vs_reinvested_total_spread'] <= 0.02
    assert gates['tied_full_vs_decoupled_backbone_spread'] == 0.0
    # Tying saves about 14k to 15k head parameters at V = 1025.
    assert 13_000 <= gates['head_params_saved_decoupled'] <= gates['head_params_saved_full'] <= 16_000
    backbones = [parameter_count(model, backbone_only=True) for model in models]
    totals = [parameter_count(model) for model in models]
    assert len({backbones[2], backbones[3], backbones[4]}) == 1 and backbones[5] > 5 * backbones[2]
    assert totals[3] < totals[4] < totals[2]
    for arm, model, total, backbone in zip(ARMS, models, totals, backbones, strict=True):
        assert total - backbone == non_backbone_count(arm)
    with pytest.raises(ValidationError, match='matched backbone'):
        gates_from_counts([100] * 4 + [103, 100], [100] * 4 + [103, 100])
    with pytest.raises(ValidationError, match='reinvested total'):
        gates_from_counts([100, 100, 100, 100, 100, 103], [100] * 6)


def test_head_modes_tie_the_output_matrix_and_decouple_its_gradient(monkeypatch):
    names = {arm: dict(tree_flatten(TokenModel(arm).trainable_parameters())) for arm in ARMS}
    assert 'head.weight' in names[SOFT_UNTIED] and 'head.weight' in names[PURE_UNTIED]
    for arm in (PURE_DECOUPLED, SOFT_FULL, SOFT_DECOUPLED, SOFT_REINVESTED):
        assert not any(name.startswith('head.') for name in names[arm])
    assert not {'bias', 'proj_a', 'proj_b'} & set(names[SOFT_FULL])
    assert {'bias', 'proj_a', 'proj_b'} <= set(names[SOFT_DECOUPLED])
    mx.random.seed(3)
    hidden = mx.random.normal((5, DIM))
    full = TokenModel(SOFT_FULL)
    assert mx.max(mx.abs(full.decode(hidden) - hidden @ full.embedding.weight.T)).item() < 1e-5
    decoupled = TokenModel(SOFT_DECOUPLED)
    residual = hidden + (hidden @ decoupled.proj_a) @ decoupled.proj_b
    expected = residual @ decoupled.embedding.weight.T + decoupled.bias
    assert mx.max(mx.abs(decoupled.decode(hidden) - expected)).item() < 1e-5
    # The forward value ignores alpha, and the head's gradient into the shared embedding scales by alpha.
    gradients = {}
    for alpha in (1.0, model_module.HEAD_ALPHA):
        monkeypatch.setattr(model_module, 'HEAD_ALPHA', alpha)
        value, grad = nn.value_and_grad(decoupled, lambda m: mx.sum(m.decode(hidden)))(decoupled)
        gradients[alpha] = (value.item(), grad['embedding']['weight'])
    assert gradients[1.0][0] == pytest.approx(gradients[model_module.HEAD_ALPHA][0], rel=1e-6)
    ratio = mx.sum(mx.abs(gradients[model_module.HEAD_ALPHA][1])) / mx.sum(mx.abs(gradients[1.0][1]))
    assert ratio.item() == pytest.approx(model_module.HEAD_ALPHA, rel=1e-4)


def test_every_arm_uses_only_common_losses():
    parameters = list(inspect.signature(training_loss).parameters)
    assert parameters == ['model', 'recall', 'targets', 'prose', 'choices']
    recall, *_ = bench.episode(random.Random(17), 48, 1, True)
    recall, labels, choices = mx.array([recall]), mx.array([1]), mx.array(list(bench.VALUES))
    prose = mx.array([[STOP, 300, 301, 302, 303, 304]])
    for arm in ARMS:
        mx.random.seed(44)
        model = TokenModel(arm)
        expected = nn.losses.cross_entropy(model(recall)[:, -1, choices], labels, reduction='mean')
        expected += model_module.PROSE_WEIGHT * nn.losses.cross_entropy(
            model(prose[:, :-1]), prose[:, 1:], reduction='mean', label_smoothing=model_module.PROSE_SMOOTHING)
        assert training_loss(model, recall, labels, prose, choices).item() == pytest.approx(expected.item(), rel=1e-4)


@pytest.mark.parametrize('arm', BANK_ARMS)
def test_soft_loss_backpropagates_into_write_and_address_projections(arm):
    mx.random.seed(11)
    model = TokenModel(arm)
    recall, *_ = bench.episode(random.Random(21), 128, 2, True)
    loss, gradients = nn.value_and_grad(model, training_loss)(
        model, mx.array([recall]), mx.array([2]), mx.array([[STOP, 300, 301, 302, 303]]),
        mx.array(list(bench.VALUES)),
    )
    assert math.isfinite(loss.item())
    for field in ('q', 'k', 'k_prev', 'v', 'sal_cur', 'sal_prev'):
        gradient = gradients['attention'][field]['weight']
        assert mx.all(mx.isfinite(gradient)).item()
        assert mx.max(mx.abs(gradient)).item() > 0
    assert abs(gradients['attention']['log_temperature'].item()) > 0


def test_anchors_are_fixed_orthonormal_and_temperature_is_learned():
    attention = TokenModel(SOFT_UNTIED).attention
    anchors = attention._anchors
    assert anchors.shape == (SLOTS, KEY_DIM)
    assert mx.max(mx.abs(anchors @ anchors.T - mx.eye(SLOTS))).item() < 1e-6
    params = dict(tree_flatten(attention.trainable_parameters()))
    assert 'log_temperature' in params and all('anchor' not in name for name in params)
    assert nn.softplus(attention.log_temperature).item() == pytest.approx(4.0)
    assert TokenModel(PURE_UNTIED).attention is None


def test_reinvested_backbone_is_deeper_and_wider_than_matched():
    depth, rank, hidden = BLOCK_PLAN[SOFT_REINVESTED]
    base_depth, base_rank, base_hidden = BLOCK_PLAN[SOFT_UNTIED]
    assert depth > base_depth and hidden is not None and hidden > DIM and base_hidden is None
    assert len(TokenModel(SOFT_REINVESTED).blocks) == depth and TokenModel(SOFT_REINVESTED).attention is not None


@pytest.mark.parametrize('arm', ARMS)
def test_stream_counts_persistent_state(arm):
    mx.random.seed(11)
    stream = bench._stream(TokenModel(arm), [300 + index % 500 for index in range(300)])
    assert (stream['attention_peak_bytes'], stream['recurrent_peak_bytes']) == bench._state_budget(arm)
    assert stream['tokens'] == 256 and stream['seconds'] > 0
    assert stream['bank_slots_used'] == (SLOTS if arm in BANK_ARMS else 0)


def test_stream_rejects_short_corpus():
    with pytest.raises(ValidationError, match='too short'):
        bench._stream(None, [1, 2, 3])


# BPE tokenizer ----------------------------------------------------------------------------

def test_bpe_has_registered_vocabulary_and_reserves_probe_symbols():
    tokenizer = real_tokenizer()
    assert VOCAB == 1025 == len(tokenizer.pieces) == 257 + len(tokenizer.merges) and STOP == 256
    assert bench.verify_reserved_tokens(tokenizer)
    assert bench.RESERVED == set(b'ABCDEFGHIJKLMNOP') | set(b'WXYZ') | set(b':;?')
    assert all(bench.RESERVED.isdisjoint(piece) for piece in tokenizer.pieces[257:])
    assert len(tokenizer.merges) == len(set(tokenizer.merges)) == MERGES
    assert tokenizer.sha256() == bench.Tokenizer(bench.fit_bpe(bench._paragraphs(bench._read_prose('train')))).sha256()


@pytest.mark.parametrize('lag', (16, 48, 80, 128))
@pytest.mark.parametrize('overwrite', (False, True))
def test_every_probe_symbol_is_one_token_through_bpe(lag, overwrite):
    tokenizer = real_tokenizer()
    rng = random.Random(lag + overwrite)
    for answer in range(4):
        tokens, supports, address, *_ = bench.episode(rng, lag, answer, overwrite)
        raw = bytes(tokens)
        encoded = tokenizer.encode(raw)
        assert tokenizer.decode(encoded) == raw
        for value in bench.RESERVED:
            assert encoded.count(value) == raw.count(value)
        assert encoded[-1] == tokens[-1] and encoded[-2] == bench.QUERY_MARKER
        # The scored answer is one token that exists in the four-way choice set.
        assert tokens[supports[address]] == bench.VALUES[answer]


def test_bpe_is_lossless_on_arbitrary_bytes_and_reserves_the_stop_token():
    tokenizer = real_tokenizer()
    rng = random.Random(5)
    for _ in range(50):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 90)))
        encoded = tokenizer.encode(data)
        assert tokenizer.decode(encoded) == data and STOP not in encoded and max(encoded) < VOCAB
    assert tokenizer.encode(b'') == []
    tokens = bench._record_tokens(tokenizer, 'Unit test record.')
    assert tokens[0] == STOP and tokenizer.decode(tokens) == b'Unit test record.\n'


def test_bpe_fit_sees_training_prose_only(monkeypatch):
    train = bench._paragraphs(bench._read_prose('train'))
    assert bench.fit_bpe(train) == bench.fit_bpe(train)
    with pytest.raises(ValidationError, match='supports only'):
        bench.fit_bpe(['too short to learn merges from.'])
    with pytest.raises(ValidationError, match='768 merges'):
        bench.Tokenizer(real_tokenizer().merges[:-1])
    # Fitting never reads another split. Any other read would fail this guard.
    monkeypatch.setattr(bench, '_git', lambda *args: pytest.fail('fit read a document'))
    assert bench.fit_bpe(train)[:2] == real_tokenizer().merges[:2]


def test_bpe_excludes_dev_and_held_out_text_by_construction():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    base = bench.fit_bpe(bench._paragraphs(train))
    assert bench.fit_bpe(bench._paragraphs(train)) == base
    with_dev = bench.fit_bpe((*bench._paragraphs(train), *bench._paragraphs(dev)))
    assert with_dev != base, 'adding dev text must change the fit, so the registered fit excludes it'
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())


# Episodes and evaluation ------------------------------------------------------------------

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


def test_eval_balances_answers_and_revisions_so_chance_is_one_quarter():
    for _, tokens, labels, stale in bench._evaluation_batches(11, 128):
        assert len(tokens) == 128
        assert all(mx.sum((labels == value) & ((stale >= 0) == revised)).item() == 16
                   for value in range(4) for revised in (False, True))
        # A constant guesser scores exactly one quarter on every lag.
        assert all(mx.mean((labels == value).astype(mx.float32)).item() == 0.25 for value in range(4))


def test_eval_episodes_do_not_depend_on_the_arm():
    first = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9881001, 128)]
    again = [(lag, tokens.tolist()) for lag, tokens, *_ in bench._evaluation_batches(9881001, 128)]
    assert first == again
    assert mx.all(bench._evaluation_batches(1, 8).__next__()[1] < 256).item()


# Prose, baselines and splits --------------------------------------------------------------

def test_baselines_and_model_scores_cover_identical_raw_bytes():
    tokenizer = real_tokenizer()
    records = ('First small record about bytes.', 'Second record, with punctuation; and more.')
    tokens, sizes = bench._scoring_inputs(tokenizer, records)
    assert sizes == [len(record.encode()) + 1 for record in records]
    for record, sequence in zip(records, tokens, strict=True):
        assert sequence[0] == STOP and tokenizer.decode(sequence) == record.encode() + b'\n'
    baseline = bench._baseline_prose(records, records)
    assert baseline['bytes'] == sum(sizes)
    mx.random.seed(2)
    model = TokenModel(SOFT_UNTIED)
    scored = bench._prose(model, tokens, sizes)
    assert scored['bytes'] == baseline['bytes']
    manual = sum(float(nn.losses.cross_entropy(model(mx.array([t[:-1]])), mx.array([t[1:]]), reduction='sum').item())
                 for t in tokens)
    assert scored['nll_nats'] == pytest.approx(manual, rel=1e-6)


def test_byte_baselines_match_a_hand_computation():
    baseline = bench._baseline_prose(('ab',), ('ab',))
    # Training data a, b, LF. Contexts are boundary, a and b. Add-0.5 over 256 symbols.
    total = 3 + 128.0
    unigram = 2 * math.log(total / 1.5) + math.log(total / 1.5)
    context_total = 1 + 128.0
    bigram = 3 * math.log(context_total / 1.5)
    assert baseline['bytes'] == 3
    assert baseline['unigram_nll_nats'] == pytest.approx(unigram)
    assert baseline['bigram_nll_nats'] == pytest.approx(bigram)


def test_real_corpus_is_document_and_paragraph_disjoint():
    train, dev = (bench._read_prose(split) for split in ('train', 'dev'))
    bench._check_disjoint(dev, train)
    assert all(records for records in (*train.values(), *dev.values()))
    assert len(bench.PROSE_SOURCES['held_out']) >= 2
    assert set(bench.PROSE_SOURCES['held_out']).isdisjoint(train.keys() | dev.keys())
    baseline = bench._baseline_prose(bench._paragraphs(train), bench._paragraphs(dev))
    assert 0 < baseline['bigram_nll_nats'] < baseline['unigram_nll_nats']
    assert baseline['bytes'] == sum(len(p.encode()) + 1 for p in bench._paragraphs(dev))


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


def test_freeze_files_are_the_five_registered_additions():
    assert len(bench.FREEZE_FILES) == 5 and bench.REPORT not in bench.FREEZE_FILES
    assert bench.BASE == '431ee975883915220a5d00706916644236229444'
    assert len(bench.HELDOUT_SEEDS) == 8 and bench.DF == 7 and bench.HELDOUT_WORKERS == 3
    assert bench.HELDOUT_SEEDS == (9881001, 9881012, 9881023, 9881034, 9881045, 9881056, 9881067, 9881078)
    assert set(bench.DEV_SEEDS).isdisjoint(bench.HELDOUT_SEEDS) and bench.DEV_SEEDS == (11, 22, 33)


def test_git_discovery_uses_path(monkeypatch):
    monkeypatch.setattr(bench.shutil, 'which', lambda name: None)
    with pytest.raises(ValidationError, match='git executable unavailable'):
        bench._git('status')


# Filesystem, lock and journal safety ------------------------------------------------------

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
    lock = tmp_path / 'held_out_w47b.lock'

    def fail_sync(fd):
        raise OSError(errno.EIO, 'injected lock sync failure')

    monkeypatch.setattr(bench.os, 'fsync', fail_sync)
    with pytest.raises(OSError) as error:
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert error.value.errno == errno.EIO and lock.is_file()
    with pytest.raises(FileExistsError):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)


def test_lock_is_private_and_syncs_file_then_directory(monkeypatch, tmp_path):
    lock = tmp_path / 'held_out_w47b.lock'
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
    lock = tmp_path / 'held_out_w47b.lock'
    lock.symlink_to(target)
    with pytest.raises(ValidationError, match='symlink'):
        bench.acquire_lock(lock, FREEZE, 'a' * 64, 'b' * 64)
    assert not target.exists()


def test_the_lock_lives_under_the_registered_private_root():
    assert str(bench.ROOT) == '/var/tmp/tmt-w47b-d41-d52-bpe-tying-soft-kv'
    assert bench.LOCK.parent == bench.ROOT and bench.LOCK.name == 'held_out_w47b.lock'


# Controls, gates and the full mock run ----------------------------------------------------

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


def test_real_untrained_controls_are_below_forty_five_percent_for_every_arm():
    for arm in ARMS:
        mx.random.seed(11)
        counts = bench._control(TokenModel(arm), 11, arm, bench.SETTINGS.per_lag)
        assert all(counts[str(lag)]['rate'] < bench.MAX_CONTROL_RECALL for lag in bench.LAGS)


def _controls():
    rows = [{'mode': mode, 'seed': seed, 'arm': arm, 'untrained': _mock_counts(32)}
            for mode, seeds in (('dev', bench.DEV_SEEDS), ('held_out', bench.HELDOUT_SEEDS))
            for seed in seeds for arm in ARMS]
    return {'rows': rows, 'max_rate': 0.25}


@pytest.mark.parametrize('defect', ('missing', 'duplicate', 'threshold'))
def test_control_evidence_requires_every_cell(defect):
    payload = _controls()
    assert len(payload['rows']) == 66
    if defect == 'missing':
        payload['rows'].pop()
    elif defect == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    else:
        payload['rows'][-1]['untrained']['16'] = bench._count(58, 128)
    with pytest.raises(ValidationError, match='66|duplicate|untrained'):
        bench._control_cells(payload)


def _dev_rows(wall=90.0):
    return [{'arm': arm, 'seed': 11, 'counts': _mock_counts(32), 'wall_seconds': wall} for arm in ARMS]


def test_dev_gates_enforce_soft_kv_recall_prose_margins_and_runtime():
    rows = _dev_rows()
    base = {'bytes': 1, 'unigram_nll_nats': 5 * math.log(2), 'bigram_nll_nats': 4 * math.log(2)}
    summary = {'arms': {arm: {'prose_bpb': 3.99} for arm in ARMS}}
    # A pure arm at 60% does not count. Only a soft-KV arm can satisfy the recall gate.
    for lag, hits in zip(bench.GATE_LAGS, (77, 77, 77), strict=True):
        rows[0]['counts'][str(lag)] = bench._count(hits, 128)
    assert not bench.dev_gates(rows, summary, base)['trained_recall_pass']
    for lag, hits in zip(bench.GATE_LAGS, (64, 83, 85), strict=True):
        rows[2]['counts'][str(lag)] = bench._count(hits, 128)
    gates = bench.dev_gates(rows, summary, base)
    assert gates['trained_recall_pass'] and gates['prose_pass'] and gates['budget_pass']
    assert gates['predicted_held_out_seconds'] == pytest.approx(48 * 90.0 / 3)
    summary['arms'][ARMS[-1]]['prose_bpb'] = 4.0
    assert not bench.dev_gates(rows, summary, base)['prose_pass']
    summary['arms'][ARMS[-1]]['prose_bpb'] = 3.99
    summary['arms'][ARMS[0]]['prose_bpb'] = 4.6
    assert not bench.dev_gates(rows, summary, base)['prose_pass']
    summary['arms'][ARMS[0]]['prose_bpb'] = 3.99
    assert not bench.dev_gates(_dev_rows(50.0), summary, base)['budget_pass']
    assert not bench.dev_gates(_dev_rows(120.0), summary, base)['budget_pass']
    rows[0]['seed'] = 22
    with pytest.raises(ValidationError, match='seed 11'):
        bench.dev_gates(rows, summary, base)


def test_mock_run_publishes_complete_lock_bound_journal(monkeypatch, tmp_path):
    root = tmp_path / 'held'
    paths = {'ROOT': root, 'LOCK': root / 'held_out_w47b.lock',
             'OUTPUT': root / 'held_out.json', 'JOURNAL': root / 'held_out.rows.jsonl'}
    for name, path in paths.items():
        monkeypatch.setattr(bench, name, path)
    controls = tmp_path / 'controls.json'
    controls.write_bytes(bench._json(_controls()))
    control_sha = hashlib.sha256(controls.read_bytes()).hexdigest()
    documents = {split: {f'docs/{split}-{i}.md': (f'{split} token{i} ' * 40 + '.',)
                         for i in range(2)} for split in ('train', 'dev', 'held_out')}
    reads = []
    fits = []

    def read_prose(split, *, freeze=None):
        reads.append((split, bench.LOCK.exists()))
        if split in ('held_out', 'held_out_audit'):
            assert bench.recover_freeze()['freeze'] == freeze == FREEZE
        return documents['held_out' if split == 'held_out_audit' else split]

    def fit(records):
        fits.append(tuple(records))
        return fake_merges()

    def mock_cell(job):
        seed, arm, settings, merges, _, corpus, control = job
        assert merges == fake_merges()
        model = TokenModel(arm)
        attn, recurrent = bench._state_budget(arm)
        capacity = SLOTS if arm in BANK_ARMS else 0
        size = sum(len(record.encode()) + 1 for record in corpus)
        return {'seed': seed, 'arm': arm, 'params': parameter_count(model),
                'backbone_params': parameter_count(model, backbone_only=True),
                'counts': _mock_counts(86 if seed == 11 else 64 + seed % 7), 'untrained': control,
                'prose': {'nll_nats': 2.0 * size, 'bytes': size},
                'stream': {'tokens': 256, 'seconds': 1.0, 'attention_peak_bytes': attn,
                           'recurrent_peak_bytes': recurrent},
                'bank': {'capacity': capacity, 'used': capacity},
                'reader': {'kind': bench.READER_KINDS[arm], 'head': bench.HEAD_KINDS[arm]},
                'last_loss': 1.0, 'train_seconds': 80.0, 'wall_seconds': 90.0}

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
    monkeypatch.setattr(bench, 'fit_bpe', fit)
    monkeypatch.setattr(bench, '_run_arm', mock_cell)
    monkeypatch.setattr(bench, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(bench, 'verify_freeze', lambda freeze: None)
    monkeypatch.setattr(bench.os, 'nice', lambda delta: 10)
    dev = tmp_path / 'dev.json'
    result = bench.run('dev', 3, str(dev), controls=str(controls))
    assert result['dev_gates']['trained_recall_pass'] and result['dev_gates']['prose_pass']
    assert result['dev_gates']['budget_pass']
    # The tokenizer is fit from the training records only, before the dev split is scored.
    assert fits == [tuple(bench._paragraphs(documents['train']))] and reads == [('train', False), ('dev', False)]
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
    with pytest.raises(ValidationError, match='workers must be between'):
        bench.run('held_out', 4, str(bench.OUTPUT), **kwargs)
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

    reads.clear()
    fits.clear()
    result = bench.run('held_out', 3, str(bench.OUTPUT), **kwargs)
    # Training and dev prose are read, and the tokenizer fit, before the lock exists. Held-out is read after it.
    assert reads == [('train', False), ('dev', False), ('held_out', True)]
    assert fits == [tuple(bench._paragraphs(documents['train']))]
    *journal, metadata = bench.read_journal(bench.JOURNAL.read_bytes())
    assert len(journal) == 48 and result['summary'] == bench.audit_journal()
    assert len(result['summary']['families']['recall']) == 72
    assert len(result['summary']['families']['prose']) == 9
    assert all(test['df'] == 7 and test['n'] == 8 for test in result['summary']['families']['recall'])
    assert json.loads(bench.OUTPUT.read_bytes())['summary'] == result['summary']
    ordered, published = bench.audit_journal(evidence=True)
    launcher = runpy.run_path(str(bench.REPO / 'scripts/run_w47b_bpe_tying_soft_kv.py'))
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
    monkeypatch.setattr(bench, 'fit_bpe', lambda records: tuple(reversed(fake_merges())))
    with pytest.raises(ValidationError, match='training-prose refit'):
        bench.audit_journal(evidence=True)
    monkeypatch.setattr(bench, 'fit_bpe', fit)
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
    def forge(mutate, message, *, trailer=None):
        rows = deepcopy(journal)
        tail = deepcopy(metadata if trailer is None else trailer)
        mutate(rows, tail['run_metadata'])
        bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*rows, tail]))
        with pytest.raises(bench.JournalError, match=message):
            bench.audit_journal()

    def params(offset):
        def mutate(rows, _):
            for row in rows:
                for field in ('params', 'backbone_params'):
                    row[field] += offset
        return mutate

    # Float, off-by-one and enormous counts all differ from the registered TokenModel counts.
    forge(params(0.0), 'invalid journal parameter')
    forge(params(1), 'invalid journal parameter')
    forge(params(10 ** 400), 'invalid journal parameter')
    # Exactly 64 correct revised probes cannot coexist with zero correct probes at every lag.
    def impossible(rows, _):
        for lag in bench.LAGS:
            rows[0]['counts'][str(lag)] = bench._count(0, bench.SETTINGS.per_lag)
        rows[0]['counts']['overwrite_latest'] = bench._count(64, 256)
    forge(impossible, 'revised-probe counts contradict')
    forge(lambda rows, meta: meta.update(training_prose_sha256='A' * 64), 'invalid journal corpus SHA-256')
    forge(lambda rows, meta: meta.update(scoring_prose_sha256='0' * 63), 'invalid journal corpus SHA-256')
    forge(lambda rows, meta: meta['scoring_documents'][next(iter(meta['scoring_documents']))].update(
        sha256='g' * 64), 'invalid journal corpus SHA-256')
    forge(lambda rows, meta: meta.update(training_prose_sha256='0' * 64), 'registered corpus')
    forge(lambda rows, meta: meta['bpe'].update(vocab=1024), 'invalid journal BPE metadata')
    forge(lambda rows, meta: meta['bpe'].update(scoring_tokens=meta['bpe']['scoring_tokens'] + 1), 'registered corpus')
    forge(lambda rows, meta: meta['bpe'].update(merges_sha256='f' * 64), 'training-prose refit')
    forge(lambda rows, meta: meta['bpe'].update(merges_sha256='F' * 64), 'invalid journal corpus SHA-256')
    # A subnormal stream duration would give infinite throughput.
    forge(lambda rows, _: rows[0]['stream'].update(seconds=5e-324), 'streaming counts')
    bench.JOURNAL.write_bytes(b''.join(bench._json(row) for row in [*journal[:-1], metadata]))
    with pytest.raises(ValidationError, match='missing or duplicating'):
        bench.audit_journal()


@pytest.mark.parametrize('raw', (b'{"x": 1, "x": 2}\n', b'{"x":NaN}\n', b'{}', b'\xff\n', b'[]\n'))
def test_malformed_journal_is_rejected(raw):
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(raw)


@pytest.mark.parametrize('field,width', [('freeze', 40), ('controls_sha256', 64), ('dev_sha256', 64)])
def test_recover_freeze_rejects_uppercase_hex(monkeypatch, tmp_path, field, width):
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w47b.lock')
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


@pytest.mark.parametrize('latest,hits,valid', [(64, 0, False), (0, 128, False), (64, 64, True), (0, 64, True),
                                                (256, 128, True), (255, 128, False), (0, 100, False), (150, 100, True)])
def test_revised_probe_counts_must_fit_per_lag_counts(latest, hits, valid):
    width = bench.SETTINGS.per_lag
    counts = {str(lag): bench._count(hits, width) for lag in bench.LAGS}
    counts.update({name: bench._count(value, len(bench.LAGS) * width // 2) for name, value in
                   zip(bench.OVERWRITE_METRICS, (latest, 0, latest), strict=True)})
    if valid:
        bench._validate_counts(counts, width)
    else:
        with pytest.raises(ValidationError, match='revised-probe counts contradict'):
            bench._validate_counts(counts, width)


def test_revised_hits_cannot_exceed_per_lag_hits_or_revised_total():
    width = bench.SETTINGS.per_lag
    counts = {str(lag): bench._count(width // 2 + 1 if lag == 16 else 0, width) for lag in bench.LAGS}
    counts.update({name: bench._count(value, len(bench.LAGS) * width // 2) for name, value in
                   zip(bench.OVERWRITE_METRICS, (width // 2 + 2, 0, width // 2 + 2), strict=True)})
    with pytest.raises(ValidationError, match='revised-probe counts contradict'):
        bench._validate_counts(counts, width)


def test_registered_parameter_counts_are_exact_ints():
    for arm in ARMS:
        total, backbone = bench._registered_params(arm)
        model = TokenModel(arm)
        assert (total, backbone) == (parameter_count(model), parameter_count(model, backbone_only=True))
        assert type(total) is int and type(backbone) is int


@pytest.mark.parametrize('depth', (10_000, 100_000))
def test_deeply_nested_json_is_a_journal_error(monkeypatch, tmp_path, depth):
    nested = b'[' * depth + b']' * depth
    with pytest.raises(bench.JournalError, match='journal'):
        bench.read_journal(nested + b'\n')
    wrapped = b'{"x": ' + nested + b'}\n'
    try:
        rows = bench.read_journal(wrapped)
    except bench.JournalError:
        pass
    else:
        # Shallow enough for the parser: it is still an object row, never a RecursionError.
        assert len(rows) == 1
    monkeypatch.setattr(bench, 'ROOT', tmp_path)
    monkeypatch.setattr(bench, 'LOCK', tmp_path / 'held_out_w47b.lock')
    tmp_path.chmod(0o700)
    bench.LOCK.write_bytes(nested)
    with pytest.raises(bench.JournalError, match='execution lock'):
        bench.recover_freeze()
    artifact = tmp_path.parent / f'{tmp_path.name}-evidence.json'
    artifact.write_bytes(nested)
    with pytest.raises(bench.JournalError, match='evidence artifact'):
        bench._read_artifact(str(artifact))
