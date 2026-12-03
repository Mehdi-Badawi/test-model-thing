from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import math
import random
import re

import mlx.core as mx
import pytest

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from tmt.model.w32b_retention_neural import NeuralReader
from tmt.model.w33_generalized_kv import ContextReader, ContextSurprise
from tmt.model.w35_multiscale_kv import (
    CONTEXT, BranchProfile, MultiScaleReader, ending_windows, teacher_index,
)
from tmt.runtime import w35_multiscale_layout as bench


def _main():
    path = Path(bench.__file__).resolve().parents[3] / 'scripts' / 'run_w35_d52_multiscale_fix.py'
    spec = importlib.util.spec_from_file_location('run_w35_d52_multiscale_fix', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def _count(module):
    from mlx.utils import tree_flatten
    return sum(param.size for _, param in tree_flatten(module.parameters()))


def test_branch_profile_is_a_band_pass_and_causal():
    rng = random.Random(0)
    branch = bytes(byte for _ in range(400) for byte in (5, 10 + rng.randrange(4)))
    deterministic = bytes([6, 9]) * 200
    spike = bytes([30, 31]) + deterministic
    writer = BranchProfile([branch, deterministic, spike])
    renamed_map = bytes(reversed(range(256)))
    renamed = BranchProfile([stream.translate(renamed_map) for stream in (branch, deterministic, spike)])
    assert writer.admitted_types == 4
    assert renamed.cutoff == pytest.approx(writer.cutoff)
    assert writer.rarity[0] == 0.0
    probe = bytes([5, 10, 6, 9, 30, 31])
    scores = writer.offers([probe], len(probe))
    longer = probe + bytes([40, 41, 42])
    assert mx.array_equal(scores, writer.offers([longer], len(longer))[:, :len(probe)]).item()
    assert float(scores[0, 1].item()) == 1.0
    assert float(scores[0, 3].item()) == 0.0
    assert float(scores[0, 5].item()) == 0.0
    renamed_scores = renamed.offers([probe.translate(renamed_map)], len(probe))
    assert mx.allclose(scores, renamed_scores).item()


def test_model_source_has_no_grammar_literals():
    source = Path(importlib.util.find_spec('tmt.model.w35_multiscale_kv').origin).read_text(encoding='utf-8')
    for token in ('~', '?', ';', 'def', 'set', 'get', 'ABCDEFG', '0123456789'):
        assert repr(token) not in source
    assert 'range(48' not in source and 'range(65' not in source


def test_readers_share_one_parameter_count():
    assert _count(MultiScaleReader(256, 32)) == _count(ContextReader(256, 32)) == _count(NeuralReader(256, 32))
    assert CONTEXT == 4


def test_teacher_uses_identity_before_the_bag():
    rarity = mx.array([0.0, 0.1, 0.1, 0.1, 8.0, 0.1, 0.1, 0.1, 0.1])
    query = mx.array([[[1, 2, 3, 4]]])
    slots_windows = mx.array([[[[1, 2, 3, 8], [0, 0, 0, 4]]]])
    slots = mx.array([[[5, 40]]])
    valid = mx.ones(slots.shape, dtype=mx.bool_)
    identity = teacher_index(query, slots_windows, mx.array([[7]]), mx.array([[[7, 1]]]), slots, valid, rarity)
    bag_only = teacher_index(query, slots_windows, mx.array([[7]]), mx.array([[[1, 1]]]), slots, valid, rarity)
    assert int(identity.item()) == 0
    assert int(bag_only.item()) == 1


def test_multiscale_address_keeps_a_shared_predecessor_distinct():
    mx.random.seed(7)
    reader = MultiScaleReader(32, 8)
    rarity = mx.array([0.0] + [1.0] * 31)
    tokens = mx.array([[5, 9, 7, 9, 4]])
    address = reader.addresses(tokens, rarity)
    assert address.shape == (1, 5, 16)
    assert not mx.allclose(address[:, 2], address[:, 4]).item()
    same = mx.array([[8, 1, 2, 3, 9, 8, 1, 2, 3, 9]])
    tied = reader.addresses(same, rarity)
    assert mx.allclose(tied[:, 4], tied[:, 9]).item()


@pytest.mark.parametrize('identity', [False, True])
def test_teachers_take_the_newest_positive_match(identity):
    rarity = mx.array([0.0, 1.0, 8.0, 1.0, 1.0, 1.0])
    query = mx.array([[[1, 2, 3, 4]]])
    slots = mx.array([[[5, 40]]])
    predecessors = mx.array([[[4, 4]]])
    valid = mx.ones(slots.shape, dtype=mx.bool_)
    windows = mx.array([[[[1, 2, 3, 4], [5, 5, 5, 4]]]])
    assert teacher_index(query, windows, query[..., -1], predecessors, slots, valid, rarity,
                         identity=identity).item() == 1
    tied_windows = mx.broadcast_to(windows[:, :, :1], windows.shape)
    assert teacher_index(query, tied_windows, query[..., -1], predecessors, slots, valid, rarity,
                         identity=identity).item() == 1


def test_reader_masks_future_and_local_slots_even_when_marked_valid():
    mx.random.seed(7)
    reader = MultiScaleReader(32, 8)
    tokens = mx.array([[4] * 3 + [1, 2] + [4] * 23 + [3, 5]])
    positions = mx.array([[27]], dtype=mx.uint32)
    slots = mx.array([[[3, 4, 28, 29]]])
    valid = mx.array([[[True, False, False, False]]])
    rarity = mx.array([0.0] + [1.0] * 31)
    base = mx.zeros((1, 1, 32))

    def frozen_prediction(mask):
        weights = mx.softmax(reader.attention_logits(tokens, positions, slots, mask, rarity), axis=-1)
        stored = mx.softmax(reader.values(), axis=-1)[tokens[:, slots[0]]]
        return mx.sum(weights[..., :-1, None] * stored, axis=-2) + weights[..., -1, None] * mx.softmax(base, axis=-1)

    expected = frozen_prediction(valid)
    forged = mx.ones_like(valid)
    assert not mx.array_equal(frozen_prediction(forged), expected).item()
    assert mx.array_equal(reader(base, tokens, positions, slots, forged, rarity), expected).item()
    assert mx.array_equal(reader(base, tokens, positions, slots, valid, rarity), expected).item()
    with pytest.raises(ValueError, match='causal masking'):
        reader(base, tokens, positions, slots, forged.astype(mx.int32), rarity)
    with pytest.raises(ValueError, match='causal window'):
        reader(base, tokens, positions, slots, forged, rarity, window=True)


def test_teacher_diagnostic_refuses_held_out_seeds():
    with pytest.raises(ValueError, match='only development seeds'):
        bench.dev_teacher_diagnostic(bench.HELDOUT_SEEDS[0])


def test_training_and_prediction_do_not_read_generator_annotations(monkeypatch):
    class RawOnly:
        text = b'ka kb kc kd ka kb kc kd ka kb kc kd ka kb kc kd'

        def __getattr__(self, name):
            pytest.fail(f'training accessed annotation {name}')

    def forbidden(*args, **kwargs):
        pytest.fail('weighted Wave 31 loss was invoked')

    monkeypatch.setattr(bench.w31, 'episode', lambda *args, **kwargs: RawOnly())
    for name in ('byte_weights', 'raw_cache_loss', 'next_byte_loss'):
        monkeypatch.setattr(bench.w31, name, forbidden)
    _base, _readers, writers, _banks, _rarities, losses, params = bench.train(
        11, replace(bench.HP, updates=2), bench.BANK,
    )
    assert params['additional'] == params['carried_reader'] == params['context_reader']
    assert writers[bench.MULTI].admitted_types >= 0
    assert not hasattr(writers[bench.MULTI], 'parameters')
    assert set(losses) == {
        'w32', 'carried_representation', 'carried_distillation',
        'context_representation', 'context_distillation',
        'multi_representation', 'multi_distillation',
    }
    assert all(math.isfinite(value) for value in losses.values())


def test_readers_and_traces_ignore_future_bytes_and_provenance(monkeypatch):
    episode = bench.w33.episode_nonadjacent(
        random.Random(11), random.Random(22), 48, 'revised', 0.4, answer='4', regime=bench.REGIMES[1],
    )
    base = bench.w32.build_model(11, bench.HP)
    vocab = base.encoder.embed.weight.shape[0]
    readers = {
        bench.CARRIED: NeuralReader(vocab, 16),
        bench.CONTEXT: ContextReader(vocab, 16),
        bench.MULTI: MultiScaleReader(vocab, 16),
    }
    raw = [episode.text] * 40
    writers = {
        bench.CARRIED: bench.TransitionUtility(raw),
        bench.CONTEXT: ContextSurprise(raw),
        bench.MULTI: BranchProfile(raw),
    }
    writers[bench.CONTEXT].fit_cutoff(raw, 8, 0.12)
    banks = {
        bench.CARRIED: bench.BANK,
        bench.CONTEXT: replace(bench.BANK, cutoff=writers[bench.CONTEXT].cutoff),
        bench.MULTI: replace(bench.BANK, cutoff=bench.TIED_CUTOFF),
    }
    rarities = {
        bench.CONTEXT: bench._rarity(writers[bench.CONTEXT], vocab),
        bench.MULTI: bench._rarity(writers[bench.MULTI], vocab),
    }
    prefix = episode.text[:-1]
    position = mx.array([[len(prefix) - 1]])

    def at(stream):
        tokens = bench.w31.pad_tokens([stream])
        logits, _info = bench.w31.forward(base, tokens, position)
        rows = mx.arange(1)[:, None]
        outputs, traces = {}, {}
        for arm in bench.ARMS:
            trace = bench.bank_trace(arm, writers[arm], readers[arm], banks[arm], [stream], tokens, rarities.get(arm))
            slot, live = trace['index'][rows, position], trace['valid'][rows, position]
            if arm == bench.CARRIED:
                outputs[arm] = readers[arm](logits, tokens, position, slot, live)
            else:
                outputs[arm] = readers[arm](logits, tokens, position, slot, live, rarities[arm])
            traces[arm] = trace
        return outputs, traces

    first, traces = at(prefix)
    second, changed = at(prefix + bytes([17]) * 12)
    for arm in bench.ARMS:
        assert mx.max(mx.abs(first[arm] - second[arm])).item() == 0.0
        for field in ('score', 'index', 'valid'):
            assert mx.array_equal(traces[arm][field][:, :len(prefix)], changed[arm][field][:, :len(prefix)]).item()

    capture = []
    changed_episode = replace(
        episode, code=(True,) * len(episode.text), definitions=(), queries=(0,),
        answers=((episode.answers[0] + 1) % 4,), value=-1, old_value=1,
    )

    class ScoreOnly:
        def __init__(self, data):
            self.text = data.text
            self.data = data

        def __getattr__(self, name):
            if not capture:
                pytest.fail(f'annotation {name} read before prediction')
            return getattr(self.data, name)

    def capturing(predict):
        def wrapped(*args):
            result = predict(*args)
            capture.append(result)
            return result
        return wrapped

    monkeypatch.setattr(bench, 'predict', capturing(bench.predict))
    for cls in (MultiScaleReader, ContextReader, NeuralReader):
        monkeypatch.setattr(cls, 'distillation_loss', lambda *args, **kwargs: pytest.fail('distilled at inference'))
    original = bench.probe_cell(base, readers, writers, banks, rarities, [ScoreOnly(episode)])
    altered = bench.probe_cell(base, readers, writers, banks, rarities, [ScoreOnly(changed_episode)])
    for arm in bench.ARMS:
        assert mx.array_equal(capture[0][0][arm], capture[1][0][arm]).item()
        assert original[arm]['bank']['definition_offers'] > altered[arm]['bank']['definition_offers']
        assert original[arm]['bank']['code_offers'] < altered[arm]['bank']['code_offers']
        assert math.isfinite(original[arm]['reader']['recall'])


def test_lock_rejects_a_cyclic_symlink_without_a_traceback(tmp_path, monkeypatch):
    main = _main()
    left = tmp_path / 'left'
    right = tmp_path / 'right'
    left.symlink_to(right)
    right.symlink_to(left)
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(left))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', left)
    assert bench.lock_is_canonical(str(left)) is False
    with pytest.raises(SystemExit) as cyclic:
        main(['--mode', 'held_out', '--lock', str(left), '--freeze', 'abc'])
    assert cyclic.value.code == 2
    with pytest.raises(SystemExit) as bad:
        main(['--mode', 'held_out', '--lock', str(tmp_path / 'held_out.lock'), '--freeze', 'abc'])
    assert bad.value.code == 2


def test_held_out_runner_enforces_the_lock_and_the_full_grid(monkeypatch):
    monkeypatch.setattr(bench, 'lock_is_canonical', lambda _text: False)
    with pytest.raises(SystemExit) as blocked:
        bench.run_benchmark('held_out', 1, freeze='abc')
    assert blocked.value.code == 2
    monkeypatch.setattr(bench, 'lock_is_canonical', lambda _text: True)
    with pytest.raises(ValueError, match='full training'):
        bench.run_benchmark('held_out', 1, hp=replace(bench.HP, updates=1), freeze='abc')
    with pytest.raises(ValueError, match='full training'):
        bench.run_benchmark('held_out', 1, hp=replace(bench.HP, per_cell=4), freeze='abc')
    with pytest.raises(ValueError, match='frozen grid'):
        bench.run_benchmark('held_out', 4, freeze=None)


@pytest.mark.parametrize('change', ['updates', 'slots', 'cells', 'cell_order', 'seed_type', 'workers_float', 'workers_bool'])
def test_invalid_frozen_settings_fail_before_lock_creation(tmp_path, monkeypatch, change):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'RUN_ROOT', tmp_path)
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    monkeypatch.setattr(bench, 'frozen_identity', lambda _freeze: {'commit': 'fixture'})
    workers, hp, bank = 4, bench.HP, bench.BANK
    if change == 'updates':
        hp = replace(hp, updates=800.0)
    elif change == 'slots':
        bank = replace(bank, slots=16.0)
    elif change == 'cells':
        monkeypatch.setattr(bench.w31, 'CELLS', bench.w31.CELLS[:-1])
    elif change == 'cell_order':
        monkeypatch.setattr(bench.w31, 'CELLS', bench.w31.CELLS[::-1])
    elif change == 'seed_type':
        monkeypatch.setattr(bench, 'HELDOUT_SEEDS', (float(bench.HELDOUT_SEEDS[0]), *bench.HELDOUT_SEEDS[1:]))
    else:
        workers = 4.0 if change == 'workers_float' else True
    with pytest.raises(ValueError):
        bench.run_benchmark('held_out', workers, hp=hp, bank=bank, freeze='fixture', lock=str(lock))
    assert list(tmp_path.iterdir()) == []


def test_lock_rejects_alias_and_noncyclic_symlink(tmp_path, monkeypatch):
    target = tmp_path / 'target'
    target.touch()
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    assert bench.lock_is_canonical(str(lock))
    with pytest.raises(SystemExit) as blocked:
        bench.run_benchmark('held_out', 4, freeze='fixture', lock=str(tmp_path / '..' / tmp_path.name / lock.name))
    assert blocked.value.code == 2
    assert not lock.exists()
    lock.symlink_to(target)
    assert not bench.lock_is_canonical(str(lock))


def _journal_rows(seeds, per_cell=64, spans=(48, 80, 128)):
    probes = {
        arm: dict(
            bank=dict(
                n=per_cell, hits=per_cell, misses=0, bank_hit=1.0, code_offers=1, code_writes=0,
                code_displaced_defs=0, definition_offers=per_cell, definition_writes=per_cell,
            ),
            reader=dict(
                n=per_cell, correct=per_cell, hit_correct=per_cell, miss_correct=0, recall=1.0,
                unrestricted_recall=1.0, acc_given_hit=1.0, acc_given_miss=None,
            ),
        )
        for arm in bench.ARMS
    }
    cells = {
        regime: {str(load): {cell: {str(span): probes for span in spans} for cell in bench.w31.CELLS}
                 for load in bench.w31.RATIOS}
        for regime in bench.REGIMES
    }
    return [
        dict(
            seed=seed, losses={'w32': 0.5}, cells=cells, train_sec=0.0, seconds=0.0, params={'base': 1},
            cutoff={'multi_bank': 0.5}, carried_contexts=1,
        )
        for seed in seeds
    ]


@pytest.mark.parametrize(('per_cell', 'spans'), [(8, (48, 80, 128)), (64, (48, 80))])
def test_incomplete_grid_cannot_publish_from_runner_or_cli(tmp_path, monkeypatch, capsys, per_cell, spans):
    rows = _journal_rows(bench.HELDOUT_SEEDS, per_cell, spans)
    journal = tmp_path / 'recorded.rows.jsonl'
    journal.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    out = tmp_path / 'recovered.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    assert 'incomplete' in capsys.readouterr().err
    assert not out.exists()

    dev_rows = {row['seed']: row for row in _journal_rows(bench.DEV_SEEDS, per_cell, spans)}
    monkeypatch.setattr(bench, 'RUN_ROOT', tmp_path)
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor',
                        lambda max_workers, mp_context: ThreadPoolExecutor(max_workers=max_workers))
    monkeypatch.setattr(bench, 'run_job', lambda seed, *_args: dev_rows[seed])
    with pytest.raises(ValueError, match='incomplete'):
        bench.run_benchmark('dev', 1)
    assert not (tmp_path / 'dev.json').exists()


def test_cli_rebuilds_sorted_payload_and_cleans_up_on_collision(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('journal publication used workers or the lock')

    monkeypatch.setattr(bench, 'acquire_lock', forbidden)
    monkeypatch.setattr(bench, 'lock_is_canonical', forbidden)
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor', forbidden)
    journal = tmp_path / 'recorded.rows.jsonl'
    rows = _journal_rows(bench.HELDOUT_SEEDS)
    raw = ''.join(json.dumps(row) + '\n' for row in reversed(rows)).encode()
    journal.write_bytes(raw)
    out = tmp_path / 'recovered.json'
    args = ['--publish-from-journal', str(journal), '--out', str(out)]
    _main()(args)
    published = out.read_bytes()
    payload = json.loads(published)
    assert payload['status'] == 'complete'
    assert payload['rows'] == rows
    assert payload['contrasts'] == bench.paired_results(rows)
    assert payload['disclosure'] == bench.pooled_disclosure(rows)
    with pytest.raises(SystemExit) as collision:
        _main()(args)
    assert collision.value.code == 2
    stderr = capsys.readouterr().err
    assert 'File exists' in stderr and 'Traceback' not in stderr
    assert out.read_bytes() == published and journal.read_bytes() == raw
    assert set(tmp_path.iterdir()) == {out, journal}


def test_lock_is_exclusive_and_publication_is_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', '/var/tmp/tmt-w35-d52-multiscale-fix/held_out_w35_d52_multiscale_fix.lock')
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', Path('/var/tmp/tmt-w35-d52-multiscale-fix/held_out_w35_d52_multiscale_fix.lock'))
    assert bench.lock_is_canonical(bench.CANONICAL_LOCK)
    assert not bench.lock_is_canonical(bench.CANONICAL_LOCK + '/')
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', bench.DEV_SEEDS)

    def attempt(_):
        try:
            bench.acquire_lock({'commit': 'fixture'})
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(4))) == 1
    out = tmp_path / 'published.json'
    bench.publish_payload(out, {'first': True})
    with pytest.raises(bench.ValidationError):
        bench.publish_payload(out, {'second': True})
    assert out.read_bytes() == b'{\n  "first": true\n}\n'


def test_out_of_order_worker_completion_sorts_journal_before_compare(tmp_path):
    journal = tmp_path / 'held_out.rows.jsonl'
    completion = [{'seed': 41578, 'done': True}, {'seed': 41501, 'done': True}, {'seed': 41545, 'done': True}]
    journal.write_text(''.join(json.dumps(row) + '\n' for row in completion), encoding='utf-8')
    disk = bench.load_journal(journal)
    memory, aligned = bench.rows_match_journal(list(reversed(completion)), disk)
    assert [row['seed'] for row in disk] == [41501, 41545, 41578]
    assert [row['seed'] for row in memory] == [row['seed'] for row in aligned]
    with pytest.raises(ValueError, match='disagree'):
        bench.rows_match_journal(completion[:2], disk)


def test_unowned_worker_cannot_start_a_held_out_fit(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', (123,))
    monkeypatch.setattr(bench, 'train', lambda *_args, **_kwargs: pytest.fail('worker started a fit'))
    with pytest.raises(ValueError, match='outside the active'):
        bench.run_job(123, bench.HP, bench.BANK)
    bench.acquire_lock({'commit': 'fixture'})
    with pytest.raises(ValueError, match='requires the owning runner'):
        bench.run_job(123, bench.HP, bench.BANK, {'commit': 'fixture'})


def test_freeze_requires_committed_lf_bytes_and_clean_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.w31, 'ROOT', tmp_path)
    for name in bench.FROZEN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'frozen\r\n')
    status = b''

    def git(args, *, cwd):
        assert args[0] == 'git' and cwd == tmp_path
        if args[1] == 'rev-parse':
            return (bench.BASE if args[-1] == 'HEAD^' else 'commit').encode()
        if args[1] == 'diff':
            return '\n'.join(f'A\t{name}' for name in bench.FROZEN_FILES).encode()
        if args[1] == 'show':
            return b'frozen\n'
        assert args[1] == 'status'
        return status

    monkeypatch.setattr(bench.subprocess, 'check_output', git)
    identity = bench.frozen_identity('commit')
    assert identity['lf_sha256'] == dict.fromkeys(bench.FROZEN_FILES, sha256(b'frozen\n').hexdigest())
    status = b' M tracked.py'
    with pytest.raises(ValueError, match='uncommitted'):
        bench.frozen_identity('commit')
    status = b''
    (tmp_path / bench.FROZEN_FILES[0]).write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='committed LF bytes differ'):
        bench.frozen_identity('commit')


def test_holm_families_keep_unavailable_pairs_and_rank_the_placeholder_last(monkeypatch):
    def metric(row, regime, ratio, cell, arm, outcome):
        if (row, regime, ratio, cell, arm, outcome) == (
            0, bench.REGIMES[2], 0.40, 'revised', bench.CARRIED, 'acc_given_hit',
        ):
            return None
        return (row + 1) * ratio / 10 if arm == bench.MULTI else 0.0

    monkeypatch.setattr(bench, 'seed_metric', metric)
    results = bench.paired_results(list(range(8)))
    assert {name: len(rows) for name, rows in results.items()} == {
        'recall': 72, 'unrestricted_recall': 72, 'acc_given_hit': 72, 'bank_hit': 72, 'code_write_rate': 12,
    }
    for family in results.values():
        available = sorted((row for row in family if row['p_raw'] is not None), key=lambda row: row['holm_rank'])
        assert all(row['df'] == 7 and row['n'] == 8 for row in available)
        assert all(row['ci95_low'] <= row['mean_diff'] <= row['ci95_high'] for row in available)
        adjusted = [row['p_holm'] for row in available]
        assert adjusted == sorted(adjusted)
        assert available[-1]['holm_rank'] <= len(family)
    missing = [row for row in results['acc_given_hit'] if row['p_raw'] is None]
    assert len(missing) == 1 and missing[0]['n'] == 7 and missing[0]['p_holm'] is None


def test_script_import_does_not_execute_the_benchmark():
    assert callable(_main())


def test_unwitnessed_admitted_byte_scores_zero():
    rng = random.Random(0)
    branch = bytes(byte for _ in range(400) for byte in (5, 10 + rng.randrange(4)))
    writer = BranchProfile([branch])
    probe = bytes([1, 2, 3, 4, 10])
    scores = writer.offers([probe], len(probe))
    assert float(scores[0, -1].item()) == 0.0
    witnessed = bytes([1, 2, 3, 5, 10])
    assert float(writer.offers([witnessed], len(witnessed))[0, -1].item()) == 1.0


def test_uint32_slot_zero_does_not_wrap():
    mx.random.seed(7)
    reader = MultiScaleReader(32, 8)
    tokens = mx.array([[4] * 3 + [1, 2] + [4] * 23 + [3, 5]])
    positions = mx.array([[27]], dtype=mx.uint32)
    rarity = mx.array([0.0] + [1.0] * 31)
    slots_u = mx.array([[[0, 4]]], dtype=mx.uint32)
    slots_i = mx.array([[[0, 4]]], dtype=mx.int32)
    valid = mx.ones(slots_u.shape, dtype=mx.bool_)
    unsigned = reader.attention_logits(tokens, positions, slots_u, valid, rarity)
    signed = reader.attention_logits(tokens, positions, slots_i, valid, rarity)
    assert mx.allclose(unsigned, signed).item()


def test_sequence_subclass_is_rejected_before_the_lock(tmp_path, monkeypatch):
    class SeedList(list):
        pass

    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', lock)
    monkeypatch.setattr(bench, 'RUN_ROOT', tmp_path)
    monkeypatch.setattr(bench, 'HELDOUT_SEEDS', SeedList(bench._FROZEN_SEEDS))
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    with pytest.raises(ValueError, match='tuple or list'):
        bench.run_benchmark('held_out', 4, freeze='fixture', lock=str(lock))
    assert list(tmp_path.iterdir()) == []


def test_missing_metric_key_exits_before_publication(tmp_path, capsys):
    rows = _journal_rows(bench.HELDOUT_SEEDS)
    del rows[0]['cells'][bench.REGIMES[0]]['0.0']['K8']['48'][bench.ARMS[0]]['reader']['miss_correct']
    journal = tmp_path / 'recorded.rows.jsonl'
    journal.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    out = tmp_path / 'recovered.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    assert 'missing metric keys' in capsys.readouterr().err
    assert not out.exists()


def test_publish_rejects_nonfinite_and_lock_collisions(tmp_path, capsys):
    rows = _journal_rows(bench.HELDOUT_SEEDS)
    journal = tmp_path / 'recorded.rows.jsonl'
    journal.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    payload = bench.rebuild_from_journal(journal)
    payload['rows'][0]['losses'] = {'w32': float('nan')}
    out = tmp_path / 'nan.json'
    with pytest.raises(ValueError, match='non-finite'):
        bench.publish_payload(out, payload)
    assert not out.exists()
    lock = bench.CANONICAL_LOCK
    for target in (lock, str(Path(lock).parent), lock + '/child'):
        with pytest.raises(SystemExit) as rejected:
            _main()(['--publish-from-journal', str(journal), '--out', target])
        assert rejected.value.code == 2
    dangling = tmp_path / 'dangling-out'
    dangling.symlink_to(lock)
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(dangling)])
    assert rejected.value.code == 2
    assert 'collides' in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == {journal, dangling}


def test_output_collision_is_rejected_before_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(tmp_path))
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', tmp_path)
    monkeypatch.setattr(bench, 'RUN_ROOT', tmp_path)
    monkeypatch.setattr(bench.os, 'nice', lambda _delta: 10)
    monkeypatch.setattr(bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='-Microsoft'))
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    monkeypatch.setattr(bench, 'frozen_identity', lambda _freeze: {'commit': 'fixture'})
    monkeypatch.setattr(bench, 'acquire_lock', lambda *args, **kwargs: pytest.fail('lock acquired'))
    with pytest.raises(SystemExit) as rejected:
        bench.run_benchmark('held_out', 4, freeze='fixture', lock=str(tmp_path))
    assert rejected.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_resolve_pinned_lock_rejects_parent_segments_and_cycles(tmp_path, monkeypatch):
    lock = tmp_path / 'held_out.lock'
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(lock))
    assert bench.resolve_pinned_lock(str(lock)) == lock
    alias = str(tmp_path / '..' / tmp_path.name / lock.name)
    with pytest.raises(ValueError, match='parent'):
        bench.resolve_pinned_lock(alias)
    left = tmp_path / 'left'
    right = tmp_path / 'right'
    left.symlink_to(right)
    right.symlink_to(left)
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', str(left))
    with pytest.raises(ValueError, match='cycle|symlink'):
        bench.resolve_pinned_lock(str(left))


# --- Post-audit remediation (Note 1) ---------------------------------------------------------


def _span_row(spans):
    """A row whose first cell holds the given (hits, hit_correct) pairs for every arm."""
    def score(hits, hit_correct):
        return dict(
            bank=dict(hits=hits, n=64), reader=dict(hit_correct=hit_correct, n=64),
        )

    cells = {bench.REGIMES[0]: {'0.0': {'K8': {
        str(index): {arm: score(hits, correct) for arm in bench.ARMS}
        for index, (hits, correct) in enumerate(spans)
    }}}}
    return dict(seed=1, cells=cells)


def test_conditional_accuracy_is_the_equal_span_mean_and_pooled_is_kept():
    row = _span_row([(1, 1), (3, 0), (0, 0)])
    args = (row, bench.REGIMES[0], 0.0, 'K8', bench.MULTI)
    assert bench.seed_metric(*args, 'acc_given_hit') == pytest.approx(0.5)
    assert bench.seed_metric(*args, 'acc_given_hit_pooled') == pytest.approx(0.25)
    undefined = _span_row([(0, 0), (0, 0)])
    args = (undefined, bench.REGIMES[0], 0.0, 'K8', bench.MULTI)
    assert bench.seed_metric(*args, 'acc_given_hit') is None
    assert bench.seed_metric(*args, 'acc_given_hit_pooled') is None


def test_conditional_reconciliation_reports_every_changed_decision(monkeypatch):
    def metric(row, regime, ratio, cell, arm, outcome):
        if outcome == 'acc_given_hit_pooled':
            return 0.01 * (row % 2) if arm == bench.MULTI else 0.01 * ((row + 1) % 2)
        return 0.5 + 0.001 * (row % 3) if arm == bench.MULTI else 0.0

    monkeypatch.setattr(bench, 'seed_metric', metric)
    result = bench.conditional_reconciliation(list(range(8)))
    assert {name: len(family) for name, family in result['families'].items()} == {
        'equal_span': 72, 'hit_weighted': 72,
    }
    assert result['decision_changes']
    for change in result['decision_changes']:
        assert change['equal_span_rejects'] != change['hit_weighted_rejects']


def test_invalid_slot_placeholder_predecessor_cannot_suppress_a_valid_overlap_match():
    mx.random.seed(3)
    reader = MultiScaleReader(32, 8)
    # Slot 0 is invalid and its placeholder predecessor is tokens[0] == 7, the query byte.
    tokens = mx.array([[7, 1, 3, 2, 5, 1, 1, 1, 3, 1, 1, 7]])
    positions = mx.array([[11]])
    slots = mx.array([[[0, 4]]], dtype=mx.int32)
    valid = mx.array([[[False, True]]])
    rarity = mx.array([0.0] * 3 + [1.0] + [0.0] * 28)
    windows = ending_windows(tokens)
    rows = mx.arange(1)[:, None]
    slot_rows = mx.arange(1)[:, None, None]
    pred_at = mx.maximum(slots.astype(mx.int64) - 1, 0)
    for identity in (True, False):
        teacher = teacher_index(
            windows[rows, positions], windows[slot_rows, pred_at], tokens[rows, positions],
            tokens[slot_rows, pred_at], slots, valid, rarity, identity=identity,
        )
        logits = reader.attention_logits(tokens, positions, slots, valid, rarity, identity=identity)
        assert teacher.tolist() == [[1]]
        assert mx.argmax(logits, axis=-1).tolist() == teacher.tolist()
        assert logits[0, 0, 0].item() == -1e9


def test_dev_distillation_audit_has_no_teacher_attention_mismatch_and_refuses_held_out():
    with pytest.raises(ValueError, match='development'):
        bench.dev_distillation_audit(bench.HELDOUT_SEEDS[0])
    with pytest.raises(ValueError, match='development'):
        bench.dev_final_query_audit(bench.HELDOUT_SEEDS[0])
    result = bench.dev_distillation_audit(11)
    assert result['positions'] > 0
    assert result['bag_mismatch'] == result['identity_mismatch'] == 0


def _write_rows(tmp_path, rows, name='recorded.rows.jsonl'):
    journal = tmp_path / name
    journal.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return journal


def _leaf(rows, kind):
    return rows[0]['cells'][bench.REGIMES[0]]['0.0']['K8']['48'][bench.ARMS[0]][kind]


def _corrupt(change):
    rows = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    bank, reader = _leaf(rows, 'bank'), _leaf(rows, 'reader')
    if change == 'extra_row_key':
        rows[0]['extra'] = 1
    elif change == 'missing_row_key':
        del rows[0]['losses']
    elif change == 'extra_metric_key':
        bank['surprise'] = 1
    elif change == 'bool_hits':
        bank['hits'] = True
    elif change == 'float_hits':
        bank['hits'] = 64.0
    elif change == 'negative_hits':
        bank['hits'], bank['misses'] = -1, 65
    elif change == 'hits_above_n':
        bank['hits'], bank['misses'] = 65, -1
    elif change == 'negative_correct':
        reader['correct'] = -1
    elif change == 'hit_correct_above_hits':
        reader['hit_correct'], reader['correct'] = 65, 65
    elif change == 'rate_disagrees':
        bank['bank_hit'] = 1.0 - 1e-6
    elif change == 'conditional_rate_disagrees':
        reader['acc_given_hit'] = 0.5
    elif change == 'undefined_rate_not_none':
        reader['acc_given_miss'] = 0.0
    elif change == 'nan_rate':
        bank['bank_hit'] = float('nan')
    elif change == 'string_count':
        reader['n'] = '64'
    elif change == 'non_object_row':
        rows[0] = [1, 2, 3]
    return rows


@pytest.mark.parametrize('change', [
    'extra_row_key', 'missing_row_key', 'extra_metric_key', 'bool_hits', 'float_hits', 'negative_hits',
    'hits_above_n', 'negative_correct', 'hit_correct_above_hits', 'rate_disagrees',
    'conditional_rate_disagrees', 'undefined_rate_not_none', 'nan_rate', 'string_count', 'non_object_row',
])
def test_journal_validation_exits_two_without_a_traceback_or_output(tmp_path, capsys, change):
    journal = _write_rows(tmp_path, _corrupt(change))
    out = tmp_path / 'recovered.json'
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(out)])
    assert rejected.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == {journal}


def test_journal_validation_accepts_a_rate_within_tolerance_and_rejects_bad_lines(tmp_path, capsys):
    rows = _journal_rows(bench.HELDOUT_SEEDS)
    rows = json.loads(json.dumps(rows))
    _leaf(rows, 'bank')['bank_hit'] = 1.0 - 1e-12
    journal = _write_rows(tmp_path, rows)
    _main()(['--publish-from-journal', str(journal), '--out', str(tmp_path / 'ok.json')])
    for name, text in (('bad.jsonl', '{not json}\n'), ('nan.jsonl', '{"seed": NaN}\n'), ('list.jsonl', '[1]\n')):
        bad = tmp_path / name
        bad.write_text(text, encoding='utf-8')
        with pytest.raises(SystemExit) as rejected:
            _main()(['--publish-from-journal', str(bad), '--out', str(tmp_path / f'{name}.json')])
        assert rejected.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err
    assert not list(tmp_path.glob('*.json.json'))


def test_publisher_never_overwrites_and_never_calls_replace(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.os, 'replace', lambda *_args: pytest.fail('publisher used os.replace'))
    out = tmp_path / 'published.json'
    bench.publish_payload(out, {'first': True})
    with pytest.raises(bench.ValidationError, match='File exists'):
        bench.publish_payload(out, {'second': True})
    assert out.read_bytes() == b'{\n  "first": true\n}\n'
    dangling = tmp_path / 'dangling.json'
    dangling.symlink_to(tmp_path / 'nowhere.json')
    with pytest.raises(bench.ValidationError):
        bench.publish_payload(dangling, {'third': True})
    assert not (tmp_path / 'nowhere.json').exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ['dangling.json', 'published.json']


def test_concurrent_publishers_keep_exactly_the_first_result(tmp_path):
    out = tmp_path / ('x' * 230 + '.json')

    def attempt(index):
        try:
            bench.publish_payload(out, {'writer': index})
            return index
        except bench.ValidationError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [value for value in pool.map(attempt, range(8)) if value is not None]
    assert len(winners) == 1
    assert json.loads(out.read_bytes()) == {'writer': winners[0]}
    assert [path.name for path in tmp_path.iterdir()] == [out.name]


def test_publisher_cleans_its_staging_file_when_the_link_fails(tmp_path, monkeypatch):
    def broken(*_args):
        raise OSError('link failed')

    monkeypatch.setattr(bench.os, 'link', broken)
    with pytest.raises(OSError, match='link failed'):
        bench.publish_payload(tmp_path / 'out.json', {'a': 1})
    assert list(tmp_path.iterdir()) == []


def test_preflight_inspects_every_prefix_and_rejects_unsafe_destinations(tmp_path, monkeypatch):
    target = tmp_path / 'dir'
    target.mkdir()
    (target / 'file').write_text('x')
    (tmp_path / 'link').symlink_to(target)
    (tmp_path / 'dangling').symlink_to(tmp_path / 'nowhere')
    (tmp_path / 'loop_a').symlink_to(tmp_path / 'loop_b')
    (tmp_path / 'loop_b').symlink_to(tmp_path / 'loop_a')
    for bad, match in (
        (tmp_path / 'dir' / 'file', 'File exists'),
        (tmp_path / 'link' / 'new.json', 'symlink'),
        (tmp_path / 'dangling', 'symlink'),
        (tmp_path / 'loop_a', 'symlink'),
        (tmp_path / 'dir' / 'file' / 'new.json', 'non-directory'),
        (f'{tmp_path}/dir/../new.json', 'parent'),
        (tmp_path / ('n' * 300), 'too long'),
    ):
        with pytest.raises(bench.ValidationError, match=match):
            bench.preflight_new_path(bad)
    assert bench.preflight_new_path(tmp_path / 'missing' / 'deeper' / 'new.json').name == 'new.json'
    seen = []
    real = bench.os.lstat
    monkeypatch.setattr(bench.os, 'lstat', lambda path: (seen.append(Path(path)), real(path))[1])
    bench.preflight_new_path(tmp_path / 'a' / 'b' / 'c')
    assert [path.name for path in seen][-3:] == ['a', 'b', 'c']


def test_cli_rejects_an_output_behind_a_symlink_before_publishing(tmp_path, capsys):
    real = tmp_path / 'real'
    real.mkdir()
    (tmp_path / 'alias').symlink_to(real)
    journal = _write_rows(tmp_path, _journal_rows(bench.HELDOUT_SEEDS))
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(tmp_path / 'alias' / 'out.json')])
    assert rejected.value.code == 2
    assert 'symlink' in capsys.readouterr().err
    assert list(real.iterdir()) == []


# --- Post-audit remediation (Note 2) ---------------------------------------------------------


def _perturb_arm(rows, arm, delta):
    for row in rows:
        for regime in row['cells'].values():
            for load in regime.values():
                for cell in load.values():
                    for span in cell.values():
                        span[arm]['bank']['bank_hit'] -= delta
                        span[arm]['reader']['recall'] -= delta


def test_cached_rates_within_tolerance_cannot_move_any_contrast(tmp_path):
    clean = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    rows = json.loads(json.dumps(clean))
    _perturb_arm(rows, bench.MULTI, 1e-12)  # 1.0 - 1e-12 passes the 1e-9 consistency check
    baseline = bench.rebuild_from_journal(_write_rows(tmp_path, clean, 'clean.rows.jsonl'))
    perturbed = bench.rebuild_from_journal(_write_rows(tmp_path, rows, 'perturbed.rows.jsonl'))
    assert perturbed['contrasts'] == baseline['contrasts']
    assert perturbed['decisions'] == baseline['decisions']
    assert perturbed['disclosure'] == baseline['disclosure']
    for metric in ('bank_hit', 'recall'):
        assert perturbed['contrasts'][metric]
        for item in perturbed['contrasts'][metric]:
            assert item['mean_diff'] == 0.0
            assert item['p_raw'] == 1.0 and item['p_holm'] == 1.0
    published = [
        item for item in perturbed['decisions']['multi_minus_baseline'] if item['metric'] in ('bank_hit', 'recall')
    ]
    assert published
    for item in published:
        assert item['mean_diff'] == 0.0 and item['p_raw'] == 1.0 and item['p_holm'] == 1.0
        assert item['improved'] is False
    for regime in bench.REGIMES:
        for cell in bench.PRIMARY_CELLS:
            row = rows[0]
            assert bench.seed_metric(row, regime, 0.0, cell, bench.MULTI, 'recall') == 1.0
            assert bench.seed_metric(row, regime, 0.0, cell, bench.MULTI, 'bank_hit') == 1.0


def _path_with_sibling_overflow(tmp_path, name='o.json'):
    """A destination of exactly PATH_MAX - 0 bytes whose fixed-width staging sibling is longer."""
    target = 4095 - len(name) - 1
    parent = str(tmp_path)
    while target - len(parent) > 201:
        parent += '/' + 'd' * 200
    parent += '/' + 'p' * (target - len(parent) - 1)
    out = f'{parent}/{name}'
    assert len(out.encode()) == 4095
    return out


def test_preflight_rejects_a_staging_sibling_beyond_path_max(tmp_path):
    out = _path_with_sibling_overflow(tmp_path)
    with pytest.raises(bench.W35ValidationError, match='too long'):
        bench.preflight_new_path(out)
    assert not Path(out).parent.exists()


@pytest.mark.parametrize('text', ['/tmp/\ud800/out.json', '/tmp/ok/\udfff.json'])
def test_unpaired_surrogate_paths_raise_a_clean_validation_error(tmp_path, monkeypatch, text):
    monkeypatch.setattr(bench, 'acquire_lock', lambda *args, **kwargs: pytest.fail('lock acquired'))
    with pytest.raises(bench.W35ValidationError, match='encodable'):
        bench.preflight_new_path(text)
    with pytest.raises(bench.W35ValidationError):
        bench.publish_payload(text, {})
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', text)
    with pytest.raises(bench.W35ValidationError, match='encodable'):
        bench.resolve_pinned_lock(text)
    assert not bench.lock_is_canonical(text)


# --- Post-audit remediation (Note 3) ---------------------------------------------------------


def _perturb_unrestricted(rows, arm, delta):
    for row in rows:
        for regime in row['cells'].values():
            for load in regime.values():
                for cell in load.values():
                    for span in cell.values():
                        span[arm]['reader']['unrestricted_recall'] -= delta


def test_unrestricted_recall_within_tolerance_cannot_move_any_contrast_or_disclosure(tmp_path):
    clean = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    rows = json.loads(json.dumps(clean))
    _perturb_unrestricted(rows, bench.MULTI, 1e-12)  # 1.0 - 1e-12 still passes the 1e-9 k/n check
    baseline = bench.rebuild_from_journal(_write_rows(tmp_path, clean, 'clean.rows.jsonl'))
    perturbed = bench.rebuild_from_journal(_write_rows(tmp_path, rows, 'perturbed.rows.jsonl'))
    assert perturbed['contrasts'] == baseline['contrasts']
    assert perturbed['decisions'] == baseline['decisions']
    assert perturbed['disclosure'] == baseline['disclosure']
    assert perturbed['contrasts']['unrestricted_recall']
    for item in perturbed['contrasts']['unrestricted_recall']:
        assert item['mean_diff'] == 0.0
        assert item['p_raw'] == 1.0 and item['p_holm'] == 1.0
    for regime in bench.REGIMES:
        for cell in bench.PRIMARY_CELLS:
            assert bench.seed_metric(rows[0], regime, 0.0, cell, bench.MULTI, 'unrestricted_recall') == 1.0


@pytest.mark.parametrize('value', [0.5 + 1e-3, 1.0 - 1e-6, 0.5 / 3, 0.5000000596046448])
def test_unrestricted_recall_that_is_not_k_over_n_is_rejected(tmp_path, value):
    rows = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    _leaf(rows, 'reader')['unrestricted_recall'] = value
    with pytest.raises(bench.W35ValidationError, match='unrestricted_recall is not k/n'):
        bench.rebuild_from_journal(_write_rows(tmp_path, rows))


def _scores_for(n, k, unrestricted):
    bank = dict(n=n, hits=n, misses=0, code_offers=0, code_writes=0, code_displaced_defs=0,
                definition_offers=0, definition_writes=0, bank_hit=1.0)
    reader = dict(n=n, correct=k, hit_correct=k, miss_correct=0, recall=k / n, acc_given_hit=k / n,
                  acc_given_miss=None, unrestricted_recall=unrestricted)
    return bank, reader


@pytest.mark.parametrize('n', [12, 64])
def test_every_float32_mx_mean_unrestricted_recall_is_accepted(n):
    for k in range(n + 1):
        value = mx.mean(mx.array([True] * k + [False] * (n - k))).item()
        bank, reader = _scores_for(n, k, value)
        bench._check_scores(bank, reader, 'test')


@pytest.mark.parametrize('n', [12, 64])
def test_unrestricted_recall_count_above_correct_is_rejected(n):
    bank, reader = _scores_for(n, 0, 1.0)
    with pytest.raises(bench.W35ValidationError, match='unrestricted_recall exceeds four-choice correct count'):
        bench._check_scores(bank, reader, 'test')
    bank, reader = _scores_for(n, 3, 4 / n)
    with pytest.raises(bench.W35ValidationError, match='unrestricted_recall exceeds four-choice correct count'):
        bench._check_scores(bank, reader, 'test')


@pytest.mark.parametrize('n', [12, 64])
def test_unrestricted_recall_count_at_or_below_correct_passes(n):
    for correct in range(n + 1):
        for k_unres in {0, max(correct - 1, 0), correct}:
            for value in (k_unres / n, mx.mean(mx.array([True] * k_unres + [False] * (n - k_unres))).item()):
                bank, reader = _scores_for(n, correct, value)
                bench._check_scores(bank, reader, 'test')


def _set_correct_zero(rows):
    reader = _leaf(rows, 'reader')
    reader.update(correct=0, hit_correct=0, miss_correct=0, recall=0.0, acc_given_hit=0.0, unrestricted_recall=1.0)


def test_unrestricted_recall_above_correct_is_rejected_by_rebuild(tmp_path):
    rows = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    _set_correct_zero(rows)
    with pytest.raises(bench.W35ValidationError, match='unrestricted_recall exceeds four-choice correct count'):
        bench.rebuild_from_journal(_write_rows(tmp_path, rows))


def test_cli_exits_two_when_unrestricted_recall_exceeds_correct(tmp_path, capsys):
    rows = json.loads(json.dumps(_journal_rows(bench.HELDOUT_SEEDS)))
    _set_correct_zero(rows)
    journal = _write_rows(tmp_path, rows)
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', str(tmp_path / 'out.json')])
    assert rejected.value.code == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err
    assert 'unrestricted_recall exceeds four-choice correct count' in err


@pytest.mark.parametrize('n,value', [(12, 1 / 12 + 1e-6), (12, 1.0 - 1e-6), (12, 0.5 + 1e-3), (64, 0.5 / 3),
                                     (64, 0.5000000596046448), (12, 0.9166670441627502)])
def test_off_grid_unrestricted_recall_is_still_rejected_for_float32_support(n, value):
    bank, reader = _scores_for(n, 1, value)
    with pytest.raises(bench.W35ValidationError, match='unrestricted_recall is not k/n'):
        bench._check_scores(bank, reader, 'test')


SURROGATES = ['\ud800', '\udc80', '\udcff', '\udfff']


@pytest.mark.parametrize('char', SURROGATES)
def test_every_utf16_surrogate_is_rejected_for_output_and_lock_paths(tmp_path, monkeypatch, char):
    text = f'/tmp/ok/{char}x.json'
    with pytest.raises(bench.W35ValidationError, match='encodable'):
        bench.preflight_new_path(text)
    with pytest.raises(bench.W35ValidationError, match='encodable'):
        bench.preflight_new_path(Path(text))
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', text)
    with pytest.raises(bench.W35ValidationError, match='encodable'):
        bench.resolve_pinned_lock(text)
    assert not bench.lock_is_canonical(text)


@pytest.mark.parametrize('char', SURROGATES)
def test_cli_exits_two_for_surrogate_output_and_lock_paths(tmp_path, capsys, char):
    journal = _write_rows(tmp_path, _journal_rows(bench.HELDOUT_SEEDS))
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', f'{tmp_path}/{char}.json'])
    assert rejected.value.code == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err
    assert 'output is not encodable as a filesystem path' in err
    with pytest.raises(SystemExit) as rejected:
        _main()(['--mode', 'held_out', '--freeze', 'x', '--lock', f'/tmp/{char}.lock'])
    assert rejected.value.code == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err
    assert 'lock path is not encodable as a filesystem path' in err
    assert 'held-out mode requires the canonical --lock path' not in err


@pytest.mark.parametrize('char', SURROGATES)
def test_surrogate_lock_gets_the_encodability_diagnostic_before_the_canonical_check(char):
    text = f'/tmp/{char}.lock'
    with pytest.raises(bench.W35ValidationError, match='^lock path is not encodable as a filesystem path$'):
        bench.check_lock_text(text)
    with pytest.raises(bench.W35ValidationError, match='^lock path is not encodable as a filesystem path$'):
        bench.resolve_pinned_lock(text)
    assert not bench.lock_is_canonical(text)


@pytest.mark.parametrize('leafless', ['/', '.'])
def test_leafless_destinations_are_rejected_before_any_sibling_is_built(tmp_path, capsys, leafless):
    full = 'output must name a file, not a root or current directory'
    with pytest.raises(bench.W35ValidationError, match=f'^{full}$'):
        bench.preflight_new_path(leafless)
    with pytest.raises(bench.W35ValidationError, match=f'^{full}$'):
        bench.write_json_excl(leafless, {})
    with pytest.raises(bench.W35ValidationError, match=f'^{full}$'):
        bench.publish_payload(leafless, {})
    journal = _write_rows(tmp_path, _journal_rows(bench.HELDOUT_SEEDS))
    with pytest.raises(SystemExit) as rejected:
        _main()(['--publish-from-journal', str(journal), '--out', leafless])
    assert rejected.value.code == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err
    # argparse prints "<prog>: error: <message>"; the whole line must be exactly that, with nothing after it.
    assert any(re.fullmatch(rf'[^:]+: error: {re.escape(full)}', line) for line in err.splitlines())
    assert 'collides with the held-out lock' not in err


def test_write_json_excl_never_unlinks_an_occupied_staging_name(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.secrets, 'token_hex', lambda size: '0' * 16)
    occupied = tmp_path / '.w35-0000000000000000.tmp'
    occupied.write_text('someone else', encoding='utf-8')
    with pytest.raises(FileExistsError):
        bench.write_json_excl(tmp_path / 'out.json', {})
    assert occupied.read_text(encoding='utf-8') == 'someone else'
    assert not (tmp_path / 'out.json').exists()
