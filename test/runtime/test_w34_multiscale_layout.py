from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import math
import random

import mlx.core as mx
import pytest

import importlib.util
from pathlib import Path

from tmt.model.w32b_retention_neural import NeuralReader
from tmt.model.w33_generalized_kv import ContextReader, ContextSurprise
from tmt.model.w34_multiscale_kv import (
    CONTEXT, BranchProfile, MultiScaleReader, teacher_index,
)
from tmt.runtime import w34_multiscale_layout as bench


def _main():
    path = Path(bench.__file__).resolve().parents[3] / 'scripts' / 'w34_multiscale_layout_run.py'
    spec = importlib.util.spec_from_file_location('w34_multiscale_layout_run', path)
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
    source = Path(importlib.util.find_spec('tmt.model.w34_multiscale_kv').origin).read_text(encoding='utf-8')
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
        bench.run_benchmark('held_out', 1, freeze=None)


def test_lock_is_exclusive_and_publication_is_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'CANONICAL_LOCK', '/var/tmp/tmt-w34-d52-multiscale-kv/held_out.lock')
    monkeypatch.setattr(bench, 'HELDOUT_LOCK', Path('/var/tmp/tmt-w34-d52-multiscale-kv/held_out.lock'))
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
    bench.w31.publish_output(out, {'first': True})
    with pytest.raises(FileExistsError):
        bench.w31.publish_output(out, {'second': True})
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
