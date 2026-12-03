from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import math
import random
from types import SimpleNamespace

import mlx.core as mx
import pytest

import importlib.util
from pathlib import Path

from tmt.model.w32b_retention_neural import NeuralReader
from tmt.model.w33_generalized_kv import (
    CONTEXT, ContextReader, ContextSurprise, ending_windows, teacher_index,
)
from tmt.runtime import w33_layout_generalization as bench


def _main():
    path = Path(bench.__file__).resolve().parents[3] / 'scripts' / 'w33_layout_generalization_run.py'
    spec = importlib.util.spec_from_file_location('w33_layout_generalization_run', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_surprise_is_renaming_invariant_and_causal():
    data = [b'abcd', b'abce', b'abcf', b'bbcg'] * 40
    permutation = bytes(reversed(range(256)))
    writer = ContextSurprise(data)
    renamed = ContextSurprise([stream.translate(permutation) for stream in data])
    prefix = b'abcd'
    longer = prefix + b'efgg'
    scores = writer.offers([prefix], len(prefix))
    assert mx.array_equal(scores, writer.offers([longer], len(longer))[:, :len(prefix)]).item()
    assert mx.allclose(
        scores, renamed.offers([prefix.translate(permutation)], len(prefix)),
    ).item()
    writer.fit_cutoff([longer * 4], window=2, rate=0.12)
    renamed.fit_cutoff([longer.translate(permutation) * 4], window=2, rate=0.12)
    assert writer.cutoff == pytest.approx(renamed.cutoff)
    assert writer.rarity[0] == 0.0


def test_model_source_has_no_grammar_literals():
    source = Path(importlib.util.find_spec('tmt.model.w33_generalized_kv').origin).read_text(encoding='utf-8')
    for token in ('~', '?', ';', 'def', 'set', 'get', 'ABCDEFG'):
        assert repr(token) not in source
    assert 'range(65' not in source


def test_context_teacher_uses_shared_bag_not_the_preceding_byte():
    common = bytes([8, 1, 2, 3, 4, 20, 21]) * 80
    writer = ContextSurprise([common, b'\n'])
    rarity = mx.array(writer.rarity)
    tokens = mx.array([[8, 8, 10, 1, 2, 20, 8, 11, 3, 4, 21, 8, 10]])
    windows = ending_windows(tokens, CONTEXT)
    slots = mx.array([[[5, 10]]])
    valid = mx.ones(slots.shape, dtype=mx.bool_)
    slot_windows = mx.stack([windows[:, 4], windows[:, 9]], axis=1)[:, None, :, :]
    choice = teacher_index(windows[:, 12:13], slot_windows, slots, valid, rarity)
    assert int(choice.item()) == 0
    query = int(tokens[0, 12].item())
    assert int(tokens[0, 4].item()) != query
    assert int(tokens[0, 9].item()) != query
    assert int(tokens[0, 5].item()) == 20


def test_context_address_splits_keys_that_share_a_predecessor():
    mx.random.seed(7)
    carried = NeuralReader(32, 8)
    context = ContextReader(32, 8)
    rarity = mx.array([0.0] + [1.0] * 31)
    tokens = mx.array([[5, 9, 7, 9, 4]])
    previous = mx.concatenate([mx.zeros_like(tokens[:, :1]), tokens[:, :-1]], axis=1)
    carried_address = carried.keys()[previous]
    assert mx.allclose(carried_address[:, 2], carried_address[:, 4]).item()
    context_address = context.addresses(tokens, rarity)
    assert not mx.allclose(context_address[:, 2], context_address[:, 4]).item()


def test_broken_layouts_keep_the_span_and_move_the_key_off_the_predecessor():
    seen = set()
    for regime in bench.REGIMES[1:]:
        for cell in bench.w31.CELLS:
            for span in bench.w31.SPANS:
                episode = bench.episode_nonadjacent(
                    random.Random(span + len(cell)), random.Random(span + 9), span, cell, 0.4,
                    answer='3', regime=regime,
                )
                assert len(episode.code) == len(episode.text)
                assert episode.queries[0] - episode.value == span
                assert episode.text[episode.value:episode.value + 1] == b'3'
                distance = next(
                    offset for offset in range(1, 5)
                    if 65 <= episode.text[episode.value - offset] <= 90
                )
                seen.add(distance)
                assert distance in (2, 3, 4)
                assert episode.text[episode.queries[0]:episode.queries[0] + 1] == b':'
                assert episode.text[episode.value - 1:episode.value] != episode.text[episode.queries[0]:episode.queries[0] + 1]
    assert seen == {2, 3, 4}
    adjacent = bench.w31.episode(random.Random(5), random.Random(6), 48, 'K16', 0.0, answer='2')
    assert adjacent.text[adjacent.value - 1:adjacent.value] == adjacent.text[adjacent.queries[0]:adjacent.queries[0] + 1]
    overlap = bench.episode_nonadjacent(
        random.Random(1), random.Random(2), 48, 'K8', 1.0, answer='1', regime=bench.REGIMES[2],
    )
    coded = bytes(byte for byte, mark in zip(overlap.text, overlap.code) if mark)
    assert any(byte in coded for byte in b'=;') and any(65 <= byte <= 90 for byte in coded)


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
    _, _, _, _, _, losses, params = bench.train(11, replace(bench.HP, updates=2), bench.BANK)
    assert params['additional'] > params['base'] or params['additional'] > 0
    assert params['additional'] != params['carried_reader'] or params['additional'] > 0
    assert set(losses) == {
        'w32', 'carried_representation', 'carried_distillation', 'context_representation', 'context_distillation',
    }
    assert all(math.isfinite(value) for value in losses.values())


def test_readers_and_traces_ignore_future_bytes_and_provenance(monkeypatch):
    episode = bench.episode_nonadjacent(
        random.Random(11), random.Random(22), 48, 'revised', 0.4, answer='4', regime=bench.REGIMES[1],
    )
    base = bench.w32.build_model(11, bench.HP)
    vocab = base.encoder.embed.weight.shape[0]
    readers = {bench.ARMS[0]: NeuralReader(vocab, 16), bench.ARMS[1]: ContextReader(vocab, 16)}
    raw = [episode.text] * 30
    writers = {bench.ARMS[0]: bench.TransitionUtility(raw), bench.ARMS[1]: ContextSurprise(raw)}
    writers[bench.ARMS[1]].fit_cutoff(raw, 8, 0.12)
    banks = {
        bench.ARMS[0]: bench.BANK,
        bench.ARMS[1]: replace(bench.BANK, cutoff=writers[bench.ARMS[1]].cutoff),
    }
    rarity = bench._rarity(writers[bench.ARMS[1]], vocab)
    prefix = episode.text[:-1]
    position = mx.array([[len(prefix) - 1]])

    def at(stream):
        tokens = bench.w31.pad_tokens([stream])
        logits, _info = bench.w31.forward(base, tokens, position)
        rows = mx.arange(1)[:, None]
        outputs, traces = {}, {}
        for arm in bench.ARMS:
            trace = bench.bank_trace(arm, writers[arm], readers[arm], banks[arm], [stream], tokens, rarity)
            slot, live = trace['index'][rows, position], trace['valid'][rows, position]
            if arm == bench.ARMS[0]:
                outputs[arm] = readers[arm](logits, tokens, position, slot, live)
            else:
                outputs[arm] = readers[arm](logits, tokens, position, slot, live, rarity)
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
    monkeypatch.setattr(ContextReader, 'distillation_loss', lambda *args, **kwargs: pytest.fail('distilled at inference'))
    monkeypatch.setattr(NeuralReader, 'distillation_loss', lambda *args, **kwargs: pytest.fail('distilled at inference'))
    original = bench.probe_cell(base, readers, writers, banks, rarity, [ScoreOnly(episode)])
    altered = bench.probe_cell(base, readers, writers, banks, rarity, [ScoreOnly(changed_episode)])
    for arm in bench.ARMS:
        assert mx.array_equal(capture[0][0][arm], capture[1][0][arm]).item()
        assert original[arm]['bank']['definition_offers'] > altered[arm]['bank']['definition_offers']
        assert original[arm]['bank']['code_offers'] < altered[arm]['bank']['code_offers']
        assert math.isfinite(original[arm]['reader']['recall'])


def test_lock_is_canonical_exclusive_and_publication_recomputes(tmp_path, monkeypatch):
    main = _main()
    with pytest.raises(SystemExit) as bad:
        main(['--mode', 'held_out', '--lock', str(tmp_path / 'held_out.lock'), '--freeze', 'abc'])
    assert bad.value.code == 2
    with pytest.raises(SystemExit) as relative:
        main(['--mode', 'held_out', '--lock', 'held_out.lock', '--freeze', 'abc'])
    assert relative.value.code == 2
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


def test_out_of_order_journal_is_published_and_rebuilds_without_workers(tmp_path, monkeypatch):
    def fake_job(seed, *_args):
        cells = {}
        for regime in bench.REGIMES:
            cells[regime] = {}
            for ratio in bench.w31.RATIOS:
                cells[regime][str(ratio)] = {}
                for cell in bench.w31.CELLS:
                    arms = {}
                    for arm in bench.ARMS:
                        correct = 3 if arm == bench.ARMS[1] else bench.DEV_SEEDS.index(seed) + 1
                        arms[arm] = dict(
                            bank=dict(hits=4, bank_hit=1.0, code_offers=int(ratio > 0), code_writes=0),
                            reader=dict(n=4, correct=correct, hit_correct=correct,
                                        recall=correct / 4, unrestricted_recall=correct / 4),
                        )
                    cells[regime][str(ratio)][cell] = {str(span): arms for span in bench.w31.SPANS}
        return dict(seed=seed, params={'base': 1}, seconds=1.0, cells=cells)

    class FinishedPool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def submit(self, job, *args):
            future = Future()
            future.set_result(job(*args))
            return future

    monkeypatch.setattr(bench, 'RUN_ROOT', tmp_path.resolve())
    monkeypatch.setattr(bench.os, 'nice', lambda _: 10, raising=False)
    monkeypatch.setattr(
        bench.os, 'uname', lambda: SimpleNamespace(nodename='DESKTOP-RQ4U46R', release='test-Microsoft'),
        raising=False,
    )
    monkeypatch.setenv('WSL_DISTRO_NAME', 'Ubuntu')
    monkeypatch.setattr(bench.concurrent.futures, 'ProcessPoolExecutor', FinishedPool)
    monkeypatch.setattr(bench.concurrent.futures, 'as_completed', reversed)
    monkeypatch.setattr(bench, 'run_job', fake_job)
    bench.run_benchmark('dev', 2)

    journal = tmp_path / 'dev.rows.jsonl'
    journal_bytes = journal.read_bytes()
    completion_order = [json.loads(line)['seed'] for line in journal_bytes.splitlines()]
    assert completion_order == list(reversed(bench.DEV_SEEDS))
    original = json.loads((tmp_path / 'dev.json').read_bytes())
    assert [row['seed'] for row in original['rows']] == list(bench.DEV_SEEDS)

    def forbidden(*_args, **_kwargs):
        pytest.fail('journal publication started the benchmark')

    monkeypatch.setattr(bench, 'run_benchmark', forbidden)
    monkeypatch.setattr(bench, 'run_job', forbidden)
    main = _main()
    rebuilt = tmp_path / 'rebuilt.json'
    command = ['--publish-from-journal', str(journal), '--out']
    main([*command, str(rebuilt)])
    result = json.loads(rebuilt.read_bytes())
    assert result.pop('journal_completion_order') == completion_order
    assert result == {key: original[key] for key in result}
    assert result['contrasts']['recall'][0]['per_seed_diffs'] == [0.5, 0.25, 0.0]

    second = tmp_path / 'second.json'
    main([*command, str(second)])
    assert second.read_bytes() == rebuilt.read_bytes()
    with pytest.raises(FileExistsError):
        main([*command, str(tmp_path / 'dev.json')])
    assert journal.read_bytes() == journal_bytes

    incomplete = tmp_path / 'incomplete.jsonl'
    incomplete.write_bytes(journal_bytes.splitlines(keepends=True)[0])
    missing_output = tmp_path / 'missing.json'
    with pytest.raises(ValueError, match='exactly one row per seed'):
        main(['--publish-from-journal', str(incomplete), '--out', str(missing_output)])
    assert not missing_output.exists()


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


def test_holm_families_keep_unavailable_pairs_and_separate_pooled_disclosure(monkeypatch):
    def metric(row, regime, ratio, cell, arm, outcome):
        if (row, regime, ratio, cell, arm, outcome) == (0, bench.REGIMES[2], 0.40, 'revised', bench.ARMS[0], 'acc_given_hit'):
            return None
        return (row + 1) * ratio / 10 if arm == bench.ARMS[1] else 0.0

    monkeypatch.setattr(bench, 'seed_metric', metric)
    results = bench.paired_results(list(range(8)))
    assert {name: len(rows) for name, rows in results.items()} == {
        'recall': 36, 'unrestricted_recall': 36, 'acc_given_hit': 36, 'bank_hit': 36, 'code_write_rate': 6,
    }
    for family in results.values():
        available = sorted((row for row in family if row['p_raw'] is not None), key=lambda row: row['holm_rank'])
        assert all(row['df'] == 7 and row['n'] == 8 for row in available)
        assert all(row['ci95_low'] <= row['mean_diff'] <= row['ci95_high'] for row in available)
        adjusted = [row['p_holm'] for row in available]
        assert adjusted == sorted(adjusted)
    missing = [row for row in results['acc_given_hit'] if row['p_raw'] is None]
    assert len(missing) == 1 and missing[0]['n'] == 7 and missing[0]['p_holm'] is None


def test_script_import_does_not_execute_the_benchmark():
    assert callable(_main())
