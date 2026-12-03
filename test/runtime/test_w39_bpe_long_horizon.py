from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

import tmt.runtime.w39_bpe_long_horizon as w39
from tmt.model.w39_bpe_long_horizon import (
    ARMS,
    CHECKPOINTS,
    DEV_SEEDS,
    HELDOUT_SEEDS,
    arm_config,
    estimated_shares,
    learn_bpe_merges,
    verify_seed_cohorts,
)
from tmt.util.validation import ValidationError

PREREG = Path(__file__).resolve().parents[2] / 'docs' / 'w39-d41-bpe-long-horizon-tying-prereg.md'


def test_heldout_cohort_matches_prereg():
    verify_seed_cohorts()
    assert len(HELDOUT_SEEDS) == 8
    assert set(HELDOUT_SEEDS).isdisjoint(DEV_SEEDS)
    text = PREREG.read_text(encoding = 'utf-8')
    assert f'HELDOUT_SEEDS = {HELDOUT_SEEDS}' in text
    for seed in HELDOUT_SEEDS:
        assert str(seed) in text


def test_snapshot_rejects_subclassed_container_and_bool():
    class Marks(tuple):
        pass

    with pytest.raises(ValidationError, match = 'plain list or tuple'):
        w39.snapshot_ints(Marks((11, 22)))
    with pytest.raises(ValidationError, match = 'plain int'):
        w39.snapshot_ints((True,))


def test_plain_path_rejects_subclasses():
    class Named(type(Path())):
        pass

    with pytest.raises(ValidationError, match = 'plain str or Path'):
        w39.plain_path(Named('x'))


def test_walk_rejects_dotdot_after_missing_component(tmp_path, monkeypatch):
    calls: list[str] = []
    real = os.lstat

    def spy(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(os, 'lstat', spy)
    target = tmp_path / 'missing' / '..' / 'leaf.json'
    with pytest.raises(ValidationError, match = r"'\.\.' component"):
        w39.walk_path(str(target))
    assert len(calls) >= 3


def test_walk_rejects_symlink_and_dangling(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(real, target_is_directory = True)
    with pytest.raises(ValidationError, match = 'symlink component'):
        w39.walk_path(str(link / 'out.json'))
    dangling = tmp_path / 'gone'
    dangling.symlink_to(tmp_path / 'absent')
    with pytest.raises(ValidationError, match = 'symlink component'):
        w39.walk_path(str(dangling))


def test_walk_rejects_eloop_and_enametoolong(tmp_path):
    loop = tmp_path / 'loop'
    loop.symlink_to(loop)
    with pytest.raises(ValidationError, match = 'ELOOP'):
        w39.walk_path(str(loop / 'leaf.json'))
    part = 'b' * 200
    long_path = str(tmp_path)
    for _ in range(40):
        long_path += '/' + part
    with pytest.raises(ValidationError, match = 'ENAMETOOLONG'):
        w39.walk_path(long_path)


def test_walk_rejects_enotdir_long_component_and_empty_basename(tmp_path):
    handle = tmp_path / 'file'
    handle.write_text('x', encoding = 'utf-8')
    with pytest.raises(ValidationError, match = 'ENOTDIR'):
        w39.walk_path(str(handle / 'child.json'))
    with pytest.raises(ValidationError, match = '255'):
        w39.walk_path(str(tmp_path / ('a' * 256)))
    with pytest.raises(ValidationError, match = 'empty basename'):
        w39.walk_path(str(tmp_path) + '/')


def test_lock_overlap_creates_nothing(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    out = root / 'nested' / 'held_out.json'
    lock = root / 'nested'
    with pytest.raises(ValidationError, match = 'lock overlaps output'):
        w39.assert_lock_disjoint(str(out), str(lock))
    assert not root.exists()


def test_cli_dotdot_exits_2_without_creating(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    code = w39.main(['--mode', 'dev', '--out', str(root / '..' / 'no.json'), '--workers', '1'])
    assert code == 2
    assert not root.exists()
    assert not (tmp_path / 'no.json').exists()


def test_publish_is_exclusive_link(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    dest = root / 'out.json'
    w39.publish_exclusive(str(dest), {'ok': 1})
    with pytest.raises(ValidationError, match = 'path exists'):
        w39.publish_exclusive(str(dest), {'ok': 2})
    assert json.loads(dest.read_text(encoding = 'utf-8'))['ok'] == 1
    assert [item.name for item in root.iterdir()] == ['out.json']
    info = os.lstat(dest)
    assert not stat.S_ISLNK(info.st_mode)


def test_publish_rejects_nonfinite(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    with pytest.raises(ValidationError, match = 'non-finite'):
        w39.publish_exclusive(str(root / 'bad.json'), {'x': float('nan')})
    assert list(root.iterdir()) == []


def _journal_rows(cohort: str) -> list[dict]:
    seeds = HELDOUT_SEEDS if cohort == 'held_out' else DEV_SEEDS
    rows = []
    for seed in seeds:
        for arm_index, arm in enumerate(ARMS):
            for step_index, step in enumerate(CHECKPOINTS):
                base = 2.0 + 0.01 * arm_index - 0.0001 * step
                rows.append({
                    'seed': seed,
                    'arm': arm,
                    'checkpoint': step,
                    'bpb': base + seed * 0.0,
                    'distinct1': 0.4,
                    'distinct2': 0.3,
                    'distinct3': 0.2,
                    'rep4': 0.1,
                    'balance': 1.0,
                    'syntax': 0.0,
                    'train_tok_s': 100.0,
                    'eval_tok_s': 50.0,
                    'param_count': 1000 + arm_index,
                    'embed_params': 400,
                    'head_params': 0 if arm == 'tied_full' else 10,
                    'block_params': 600,
                    'embed_share': 0.4,
                    'block_share': 0.6,
                    'embedding_side_share': 0.4 if arm == 'tied_full' else 0.5,
                    'train_loss': 1.5,
                })
    return rows


def test_journal_ratio_tolerance(tmp_path, monkeypatch):
    root = tmp_path / 'art'
    root.mkdir()
    monkeypatch.setattr(w39, 'ARTIFACT_ROOT', str(root))
    document = w39.build_document('held_out', _journal_rows('held_out'))
    assert document['summary']['df'] == 7
    w39.validate_journal(document)
    broken = json.loads(json.dumps(document))
    broken['summary']['arms']['tied_full']['delta_vs_untied']['slope'] += 1e-6
    with pytest.raises(ValidationError, match = 'ratio mismatch'):
        w39.validate_journal(broken)
    journal = root / 'journal.json'
    journal.write_text(json.dumps(broken), encoding = 'utf-8')
    code = w39.main([
        '--publish-from-journal', str(journal),
        '--out', str(root / 'published.json'),
    ])
    assert code == 2
    assert not (root / 'published.json').exists()


def test_metric_definitions():
    assert w39.distinct_n((1, 1, 1), 1) == pytest.approx(1 / 3)
    assert w39.repetition4((1, 2, 3, 4, 1, 2, 3, 4)) == pytest.approx(0.2)
    assert w39.delimiter_balance(b'Ada (saw)') == pytest.approx(1.0)
    assert w39.delimiter_balance(b')') == pytest.approx(0.0)
    assert w39.syntactic_validity(b'Ada saw the box in the lab.') == 1.0
    assert w39.syntactic_validity(b'Ada saw the') == 0.0


def test_parameter_shares_flip_and_gradients_are_single():
    merges = learn_bpe_merges()
    untied = estimated_shares('untied', merges)
    tied = estimated_shares('tied_full', merges)
    assert untied['embedding_side_share'] > 0.5
    assert tied['block_share'] > 0.5
    assert tied['total'] < untied['total']
    partial = estimated_shares('partial_vocab_tied', merges)
    assert tied['total'] < partial['total'] < untied['total']
    audits = [w39.audit_embedding_grad(arm, 11, merges) for arm in ('untied', 'tied_full')]
    by_arm = {row['arm']: row for row in audits}
    assert by_arm['tied_full']['full_matrices'] == 1
    assert by_arm['untied']['full_matrices'] == 2
    assert by_arm['tied_full']['embed_shape'] == (untied['vocab'], arm_config('tied_full')['dim'])
    assert by_arm['tied_full']['param_count'] == tied['total']
