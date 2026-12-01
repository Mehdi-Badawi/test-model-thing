from collections import Counter
from itertools import product
import json

import pytest

from tmt.cli import cli, handlers
from tmt.runtime import cl_suite_v4 as suite
from tmt.util.validation import ValidationError


def test_matrix_matches_document_and_optimizer_budgets():
    prior, nights = suite.v3.corpus(11, 8)
    assert tuple(suite.protocol()['models']) == ('tmt0', 'tmt1', 'gdn', 'cms')
    assert len(suite.METHODS) == 7
    for method, view in product(suite.METHODS, suite.VIEWS):
        target = suite.budget(method, view)
        windows = suite.v3.document_schedule(prior, nights[0].shift, suite.replay_lanes(method, view), target)
        assert len(windows) == target.updates
        assert sum(window.replay_tokens for window in windows) == target.replay_docs * suite.v3.DOC_BYTES
        if view == suite.VIEWS[0]:
            assert target.updates == 16
        else:
            counts = Counter(index for window in windows if window.reset
                             for index in window.document_ids if index >= len(prior))
            assert len(counts) == suite.v3.STREAM_DOCS
            assert set(counts.values()) == {suite.VIEWS.index(view)}
    assert suite.budget(suite.ROLLING, suite.VIEWS[0]).replay_docs == 24
    assert suite.protocol()['rolling']['kl_weight'] == 2.0
    assert suite.protocol()['rolling']['origin_share_after_first_night'] == 0.10


def test_held_out_run_requires_freeze_and_a_separate_full_horizon_shard():
    assert suite.SEEDS == (495, 506, 517, 528, 539)
    with pytest.raises(ValidationError, match='full lowercase --freeze SHA'):
        suite.run([suite.SEEDS[0]], 8)
    with pytest.raises(ValidationError, match='only held-out seeds and eight nights'):
        suite.run([11, suite.SEEDS[0]], 8, freeze='a' * 40)
    with pytest.raises(ValidationError, match='only held-out seeds and eight nights'):
        suite.run([suite.SEEDS[0]], 4, freeze='a' * 40)


def test_salience_is_invariant_to_vocab_permutation_and_context_order():
    rows = [[((1, 4), 3)], [((4, 1), 3)], [((1, 4), 3)], [((4, 2), 2)],
            [((4, 0), 2)], [((4, 0), 256)], [((4, 0), 256)], [((4, 0), 256)]]
    scores = suite.contextual_salience(rows)
    assert scores[0][0] > 0
    renamed = [[(tuple(256 - token for token in reversed(context)), 256 - target) for context, target in document]
               for document in rows]
    assert suite.contextual_salience(renamed) == scores

    documents, nights = suite.v3.corpus(11, 4)
    rename = bytes.maketrans(bytes(range(256)), bytes(reversed(range(256))))
    reversed_ids = tuple(doc.translate(rename) for doc in documents)
    first, second = suite.SalienceBuffer(11), suite.SalienceBuffer(11)
    first.extend(documents)
    second.extend(reversed_ids)
    first.extend(nights[0].shift)
    second.extend(tuple(doc.translate(rename) for doc in nights[0].shift))
    assert len(first.documents) == suite.MICRO_DOCUMENTS
    assert second.documents == tuple(doc.translate(rename) for doc in first.documents)
    assert first.nbytes == second.nbytes == suite.MICRO_DOCUMENTS * 32


def shard(seed, parameters, score, wall_seconds):
    rows = []
    for architecture, method in product(suite.ARCHITECTURES, suite.METHODS):
        for target, views in suite.paths(method).items():
            nights = []
            for night in range(1, 5):
                nights.append({
                    'night': night,
                    'training': {**target.report(), 'parameters': parameters, 'retained_bytes': 100,
                                 'retained_aux_bytes': 0},
                    'scores': {'latest_recall_pct': score, 'retained_recall_pct': score, 'updated_recall_pct': score},
                    'timing': {'wall_seconds': wall_seconds},
                    **({'adapter_detach_max_abs_logit_delta': 0.0} if method == suite.ADAPTER else {}),
                })
            rows.append({'seed': seed, 'architecture': architecture, 'method': method, 'views': views, 'nights': nights})
    result = suite.report(suite.protocol(), [4], [seed], rows, None, wall_seconds)
    # Merge must derive these fields from raw rows, even when a shard cached the wrong value.
    result['summary'] = []
    result['max_min_parameter_gap_pct'] = 99
    result['content_sha256'] = 'ignored'
    return result


def test_merge_cli_rebuilds_summary_and_gap_and_hashes_semantic_content(tmp_path, monkeypatch):
    left, right, output = (tmp_path / name for name in ('left.json', 'right.json', 'merged.json'))
    left.write_text(json.dumps(shard(11, 100, 10, 1)))
    right.write_text(json.dumps(shard(22, 104, 20, 5)))
    replaces = []
    replace = handlers.os.replace

    def capture(stage, destination):
        replaces.append((stage, destination))
        replace(stage, destination)

    monkeypatch.setattr(handlers.os, 'replace', capture)
    args = ['cl-suite-v4', 'merge', '--json', str(output)]
    cli.main([*args, str(right), str(left)])
    first = json.loads(output.read_text())
    original = output.read_bytes()
    cli.main([*args, str(left), str(right)])
    assert output.read_bytes() == original
    assert len(replaces) == 2 and all(stage.parent == tmp_path and destination == output
                                      for stage, destination in replaces)
    assert first['seeds'] == [11, 22]
    assert first['max_min_parameter_gap_pct'] == pytest.approx(4)
    assert first['summary'][0]['scores']['latest_recall_pct']['mean'] == 15
    assert first['summary_sha256'] == suite.digest(first['summary'])

    right.write_text(json.dumps(shard(22, 104, 20, 11)))
    cli.main([*args, str(left), str(right)])
    revised = json.loads(output.read_text())
    assert revised['timing'] != first['timing']
    assert revised['source_shards'] != first['source_shards']
    assert revised['content_sha256'] == first['content_sha256']
    assert revised['summary_sha256'] == first['summary_sha256']

    right.write_text(json.dumps(shard(22, 104, 21, 11)))
    cli.main([*args, str(left), str(right)])
    changed = json.loads(output.read_text())
    assert changed['summary_sha256'] != first['summary_sha256']
    assert changed['content_sha256'] != first['content_sha256']


@pytest.mark.parametrize(('defect', 'message'), [
    ('protocol', 'protocol mismatch'), ('duplicate', 'duplicate seeds'), ('missing', 'missing trajectories'),
    ('detach', 'nonzero adapter detach'), ('freeze', 'freeze mismatch'),
])
def test_merge_rejects_bad_shards_before_replacing_destination(tmp_path, capsys, defect, message):
    left, right, output = (tmp_path / name for name in ('left.json', 'right.json', 'merged.json'))
    left.write_text(json.dumps(shard(11, 100, 10, 1)))
    data = shard(11 if defect == 'duplicate' else 22, 100, 20, 1)
    if defect == 'protocol':
        data['protocol']['ewc']['strength'] = 1
    if defect == 'missing':
        data['runs'].pop()
    if defect == 'detach':
        row = next(row for row in data['runs'] if row['method'] == suite.ADAPTER)
        row['nights'][0]['adapter_detach_max_abs_logit_delta'] = 1e-9
    if defect == 'freeze':
        data['freeze_commit'] = 'a' * 40
    right.write_text(json.dumps(data))
    output.write_text('existing report')
    with pytest.raises(SystemExit) as error:
        cli.main(['cl-suite-v4', 'merge', str(left), str(right), '--json', str(output)])
    assert error.value.code == 1 and message in capsys.readouterr().err
    assert output.read_text() == 'existing report'
