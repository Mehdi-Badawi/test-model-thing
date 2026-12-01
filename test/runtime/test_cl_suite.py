from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tmt.cli import cli
from tmt.runtime import cl_suite as suite, scaled_archs as scaled
from tmt.util.validation import ValidationError


def test_cli_registration_and_defaults(capsys):
    args = cli.setup().parse_args(['cl-suite'])
    assert args.command == 'cl-suite'
    assert args.json == Path('runs/cl-suite.json')
    assert args.markdown is args.seeds is args.warmup_updates is args.shift_updates is None
    assert suite.SEEDS == (11, 22, 33, 44, 55)
    cli.main(['cl-suite', '--help'])
    help_text = capsys.readouterr().out
    assert help_text.startswith('## cl-suite')
    for flag in ('--json', '--markdown', '--seeds', '--warmup-updates', '--shift-updates'):
        assert flag in help_text


def test_cli_works_without_distribution_metadata(monkeypatch):
    import importlib.metadata

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, 'distribution', missing)
    assert cli.setup().parse_args(['cl-suite']).command == 'cl-suite'


@pytest.mark.parametrize('seeds,warmup,shift', [
    ([], 2, 2), ([11, 11], 2, 2), ([-1], 2, 2), ([11], 0, 2), ([11], 2, 3), ([11], True, 2),
])
def test_invalid_budget_or_seeds_fail_before_training(seeds, warmup, shift, monkeypatch, forbid_call):
    monkeypatch.setattr(suite, 'Model', forbid_call)
    with pytest.raises(ValidationError):
        suite.run(seeds, warmup, shift)


def test_cli_recovers_output_collision(tmp_path, monkeypatch, forbid_call):
    output = str(tmp_path / 'report')
    monkeypatch.setattr(suite, 'run', forbid_call)
    with pytest.raises(SystemExit, match='2'):
        cli.main(['cl-suite', '--json', output, '--markdown', output])


@pytest.mark.parametrize('flag', ['--json', '--markdown'])
def test_cli_checks_output_parent_before_training(flag, tmp_path, monkeypatch, forbid_call):
    monkeypatch.setattr(suite, 'run', forbid_call)
    with pytest.raises(SystemExit, match='1'):
        cli.main(['cl-suite', flag, str(tmp_path / 'missing' / 'report')])


def test_schedules_carry_lanes_and_account_for_every_target():
    corpus = scaled.make_corpus(11)
    schedules = suite.schedules(corpus.base, corpus.shift)
    documents = corpus.base + corpus.shift
    for key, schedule in schedules.items():
        seen = []
        for first, second in zip(schedule[::2], schedule[1::2], strict=True):
            assert first.reset and not second.reset
            assert first.document_ids == second.document_ids
            assert (first.offset, second.offset) == (0, suite.WIDTH)
            assert first.replay_tokens == second.replay_tokens == (64 if key == 'replay' else 0)
            assert len(first.current) == len(second.current) == suite.BATCH
            for lane, index in enumerate(first.document_ids):
                assert bytes(first.current[lane] + second.current[lane]) == documents[index]
                assert first.target[lane] + second.target[lane] == (*documents[index][1:], suite.STOP)
                seen.append(index)
        n = len(corpus.base)
        expected = {'warmup': range(n), 'online': range(n, len(documents)), 'replay': range(len(documents))}
        assert sorted(seen) == list(expected[key])


def test_eval_split_rejects_training_prompt_overlap():
    corpus = scaled.make_corpus(11)
    assert suite.score_split(corpus) == {'heldout_prompts': 48, 'training_prompt_overlap': 0}
    leaked = scaled.PROBE_FORMAT.format(corpus.updated[0].name).encode() + b'1.'
    with pytest.raises(RuntimeError, match='overlap'):
        suite.score_split(replace(corpus, shift=corpus.shift + (leaked,)))


def test_evaluation_rejects_nonfinite_margins(monkeypatch):
    monkeypatch.setattr(scaled, 'evaluate', lambda *args: ({'nll': 1.0}, [math.nan]))
    with pytest.raises(RuntimeError, match='non-finite held-out'):
        suite.evaluate(None, None)


def test_train_checks_optimizer_step_and_replay_balance():
    corpus = scaled.make_corpus(11)
    schedule = suite.schedules(corpus.base, corpus.shift)
    steps = {'step': mx.array(0)}
    model = SimpleNamespace(
        optimizer=SimpleNamespace(opt=SimpleNamespace(state=steps)),
        train_window=lambda *args, **kwargs: None,
    )
    with pytest.raises(RuntimeError, match='update/token budget'):
        suite.train(model, schedule['online'], 2)
    model.train_window = lambda *args, **kwargs: steps.update(step=steps['step'] + 1)
    with pytest.raises(RuntimeError, match='replay balance'):
        suite.train(model, schedule['online'], 2, replay=True)
    with pytest.raises(RuntimeError, match='batch shape'):
        suite.train(model, [replace(schedule['online'][0], target=())], 2)


def test_conflict_mask_uses_only_observed_target_and_is_detached():
    logits = mx.array([[[math.log(4), 0.0], [math.log(4), 0.0]]])
    teacher = suite.log_probs(mx.array([[[0.0, math.log(4)], [0.0, math.log(4)]]]))
    labels = mx.array([[0, 1]])

    def losses(outputs, gamma):
        return suite.lwf_loss(outputs, teacher, labels, gamma)['anchor_kl']

    weights = mx.array([[math.exp(-6), 1.0]])
    assert mx.allclose(losses(logits, 2), weights * losses(logits, 0)).item()
    plain = mx.grad(lambda output: losses(output, 0).sum())(logits)
    masked = mx.grad(lambda output: losses(output, 2).sum())(logits)
    assert mx.allclose(masked, weights[..., None] * plain).item()


@pytest.mark.parametrize('block', scaled.BLOCKS)
def test_scaled_architectures_use_two_layers_and_matched_parameter_counts(block):
    model = suite.Model({**scaled.model_config(block, scaled.LAYERS), 'seq_len': suite.WIDTH})
    assert model.config['loss'] == 'ceonly'
    assert model.config['dim'] == 128
    assert len(model.blocks) == 2
    assert (model.batch_size, model.seq_len) == (16, 8)
    assert 99_000 <= model.count() <= 102_000
    model.reset(batch_size=suite.BATCH)
    assert suite.tensor_bytes(model.parameters()) == (
        suite.tensor_bytes(model.trainable_parameters()) + suite.tensor_bytes(model.snapshot())
    )


def without_timing(value):
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key != 'wall_seconds'}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def test_real_cli_report_and_determinism(tmp_path, monkeypatch, capsys):
    make_corpus = scaled.make_corpus
    config = scaled.model_config

    def shorter_corpus(seed):
        corpus = make_corpus(seed)
        return replace(corpus, base=corpus.base[:16], shift=corpus.shift[:16])

    def small_model(block, layers):
        return {**config(block, layers), 'dim': 16, 'layers': 1, 'ffn_dim': 16, 'spread': 4}

    # Keep the real trainer, all methods, scoring and CLI with a smaller model.
    monkeypatch.setattr(scaled, 'BLOCKS', ('tmt0',))
    monkeypatch.setattr(scaled, 'make_corpus', shorter_corpus)
    monkeypatch.setattr(scaled, 'model_config', small_model)
    monkeypatch.setattr(suite.modular, 'RANK', 1)
    output, md = tmp_path / 'report.json', tmp_path / 'report.md'
    cli.main(['cl-suite', '--seeds', '11', '22', '--warmup-updates', '2', '--shift-updates', '2',
              '--json', str(output), '--markdown', str(md)])
    report = json.loads(output.read_text(encoding='utf-8'))
    assert capsys.readouterr().out == md.read_text(encoding='utf-8')
    assert set(report) == {'schema_version', 'benchmark', 'seeds', 'protocol', 'verification',
                           'runs', 'summary', 'wall_seconds'}
    assert report['schema_version'] == 1 and report['benchmark'] == 'cl-suite'
    assert report['seeds'] == [11, 22]
    assert report['protocol']['batch_size'] == 16
    assert report['protocol']['seq_len'] == 8
    assert report['verification']['optimizer_budgets_matched']
    assert [split['training_prompt_overlap'] for split in report['verification']['evaluation_splits']] == [0, 0]
    assert len(report['runs']) == 14
    for row in report['runs']:
        training = row['training']
        replay = row['method'] in (suite.REPLAY, suite.SLEEP)
        assert (training['opt_updates'], training['step_start'], training['step_end']) == (2, 2, 4)
        assert training['opt_tokens'] == row['warmup']['opt_tokens'] == 256
        assert training['replay_tokens'] == (128 if replay else 0)
        assert training['stream_tokens'] + training['replay_tokens'] == 256
        assert training['wake_tokens'] == (512 if row['method'] == suite.SLEEP else 0)
        assert training['parameters'] > 0 and training['wall_seconds'] > 0
        assert training['memory_bytes'] == sum(training['memory'].values()) > 0
        assert training['memory']['parameter_bytes'] == 4 * training['parameters']
        assert all(math.isfinite(value) for value in row['after'].values())
        if row['method'] == suite.ADAPTER:
            assert row['detached'] == {'after': row['before'], 'matches_warmup': True}
            assert training['optimized_parameters'] == 16 + 257
            assert training['parameters'] > training['optimized_parameters']
    assert [row['method'] for row in report['summary']] == [*suite.METHODS, suite.TBPTT, suite.ADAPTER]
    assert all(row['scores']['updated_recall_pct']['n'] == 2 for row in report['summary'])
    assert all(row['training']['opt_tokens'] == {'mean': 256, 'std': 0.0, 'n': 2}
               for row in report['summary'])
    repeated = json.loads(suite.json_report(suite.run([11, 22], 2, 2)))
    assert without_timing(report) == without_timing(repeated)


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_json_rejects_nonfinite_values(bad):
    with pytest.raises(ValueError):
        suite.json_report({'runs': [{'training': {'wall_seconds': bad}}]})
