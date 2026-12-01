import statistics

import pytest

from tmt.cli.cli import setup
from tmt.runtime import benchmark
from tmt.util.validation import ValidationError


def test_cola_multi_seed_and_legacy_shape(tmp_path, monkeypatch, model_init, model_snapshot):
    cola = tmp_path / 'cola.tsv'
    cola.write_text('x\t0\tx\tABC\nx\t1\tx\tBBC\nx\t1\tx\tCAC\nx\t0\tx\tACA\n')
    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'ABC',))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', ())
    model = model_init()
    model.train_step((65, 66, False))
    original = model_snapshot(model)

    report = benchmark.benchmark(model, cola, seeds = [11, 22, 33], epochs = 2)
    single = benchmark.benchmark(model, cola, 22, epochs = 2)
    assert list(single) == ['cola', 'bpb']
    assert report['seeds'] == [11, 22, 33]
    assert [run['seed'] for run in report['runs']] == report['seeds']
    assert single == {'cola': report['runs'][1]['cola'], 'bpb': report['bpb']}
    assert model_snapshot(model) == original

    for epoch, row in enumerate(report['aggregate']['cola']):
        assert row['epoch'] == epoch + 1
        for split in ('train', 'held'):
            for metric in ('tp', 'tn', 'fp', 'fn', 'mcc'):
                values = [run['cola'][epoch][split][metric] for run in report['runs']]
                assert row[split][metric] == {
                    'n': 3, 'mean': statistics.mean(values), 'std': statistics.stdev(values),
                }


@pytest.mark.parametrize('seed,seeds', [(None, None), (11, [11]), (None, []), (None, [11, 11]), (None, [-1])])
def test_validate_seeds(seed, seeds):
    with pytest.raises(ValidationError):
        benchmark.validate_seeds(seed, seeds)


def test_seed_flags_are_mutually_exclusive():
    parser = setup()
    args = parser.parse_args(['benchmark', 'model.safetensors', 'out.json', '--seeds', '11', '22', '33'])
    assert args.seed is None and args.seeds == [11, 22, 33]
    with pytest.raises(SystemExit):
        parser.parse_args(['cl-benchmark', 'out.json', '--seed', '11', '--seeds', '11', '22'])
