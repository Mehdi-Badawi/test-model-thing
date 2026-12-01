"""Verify truncation, revocation, isolation, and accounting through the matrix entry points."""

import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.runtime import cl_benchmark as cl, modular_matrix as matrix, scaled_archs as scaled
from tmt.util.validation import ValidationError


def test_tbptt_matches_finite_difference_with_fixed_boundary(model_init, monkeypatch):
    config = {'batch_size': 2, 'seq_len': 8, 'layers': 2, 'loss': 'ceonly'}
    online = model_init(config)
    truncated = model_init({**config, 'tbptt_window': 8})
    first = [[87, 88] * 4, [89, 90] * 4]
    current = [[65, 66] * 4, [67, 68, 69]]
    target = [[66, 65] * 4, [68, 69, 70]]
    reset = (False, True)
    gradients = {}

    def capture(name):
        def apply(_, grads):
            gradients[name] = dict(util.tree_flatten(grads))
            mx.eval(gradients[name])
        return apply

    for name, model in (('online', online), ('truncated', truncated)):
        monkeypatch.setattr(model.optimizer, 'apply', capture(name))
        model.train_window(first, first, reset=(True, True))
    boundary = truncated.snapshot()
    params = dict(util.tree_flatten(truncated.trainable_parameters()))
    batch_loss, (logits, _) = truncated.train_window(current, target, reset=reset)
    end = truncated.snapshot()
    _, (online_logits, _) = online.train_window(current, target, reset=reset)
    assert mx.allclose(logits, online_logits).item()
    for before, after in zip(boundary, end, strict=True):
        assert before['embedids'].size == after['embedids'].size == 0
    expected = gradients['truncated']
    embed = 'encoder.embed.weight'
    assert mx.all(expected[embed][87:91] == 0).item()
    assert mx.any(mx.abs(gradients['online'][embed][87:89]) > 1e-6).item()

    def loss_at(name, index, delta):
        changed = params[name].reshape(-1).at[index].add(delta).reshape(params[name].shape)
        truncated.update(util.tree_unflatten([(name, changed)]))
        # Preserve lane 0 and zero lane 1 without changing the parameter-dependent rollout.
        truncated.restore([{**fields, 'states': fields['states'].at[1].add(-fields['states'][1])}
                           for fields in boundary])
        _, scores = truncated.rollout_window(current)
        nll = sum(mx.sum(mx.logsumexp(scores[lane, :len(tokens)], axis=-1)
                         - scores[lane, mx.arange(len(tokens)), mx.array(tokens)])
                  for lane, tokens in enumerate(target))
        return nll.item() / sum(map(len, target))

    step = 0.001
    for name in (embed, 'blocks.0.decay', 'blocks.1.weights.weight', 'decoder.decode.weight'):
        flat = expected[name].reshape(-1)
        index = mx.argmax(mx.abs(flat)).item()
        assert abs(flat[index].item()) > 1e-5
        assert loss_at(name, index, 0) == pytest.approx(batch_loss.item(), abs=1e-6)
        finite_difference = (loss_at(name, index, step) - loss_at(name, index, -step)) / (2 * step)
        assert flat[index].item() == pytest.approx(finite_difference, abs=5e-4, rel=0.01)
        truncated.update(util.tree_unflatten([(name, params[name])]))


@pytest.mark.parametrize('config', ({'block': 'tmt1', 'seq_len': 8}, {'block': 'tmt0', 'seq_len': 16}))
def test_tbptt_requires_supported_block_and_horizon(model_init, config):
    with pytest.raises(ValidationError, match='tbptt_window'):
        model_init({**config, 'tbptt_window': 8})


def test_modular_adapter_detach_restores_exact_logits_and_base_optimizer(model_init):
    model = model_init({'batch_size': 2, 'seq_len': 8, 'loss': 'ceonly'})
    adapter = cl.DecoderAdapter(model, rank=2, seed=11)
    source, target = [[65, 66], [67, 68]], [[66, 65], [68, 67]]
    _, before = model.rollout_window(source, reset=True)
    params = model.trainable_parameters()
    assert math.isfinite(adapter.train_window(model, source, target, reset=True).item())
    features, detached = model.rollout_window(source, reset=True)
    assert not mx.array_equal(adapter(features, detached), before).item()
    assert mx.array_equal(detached, before).item()
    assert model.optimizer.opt.state['step'].item() == 0
    assert adapter.optimizer_step == 1
    for (_, initial), (_, final) in zip(util.tree_flatten(params), util.tree_flatten(model.trainable_parameters())):
        assert mx.array_equal(initial, final).item()


@pytest.mark.parametrize('bad', (float('nan'), float('inf')))
@pytest.mark.parametrize('arm', ('tmt0', matrix.TBPTT, matrix.ADAPTER))
def test_nonfinite_loss_refuses_optimizer_update(model_init, bad, arm):
    config = {'batch_size': 2, 'seq_len': 8, 'loss': 'ceonly'}
    if arm == matrix.TBPTT:
        config['tbptt_window'] = 8
    model = model_init(config)
    source, target = [[65, 66], [67, 68]], [[66, 65], [68, 67]]

    def bad_loss(logits):
        return {'bad': mx.full(logits.shape[:-1], bad)}

    params = model.trainable_parameters()
    if arm == matrix.ADAPTER:
        adapter = cl.DecoderAdapter(model, rank=2, seed=11)
        with pytest.raises(RuntimeError, match='non-finite'):
            adapter.train_window(model, source, target, reset=True, logit_loss=bad_loss)
        assert adapter.optimizer_step == 0
    else:
        with pytest.raises(RuntimeError, match='non-finite'):
            model.train_window(source, target, logit_loss=bad_loss, check_finite=True)
    assert model.optimizer.opt.state['step'].item() == 0
    for (_, initial), (_, final) in zip(util.tree_flatten(params), util.tree_flatten(model.trainable_parameters())):
        assert mx.array_equal(initial, final).item()


@pytest.mark.parametrize('probe', matrix.PROBES)
def test_probe_data_uses_disjoint_prompts_and_exact_answers(probe):
    train, heldout = matrix.probe_data(11, probe, 60, 16)
    assert {row.prompt for row in train}.isdisjoint(row.prompt for row in heldout)
    assert len({row.prompt for row in heldout}) == 16
    for row in (*train, *heldout):
        content = row.prompt.lstrip(b'+')
        assert len(row.prompt) % matrix.K == 0
        query = content[-1]
        if probe.startswith('Track'):
            size = int(probe.split()[1])
            first, latest = content[:2 * size], content[2 * size:-2]
            old, new = dict(zip(first[::2], first[1::2])), dict(zip(latest[::2], latest[1::2]))
            assert set(old) == set(new) and len(new) == size
            assert all(old[key] != new[key] for key in new)
        else:
            span = int(probe.split()[1][:-1])
            assert len(content[4:-2]) == span and set(content[4:-2]) <= set(b'xyz')
            new = dict(zip(content[:4:2], content[1:4:2]))
        assert row.answer == new[query]


def test_probe_and_shift_match_both_optimizer_budgets():
    seed, updates = 11, 4
    probe = matrix.PROBES[0]
    train, heldout = matrix.probe_data(seed, probe, updates, 3)
    rows = matrix.run_probe(seed, probe, train, heldout, updates, None)
    assert tuple(rows) == matrix.ARMS
    for row in rows.values():
        assert row['opt_updates'] == updates
        assert row['opt_tokens'] == updates * scaled.BATCH * matrix.K
        assert row['answer_targets'] == len(train)
    assert max(row['parameters'] for row in rows.values()) <= 1.05 * min(row['parameters'] for row in rows.values())
    shift = matrix.run_shift(seed, warmup_updates=4, updates=8)
    for arm, row in shift['arms'].items():
        assert row['training']['opt_updates'] == 8
        assert row['training']['opt_tokens'] == 8 * scaled.BATCH * scaled.WIDTH
        if arm == scaled.SLEEP_TOKEN:
            assert row['training']['wake_tokens'] == 1024
    assert shift['arms'][matrix.DETACHED]['forgetting_delta'] == 0.0
    assert shift['arms'][matrix.DETACHED]['after'] == shift['before']
    with pytest.raises(RuntimeError, match='budget was not met'):
        matrix.optimizer_budget(8, 2047, 8, 8, 2048)
