import mlx.core as mx
import mlx.nn as nn
import pytest

from tmt.model.moe_trace import MoETraceBlock


def reference_step(model, x, state):
    """Slow scalar-lane oracle, intentionally independent of vectorized scatter."""
    probs = mx.softmax(model.router(x) / model.temperature, axis=-1)
    ids = mx.argpartition(-probs, kth=model.top_k - 1, axis=-1)[:, :model.top_k].tolist()
    rows, states = [], []
    for lane, chosen in enumerate(ids):
        weights = probs[lane, chosen] / mx.sum(probs[lane, chosen])
        reads, experts = [], []
        for expert in range(model.experts):
            old = state[lane, expert]
            if expert not in chosen:
                experts.append(old)
                continue
            decay = mx.sigmoid(model.decay[expert])
            if model.kind == 'tmt0':
                updated = decay * old + x[lane] @ model.write[expert]
                read = updated @ model.read[expert]
            else:
                key = x[lane] @ model.key[expert]
                query = x[lane] @ model.query[expert]
                key = key / mx.sqrt(mx.maximum(mx.sum(key * key), 1e-12))
                query = query / mx.sqrt(mx.maximum(mx.sum(query * query), 1e-12))
                value = x[lane] @ model.value[expert]
                beta = mx.sigmoid(model.beta[expert])
                updated = decay * (old @ (mx.eye(model.rank) - beta * key[:, None] * key[None, :])) + beta * value[:, None] * key[None, :]
                read = (updated @ query) @ model.read[expert]
            experts.append(updated)
            reads.append((expert, read))
        rows.append(x[lane] + sum(weights[chosen.index(expert)] * read for expert, read in reads))
        states.append(mx.stack(experts))
    return mx.stack(rows), mx.stack(states)


@pytest.mark.parametrize('kind', ['tmt0', 'gdn'])
def test_vectorized_dispatch_matches_reference_across_steps(kind):
    mx.random.seed(11)
    model = MoETraceBlock(5, kind=kind, rank=3)
    state = mx.random.normal(model.initial_state(4).shape)
    reference = state
    for _ in range(3):
        x = mx.random.normal((4, 5))
        expected, reference = reference_step(model, x, reference)
        output, state, aux, load = model.step(x, state)
        assert mx.allclose(output, expected, atol=1e-5, rtol=1e-5).item()
        assert mx.allclose(state, reference, atol=1e-5, rtol=1e-5).item()
        assert mx.isfinite(aux).item()
        assert mx.allclose(mx.sum(load), mx.array(1.)).item()


@pytest.mark.parametrize('batch', [1, 16, 64])
@pytest.mark.parametrize('kind', ['tmt0', 'gdn'])
def test_vectorized_dispatch_batch_shapes_and_reference(kind, batch):
    mx.random.seed(22)
    model = MoETraceBlock(4, kind=kind, rank=2)
    x = mx.random.normal((batch, 4))
    state = mx.random.normal(model.initial_state(batch).shape)
    expected, expected_state = reference_step(model, x, state)
    output, new_state, _, _ = model.step(x, state)
    assert output.shape == (batch, 4)
    assert new_state.shape == state.shape
    assert mx.allclose(output, expected, atol=1e-5, rtol=1e-5).item()
    assert mx.allclose(new_state, expected_state, atol=1e-5, rtol=1e-5).item()


def test_balancing_loss_has_finite_router_gradients():
    mx.random.seed(22)
    model = MoETraceBlock(5)
    x = mx.ones((7, 5))
    def loss(model):
        return model.step(x, model.initial_state(7))[2]
    value, grads = nn.value_and_grad(model, loss)(model)
    gradient = grads['router']['weight']
    assert mx.isfinite(value).item()
    assert mx.all(mx.isfinite(gradient)).item()
    assert mx.sum(mx.abs(gradient)).item() > 0


def test_expert_state_has_finite_gradients():
    mx.random.seed(33)
    model = MoETraceBlock(4, kind='gdn')
    x = mx.random.normal((2, 4))
    def loss(state):
        output, new_state, _, _ = model.step(x, state)
        return mx.sum(output) + mx.sum(new_state)
    gradient = mx.grad(loss)(model.initial_state(2))
    assert mx.all(mx.isfinite(gradient)).item()


def test_cms_ffn_matches_separate_level_updates():
    mx.random.seed(33)
    model = MoETraceBlock(4, cms_ffn=True, rank=2)
    expert_state, cms_state = model.initial_state(2)
    cms_state = mx.random.normal(cms_state.shape)
    x = mx.random.normal((2, 4))
    routed, expected_experts = reference_step(model, x, expert_state)
    features = model.cms_norm(routed)
    beta = mx.sigmoid(model.cms_beta(features))
    decay = mx.sigmoid(model.cms_decay)
    targets = (features - cms_state[:, 2] - cms_state[:, 1],
               features - cms_state[:, 2], features)
    expected_cms = mx.stack([decay[i] * cms_state[:, i] + (1 - decay[i]) * beta[:, i, None] * targets[i]
                             for i in range(3)], axis=1)
    expected = routed + sum(nn.silu(expected_cms[:, i] @ model.cms_up[i]) @ model.cms_down[i]
                            for i in range(3))
    actual, (new_experts, new_cms), _, _ = model.step(x, (expert_state, cms_state))
    assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item()
    assert mx.allclose(new_experts, expected_experts, atol=1e-5, rtol=1e-5).item()
    assert mx.allclose(new_cms, expected_cms, atol=1e-5, rtol=1e-5).item()

    def loss(model):
        return mx.sum(model.step(x, (expert_state, cms_state))[0])
    _, grads = nn.value_and_grad(model, loss)(model)
    assert mx.all(mx.isfinite(grads['cms_up'])).item()
    assert mx.sum(mx.abs(grads['cms_up'])).item() > 0


@pytest.mark.parametrize('kind', ['tmt0', 'gdn'])
def test_output_gradients_and_parameter_checkpoint(kind, tmp_path):
    from mlx.utils import tree_flatten, tree_unflatten

    mx.random.seed(11)
    model = MoETraceBlock(4, kind=kind, rank=2)
    x = mx.random.normal((3, 4))
    state = model.initial_state(3)
    def loss(model):
        output, _, auxiliary, _ = model.step(x, state)
        return mx.sum(output * output) + 0.01 * auxiliary
    value, gradients = nn.value_and_grad(model, loss)(model)
    assert mx.isfinite(value).item()
    for _, gradient in tree_flatten(gradients):
        assert mx.all(mx.isfinite(gradient)).item()
    assert mx.sum(mx.abs(gradients['router']['weight'])).item() > 0

    path = str(tmp_path / 'expert.safetensors')
    mx.save_safetensors(path, dict(tree_flatten(model.trainable_parameters())))
    replica = MoETraceBlock(4, kind=kind, rank=2)
    replica.update(tree_unflatten(list(mx.load(path).items())))
    expected, expected_state, _, _ = model.step(x, state)
    output, new_state, _, _ = replica.step(x, state)
    assert mx.allclose(output, expected).item()
    assert mx.allclose(new_state, expected_state).item()


@pytest.mark.parametrize('block', ['moe_trace', 'moe_trace_cms'])
@pytest.mark.parametrize('kind', ['tmt0', 'gdn'])
def test_model_window_state_and_checkpoint(block, kind, model_init, tmp_path):
    from tmt.runtime import checkpoint
    from tmt.util.validation import ValidationError

    config = {'block': block, 'expert_kind': kind, 'loss': 'ceonly', 'layers': 1,
              'batch_size': 2, 'seq_len': 4}
    whole, split = model_init(config), model_init(config)
    _, expected = whole.rollout_window([[65, 66, 67], [70, 71]], reset=True)
    split.rollout_window([[65], [70]], reset=True)
    _, actual = split.rollout_window([[66, 67], [71]])
    assert mx.allclose(actual[0], expected[0, 1:3], atol=1e-5).item()
    assert mx.allclose(actual[1, 0], expected[1, 1], atol=1e-5).item()
    # A padded step cannot advance the shorter lane's state.
    for name in whole.blocks[0].statefields:
        assert mx.allclose(getattr(whole.blocks[0], name), getattr(split.blocks[0], name), atol=1e-5).item()

    loss, _ = split.train_window([[65, 66], [67]], [[66, 67], [68]], reset=(True, True), check_finite=True)
    assert mx.isfinite(loss).item()
    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, split, split.config, None)
    loaded, _ = checkpoint.load(path)
    for name in split.blocks[0].statefields:
        assert mx.allclose(getattr(loaded.blocks[0], name), getattr(split.blocks[0], name)[0]).item()
    before = path.read_bytes()
    split.blocks[0].states = mx.full(split.blocks[0].states.shape, float('nan'))
    with pytest.raises(ValidationError, match='finite'):
        checkpoint.save(path, split, split.config, None)
    assert path.read_bytes() == before


def test_router_auxiliary_enters_model_training(model_init):
    config = {'block': 'moe_trace', 'loss': 'ceonly', 'batch_size': 2, 'seq_len': 2, 'layers': 1}
    baseline = model_init({**config, 'router_aux': 0.0})
    balanced = model_init({**config, 'router_aux': 0.25})
    inputs, targets = [[65, 66], [65, 66]], [[66, 67], [66, 67]]
    plain, _ = baseline.train_window(inputs, targets, reset=(True, True))
    with_aux, _ = balanced.train_window(inputs, targets, reset=(True, True))
    assert with_aux.item() > plain.item()


def test_checkpoint_rejects_nonfinite_parameters_on_save_and_load(model_init, tmp_path):
    from tmt.runtime import checkpoint
    from tmt.util.validation import ValidationError

    model = model_init({'block': 'moe_trace', 'loss': 'ceonly'})
    path = tmp_path / 'checkpoint.safetensors'
    checkpoint.save(path, model, model.config, None)
    original = path.read_bytes()
    weight = model.blocks[0].core.write
    model.blocks[0].core.write = mx.full(weight.shape, float('nan'))
    with pytest.raises(ValidationError, match='finite'):
        checkpoint.save(path, model, model.config, None)
    assert path.read_bytes() == original

    tensors, metadata = mx.load(str(path), return_metadata=True)
    key = 'm.blocks.0.core.write'
    tensors[key] = mx.full(tensors[key].shape, float('inf'))
    mx.save_safetensors(str(path), tensors, metadata=metadata)
    with pytest.raises(ValidationError, match='finite'):
        checkpoint.load(path)
