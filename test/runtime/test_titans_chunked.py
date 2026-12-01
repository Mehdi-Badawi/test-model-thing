import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
import pytest

from tmt.runtime import episodic


LEARNED = {
    'block': 'titans', 'loss': 'ceonly',
    'titans_learned_memory': True, 'titans_surprise_threshold': 0.65,
}


def assert_parity(actual, expected):
    actual_leaves = tree_flatten(actual)
    expected_leaves = tree_flatten(expected)
    for (name, value), (expected_name, reference) in zip(actual_leaves, expected_leaves, strict = True):
        assert name == expected_name
        assert value.shape == reference.shape
        assert value.dtype == reference.dtype
        assert mx.max(mx.abs(value - reference)).item() <= 1e-6, name


@pytest.mark.parametrize('dim', [32, 64, 128])
@pytest.mark.parametrize('length', [1, 7, 8, 9, 15, 16, 17, 32])
@pytest.mark.parametrize('batch_size', [1, 3])
def test_chunked_rollout_and_gradients_match_token_loop(model_init, dim, length, batch_size):
    model = model_init({**LEARNED, 'dim': dim})
    tokens = ((mx.arange(batch_size * length) * 53 + 17) % 256).reshape(batch_size, length)
    targets = (tokens[:, -1] + 7) % 256
    episode = episodic.EpisodeBatch(tokens[:, :-1], tokens[:, -1:], targets)
    state = episodic.initial_state(model, batch_size)
    parameters = model.trainable_parameters()

    def reference(params):
        model.update(params)
        outputs, next_state = episodic.rollout(model, tokens, state, trace = [])
        logits = model.decoder.decode(outputs)
        loss = nn.losses.cross_entropy(logits[:, -1], targets, reduction = 'mean')
        return loss, (logits, next_state)

    mx.disable_compile()
    try:
        (loss_and_aux, reference_gradient) = mx.value_and_grad(reference)(parameters)
    finally:
        mx.enable_compile()
        model.update(parameters)
    reference_loss, (reference_logits, reference_state) = loss_and_aux
    outputs, state_after = episodic.rollout(model, tokens, state)
    (loss, meta_state), gradient = episodic.episode_value_and_grad(model, episode)
    assert_parity(
        (model.decoder.decode(outputs), state_after, loss, meta_state, gradient),
        (reference_logits, reference_state, reference_loss, reference_state, reference_gradient),
    )


@pytest.mark.parametrize('threshold,ungated', [(0.0, False), (0.05, False), (0.65, True)])
@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('checkpoint_chunks', [False, True])
def test_chunked_multilayer_state_and_boundary_gradients(model_init, threshold, ungated, detach, checkpoint_chunks):
    model = model_init({
        **LEARNED, 'dim': 32, 'layers': 2, 'titans_learned_memory': ungated,
        'titans_surprise_threshold': threshold,
        'titans_checkpoint_chunks': checkpoint_chunks,
    })
    tokens = mx.arange(20).reshape(1, -1)
    _, warm = episodic.rollout(model, tokens[:, :3], episodic.initial_state(model, 1), trace = [])
    warm = tree_map(mx.stop_gradient, warm)

    def read(state, trace):
        hidden, final = episodic.rollout(
            model, tokens[:, 3:], state, detach = detach, ungated = ungated, trace = trace,
        )
        return mx.sum(hidden[:, -1]), (hidden, final)

    assert_parity(mx.value_and_grad(read)(warm, None), mx.value_and_grad(read)(warm, []))


def test_empty_episode_preserves_incoming_state(model_init):
    model = model_init(LEARNED)
    state = episodic.initial_state(model, 2)
    outputs, final = episodic.rollout(model, mx.zeros((2, 0), dtype = mx.int32), state)
    assert outputs.shape == (2, 0, model.config['dim'])
    assert_parity(final, state)


@pytest.mark.parametrize('fast', [False, True])
def test_hybrid_chunked_rollout_matches_uncompiled_with_working_memory(model_init, fast):
    model = model_init({**LEARNED, 'layers': 2, 'titans_working_memory': True})
    working = model.blocks[-1]
    working.weights.weight = mx.ones_like(working.weights.weight) * 0.05
    tokens = mx.arange(34).reshape(2, -1)
    state = episodic.initial_state(model, 2)
    mx.disable_compile()
    try:
        reference = episodic.rollout(model, tokens, state, fast = fast, trace = [])
    finally:
        mx.enable_compile()
    actual = episodic.rollout(model, tokens, state, fast = fast)
    assert_parity(actual, reference)
    if not fast:
        for before, after in zip(state[:-1], actual[1][:-1], strict = True):
            assert mx.array_equal(before['M'], after['M']).item()


@pytest.mark.parametrize('loss_name', ['ceonly', 'tmt0'])
def test_compiled_online_step_matches_eager_updates(model_init, loss_name):
    config = {**LEARNED, 'dim': 32, 'layers': 2, 'loss': loss_name}
    candidate, reference = model_init(config), model_init(config)
    for index in range(5):
        token = mx.array(65 + index)
        target = mx.array(66 + index)
        if index == 3:
            # A new slow value must be observed even after the graph is cached.
            for model in (candidate, reference):
                model.encoder.freeze()
                model.encoder.embed.weight = model.encoder.embed.weight * 0.9
                mx.eval(model.encoder.parameters())
        if index == 4:
            candidate.freeze()
            reference.freeze()

        parameters = reference.trainable_parameters()

        def objective(params, _probe):
            reference.update(params)
            return reference._training_loss(reference.step(token), target)

        try:
            (expected, (states, _, logits, stop, terms)), (grads, _) = mx.value_and_grad(
                objective, argnums = (0, 1),
            )(parameters, mx.array(0.0))
        finally:
            reference.update(parameters)
        for block, fields in zip(reference.blocks, states, strict = True):
            block.commit(fields, {})
        reference.optimizer.apply(reference, grads)

        metrics = {}
        value, output = candidate.train_step((token.item(), target.item(), False), metrics)
        assert_parity((value, output), (expected, (logits, stop)))
        assert set(metrics) == set(terms)
        for name, term in terms.items():
            assert abs(metrics[name] - term.item()) <= 1e-6
        assert_parity(candidate.parameters(), reference.parameters())
        assert_parity(candidate.optimizer.opt.state, reference.optimizer.opt.state)
        assert candidate.optimizer.opt.state['step'].item() == index + 1
