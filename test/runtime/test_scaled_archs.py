"""Contract tests for the scaled real-engine comparison."""

import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.runtime import checkpoint, scaled_archs as scaled
from tmt.util.validation import ValidationError


@pytest.mark.parametrize('block', scaled.BLOCKS)
def test_ragged_rollout_matches_scalar_lanes(model_init, block):
    config = {'block': block, 'layers': 2, 'ffn_dim': 7}
    packed = model_init(config)
    independent = [model_init(config) for _ in range(3)]
    for rows in ([[65, 66, 67], [68], []], [[70], [], [69, 70]]):
        _, out = packed.rollout_window(rows)
        for lane, (worker, tokens) in enumerate(zip(independent, rows, strict=True)):
            for position, token in enumerate(tokens):
                _, (logits, _) = worker.step(mx.array(token), frozen=True)
                assert mx.allclose(logits, out[lane, position], atol=1e-6, rtol=1e-5).item()
            for batched, scalar in zip(packed.blocks, worker.blocks, strict=True):
                for name in scalar.statefields:
                    assert mx.allclose(getattr(batched, name)[lane], getattr(scalar, name), atol=1e-6).item()


@pytest.mark.parametrize('block', ('gdn', 'cms', 'titans'))
def test_batched_one_token_gradient_with_history(monkeypatch, model_init, block):
    config = {'block': block, 'layers': 2, 'rank': 2, 'loss': 'ceonly'}
    packed = model_init({**config, 'batch_size': 3, 'seq_len': 3})
    scalars = [model_init(config) for _ in range(3)]

    def capture(model):
        gradients = {}

        def apply(_, grads):
            gradients.update(util.tree_flatten(grads))
            mx.eval(gradients)

        monkeypatch.setattr(model.optimizer, 'apply', apply)
        return gradients

    combined = capture(packed)
    individual = [capture(model) for model in scalars]
    for currents, targets, resets in (
        ([[65], [66], [65]], [[67], [68], [67]], [True] * 3),
        ([[67], [68], [67]], [[65], [66], [68]], [False] * 3),
        ([[65], [65], []], [[69], [70], []], [False, True, False]),
    ):
        loss, _ = packed.train_window(currents, targets, reset=resets)
        losses, active = [], []
        for model, grads, current, target, reset in zip(scalars, individual, currents, targets, resets):
            if reset:
                model.reset()
            if current:
                scalar_loss, _ = model.train_step((current[0], target[0], False))
                losses.append(scalar_loss.item())
                active.append(grads)
        assert loss.item() == pytest.approx(sum(losses) / len(losses), abs=1e-6)
        for name, gradient in combined.items():
            expected = sum(grads[name] for grads in active) / len(active)
            assert mx.allclose(gradient, expected, atol=2e-6, rtol=1e-5).item(), name


@pytest.mark.parametrize('block', scaled.BLOCKS)
def test_batched_checkpoint_validates_every_lane(model_init, block, tmp_path):
    config = {'block': block, 'batch_size': 2, 'seq_len': 3, 'rank': 2, 'ffn_dim': 7}
    model = model_init(config)
    loss, _ = model.train_window([[65, 66], [65, 66, 67]], [[66, 67], [66, 67, 68]])
    assert math.isfinite(loss.item())
    good = model.snapshot()
    path = tmp_path / 'state.safetensors'
    checkpoint.save(path, model, model.config, None)
    loaded, _ = checkpoint.load(path)
    state = model.blocks[0].statefields[0]
    expected = getattr(model.blocks[0], state)[0]
    assert mx.array_equal(loaded.snapshot()[0][state], expected).item()

    for fault in (float('nan'), float('inf')):
        fields = {**good[0], state: mx.stack([expected, mx.full_like(expected, fault)])}
        with pytest.raises(ValidationError):
            model.restore([fields])
        assert mx.array_equal(model.snapshot()[0][state], good[0][state]).item()
        setattr(model.blocks[0], state, fields[state])
        with pytest.raises(ValidationError):
            checkpoint.save(path, model, model.config, None)
        model.restore(good)

    # Inject a non-finite runtime array into the legacy single-lane format.
    tensors, metadata = mx.load(path, return_metadata=True)
    tensors[f'm.blocks.0.{state}'] = mx.full_like(expected, float('nan'))
    mx.save_safetensors(path, tensors, metadata)
    with pytest.raises(ValidationError):
        checkpoint.load(path)


@pytest.mark.parametrize('layers', (2, 4))
def test_parameter_match_and_balanced_control(model_init, layers):
    counts = [model_init(scaled.model_config(block, layers)).count() for block in scaled.BLOCKS]
    assert max(counts) <= 1.05 * min(counts)
    if layers == 4:
        assert all(250_000 <= count <= 300_000 for count in counts)

    corpus = scaled.make_corpus(11)
    assert [len(getattr(corpus, part)) for part in ('unchanged', 'new', 'updated')] == [16] * 3
    assert len({fact.name for part in ('unchanged', 'new', 'updated') for fact in getattr(corpus, part)}) == 48
    assert set(corpus.control) <= set(corpus.base)
    assert all(shift[:-3] == control[:-3] and shift[-2:] == control[-2:]
               for shift, control in zip(corpus.shift, corpus.control, strict=True))
    assert len(list(scaled.batches(corpus.shift, stop=True))) == 4


@pytest.mark.parametrize('block', ('tmt0', 'tmt1'))
def test_batched_wake_matches_scalar_and_sleep_spends_fixed_updates(model_init, block):
    config = {'block': block, 'consolidation': {'capacity': 16, 'sleep_steps': 3, 'seed': 11}}
    scalar = model_init(config)
    packed = model_init({**config, 'batch_size': 2, 'seq_len': 4})
    documents = (b'abcd', b'ace', b'd')
    for doc in documents:
        for pos, (current, target) in enumerate(zip(doc, (*doc[1:], 256), strict=True)):
            scalar.consolidation.wake_step(scalar, (current, target, target == 256), tuple(doc[:pos]))
    assert packed.consolidation.wake_documents(packed, documents) == 8
    single, multi = scalar.consolidation, packed.consolidation
    for left, right in zip(single.memory.episodes, multi.memory.episodes, strict=True):
        assert (left.context, left.target) == (right.context, right.target)
        assert mx.allclose(left.arrival, right.arrival, atol=1e-3).item()
        assert mx.allclose(left.teacher, right.teacher, atol=1e-3).item()
    assert mx.allclose(single._fast, multi._fast, atol=1e-6).item()

    sleep = multi.sleep(packed, batched=True)
    assert sleep.steps == packed.optimizer.opt.state['step'].item() == 3
    assert math.isfinite(sleep.loss)
    assert mx.all(multi._fast == 0).item()
    assert all(block.batch_size == 1 for block in packed.blocks)


def test_titans_reset_m_uses_same_slow_weights(model_init):
    config = {'block': 'titans', 'layers': 2, 'ffn_dim': 7}
    live = model_init(config)
    slow = model_init({**config, 'titans_reset_memory': True})
    slow.update(live.trainable_parameters())
    source = [[65, 66, 67], [68, 69, 70]]
    _, live_logits = live.rollout_window(source)
    _, slow_logits = slow.rollout_window(source)
    assert mx.allclose(live_logits[:, 0], slow_logits[:, 0], atol=1e-6).item()
    assert not mx.allclose(live_logits[:, 1:], slow_logits[:, 1:]).item()
    assert all(mx.all(block.M == 0).item() for block in slow.blocks)
    assert any(mx.any(block.M != 0).item() for block in live.blocks)


def _sleep_inputs():
    config = scaled.model_config('tmt0', 2)
    checkpoint.seed(11)
    model = scaled.Model(config)
    state = model.trainable_parameters(), util.tree_map(lambda value: value, model.optimizer.opt.state)
    return config, state, scaled.make_corpus(11)


def test_sleep_arm_accounts_updates_and_tokens():
    config, state, corpus = _sleep_inputs()
    arrivals = sum(map(len, corpus.base[:2 * scaled.BATCH] + corpus.shift[:2 * scaled.BATCH]))
    for updates in (2, 4):
        _, training = scaled.sleep_arm(config, state, corpus, 11, updates)
        assert training.updates == updates
        assert training.optimized_tokens == updates * scaled.BATCH
        assert training.wake_tokens == arrivals
        report = training.report()
        assert report['tokens_per_second'] == pytest.approx(
            (training.optimized_tokens + training.wake_tokens) / training.elapsed_seconds)


@pytest.mark.parametrize('field', ('loss', 'teacher_kl', 'anchor_kl'))
@pytest.mark.parametrize('bad', (float('nan'), float('inf')))
def test_sleep_arm_rejects_non_finite_loss(monkeypatch, field, bad):
    config, state, corpus = _sleep_inputs()

    from tmt.runtime import consolidation
    original = consolidation.Consolidation.sleep

    def sleep(self, model, **kwargs):
        report = original(self, model, **kwargs)
        values = {'steps': report.steps, 'loss': report.loss, 'teacher_kl': report.teacher_kl,
                  'anchor_kl': report.anchor_kl, field: bad}
        return consolidation.SleepReport(**values)

    monkeypatch.setattr(consolidation.Consolidation, 'sleep', sleep)
    with pytest.raises(RuntimeError, match='non-finite tmt0 sleep loss'):
        scaled.sleep_arm(config, state, corpus, 11, 2)


def test_titans_reset_arm_uses_clamped_reference_and_keeps_live_reference():
    corpus = scaled.make_corpus(11)
    result = scaled.run_block('titans', 2, 11, corpus, scaled.lm_schedule(11)[:1], 4, 8)
    arm = result['arms'][scaled.RESET_ARM]
    assert 'forgetting_delta_live_ref' in arm
    assert math.isfinite(arm['forgetting_delta']) and math.isfinite(arm['forgetting_delta_live_ref'])
    assert arm['forgetting_delta'] != pytest.approx(arm['forgetting_delta_live_ref'])
    assert scaled.SLEEP_STEP not in result['arms']


def test_wake_to_sleep_arms_report_matched_budgets():
    corpus = scaled.make_corpus(11)
    result = scaled.run_block('tmt0', 2, 11, corpus, scaled.lm_schedule(11)[:1], 4, 8)
    step, token = result['arms'][scaled.SLEEP_STEP], result['arms'][scaled.SLEEP_TOKEN]
    online = result['arms']['Online']['training']
    assert step['training']['updates'] == online['updates'] == 8
    assert token['training']['optimized_tokens'] == online['optimized_tokens'] == 8 * scaled.BATCH * scaled.WIDTH
    assert token['training']['updates'] == 8 * scaled.BATCH
    assert step['training']['optimized_tokens'] == 8 * scaled.BATCH
    assert 'Wake-to-Sleep' not in result['arms']
