"""Exercise the label-free boundary, matched budgets, and exact revocation."""

import mlx.core as mx
import pytest

from tmt.runtime import cl_benchmark as cl, routing_benchmark as routing, scaled_archs as scaled
from tmt.runtime.adapter_routing import KeySupport, RoutingConfig


def test_content_support_is_causal_and_bounded():
    gate = KeySupport()
    config = RoutingConfig(0.8, 4)
    a, b = b'AB'
    assert gate.alpha((a, b), config) == (0.0, 0.0)
    gate.observe((a,))
    assert gate.alpha((a, b), config) == (0.2, 0.0)
    assert gate.alpha((a, b), config) == (0.2, 0.0)
    gate.observe((a,) * 10)
    assert gate.alpha((a, b), config) == (0.8, 0.0)


def test_router_receives_only_keys_when_wrappers_and_labels_change(model_init):
    model = model_init({'batch_size': 2, 'seq_len': 16})
    adapter = cl.DecoderAdapter(model, rank=2, seed=11)
    state = KeySupport()
    config = RoutingConfig(1.0, 1)
    calls = []

    def spy(keys):
        assert keys == tuple(b'AZ')
        result = state.alpha(keys, config)
        calls.append(result)
        return result

    train = [[*b'Save code -> A1.'], [*b'Read code -> X2.']]
    other = [[*b'Wipe abcd ++ A4!'], [*b'Wake abcd ++ X3!']]
    assert routing.observed_keys(train) == routing.observed_keys(other) == tuple(b'AX')
    state.observe(routing.observed_keys(train))
    initial = (cl.Fact('A', '1', '2'), cl.Fact('Z', '2', '1'))
    changed = (cl.Fact('A', '4', '3'), cl.Fact('Z', '3', '4'))
    routing.score(model, routing.Session((), {'unchanged': initial}), adapter, route=spy)
    routing.score(model, routing.Session((), {'updated': changed}), adapter,
                  route=spy, wrapper='AZ in a different wrapper -> ')
    assert calls == [(1.0, 0.0)] * 2


def test_zero_gate_restores_exact_logits_in_mixed_batch(model_init):
    model = model_init({'batch_size': 2, 'seq_len': 8, 'loss': 'ceonly'})
    adapter = cl.DecoderAdapter(model, rank=2, seed=11)
    current, target = [[65, 66], [67, 68]], [[66, 65], [68, 67]]
    adapter.train_window(model, current, target, reset=True)
    features, logits = model.rollout_window(current, reset=True, fast=False)
    assert adapter(features, logits, alpha=0.0) is logits
    mixed = adapter(features, logits, alpha=mx.array([[0.0, 1.0], [1.0, 0.0]]))
    attached = adapter(features, logits)
    for lane in range(2):
        assert mx.array_equal(mixed[lane, lane], logits[lane, lane]).item()
        assert mx.array_equal(mixed[lane, 1-lane], attached[lane, 1-lane]).item()
        assert not mx.array_equal(mixed[lane, 1-lane], logits[lane, 1-lane]).item()


def test_four_night_stream_uses_disjoint_probes_and_revisits_prior_keys():
    base, nights = routing.four_nights(11)
    prior = {chr(doc[routing.KEY_POSITION]): chr(doc[routing.KEY_POSITION + 1]) for doc in base}
    for index, session in enumerate(nights):
        groups = session.groups
        keys = [{fact.name for fact in facts} for facts in groups.values()]
        assert sum(map(len, keys)) == len(set.union(*keys))
        assert all(fact.name not in prior for fact in groups['new'])
        assert all(prior[fact.name] == fact.alternative != fact.target for fact in groups['updated'])
        assert all(prior[fact.name] == fact.target for fact in groups.get('retained', ()))
        current = {fact.name: fact.target for name in ('new', 'updated') for fact in groups[name]}
        arrival = {chr(doc[routing.KEY_POSITION]): chr(doc[routing.KEY_POSITION + 1])
                   for doc in session.documents}
        assert arrival == current
        assert len(session.documents) == 2 * len(current)
        assert len(groups.get('retained', ())) == (0, 12, 22, 32)[index]
        prior.update(current)


def test_routing_arms_share_budget_and_keep_the_warmup_exact(monkeypatch):
    monkeypatch.setattr(routing, 'UPDATES', 2)
    monkeypatch.setattr(routing, 'BUDGET', 2 * scaled.BATCH * scaled.WIDTH)
    monkeypatch.setattr(scaled, 'WARMUP_UPDATES', 4)
    config = RoutingConfig(1.0, 1)
    replay = routing.run_workload(11, *routing.shift(11), (config,))['nights'][0]
    assert tuple(replay['arms']) == routing.ARMS
    for arm, row in replay['arms'].items():
        assert row['training']['opt_updates'] == 2
        assert row['training']['opt_tokens'] == 512
        assert row['training']['wake_tokens'] == (1024 if arm == routing.SLEEP else 0)
        assert row['training']['replay_tokens'] == (256 if arm == routing.REPLAY else 0)
    detached = replay['arms'][routing.DETACHED]
    assert detached['forgetting_delta'] == 0.0
    assert detached['after'] == replay['warmup']
    assert replay['arms'][routing.SELF] == replay['arms'][routing.ORACLE]


def test_held_out_requires_clean_freeze_with_full_sha(tmp_path, monkeypatch):
    sha = 'a' * 40
    status = b''

    def git(command, **kwargs):
        assert kwargs['text']
        return sha if command[1] == 'rev-parse' else status.decode()

    monkeypatch.setattr(routing.subprocess, 'check_output', git)
    manifest = tmp_path / 'freeze.json'
    monkeypatch.setattr(routing, 'FROZEN_CONFIG', manifest)
    with pytest.raises(ValueError, match='freeze dev routing'):
        routing.frozen_config(sha)
    config = {'strength': 0.5, 'full_support': 16}
    routing.write_json(manifest, {'dev_seeds': (11, 22, 44), 'routing': config})
    with pytest.raises(ValueError, match='designated dev seeds'):
        routing.frozen_config(sha)
    routing.write_json(manifest, {'dev_seeds': routing.DEV, 'routing': config})
    with pytest.raises(ValueError, match='full freeze SHA'):
        routing.frozen_config(sha[:7])
    status = b' M src/tmt/runtime/adapter_routing.py'
    with pytest.raises(ValueError, match='clean HEAD'):
        routing.frozen_config(sha)
    status = b''
    assert routing.frozen_config(sha) == RoutingConfig(**config)
