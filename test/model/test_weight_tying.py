from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model, estimate_stack_params
from tmt.model.model import Model
from tmt.model.tokenizers import BPE
from tmt.runtime.checkpoint import DEFAULT_CONFIG, load, save
from tmt.runtime.i48_benchmark import (
    bptt_batch_update,
    forward_sequence_logits,
    generate_assoc_episode,
    generate_multihop_episode,
)
from tmt.runtime.w27_weight_tying_benchmark import (
    ARM_ORDER_W27,
    W27_DEV_SEEDS,
    W27_HELD_OUT_SEEDS,
    W27Hyperparams,
    _tokenize_with_answer_alignment,
    acquire_held_out_lock,
    build_w27_arm_specs,
    build_w27_bpe_merges,
    verify_w27_seed_split,
)
from tmt.util.validation import ValidationError

def _test_merges() -> list[tuple[int, int]]:
    return [(ord('t'), ord('h')), (257, ord('e')), (ord(' '), 258)]

def _base_cfg(arch: str, *, dim: int = 16, tie_weights: bool | None = None) -> dict:
    stack = ('tmt0', 'tmt0', 'tmt0', 'tmt0') if arch == 'tmt0' else ('tmt0', 'tmt0', 'tmt0', 'swa')
    cfg: dict = {
        **DEFAULT_CONFIG,
        'dim': dim,
        'layers': 4,
        'spread': 8,
        'block': stack[0],
        'block_stack': stack,
        'loss': 'ceonly',
        'lr': (1, 100, 3e-3),
    }
    if arch == 'tmt0x3+swa':
        cfg['swa_window'] = 12
        cfg['swa_heads'] = 2
        cfg['swa_head_dim'] = 4
    if tie_weights is not None:
        cfg['tie_weights'] = tie_weights
    return cfg

def test_weight_tying_default_off_backward_compatible():
    cfg = _base_cfg('tmt0', dim = 16)
    model = Model(cfg)
    assert model.tie_weights is False
    assert 'tie_weights' not in model.config
    assert isinstance(model.decoder.decode, nn.Linear)
    assert model.decoder._tied is None

    with pytest.raises(ValidationError, match = 'conflicts'):
        Model({**cfg, 'tie_weights': False}, tie_weights = True)

    with pytest.raises(ValidationError):
        Model({**cfg, 'tie_weights': 'yes'})  # type: ignore[dict-item]

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('use_bpe', (False, True))
def test_weight_tying_param_count_no_double_counting(arch: str, use_bpe: bool):
    merges = _test_merges() if use_bpe else None
    cfg_untied = _base_cfg(arch, dim = 16, tie_weights = False)
    cfg_tied = _base_cfg(arch, dim = 16, tie_weights = True)

    m_untied = Model(cfg_untied, merges = merges)
    m_tied = Model(cfg_tied, merges = merges)

    vocab = m_tied.aux['vocab']
    dim = cfg_tied['dim']
    assert m_tied.tie_weights is True
    assert m_untied.count() - m_tied.count() == vocab * dim + vocab
    assert estimate_stack_params(m_tied.config, vocab = vocab) == m_tied.count()
    assert estimate_stack_params(m_untied.config, vocab = vocab) == m_untied.count()

    # Decoder has zero independent parameters and embed.weight appears exactly once.
    assert dict(util.tree_flatten(m_tied.decoder.trainable_parameters())) == {}
    flat_names = [name for name, _ in util.tree_flatten(m_tied.trainable_parameters())]
    assert flat_names.count('encoder.embed.weight') == 1
    assert not any(name.startswith('decoder.') for name in flat_names)

    bd = m_tied.param_breakdown()
    assert bd['head'] == 0
    assert bd['embed'] == vocab * dim
    assert bd['enc_dec'] == vocab * dim
    assert bd['total'] == bd['enc_dec'] + bd['trunk'] == m_tied.count()

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
def test_weight_tying_shared_identity_and_logit_grad_flow(arch: str):
    cfg = _base_cfg(arch, dim = 16)
    mx.random.seed(7)
    model = Model(cfg, tie_weights = True)
    assert model.decoder._tied is not None
    assert model.decoder._tied[0] is model.encoder.embed

    # Forward decode matches transpose of encoder.embed.weight
    probe_x = mx.random.normal(shape = (3, 16))
    logits_tied = model.decoder.decode(probe_x)
    logits_ref = mx.matmul(probe_x, model.encoder.embed.weight.T)
    mx.eval(logits_tied, logits_ref)
    assert float(mx.max(mx.abs(logits_tied - logits_ref)).item()) <= 1e-6

    # Verify gradient flow from output logits to an unused input-embedding target row (token 200)
    target_tok = 200
    before_weight = mx.array(model.encoder.embed.weight)
    mx.eval(before_weight)

    params = model.trainable_parameters()

    def loss_fn(p):
        model.update(p)
        _, (out, _) = model.step(mx.array(65))
        return -out[target_tok] + mx.logsumexp(out)

    _, grads = mx.value_and_grad(loss_fn)(params)
    model.update(params)
    mx.eval(grads)
    row_grad = grads['encoder']['embed']['weight'][target_tok]
    assert float(mx.sum(mx.abs(row_grad)).item()) > 0.0

    # Shared weight identity persists across both online train_step and batched BPTT updates
    model.train_step((65, target_tok, False))
    after_step_weight = mx.array(model.encoder.embed.weight)
    mx.eval(after_step_weight)
    assert float(mx.sum(mx.abs(after_step_weight[target_tok] - before_weight[target_tok])).item()) > 0.0

    batch = [((65, 66, 67), (66, 67, 201), (0.33, 0.33, 0.34))]
    bptt_batch_update(model, batch)
    assert model.decoder._tied[0] is model.encoder.embed
    logits_after = model.decoder.decode(probe_x)
    ref_after = mx.matmul(probe_x, model.encoder.embed.weight.T)
    mx.eval(logits_after, ref_after)
    assert float(mx.max(mx.abs(logits_after - ref_after)).item()) <= 1e-6

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('tie', (False, True))
@pytest.mark.parametrize('use_bpe', (False, True))
def test_weight_tying_checkpoint_save_load_roundtrip(arch: str, tie: bool, use_bpe: bool, tmp_path: Path, model_snapshot):
    merges = _test_merges() if use_bpe else None
    raw_cfg = _base_cfg(arch, dim = 16)
    mx.random.seed(13)
    model = Model(raw_cfg, merges = merges, tie_weights = tie)

    for a, b in ((65, 66), (66, 67), (67, 68)):
        model.train_step((a, b, False))
    bptt_batch_update(model, [((68, 69, 70), (69, 70, 71), (0.33, 0.33, 0.34))])

    before = model_snapshot(model)
    ckpt = tmp_path / f'{arch}_tie_{tie}_bpe_{use_bpe}.safetensors'
    # Intentionally pass raw_cfg (without 'tie_weights') when tie=True to verify save() persists tied state.
    save(ckpt, model, raw_cfg, model.tokenizer.mergelist())

    tensors = mx.load(str(ckpt))
    if tie:
        assert not any(k.startswith('m.decoder.') or k.startswith('o.decoder.') for k in tensors)
    else:
        assert 'm.decoder.decode.weight' in tensors
        assert 'm.decoder.decode.bias' in tensors

    loaded, resolved = load(ckpt)
    assert loaded.tie_weights is tie
    assert bool(resolved.get('tie_weights', False)) is tie
    assert loaded.count() == model.count()
    assert model_snapshot(loaded) == before
    if tie:
        assert loaded.decoder._tied is not None
        assert loaded.decoder._tied[0] is loaded.encoder.embed

    # Verify continuing training produces exact bit-identical states on loaded vs original
    loaded.train_step((71, 72, False))
    model.train_step((71, 72, False))
    assert model_snapshot(loaded) == model_snapshot(model)

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
def test_weight_tying_strict_causality_and_bptt_parity(arch: str):
    merges = _test_merges()
    cfg = _base_cfg(arch, dim = 16, tie_weights = True)
    model = build_stack_model(cfg, model_seed = 19, merges = merges)

    seq_a = model.tokenizer.encode(b'the boat a1;b2;c3;d4;calm;?b2')
    cutoff = len(seq_a) // 2
    seq_b = seq_a[:cutoff + 1] + [((tok + 17) % 120) + 33 for tok in seq_a[cutoff + 1:]]

    def step_rollout(seq: list[int]) -> list[mx.array]:
        model.reset()
        outs = []
        for tok in seq:
            _, (logits, _) = model.step(mx.array(tok), frozen = True)
            mx.eval(logits)
            outs.append(mx.array(logits))
        return outs

    step_a = step_rollout(seq_a)
    step_b = step_rollout(seq_b)
    for t in range(cutoff + 1):
        assert float(mx.max(mx.abs(step_a[t] - step_b[t])).item()) == 0.0

    bptt_a = forward_sequence_logits(model, seq_a, differentiable = True)
    bptt_b = forward_sequence_logits(model, seq_b, differentiable = True)
    mx.eval(bptt_a, bptt_b)
    assert float(mx.max(mx.abs(bptt_a[:cutoff + 1] - bptt_b[:cutoff + 1])).item()) == 0.0
    assert float(mx.max(mx.abs(bptt_a[cutoff + 1:] - bptt_b[cutoff + 1:])).item()) > 0.0
    assert float(mx.max(mx.abs(bptt_a - mx.stack(step_a, axis = 0))).item()) <= 1e-5

def test_w27_iso_total_parity_seed_guards_and_bpe_alignment(tmp_path: Path):
    assert verify_w27_seed_split(W27_DEV_SEEDS, 'dev') == W27_DEV_SEEDS
    assert verify_w27_seed_split(W27_HELD_OUT_SEEDS, 'held_out') == W27_HELD_OUT_SEEDS
    assert set(W27_DEV_SEEDS).isdisjoint(set(W27_HELD_OUT_SEEDS))

    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_w27_seed_split((11, 26601), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_w27_seed_split((11, 22, 33), 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'):
        verify_w27_seed_split((11, 11, 22), 'dev')

    lock_file = tmp_path / 'held_out.lock'
    assert acquire_held_out_lock(lock_file) == lock_file
    assert lock_file.exists()
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        acquire_held_out_lock(lock_file)

    hp = W27Hyperparams()
    specs, merges = build_w27_arm_specs(hp)
    assert tuple(specs.keys()) == ARM_ORDER_W27
    assert len(merges) == hp.bpe_merges

    bpe = BPE(merges)
    assert bpe.size == 257 + hp.bpe_merges

    # Verify exact parameter counts & <= 3% iso-total parity
    for vocab_regime in ('byte', 'bpe1025'):
        for arch in ('tmt0', 'tmt0x3+swa'):
            u_spec = specs[f'{vocab_regime}:{arch}:untied']
            id_spec = specs[f'{vocab_regime}:{arch}:tied_iso_dim']
            it_spec = specs[f'{vocab_regime}:{arch}:tied_iso_total']

            u_m = build_stack_model(u_spec['config'], model_seed = 11, merges = u_spec['merges'])
            id_m = build_stack_model(id_spec['config'], model_seed = 11, merges = id_spec['merges'])
            it_m = build_stack_model(it_spec['config'], model_seed = 11, merges = it_spec['merges'])

            assert u_m.count() == u_spec['estimated_params']
            assert id_m.count() == id_spec['estimated_params']
            assert it_m.count() == it_spec['estimated_params']
            assert id_m.count() < u_m.count()
            assert abs(it_m.count() - u_m.count()) / float(u_m.count()) <= 0.03

    # Verify BPE boundary safety on 1-hop & 2-hop recall episodes
    import random
    rng = random.Random(11)
    for slot in range(32):
        full_a, prompt_a, ans_a = generate_assoc_episode(rng, 4, 10, query_slot = slot % 4)
        assert bpe.encode(full_a) == bpe.encode(prompt_a) + [ord(ans_a)]
        toks_a, pos_a = _tokenize_with_answer_alignment(bpe, full_a, [len(prompt_a) - 1])
        assert toks_a[pos_a[0] + 1] == ord(ans_a)

        full_m, prompt_m, br, ans_m = generate_multihop_episode(rng, 4, 4, query_slot = slot % 4)
        assert bpe.encode(full_m) == bpe.encode(prompt_m) + [ord(br), ord(ans_m)]
