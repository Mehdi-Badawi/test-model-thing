from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model, estimate_stack_params
from tmt.model.model import Model
from tmt.runtime.checkpoint import DEFAULT_CONFIG, load, save
from tmt.runtime.i48_benchmark import bptt_batch_update, forward_sequence_logits
from tmt.runtime.w27_weight_tying_benchmark import acquire_held_out_lock
from tmt.runtime.w28_decoupled_tied_head_benchmark import (
    ARM_ORDER_W28,
    W28_DEV_SEEDS,
    W28_HELD_OUT_SEEDS,
    W28Hyperparams,
    build_w28_arm_specs,
    summarize_w28_benchmark,
    verify_w28_seed_split,
)
from tmt.util.validation import ValidationError

def _test_merges() -> list[tuple[int, int]]:
    return [(ord('t'), ord('h')), (257, ord('e')), (ord(' '), 258)]

def _cfg(
    arch: str,
    *,
    dim: int = 16,
    tie_weights: bool | None = None,
    tied_head_mode: str | None = None,
    tied_head_rank: int | None = None,
    tied_head_init_scale: float | None = None,
) -> dict:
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
    if tied_head_mode is not None:
        cfg['tied_head_mode'] = tied_head_mode
    if tied_head_rank is not None:
        cfg['tied_head_rank'] = tied_head_rank
    if tied_head_init_scale is not None:
        cfg['tied_head_init_scale'] = tied_head_init_scale
    return cfg

def test_decoupled_tied_head_validation_and_backward_compat():
    # Plain tie_weights=True leaves tied_head_mode out of config for Wave 27 compatibility.
    plain = Model(_cfg('tmt0', tie_weights = True))
    assert plain.tie_weights is True
    assert plain.tied_head_mode == 'plain'
    assert 'tied_head_mode' not in plain.config

    with pytest.raises(ValidationError, match = 'requires tie_weights=True'):
        Model(_cfg('tmt0', tie_weights = False, tied_head_mode = 'rmsnorm_scale'))

    with pytest.raises(ValidationError, match = 'requires tie_weights=True'):
        Model(_cfg('tmt0'), tied_head_mode = 'lowrank_proj')

    with pytest.raises(ValidationError, match = 'conflicts'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'rmsnorm_scale'), tied_head_mode = 'lowrank_proj')

    with pytest.raises(ValidationError, match = 'unknown'):
        Model(_cfg('tmt0', tie_weights = True), tied_head_mode = 'bad_mode')

    with pytest.raises(ValidationError):
        Model(_cfg('tmt0', dim = 16, tie_weights = True, tied_head_mode = 'lowrank_proj', tied_head_rank = 32))

    with pytest.raises(ValidationError):
        Model(_cfg('tmt0', dim = 16, tie_weights = True, tied_head_mode = 'rmsnorm_scale', tied_head_init_scale = 0.0))

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('use_bpe', (False, True))
@pytest.mark.parametrize('mode', ('rmsnorm_scale', 'lowrank_proj'))
def test_decoupled_param_counts_no_double_counting(arch: str, use_bpe: bool, mode: str):
    merges = _test_merges() if use_bpe else None
    dim = 16
    rank = 4
    m_untied = Model(_cfg(arch, dim = dim, tie_weights = False), merges = merges)
    m_plain = Model(_cfg(arch, dim = dim, tie_weights = True), merges = merges)
    m_dec = Model(
        _cfg(
            arch,
            dim = dim,
            tie_weights = True,
            tied_head_mode = mode,
            tied_head_rank = rank if mode == 'lowrank_proj' else None,
        ),
        merges = merges,
    )

    vocab = m_dec.aux['vocab']
    expected_head = (dim + vocab) if mode == 'rmsnorm_scale' else (2 * dim * rank + vocab)
    assert m_dec.count() - m_plain.count() == expected_head
    assert estimate_stack_params(m_dec.config, vocab = vocab) == m_dec.count()

    flat_names = [name for name, _ in util.tree_flatten(m_dec.trainable_parameters())]
    assert flat_names.count('encoder.embed.weight') == 1

    bd = m_dec.param_breakdown()
    assert bd['embed'] == vocab * dim
    assert bd['head'] == expected_head
    assert bd['enc_dec'] == vocab * dim + expected_head
    assert bd['total'] == bd['enc_dec'] + bd['trunk'] == m_dec.count()
    assert m_dec.count() < m_untied.count()

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('mode', ('rmsnorm_scale', 'lowrank_proj'))
def test_decoupled_forward_parity_shared_embed_and_grad_flow(arch: str, mode: str):
    cfg = _cfg(
        arch,
        dim = 16,
        tie_weights = True,
        tied_head_mode = mode,
        tied_head_rank = 4 if mode == 'lowrank_proj' else None,
        tied_head_init_scale = 1.5 if mode == 'rmsnorm_scale' else 0.1,
    )
    mx.random.seed(21)
    model = Model(cfg)
    assert model.decoder._tied is not None
    assert model.decoder._tied[0] is model.encoder.embed

    probe_x = mx.random.normal(shape = (3, 16))
    logits = model.decoder.decode(probe_x)
    if mode == 'rmsnorm_scale':
        normed = mx.fast.rms_norm(probe_x, model.decoder.norm.weight, model.decoder.norm.eps)
        ref = mx.matmul(normed, model.encoder.embed.weight.T) + model.decoder.bias
    else:
        decoupled = probe_x + mx.matmul(mx.matmul(probe_x, model.decoder.proj_a), model.decoder.proj_b)
        ref = mx.matmul(decoupled, model.encoder.embed.weight.T) + model.decoder.bias
    mx.eval(logits, ref)
    assert float(mx.max(mx.abs(logits - ref)).item()) <= 1e-6

    # Check gradient flow to unused embedding row 200 and to decoder head params
    target_tok = 200
    before_embed = mx.array(model.encoder.embed.weight)
    mx.eval(before_embed)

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
    assert float(mx.sum(mx.abs(grads['decoder']['bias'])).item()) > 0.0

    # Shared identity persists across online train_step and batched BPTT
    model.train_step((65, target_tok, False))
    after_step_embed = mx.array(model.encoder.embed.weight)
    mx.eval(after_step_embed)
    assert float(mx.sum(mx.abs(after_step_embed[target_tok] - before_embed[target_tok])).item()) > 0.0

    batch = [((65, 66, 67), (66, 67, 201), (0.33, 0.33, 0.34))]
    bptt_batch_update(model, batch)
    assert model.decoder._tied[0] is model.encoder.embed

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('mode', ('rmsnorm_scale', 'lowrank_proj'))
@pytest.mark.parametrize('use_bpe', (False, True))
def test_decoupled_checkpoint_save_load_roundtrip(
    arch: str, mode: str, use_bpe: bool, tmp_path: Path, model_snapshot
):
    merges = _test_merges() if use_bpe else None
    raw_cfg = _cfg(
        arch,
        dim = 16,
        tied_head_rank = 4 if mode == 'lowrank_proj' else None,
        tied_head_init_scale = 0.0 if mode == 'lowrank_proj' else 1.5,
    )
    mx.random.seed(17)
    model = Model(raw_cfg, merges = merges, tie_weights = True, tied_head_mode = mode)

    for a, b in ((65, 66), (66, 67), (67, 68)):
        model.train_step((a, b, False))
    bptt_batch_update(model, [((68, 69, 70), (69, 70, 71), (0.33, 0.33, 0.34))])

    before = model_snapshot(model)
    ckpt = tmp_path / f'{arch}_{mode}_bpe_{use_bpe}.safetensors'
    save(ckpt, model, raw_cfg, model.tokenizer.mergelist())

    tensors = mx.load(str(ckpt))
    assert 'm.decoder.bias' in tensors
    assert 'm.decoder.decode.weight' not in tensors

    loaded, resolved = load(ckpt)
    assert loaded.tie_weights is True
    assert loaded.tied_head_mode == mode
    assert resolved.get('tied_head_mode') == mode
    assert loaded.count() == model.count()
    assert model_snapshot(loaded) == before
    assert loaded.decoder._tied is not None
    assert loaded.decoder._tied[0] is loaded.encoder.embed

    loaded.train_step((71, 72, False))
    model.train_step((71, 72, False))
    assert model_snapshot(loaded) == model_snapshot(model)

@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('mode', ('rmsnorm_scale', 'lowrank_proj'))
def test_decoupled_strict_causality_and_bptt_parity(arch: str, mode: str):
    merges = _test_merges()
    cfg = _cfg(
        arch,
        dim = 16,
        tie_weights = True,
        tied_head_mode = mode,
        tied_head_rank = 4 if mode == 'lowrank_proj' else None,
        tied_head_init_scale = 0.1 if mode == 'lowrank_proj' else 1.0,
    )
    model = build_stack_model(cfg, model_seed = 23, merges = merges)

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

def test_w28_arm_matrix_budget_and_seed_guards(tmp_path: Path):
    assert verify_w28_seed_split(W28_DEV_SEEDS, 'dev') == W28_DEV_SEEDS
    assert verify_w28_seed_split(W28_HELD_OUT_SEEDS, 'held_out') == W28_HELD_OUT_SEEDS
    assert set(W28_DEV_SEEDS).isdisjoint(set(W28_HELD_OUT_SEEDS))

    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_w28_seed_split((11, 27101), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_w28_seed_split((11, 22, 33), 'held_out')

    lock_file = tmp_path / 'held_out_w28.lock'
    assert acquire_held_out_lock(lock_file) == lock_file
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        acquire_held_out_lock(lock_file)

    hp = W28Hyperparams()
    specs, merges = build_w28_arm_specs(hp, enforce_budget = True)
    assert tuple(specs.keys()) == ARM_ORDER_W28
    assert len(ARM_ORDER_W28) == 16
    assert len(merges) == hp.bpe_merges

    for arm_id, spec in specs.items():
        m = build_stack_model(spec['config'], model_seed = 11, merges = spec['merges'])
        assert m.count() == spec['estimated_params']
        if spec['tying'] == 'tied_rmsnorm_scale':
            assert spec['head_extra_pct_vs_untied'] < 0.01
        if spec['tying'] == 'tied_lowrank_proj':
            assert spec['head_extra_pct_vs_untied'] <= 0.02
        if spec['vocab_regime'] == 'bpe1025' and spec['tying'] != 'untied':
            assert spec['param_savings_pct'] > 0.40

    with pytest.raises(ValidationError, match = 'exceeds'):
        build_w28_arm_specs(W28Hyperparams(lowrank_rank = 8), enforce_budget = True)

    with pytest.raises(ValidationError, match = 'exceeds'):
        build_w28_arm_specs(W28Hyperparams(lowrank_rank = 16), enforce_budget = True)

def test_w28_summary_holm_bonferroni_24_pairs():
    specs, _ = build_w28_arm_specs(W28Hyperparams(), enforce_budget = True)
    runs = []
    for seed_idx, seed in enumerate((11, 22, 33, 44, 55)):
        for arm_idx, arm in enumerate(ARM_ORDER_W28):
            sp = specs[arm]
            base = 2.0 + 0.05 * seed_idx + 0.1 * (arm_idx % 4)
            runs.append({
                'arm': arm,
                'vocab_regime': sp['vocab_regime'],
                'vocab_size': sp['vocab_size'],
                'arch': sp['arch'],
                'tying': sp['tying'],
                'tie_weights': sp['tying'] != 'untied',
                'tied_head_mode': sp['tied_head_mode'],
                'seed': seed,
                'dim': sp['config']['dim'],
                'param_breakdown': {'total': sp['estimated_params'], 'embed': 0, 'head': 0, 'enc_dec': 0, 'trunk': 0},
                'param_count': sp['estimated_params'],
                'param_savings_pct': sp['param_savings_pct'],
                'head_extra_pct_vs_untied': sp['head_extra_pct_vs_untied'],
                'train_tokens': 1000,
                'train_updates': 10,
                'metrics': {
                    'prose_bpb': base,
                    'live_recall_choice': 0.5 + 0.05 * (arm_idx % 4) + 0.01 * seed_idx,
                    'assoc_choice': 0.5 + 0.05 * (arm_idx % 4),
                    'multihop_choice': 0.5 + 0.05 * (arm_idx % 4),
                    'multihop_hop1': 0.4,
                    'train_tokens_per_sec': 2000.0 + 100.0 * (arm_idx % 4),
                    'tput_b1_tok_s': 1000.0,
                    'tput_b8_tok_s': 3000.0 + 100.0 * (arm_idx % 4),
                    'tput_b32_tok_s': 4000.0 + 100.0 * (arm_idx % 4),
                    'train_peak_mlx_mb': 12.0,
                    'peak_mlx_mb_b32': 15.0,
                    'param_opt_mb': 0.5,
                    'active_mlx_mb_b1': 0.5,
                    'active_mlx_mb_b8': 0.5,
                    'active_mlx_mb_b32': 0.5,
                    'peak_mlx_mb_b1': 4.0,
                    'peak_mlx_mb_b8': 6.0,
                    'peak_rss_mb': 100.0,
                },
            })
    summary = summarize_w28_benchmark(runs, (11, 22, 33, 44, 55))
    assert len(summary['arms']) == 16
    assert len(summary['paired_holm']['prose_bpb']) == 24
