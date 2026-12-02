from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model, estimate_stack_params
from tmt.model.model import Model, TIED_HEAD_MODES
from tmt.runtime.checkpoint import DEFAULT_CONFIG, load, save
from tmt.runtime.i48_benchmark import forward_sequence_logits
from tmt.runtime.w27_weight_tying_benchmark import acquire_held_out_lock
from tmt.runtime.w29_partial_hybrid_tying_benchmark import (
    ARCH_NAMES,
    ARM_ORDER_W29,
    GRAD_ADAPTERS,
    GRAD_ALPHAS,
    LOW_RANK_CANDIDATES,
    W29_DEV_SEEDS,
    W29_HELD_OUT_SEEDS,
    W29_HOLM_M,
    W29Hyperparams,
    build_w29_arm_specs,
    select_grad_decoupled,
    select_lowrank_hi,
    summarize_w29_benchmark,
    verify_w29_seed_split,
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
    tied_head_alpha: float | None = None,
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
    if tied_head_alpha is not None:
        cfg['tied_head_alpha'] = tied_head_alpha
    return cfg


def test_w29_modes_extend_without_dropping_wave28():
    assert TIED_HEAD_MODES[:3] == ('plain', 'rmsnorm_scale', 'lowrank_proj')
    assert 'grad_decoupled' in TIED_HEAD_MODES


def test_grad_decoupled_validation():
    with pytest.raises(ValidationError, match = 'tied_head_alpha'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'grad_decoupled'))
    with pytest.raises(ValidationError, match = 'tie_weights=True'):
        Model(_cfg('tmt0', tie_weights = False, tied_head_mode = 'grad_decoupled', tied_head_alpha = 0.25))
    with pytest.raises(ValidationError, match = 'boolean'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'grad_decoupled', tied_head_alpha = True))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match = r'\[0, 1\]'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'grad_decoupled', tied_head_alpha = 1.5))
    with pytest.raises(ValidationError):
        Model(_cfg(
            'tmt0', dim = 16, tie_weights = True, tied_head_mode = 'grad_decoupled',
            tied_head_alpha = 0.0, tied_head_rank = 32,
        ))

    plain = Model(_cfg('tmt0', tie_weights = True))
    assert plain.tied_head_mode == 'plain'
    assert 'tied_head_mode' not in plain.config
    assert 'tied_head_alpha' not in plain.config


@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('use_bpe', (False, True))
@pytest.mark.parametrize('adapter', (0, 8))
def test_grad_decoupled_param_counts_no_double_counting(arch: str, use_bpe: bool, adapter: int):
    merges = _test_merges() if use_bpe else None
    dim = 16
    m_untied = Model(_cfg(arch, dim = dim, tie_weights = False), merges = merges)
    m_plain = Model(_cfg(arch, dim = dim, tie_weights = True), merges = merges)
    m_dec = Model(
        _cfg(
            arch,
            dim = dim,
            tie_weights = True,
            tied_head_mode = 'grad_decoupled',
            tied_head_alpha = 0.25,
            tied_head_rank = adapter if adapter else None,
            tied_head_init_scale = 0.5 if adapter else None,
        ),
        merges = merges,
    )
    vocab = m_dec.aux['vocab']
    expected_head = vocab + 2 * dim * adapter
    assert m_dec.count() - m_plain.count() == expected_head
    assert estimate_stack_params(m_dec.config, vocab = vocab) == m_dec.count()
    flat_names = [name for name, _ in util.tree_flatten(m_dec.trainable_parameters())]
    assert flat_names.count('encoder.embed.weight') == 1
    assert not any(name.endswith('grad_alpha') or name.endswith('adapter_rank') for name in flat_names)
    bd = m_dec.param_breakdown()
    assert bd['embed'] == vocab * dim
    assert bd['head'] == expected_head
    assert bd['total'] == m_dec.count()
    assert m_dec.count() < m_untied.count()
    if adapter == 0:
        assert 'proj_a' not in flat_names[-1]


def test_grad_decoupled_forward_matches_tied_and_scales_embed_grad():
    dim = 16
    cfg = _cfg(
        'tmt0',
        dim = dim,
        tie_weights = True,
        tied_head_mode = 'grad_decoupled',
        tied_head_alpha = 1.0,
    )
    mx.random.seed(21)
    model = Model(cfg)
    probe = mx.random.normal(shape = (4, dim))
    logits = model.decoder.decode(probe)
    ref = model.encoder.embed.as_linear(probe)
    mx.eval(logits, ref)
    assert float(mx.max(mx.abs(logits - ref)).item()) <= 1e-6

    def embed_grad(alpha: float) -> mx.array:
        model.decoder.grad_alpha = alpha
        params = model.trainable_parameters()

        def loss_fn(p):
            model.update(p)
            return mx.sum(model.decoder.decode(probe))

        _, grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        mx.eval(grads)
        return grads['encoder']['embed']['weight']

    g1 = embed_grad(1.0)
    g_half = embed_grad(0.5)
    g0 = embed_grad(0.0)
    assert float(mx.max(mx.abs(g0)).item()) <= 1e-6
    assert float(mx.max(mx.abs(g_half - 0.5 * g1)).item()) <= 1e-4
    assert float(mx.sum(mx.abs(g1)).item()) > 0.0

    # Input-token path still reaches the shared embedding when the LM head is fully detached.
    model.decoder.grad_alpha = 0.0
    params = model.trainable_parameters()

    def step_loss(p):
        model.update(p)
        _, (out, _) = model.step(mx.array(65))
        return -out[200] + mx.logsumexp(out)

    _, step_grads = mx.value_and_grad(step_loss)(params)
    model.update(params)
    mx.eval(step_grads)
    assert float(mx.sum(mx.abs(step_grads['encoder']['embed']['weight'][65])).item()) > 0.0


@pytest.mark.parametrize('adapter', (0, 8))
def test_grad_decoupled_checkpoint_roundtrip(adapter: int, tmp_path: Path, model_snapshot):
    raw_cfg = _cfg(
        'tmt0x3+swa',
        dim = 16,
        tied_head_alpha = 0.0,
        tied_head_rank = adapter if adapter else None,
        tied_head_init_scale = 0.0 if adapter else None,
    )
    merges = _test_merges()
    mx.random.seed(17)
    model = Model(raw_cfg, merges = merges, tie_weights = True, tied_head_mode = 'grad_decoupled')
    for a, b in ((65, 66), (66, 67), (67, 68)):
        model.train_step((a, b, False))
    before = model_snapshot(model)
    ckpt = tmp_path / f'grad_adapter_{adapter}.safetensors'
    save(ckpt, model, raw_cfg, model.tokenizer.mergelist())
    tensors = mx.load(str(ckpt))
    assert 'm.decoder.bias' in tensors
    assert 'm.decoder.decode.weight' not in tensors
    assert 'm.encoder.embed.weight' in tensors
    loaded, resolved = load(ckpt)
    assert loaded.tie_weights is True
    assert loaded.tied_head_mode == 'grad_decoupled'
    assert resolved['tied_head_alpha'] == 0.0
    assert loaded.decoder.grad_alpha == 0.0
    assert int(loaded.decoder.adapter_rank) == adapter
    assert loaded.count() == model.count()
    assert model_snapshot(loaded) == before
    assert loaded.decoder._tied[0] is loaded.encoder.embed
    loaded.train_step((71, 72, False))
    model.train_step((71, 72, False))
    assert model_snapshot(loaded) == model_snapshot(model)


@pytest.mark.parametrize('alpha', (0.0, 0.5))
def test_grad_decoupled_strict_causality(alpha: float):
    cfg = _cfg(
        'tmt0',
        dim = 16,
        tie_weights = True,
        tied_head_mode = 'grad_decoupled',
        tied_head_alpha = alpha,
        tied_head_rank = 8,
        tied_head_init_scale = 0.5,
    )
    model = build_stack_model(cfg, model_seed = 23, merges = _test_merges())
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
    assert float(mx.max(mx.abs(bptt_a - mx.stack(step_a, axis = 0))).item()) <= 1e-5


def test_lowrank_hi_forward_is_residual_projection():
    dim = 16
    rank = 16
    cfg = _cfg(
        'tmt0',
        dim = dim,
        tie_weights = True,
        tied_head_mode = 'lowrank_proj',
        tied_head_rank = rank,
        tied_head_init_scale = 0.5,
    )
    mx.random.seed(4)
    model = Model(cfg)
    probe = mx.random.normal(shape = (2, dim))
    logits = model.decoder.decode(probe)
    hidden = probe + mx.matmul(mx.matmul(probe, model.decoder.proj_a), model.decoder.proj_b)
    ref = model.encoder.embed.as_linear(hidden) + model.decoder.bias
    mx.eval(logits, ref)
    assert float(mx.max(mx.abs(logits - ref)).item()) <= 1e-5
    assert model.count() - Model(_cfg('tmt0', dim = dim, tie_weights = True)).count() == 2 * dim * rank + model.aux['vocab']


def _row(rank: int, live: float, byte_delta: tuple[float, float], save: float = 0.40) -> dict:
    return {
        'rank': rank,
        'live_recall': live,
        'byte_bpb': {'tmt0': 2.0 + byte_delta[0], 'tmt0x3+swa': 2.0 + byte_delta[1]},
        'plain_byte_bpb': {'tmt0': 2.0, 'tmt0x3+swa': 2.0},
        'bpe_savings': {'tmt0': save, 'tmt0x3+swa': save},
    }


def test_dev_selection_rules():
    # r=24 has the best recall but regresses byte BPB, so r=16 wins inside the safe pool.
    # r=12 is safe and within 1pp of r=16, so the smaller rank would win if recalls were tied;
    # here r=16 is more than 1pp better.
    chosen = select_lowrank_hi((
        _row(12, 0.50, (0.0, -0.01)),
        _row(16, 0.62, (-0.02, 0.0)),
        _row(24, 0.80, (0.20, 0.0)),
    ))
    assert chosen['rank'] == 16
    assert chosen['fallback_no_byte_safe'] is False
    assert chosen['eligible_ranks'] == [12, 16]

    tied = select_lowrank_hi((
        _row(12, 0.600, (0.0, 0.0)),
        _row(16, 0.605, (0.0, 0.0)),
        _row(24, 0.40, (0.1, 0.1)),
    ))
    assert tied['rank'] == 12

    fallback = select_lowrank_hi((
        _row(12, 0.90, (0.30, 0.01)),
        _row(16, 0.40, (0.05, 0.05)),
        _row(24, 0.70, (0.20, 0.04)),
    ))
    assert fallback['fallback_no_byte_safe'] is True
    assert fallback['rank'] == 16

    def grow(alpha: float, adapter: int, live: float, delta: float) -> dict:
        return {
            'alpha': alpha,
            'adapter_rank': adapter,
            'live_recall': live,
            'byte_bpb': {'tmt0': 2.0 + delta, 'tmt0x3+swa': 2.0},
            'plain_byte_bpb': {'tmt0': 2.0, 'tmt0x3+swa': 2.0},
            'bpe_savings': {'tmt0': 0.40, 'tmt0x3+swa': 0.40},
        }

    rows = [
        grow(0.0, 0, 0.70, 0.0),
        grow(0.0, 8, 0.80, 0.05),
        grow(0.25, 0, 0.72, 0.0),
        grow(0.25, 8, 0.71, 0.0),
        grow(0.5, 0, 0.60, 0.0),
        grow(0.5, 8, 0.59, 0.0),
    ]
    picked = select_grad_decoupled(rows)
    assert picked['alpha'] == 0.25
    assert picked['adapter_rank'] == 0
    assert picked['fallback_no_byte_safe'] is False

    tie_rows = [
        grow(0.0, 0, 0.700, 0.0),
        grow(0.0, 8, 0.705, 0.0),
        grow(0.25, 0, 0.702, 0.0),
        grow(0.25, 8, 0.90, 0.2),
        grow(0.5, 0, 0.701, 0.0),
        grow(0.5, 8, 0.50, 0.0),
    ]
    tied_grad = select_grad_decoupled(tie_rows)
    assert (tied_grad['alpha'], tied_grad['adapter_rank']) == (0.5, 0)


def test_w29_arm_matrix_budget_and_seed_guards(tmp_path: Path):
    assert verify_w29_seed_split(W29_DEV_SEEDS, 'dev') == W29_DEV_SEEDS
    assert verify_w29_seed_split(W29_HELD_OUT_SEEDS, 'held_out') == W29_HELD_OUT_SEEDS
    assert set(W29_DEV_SEEDS).isdisjoint(set(W29_HELD_OUT_SEEDS))
    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_w29_seed_split((11, 27601), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_w29_seed_split((11, 22, 33), 'held_out')

    lock_file = tmp_path / 'held_out_w29.lock'
    assert acquire_held_out_lock(lock_file) == lock_file
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        acquire_held_out_lock(lock_file)

    for rank in LOW_RANK_CANDIDATES:
        specs, merges = build_w29_arm_specs(W29Hyperparams(lowrank_rank = rank), enforce_budget = True)
        assert len(merges) == W29Hyperparams().bpe_merges
        for arch in ARCH_NAMES:
            for tying in ('tied_lowrank_hi', 'tied_plain', 'untied'):
                arm = f'bpe1025:{arch}:{tying}'
                if tying != 'untied':
                    assert specs[arm]['param_savings_pct'] >= 0.35
            hi = specs[f'bpe1025:{arch}:tied_lowrank_hi']
            model = build_stack_model(hi['config'], model_seed = 11, merges = hi['merges'])
            assert model.count() == hi['estimated_params']
            names = [name for name, _ in util.tree_flatten(model.trainable_parameters())]
            assert names.count('encoder.embed.weight') == 1

    for alpha in GRAD_ALPHAS:
        for adapter in GRAD_ADAPTERS:
            specs, _ = build_w29_arm_specs(
                W29Hyperparams(grad_alpha = alpha, adapter_rank = adapter),
                enforce_budget = True,
            )
            for arch in ARCH_NAMES:
                arm = specs[f'bpe1025:{arch}:tied_grad_decoupled']
                assert arm['param_savings_pct'] >= 0.35
                assert arm['config']['tied_head_alpha'] == alpha
                model = build_stack_model(arm['config'], model_seed = 11, merges = arm['merges'])
                assert model.count() == arm['estimated_params']

    assert len(ARM_ORDER_W29) == 16


def test_w29_summary_holm_family_is_24():
    specs, _ = build_w29_arm_specs(W29Hyperparams(), enforce_budget = True)
    runs = []
    for seed_idx, seed in enumerate((11, 22, 33, 44, 55)):
        for arm_idx, arm in enumerate(ARM_ORDER_W29):
            sp = specs[arm]
            base = 1.0 + 0.01 * seed_idx + 0.02 * (arm_idx % 4)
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
                'param_breakdown': {'total': sp['estimated_params'], 'embed': 1, 'head': 1, 'enc_dec': 2, 'trunk': 1},
                'param_count': sp['estimated_params'],
                'param_savings_pct': sp['param_savings_pct'],
                'head_extra_pct_vs_untied': sp['head_extra_pct_vs_untied'],
                'train_tokens': 1000,
                'train_updates': 10,
                'metrics': {
                    'prose_bpb': base,
                    'live_recall_choice': 0.4 + 0.05 * (arm_idx % 4) + 0.01 * seed_idx,
                    'assoc_choice': 0.4,
                    'multihop_choice': 0.4,
                    'train_tokens_per_sec': 1000.0,
                    'tput_b1_tok_s': 1000.0,
                    'tput_b8_tok_s': 2000.0,
                    'tput_b32_tok_s': 3000.0,
                    'train_peak_mlx_mb': 12.0,
                    'peak_mlx_mb_b32': 20.0,
                },
            })
    summary = summarize_w29_benchmark(runs, (11, 22, 33, 44, 55))
    assert summary['holm_m'] == W29_HOLM_M == 24
    assert len(summary['paired_holm']['live_recall_choice']) == 24
    assert len(summary['paired_holm']['prose_bpb']) == 24
    primary = [
        row for row in summary['paired_holm']['live_recall_choice']
        if row['comparison'] == 'bpe1025:tmt0x3+swa:tied_lowrank_hi - bpe1025:tmt0x3+swa:tied_plain'
    ]
    assert len(primary) == 1
