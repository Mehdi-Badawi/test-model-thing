from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.hybrid import build_stack_model, estimate_stack_params
from tmt.model.model import Model, TIED_HEAD_MODES
from tmt.runtime.checkpoint import DEFAULT_CONFIG, load, save
from tmt.runtime.i48_benchmark import forward_sequence_logits
from tmt.runtime.w27_weight_tying_benchmark import W27_HELD_OUT_SEEDS, acquire_held_out_lock
from tmt.runtime.w29_partial_hybrid_tying_benchmark import W29_HELD_OUT_SEEDS
from tmt.runtime.w30_partial_vocab_split_tying_benchmark import (
    ARCH_NAMES,
    ARM_ORDER_W30,
    W30_DEV_SEEDS,
    W30_HELD_OUT_SEEDS,
    W30_HOLM_M,
    W30Hyperparams,
    build_w30_arm_specs,
    max_prefix_keeping_savings,
    summarize_w30_benchmark,
    verify_w30_seed_split,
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
    untied_vocab_prefix: int | None = None,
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
    if untied_vocab_prefix is not None:
        cfg['untied_vocab_prefix'] = untied_vocab_prefix
    return cfg


def test_partial_vocab_extends_prior_modes():
    assert TIED_HEAD_MODES[:4] == ('plain', 'rmsnorm_scale', 'lowrank_proj', 'grad_decoupled')
    assert TIED_HEAD_MODES[-1] == 'partial_vocab'


def test_partial_vocab_validation():
    with pytest.raises(ValidationError, match = 'untied_vocab_prefix'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'partial_vocab'))
    with pytest.raises(ValidationError, match = 'tie_weights=True'):
        Model(_cfg('tmt0', tie_weights = False, tied_head_mode = 'partial_vocab', untied_vocab_prefix = 8))
    with pytest.raises(ValidationError, match = 'boolean'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'partial_vocab', untied_vocab_prefix = True))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match = 'partial_vocab'):
        Model(_cfg('tmt0', tie_weights = True, tied_head_mode = 'plain', untied_vocab_prefix = 8))
    with pytest.raises(ValidationError, match = 'partial_vocab'):
        Model(_cfg(
            'tmt0', tie_weights = True, tied_head_mode = 'grad_decoupled',
            tied_head_alpha = 0.25, untied_vocab_prefix = 8,
        ))
    with pytest.raises(ValidationError, match = '1 <= K < vocab'):
        Model(_cfg('tmt0', dim = 16, tie_weights = True, tied_head_mode = 'partial_vocab', untied_vocab_prefix = 257))
    with pytest.raises(ValidationError, match = r'\[0, 1\]'):
        Model(_cfg(
            'tmt0', tie_weights = True, tied_head_mode = 'partial_vocab',
            untied_vocab_prefix = 8, tied_head_alpha = 1.5,
        ))

    plain = Model(_cfg('tmt0', tie_weights = True))
    assert plain.tied_head_mode == 'plain'
    assert 'tied_head_mode' not in plain.config
    assert 'untied_vocab_prefix' not in plain.config
    assert 'tied_head_alpha' not in plain.config


@pytest.mark.parametrize('arch', ('tmt0', 'tmt0x3+swa'))
@pytest.mark.parametrize('use_bpe', (False, True))
@pytest.mark.parametrize('alpha', (None, 0.25))
@pytest.mark.parametrize('adapter', (0, 4))
def test_partial_vocab_param_counts_no_double_counting(arch: str, use_bpe: bool, alpha: float | None, adapter: int):
    merges = _test_merges() if use_bpe else None
    dim = 16
    k = 8
    m_untied = Model(_cfg(arch, dim = dim, tie_weights = False), merges = merges)
    m_plain = Model(_cfg(arch, dim = dim, tie_weights = True), merges = merges)
    m_part = Model(
        _cfg(
            arch,
            dim = dim,
            tie_weights = True,
            tied_head_mode = 'partial_vocab',
            untied_vocab_prefix = k,
            tied_head_alpha = alpha,
            tied_head_rank = adapter if adapter else None,
            tied_head_init_scale = 0.05 if adapter else None,
        ),
        merges = merges,
    )
    vocab = m_part.aux['vocab']
    expected_head = k * dim + 2 * dim * adapter
    assert m_part.count() - m_plain.count() == expected_head
    assert estimate_stack_params(m_part.config, vocab = vocab) == m_part.count()
    flat_names = [name for name, _ in util.tree_flatten(m_part.trainable_parameters())]
    assert flat_names.count('encoder.embed.weight') == 1
    assert 'decoder.untied_prefix' in flat_names
    assert not any('grad_alpha' in name or name.endswith('untied_k') or name.endswith('adapter_rank') for name in flat_names)
    assert not any(name.endswith('decode.weight') for name in flat_names)
    bd = m_part.param_breakdown()
    assert bd['embed'] == vocab * dim
    assert bd['head'] == expected_head
    assert bd['total'] == m_part.count()
    assert m_part.count() < m_untied.count()
    assert m_part.decoder.untied_prefix.shape == (k, dim)
    assert m_part.decoder._tied[0] is m_part.encoder.embed


def test_partial_vocab_forward_and_split_gradients():
    dim = 16
    k = 8
    cfg = _cfg(
        'tmt0',
        dim = dim,
        tie_weights = True,
        tied_head_mode = 'partial_vocab',
        untied_vocab_prefix = k,
        tied_head_alpha = 0.25,
    )
    mx.random.seed(21)
    model = Model(cfg)
    probe = mx.random.normal(shape = (4, dim))
    logits = model.decoder.decode(probe)
    ref = model.encoder.embed.as_linear(probe)
    mx.eval(logits, ref)
    assert float(mx.max(mx.abs(logits - ref)).item()) <= 1e-5

    model.decoder.untied_prefix = mx.zeros_like(model.decoder.untied_prefix)
    shifted = model.decoder.decode(probe)
    ref_tail = model.encoder.embed.as_linear(probe)[:, k:]
    mx.eval(shifted, ref_tail)
    assert float(mx.max(mx.abs(shifted[:, k:] - ref_tail)).item()) <= 1e-5
    assert float(mx.max(mx.abs(shifted[:, :k])).item()) <= 1e-5

    # Restore a nonzero prefix so its gradient is observable, independent of alpha.
    mx.random.seed(22)
    model.decoder.untied_prefix = mx.random.normal(shape = (k, dim), scale = 0.1)
    probe = mx.random.normal(shape = (4, dim))

    def grads_at(alpha: float) -> tuple[mx.array, mx.array]:
        model.decoder.grad_alpha = alpha
        params = model.trainable_parameters()

        def loss_fn(p):
            model.update(p)
            return mx.sum(model.decoder.decode(probe))

        _, grads = mx.value_and_grad(loss_fn)(params)
        model.update(params)
        mx.eval(grads)
        return grads['encoder']['embed']['weight'], grads['decoder']['untied_prefix']

    g1, p1 = grads_at(1.0)
    g_quarter, p_quarter = grads_at(0.25)
    g0, p0 = grads_at(0.0)
    assert float(mx.max(mx.abs(g1[:k])).item()) <= 1e-5
    assert float(mx.max(mx.abs(g_quarter[:k])).item()) <= 1e-5
    assert float(mx.max(mx.abs(g0[:k])).item()) <= 1e-5
    assert float(mx.max(mx.abs(g0[k:])).item()) <= 1e-5
    assert float(mx.sum(mx.abs(g1[k:])).item()) > 0.0
    assert float(mx.max(mx.abs(g_quarter[k:] - 0.25 * g1[k:])).item()) <= 1e-4
    assert float(mx.sum(mx.abs(p1)).item()) > 0.0
    assert float(mx.max(mx.abs(p1 - p_quarter)).item()) <= 1e-4
    assert float(mx.max(mx.abs(p1 - p0)).item()) <= 1e-4

    # Prefix input token reaches E[:K]. The tail still carries the scaled output gradient.
    model.decoder.grad_alpha = 0.25
    params = model.trainable_parameters()

    def step_loss(p):
        model.update(p)
        _, (out, _) = model.step(mx.array(3))
        return -out[200] + mx.logsumexp(out)

    _, step_grads = mx.value_and_grad(step_loss)(params)
    model.update(params)
    mx.eval(step_grads)
    embed_g = step_grads['encoder']['embed']['weight']
    prefix_g = step_grads['decoder']['untied_prefix']
    assert float(mx.sum(mx.abs(embed_g[3])).item()) > 0.0
    assert float(mx.sum(mx.abs(embed_g[k:])).item()) > 0.0
    assert float(mx.sum(mx.abs(prefix_g)).item()) > 0.0
    untouched = [i for i in range(k) if i != 3]
    assert float(mx.max(mx.abs(embed_g[untouched])).item()) <= 1e-5


@pytest.mark.parametrize('alpha', (None, 0.25))
def test_partial_vocab_checkpoint_roundtrip(alpha: float | None, tmp_path: Path, model_snapshot):
    raw_cfg = _cfg(
        'tmt0x3+swa',
        dim = 16,
        untied_vocab_prefix = 8,
        tied_head_alpha = alpha,
        tied_head_rank = 4,
        tied_head_init_scale = 0.0,
    )
    merges = _test_merges()
    mx.random.seed(17)
    model = Model(raw_cfg, merges = merges, tie_weights = True, tied_head_mode = 'partial_vocab')
    for a, b in ((65, 66), (66, 67), (67, 68)):
        model.train_step((a, b, False))
    before = model_snapshot(model)
    ckpt = tmp_path / f'partial_alpha_{alpha}.safetensors'
    save(ckpt, model, raw_cfg, model.tokenizer.mergelist())
    tensors = mx.load(str(ckpt))
    assert 'm.decoder.untied_prefix' in tensors
    assert 'm.decoder.bias' not in tensors
    assert 'm.decoder.decode.weight' not in tensors
    assert 'm.encoder.embed.weight' in tensors
    assert sum(1 for name in tensors if name.endswith('embed.weight')) == 1
    loaded, resolved = load(ckpt)
    assert loaded.tie_weights is True
    assert loaded.tied_head_mode == 'partial_vocab'
    assert resolved['untied_vocab_prefix'] == 8
    if alpha is None:
        assert 'tied_head_alpha' not in resolved
        assert loaded.decoder.grad_alpha == 1.0
    else:
        assert resolved['tied_head_alpha'] == alpha
        assert loaded.decoder.grad_alpha == alpha
    assert loaded.count() == model.count()
    assert model_snapshot(loaded) == before
    assert loaded.decoder._tied[0] is loaded.encoder.embed
    loaded.train_step((71, 72, False))
    model.train_step((71, 72, False))
    assert model_snapshot(loaded) == model_snapshot(model)


def test_partial_vocab_strict_causality():
    cfg = _cfg(
        'tmt0',
        dim = 16,
        tie_weights = True,
        tied_head_mode = 'partial_vocab',
        untied_vocab_prefix = 8,
        tied_head_alpha = 0.25,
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


def test_w30_cohorts_budget_and_lock(tmp_path: Path):
    assert verify_w30_seed_split(W30_DEV_SEEDS, 'dev') == W30_DEV_SEEDS
    assert verify_w30_seed_split(W30_HELD_OUT_SEEDS, 'held_out') == W30_HELD_OUT_SEEDS
    assert set(W30_DEV_SEEDS).isdisjoint(set(W30_HELD_OUT_SEEDS))
    assert set(W30_HELD_OUT_SEEDS).isdisjoint(set(W27_HELD_OUT_SEEDS))
    assert set(W30_HELD_OUT_SEEDS).isdisjoint(set(W29_HELD_OUT_SEEDS))
    with pytest.raises(ValidationError, match = 'held-out seeds'):
        verify_w30_seed_split((11, 28301), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        verify_w30_seed_split((11, 22, 33), 'held_out')
    with pytest.raises(ValidationError, match = 'earlier held-out'):
        verify_w30_seed_split((11, 27601), 'dev')

    lock_file = tmp_path / 'held_out_w30.lock'
    assert acquire_held_out_lock(lock_file) == lock_file
    with pytest.raises(ValidationError, match = 'O_EXCL'):
        acquire_held_out_lock(lock_file)

    hp = W30Hyperparams()
    specs, merges = build_w30_arm_specs(hp, enforce_budget = True)
    assert len(merges) == hp.bpe_merges
    assert len(ARM_ORDER_W30) == 20
    assert set(specs) == set(ARM_ORDER_W30)

    for arch in ARCH_NAMES:
        bpe_arm = specs[f'bpe1025:{arch}:tied_partial_vocab']
        assert bpe_arm['untied_vocab_prefix'] == 256
        assert bpe_arm['param_savings_pct'] >= 0.30
        assert bpe_arm['tied_vocab_fraction'] >= 0.75
        both = specs[f'bpe1025:{arch}:tied_partial_vocab_grad_decoupled']
        assert both['tied_head_alpha'] == 0.25
        assert both['estimated_params'] == bpe_arm['estimated_params']
        assert specs[f'bpe1025:{arch}:tied_grad_decoupled']['config']['tied_head_alpha'] == 0.25
        assert 'untied_vocab_prefix' not in specs[f'bpe1025:{arch}:tied_grad_decoupled']['config']
        assert 'tied_head_mode' not in specs[f'byte:{arch}:tied_plain']['config'] or (
            specs[f'byte:{arch}:tied_plain']['config']['tied_head_mode'] == 'plain'
        )
        cap = max_prefix_keeping_savings(
            arch = arch,
            dim = int(bpe_arm['config']['dim']),
            vocab = int(bpe_arm['vocab_size']),
            vocab_regime = 'bpe1025',
            hp = hp,
        )
        assert 256 <= cap
        assert cap < int(bpe_arm['vocab_size'])

        for tying in ('tied_partial_vocab', 'tied_partial_vocab_grad_decoupled', 'tied_grad_decoupled', 'untied'):
            arm = specs[f'bpe1025:{arch}:{tying}']
            model = build_stack_model(arm['config'], model_seed = 11, merges = arm['merges'])
            assert model.count() == arm['estimated_params']
            names = [name for name, _ in util.tree_flatten(model.trainable_parameters())]
            assert names.count('encoder.embed.weight') == 1
            if tying.startswith('tied_partial'):
                assert model.decoder.untied_prefix.shape[0] == 256
                assert 'decoder.untied_prefix' in names


def test_w30_summary_holm_family_is_40_and_ci_is_paired():
    specs, _ = build_w30_arm_specs(W30Hyperparams(), enforce_budget = True)
    runs = []
    seeds = (11, 22, 33, 44, 55)
    for seed_idx, seed in enumerate(seeds):
        for arm_idx, arm in enumerate(ARM_ORDER_W30):
            sp = specs[arm]
            base = 1.0 + 0.01 * seed_idx + 0.02 * (arm_idx % 5)
            runs.append({
                'arm': arm,
                'vocab_regime': sp['vocab_regime'],
                'vocab_size': sp['vocab_size'],
                'arch': sp['arch'],
                'tying': sp['tying'],
                'tie_weights': sp['tying'] != 'untied',
                'tied_head_mode': sp['tied_head_mode'],
                'untied_vocab_prefix': sp['untied_vocab_prefix'],
                'tied_head_alpha': sp['tied_head_alpha'],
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
                    'live_recall_choice': 0.4 + 0.01 * (arm_idx % 5) + 0.01 * seed_idx,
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
    summary = summarize_w30_benchmark(runs, seeds)
    assert summary['holm_m'] == W30_HOLM_M == 40
    assert summary['ci_label'] == '95% Paired CI'
    assert len(summary['paired_holm']['live_recall_choice']) == 40
    primary = [
        row for row in summary['paired_holm']['live_recall_choice']
        if row['comparison'] == (
            'bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled - bpe1025:tmt0x3+swa:tied_plain'
        )
    ]
    assert len(primary) == 1
    assert primary[0]['df'] == 4
    assert 'ci95_low' in primary[0] and 'ci95_high' in primary[0]
    assert 'p_holm' in primary[0]
