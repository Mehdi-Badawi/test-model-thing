from __future__ import annotations

import json
import math

import mlx.core as mx
import mlx.utils as util
import pytest

from tmt.model.blocks import BLOCKS
from tmt.model.model import Model
from tmt.runtime.checkpoint import load, preserve_seed, save, seed
from tmt.runtime.complex_rtrl_i10 import (
    ARMS,
    ComplexRTRLBlock,
    arm_config,
    build_arm_model,
    halflives_logspace,
    learned_halflives,
)
from tmt.util.validation import ValidationError


def test_i10_registry_and_param_parity():
    assert BLOCKS['complex_rtrl_2x2'] is ComplexRTRLBlock
    assert BLOCKS['complex_diag_trace'] is ComplexRTRLBlock

    counts = {}
    with preserve_seed():
        for arm in ARMS:
            seed(11)
            m = build_arm_model(arm, dim=32, layers=1)
            counts[arm] = m.count()

    lo = min(counts.values())
    hi = max(counts.values())
    spread = (hi - lo) / lo
    assert spread <= 0.03, (counts, spread)


def test_i10_halflives_logspace_and_learned_quantiles():
    hl = halflives_logspace(64.0, 16)
    assert hl.shape == (16,)
    assert math.isclose(float(hl[0].item()), 1.0, rel_tol=1e-5)
    assert math.isclose(float(hl[-1].item()), 64.0, rel_tol=1e-5)

    m = build_arm_model('complex_rtrl_2x2', dim=16, spread=64.0)
    q = learned_halflives(m.blocks[0].decay_logit)
    assert q['min'] <= q['median'] <= q['max']
    assert math.isclose(q['min'], 1.0, rel_tol=1e-3)
    assert math.isclose(q['max'], 64.0, rel_tol=1e-3)


def _online_step_grads(model: Model, tokens: list[int], target: int) -> dict[str, mx.array]:
    """Run tokens[0..T-1] online without weight updates and return RTRL grads at final step."""
    model.reset()
    last_grads = None
    for idx, tok in enumerate(tokens):
        byte = mx.array(tok)
        params = model.trainable_parameters()

        def fwd(p, probes):
            model.update(p)
            (x, states, auxiliary), (output, _) = model.step(byte, probes)
            terms = {}
            tgt = mx.array(target)
            loss = model.loss.loss({'x': x, 'output': output, 'target': tgt, 'target_emb': mx.stop_gradient(model.encoder(tgt))}, terms)
            return loss, (states, auxiliary)

        (_, (states, auxiliary)), (grads, probegrads) = mx.value_and_grad(fwd, argnums=(0, 1))(
            params, [b.probe() for b in model.blocks]
        )
        model.update(params)
        for i, block in enumerate(model.blocks):
            grad = grads['blocks'][i]
            adjusted, traces, aux = block.grads((byte, states[i], auxiliary[i]), grad, probegrads[i])
            grads['blocks'][i] = adjusted
            ids, rows = aux.get('encoder_ids'), aux.get('encoder_rows')
            if ids is not None and rows is not None and ids.shape[0] > 0:
                w = grads['encoder']['embed']['weight']
                grads['encoder']['embed']['weight'] = w.at[ids].add(rows)
            block.commit(states[i], traces)
        last_grads = grads
    mx.eval(last_grads)
    return {k: v for k, v in util.tree_flatten(last_grads)}


def _bptt_final_step_grads(model: Model, tokens: list[int], target: int) -> dict[str, mx.array]:
    """Exact BPTT gradient of the final step loss L_{T-1} with respect to parameters."""
    params = model.trainable_parameters()

    def unroll(p):
        model.update(p)
        model.reset()
        output = None
        x = None
        for tok in tokens:
            (x, states, _), (output, _) = model.step(mx.array(tok), frozen=False)
            for b, st in zip(model.blocks, states):
                # Keep gradient graph connected through states
                b.states = st['states']
        terms = {}
        tgt = mx.array(target)
        loss = model.loss.loss({'x': x, 'output': output, 'target': tgt, 'target_emb': mx.stop_gradient(model.encoder(tgt))}, terms)
        return loss

    _, grads = mx.value_and_grad(unroll)(params)
    model.reset()
    mx.eval(grads)
    return {k: v for k, v in util.tree_flatten(grads)}


def test_complex_rtrl_2x2_matches_bptt_and_finite_diff():
    with preserve_seed():
        seed(42)
        model = build_arm_model('complex_rtrl_2x2', dim=6, layers=1, spread=16.0)
        # Nonzero initial gate/phase weights so all cross-couplings are active
        blk = model.blocks[0]
        blk.w_g = mx.array([0.4, -0.3, 0.2, -0.5, 0.1, 0.3], dtype=mx.float32)
        blk.b_g = mx.array([-0.2, 0.1, 0.3, -0.1, 0.2, -0.3], dtype=mx.float32)
        blk.w_theta = mx.array([0.5, -0.4, 0.3], dtype=mx.float32)
        blk.b_theta = mx.array([0.1, -0.2, 0.4], dtype=mx.float32)
        mx.eval(model.parameters())

    tokens = [65, 66, 65, 67, 66, 68]
    target = 69

    rtrl = _online_step_grads(model, tokens, target)
    bptt = _bptt_final_step_grads(model, tokens, target)

    checked_keys = [
        'blocks.0.decay_logit',
        'blocks.0.theta_base',
        'blocks.0.w_g',
        'blocks.0.b_g',
        'blocks.0.w_theta',
        'blocks.0.b_theta',
        'encoder.embed.weight',
    ]
    for key in checked_keys:
        diff = float(mx.max(mx.abs(rtrl[key] - bptt[key])).item())
        assert diff < 1e-4, f'{key} max_abs_diff={diff}'

    # Also verify against central finite differences on decay_logit and theta_base
    eps = 1e-3
    for param_name in ('decay_logit', 'theta_base', 'w_theta'):
        orig = mx.array(getattr(blk, param_name))
        fd = []
        for idx in range(orig.shape[0]):
            delta = mx.array([eps if i == idx else 0.0 for i in range(orig.shape[0])], dtype=mx.float32)
            for sign, vals in ((1.0, []), (-1.0, [])):
                pass
            setattr(blk, param_name, orig + delta)
            model.reset()
            for tok in tokens:
                (x, _, _), (out, _) = model.step(mx.array(tok), frozen=True)
            lp = float(model.loss.loss({'x': x, 'output': out, 'target': mx.array(target), 'target_emb': mx.zeros((6,))}, {}).item())

            setattr(blk, param_name, orig - delta)
            model.reset()
            for tok in tokens:
                (x, _, _), (out, _) = model.step(mx.array(tok), frozen=True)
            lm = float(model.loss.loss({'x': x, 'output': out, 'target': mx.array(target), 'target_emb': mx.zeros((6,))}, {}).item())
            fd.append((lp - lm) / (2.0 * eps))
        setattr(blk, param_name, orig)
        fd_arr = mx.array(fd, dtype=mx.float32)
        diff_fd = float(mx.max(mx.abs(rtrl[f'blocks.0.{param_name}'] - fd_arr)).item())
        assert diff_fd < 5e-4, f'{param_name} finite-diff mismatch {diff_fd}'


def test_complex_diag_trace_differs_from_bptt():
    with preserve_seed():
        seed(42)
        model = build_arm_model('complex_diag_trace', dim=6, layers=1, spread=16.0)
        blk = model.blocks[0]
        blk.w_theta = mx.array([0.5, -0.4, 0.3], dtype=mx.float32)
        mx.eval(model.parameters())

    tokens = [65, 66, 65, 67, 66, 68]
    rtrl = _online_step_grads(model, tokens, 69)
    bptt = _bptt_final_step_grads(model, tokens, 69)
    diff = float(mx.max(mx.abs(rtrl['blocks.0.theta_base'] - bptt['blocks.0.theta_base'])).item())
    assert diff > 1e-4


@pytest.mark.parametrize('arm', ['complex_rtrl_2x2', 'complex_diag_trace'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')], ids=['nan', 'posinf', 'neginf'])
def test_complex_rtrl_restore_rejects_nonfinite_atomically(arm, value, tmp_path):
    with preserve_seed():
        seed(11)
        model = build_arm_model(arm, dim=8, layers=1)
    model.train_step((65, 66, False))
    target = model.blocks[0]
    saved = target.snapshot()

    for field in target.fields():
        if not mx.issubdtype(saved[field].dtype, mx.floating):
            continue
        bad = {**saved, field: mx.full(saved[field].shape, value, dtype=saved[field].dtype)}
        with pytest.raises(ValidationError, match='finite'):
            target.restore(bad)
        for name in target.fields():
            assert mx.array_equal(getattr(target, name), saved[name]).item()

    # Also check embedids out-of-vocab / duplicate rejection
    bad_ids = {**saved, 'embedids': mx.full(saved['embedids'].shape, -1, dtype=mx.int32)}
    with pytest.raises(ValidationError):
        target.restore(bad_ids)
    for name in target.fields():
        assert mx.array_equal(getattr(target, name), saved[name]).item()

    # Checkpoint load guard
    path = tmp_path / 'ok.safetensors'
    broken = tmp_path / 'bad.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    with open(path, 'rb') as handle:
        size = int.from_bytes(handle.read(8), 'little')
        header = json.loads(handle.read(size))
    tensors = dict(mx.load(path))
    tensors['m.blocks.0.states'] = mx.full(saved['states'].shape, value, dtype=saved['states'].dtype)
    mx.save_safetensors(broken, tensors, metadata={'tmt': header['__metadata__']['tmt']})
    with pytest.raises(ValidationError):
        load(broken)


def test_complex_rtrl_o1_sequence_state():
    with preserve_seed():
        seed(11)
        model = build_arm_model('complex_rtrl_2x2', dim=16, layers=1)
    blk = model.blocks[0]
    for step_idx in range(150):
        tok = 65 + (step_idx % 8)
        nxt = 65 + ((step_idx + 1) % 8)
        model.train_step((tok, nxt, False))
        assert blk.states.shape == (8, 2)
        assert blk.decaytrace.shape == (8, 2)
        assert blk.wgtrace.shape == (8, 2, 2)
        assert blk.embedids.shape[0] <= 8
        assert blk.embedrows.shape == (blk.embedids.shape[0], 8, 2, 2)

