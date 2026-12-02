from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import pytest

from tmt.model.blocks import TMT0Block
from tmt.model.kg_ppr import (
    DEV_SEEDS, HELDOUT_SEEDS, N_NODES,
    apply_reinjection, check_seeds, claim_once, flat_mass, holm, layer_norm_kg,
    multi_hop_ppr, paired_t, reinjection_delta, select_hyperparams, student_t_crit,
    student_t_two_tail, value_bias,
)
from tmt.model.modern_blocks import GatedDeltaNetBlock
from tmt.util.validation import ValidationError

LN = mx.array(3.0)
NAIVE = mx.array(2.0)
WEIGHT = mx.array(0.0)


def _gap(left: mx.array, right: mx.array) -> float:
    return float(mx.max(mx.abs(left - right)).item())

def test_closed_gate_has_exact_zero_delta():
    hidden = mx.array([0.25, -0.5, 0.125, 1.0])
    kg = mx.array([1.0e6, -1.0e6, 3.0e5, -2.0e5])

    closed = apply_reinjection(hidden, kg, LN, mx.array(0.0))
    untouched = apply_reinjection(hidden, kg, WEIGHT, mx.array(4.0))

    assert _gap(closed, hidden) == 0.0
    assert _gap(untouched, hidden) == 0.0

    opened = apply_reinjection(hidden, kg, LN, mx.array(1.0))
    assert _gap(opened, hidden) > 0.1

def test_closed_gate_gradient_is_defined():
    hidden = mx.array([0.2, -0.1, 0.4, 0.3])
    kg = mx.array([1.0, -2.0, 0.5, 0.25])

    def loss(gate):
        return apply_reinjection(hidden, kg, LN, gate)[0]

    grad = mx.grad(loss)(mx.array(0.0))
    assert math.isfinite(float(grad.item()))
    assert abs(float(grad.item())) > 1e-5

def test_ln_delta_is_norm_bounded_and_naive_is_not():
    kg = mx.array([1.0e6, -1.0e6, 3.0e5, -2.0e5])
    gated = reinjection_delta(kg, LN, mx.array(1.0))
    half = reinjection_delta(kg, LN, mx.array(0.5))
    naive = reinjection_delta(kg, NAIVE, mx.array(1.0))

    gated_rms = float(mx.sqrt(mx.mean(gated * gated)).item())
    half_rms = float(mx.sqrt(mx.mean(half * half)).item())
    naive_rms = float(mx.sqrt(mx.mean(naive * naive)).item())

    assert math.isfinite(gated_rms) and gated_rms <= 1.0
    assert half_rms <= 0.5
    assert naive_rms > 100.0
    assert bool(mx.all(mx.isfinite(layer_norm_kg(kg))).item())

def test_value_bias_of_zero_is_zero():
    bias = value_bias(mx.zeros((8,)), 2, 4)
    assert float(mx.max(mx.abs(bias)).item()) == 0.0

@pytest.mark.parametrize('kind', (TMT0Block, GatedDeltaNetBlock))
def test_blocks_closed_gate_matches_and_open_gate_stays_finite(kind):
    block = kind({'dim': 4, 'spread': 4}, {'vocab': 257})
    enc = mx.arange(4, dtype = mx.float32) / 4.0
    zeros = mx.zeros((4,))
    kg = mx.arange(4, dtype = mx.float32) * 1.0e6 - 5.0e5
    base, _, _ = block({'enc': enc, 'x': zeros}, block.probe())
    closed_inputs = {
        'enc': enc, 'x': zeros, 'kg_vec': kg, 'kg_mode': LN, 'kg_gate': mx.array(0.0),
    }
    closed, _, _ = block(closed_inputs, block.probe())
    opened, opened_state, _ = block(
        {**closed_inputs, 'kg_gate': mx.array(1.0)}, block.probe(),
    )

    assert _gap(base, closed) == 0.0
    assert _gap(opened, closed) > 0.0
    assert all(bool(mx.all(mx.isfinite(value)).item()) for value in (opened, *opened_state.values()))

def test_two_hop_weight_is_explicit():
    adjacency = mx.zeros((3, 3)).at[0, 1].add(1.0).at[1, 2].add(1.0)
    seed = mx.array([1.0, 0.0, 0.0])

    hopped = multi_hop_ppr(adjacency, seed, 1.0, 1.0)
    muted = multi_hop_ppr(adjacency, seed, 0.5, 0.0)
    flat = flat_mass(adjacency, seed)

    assert mx.allclose(hopped, mx.array([0.0, 0.0, 1.0])).item()
    assert mx.allclose(muted, mx.array([0.5, 0.25, 0.0])).item()
    assert mx.allclose(flat, mx.array([0.0, 1.0, 0.0])).item()

def test_seed_and_attempt_guards():
    check_seeds('dev', DEV_SEEDS)
    check_seeds('heldout', HELDOUT_SEEDS)

    with pytest.raises(ValidationError): check_seeds('dev', (11, 22, 7501))
    with pytest.raises(ValidationError): check_seeds('heldout', (11, 22, 33, 44, 55))

    root = Path('runs') / 'kg-ppr-gdn-2hop-i15' / 'guard-unit'
    marker = root / 'ATTEMPT'
    if marker.exists(): marker.unlink()

    claim_once(marker)

    try:
        with pytest.raises(ValidationError, match = 'already attempted'): claim_once(marker)
    finally:
        marker.unlink()

def test_ood_prose_parity_and_entity_gate(model_init):
    from tmt.runtime.kg_ppr_protocol import PROSE, entity_table, mother_graph, rollout_logits

    assert all(byte > N_NODES for byte in PROSE)
    graph = mother_graph()

    for arch in ('tmt0', 'gdn'):
        model = model_init({'block': arch, 'dim': 8, 'layers': 1, 'spread': 4, 'loss': 'ceonly'})
        table = entity_table(int(model.config['dim']))
        scale = mx.array(1.5)
        plain = rollout_logits(model, PROSE[:24], 'weight_only', scale, table, graph, 0.7, 2.0)
        gated = rollout_logits(model, PROSE[:24], 'kg_ppr_ln_gated', scale, table, graph, 0.7, 2.0)

        for left, right in zip(plain, gated): assert _gap(left, right) == 0.0

        base = rollout_logits(model, [1], 'weight_only', mx.array(1.0), table, graph, 0.7, 2.0)[-1]
        moved = rollout_logits(model, [1], 'kg_ppr_ln_gated', mx.array(1.0), table, graph, 0.7, 2.0)[-1]
        assert _gap(base, moved) > 1e-5

def test_student_t_and_holm_and_selection():
    assert student_t_two_tail(2.7764451051977987, 4) == pytest.approx(0.05, abs = 1e-4)
    assert student_t_crit(4) == pytest.approx(2.7764451051977987, abs = 1e-3)

    zeros = paired_t([0.2, 0.4, 0.6], [0.2, 0.4, 0.6])
    assert zeros['mean'] == 0.0 and zeros['p'] == 1.0 and zeros['defined']

    adjusted = holm([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)

    def row(alpha, weight, accuracy, ood, finite = True):
        return {
            'alpha': alpha, 'two_hop_weight': weight, 'finite': finite,
            'hop1': accuracy, 'hop2': accuracy, 'revised': accuracy, 'ood_bpb': ood,
        }

    tied = select_hyperparams([row(0.85, 4.0, 0.5, 3.0), row(0.45, 1.0, 0.5, 3.0)])
    assert tied['alpha'] == 0.45 and tied['two_hop_weight'] == 1.0

    better = select_hyperparams([row(0.45, 1.0, 0.2, 1.0), row(0.85, 4.0, 0.9, 5.0)])
    assert better['alpha'] == 0.85

    broken = row(0.45, 1.0, 0.99, 1.0, finite = False)
    survived = select_hyperparams([broken, row(0.85, 4.0, 0.1, 9.0)])
    assert survived['alpha'] == 0.85
