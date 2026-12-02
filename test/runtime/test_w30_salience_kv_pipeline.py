from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils as util
import pytest

import tmt.runtime.checkpoint as checkpoint
import tmt.runtime.d51_heavy_rear_k4_eager as d51_w29
import tmt.runtime.d51_k_scaling_hnet as d51_k
import tmt.runtime.w30_salience_kv_pipeline as w30
from tmt.model.hybrid import build_stack_model
from tmt.util.validation import ValidationError

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
import run_w30_salience_kv_pipeline as w30_cli  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 0.0 Future-Token Causality on Decoupled Rear SalienceKVSWABlock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('partition', [(8,), (3, 5), (1, 1, 2, 4)])
def test_exact_zero_future_token_causality_decoupled_rear_salience_kv(partition: tuple[int, ...]):
    hp = w30.W30Hyperparams(base_dim = 24, updates = 4, swa_heads = 2, swa_head_dim = 4, swa_window = 6, kv_slots = 4)
    cfgs = w30.build_backbone_configs(hp, (w30.BACKBONE_SALIENCE,))
    model = build_stack_model(cfgs[w30.BACKBONE_SALIENCE], model_seed = 7)

    seq_a = mx.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]], dtype = mx.int32)
    cut = 11
    seq_b = mx.concatenate([seq_a[:, :cut], mx.array([[201, 202, 203, 204, 205]], dtype = mx.int32)], axis = 1)

    out_a = w30.forward_staged_batched(model, seq_a, partition, detach_boundaries = True)
    out_b = w30.forward_staged_batched(model, seq_b, partition, detach_boundaries = True)
    mx.eval(out_a['logits'], out_b['logits'], *out_a['stage_outputs'], *out_b['stage_outputs'])

    max_logit_diff = float(mx.max(mx.abs(out_a['logits'][:, :cut, :] - out_b['logits'][:, :cut, :])).item())
    assert max_logit_diff == 0.0, f'future-token leakage in logits for partition {partition}: {max_logit_diff}'

    for s, (ha, hb) in enumerate(zip(out_a['stage_outputs'], out_b['stage_outputs'])):
        stage_diff = float(mx.max(mx.abs(ha[:, :cut, :] - hb[:, :cut, :])).item())
        assert stage_diff == 0.0, f'future-token leakage in stage {s} for partition {partition}: {stage_diff}'


def test_batched_forward_matches_step_by_step_salience_kv_stack():
    hp = w30.W30Hyperparams(base_dim = 24, updates = 4, swa_heads = 2, swa_head_dim = 4, swa_window = 6, kv_slots = 4)
    cfgs = w30.build_backbone_configs(hp, (w30.BACKBONE_SALIENCE,))
    model = build_stack_model(cfgs[w30.BACKBONE_SALIENCE], model_seed = 19)

    tokens = [65, 49, 59, 66, 50, 59, 32, 97, 98, 99, 100, 101, 102, 103, 63, 65]
    batched = w30.forward_staged_batched(
        model, mx.array([tokens], dtype = mx.int32), (1, 1, 2, 4), detach_boundaries = True
    )['logits'][0]
    mx.eval(batched)

    model.reset()
    step_logits = []
    for tok in tokens:
        _, (logits, _) = model.step(mx.array(tok, dtype = mx.int32), frozen = True)
        step_logits.append(mx.array(logits))
    unrolled = mx.stack(step_logits, axis = 0)
    mx.eval(unrolled)

    max_diff = float(mx.max(mx.abs(batched - unrolled)).item())
    assert max_diff < 1e-4, f'batched vs step-by-step mismatch: {max_diff}'


# ---------------------------------------------------------------------------
# 2. Exact Zero Cross-Stage Gradient Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('align_mode', w30.ALIGN_MODES)
@pytest.mark.parametrize('align_target', w30.ALIGN_TARGETS)
def test_exact_zero_cross_stage_gradient_isolation(align_mode: str, align_target: str):
    hp = w30.W30Hyperparams(
        base_dim = 20,
        updates = 4,
        swa_heads = 2,
        swa_head_dim = 4,
        swa_window = 6,
        kv_slots = 4,
        align_mode = align_mode,
        align_target = align_target,
        align_weight = 0.25,
    )
    cfgs = w30.build_backbone_configs(hp, (w30.BACKBONE_SALIENCE,))
    model = build_stack_model(cfgs[w30.BACKBONE_SALIENCE], model_seed = 13)
    partition = (1, 1, 2, 4)

    in_ids = mx.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]], dtype = mx.int32)
    tgt_ids = mx.array([[20, 30, 40, 50, 60, 70, 80, 90, 100, 110]], dtype = mx.int32)
    weights = mx.ones((1, 10), dtype = mx.float32)

    # Loss on rear stage (stage 3) via detached forward must have EXACT 0.0 gradient on stages 0, 1, 2
    def rear_loss_fn(params):
        model.update(params)
        out = w30.forward_staged_batched(model, in_ids, partition, detach_boundaries = True)
        return d51_k._weighted_ce(out['logits'], tgt_ids, weights)

    params = model.trainable_parameters()
    _, rear_grads = mx.value_and_grad(rear_loss_fn)(params)
    model.update(params)
    mx.eval(rear_grads)

    # Encoder and blocks 0..3 belong to stages 0, 1, 2 -> exact 0.0 grad!
    for _, g in util.tree_flatten(rear_grads['encoder']):
        assert float(mx.max(mx.abs(g)).item()) == 0.0
    for blk_idx in range(4):
        for _, g in util.tree_flatten(rear_grads['blocks'][blk_idx]):
            assert float(mx.max(mx.abs(g)).item()) == 0.0

    # Rear stage blocks 4..7 and decoder MUST have non-zero grad
    rear_norm = sum(float(mx.sum(g * g).item()) for _, g in util.tree_flatten(rear_grads['blocks'][7]))
    assert rear_norm > 0.0

    # Loss on stage 1 with boundary alignment to stage 2 / enc must have EXACT 0.0 grad on stage 0, 2, 3
    def stage1_align_loss_fn(params):
        model.update(params)
        out = w30.forward_staged_batched(model, in_ids, partition, detach_boundaries = True)
        h1 = out['stage_outputs'][1]
        h2_sg = mx.stop_gradient(out['stage_outputs'][2])
        enc_sg = mx.stop_gradient(out['enc'])
        if align_target == 'next_stage':
            return w30.boundary_alignment_loss(h1, h2_sg, weights, mode = align_mode)
        if align_target == 'enc':
            return w30.boundary_alignment_loss(h1, enc_sg, weights, mode = align_mode)
        return 0.5 * (
            w30.boundary_alignment_loss(h1, h2_sg, weights, mode = align_mode)
            + w30.boundary_alignment_loss(h1, enc_sg, weights, mode = align_mode)
        )

    _, s1_grads = mx.value_and_grad(stage1_align_loss_fn)(params)
    model.update(params)
    mx.eval(s1_grads)

    for _, g in util.tree_flatten(s1_grads['encoder']):
        assert float(mx.max(mx.abs(g)).item()) == 0.0
    for blk_idx in (0, 2, 3, 4, 5, 6, 7):
        for _, g in util.tree_flatten(s1_grads['blocks'][blk_idx]):
            assert float(mx.max(mx.abs(g)).item()) == 0.0
    for _, g in util.tree_flatten(s1_grads['decoder']):
        assert float(mx.max(mx.abs(g)).item()) == 0.0


def test_exact_zero_cross_stage_gradient_isolation_diffusion_bridge():
    hp = w30.W30Hyperparams(base_dim = 20, updates = 4, swa_heads = 2, swa_head_dim = 4, swa_window = 6, kv_slots = 4)
    cfg = w30.build_backbone_configs(hp, (w30.BACKBONE_SALIENCE,))[w30.BACKBONE_SALIENCE]
    model = build_stack_model(cfg, model_seed = 17)
    partition = (1, 1, 2, 4)
    dim = int(cfg['dim'])
    bridge = d51_k.DiffusionBridgeHead(dim)

    in_ids = mx.array([[10, 20, 30, 40, 50, 60, 70, 80]], dtype = mx.int32)
    weights = mx.ones((1, 8), dtype = mx.float32)
    tau = mx.array([0.5], dtype = mx.float32)
    eps = mx.random.normal((1, 8, dim))

    def stage2_bridge_loss(params):
        model.update(params)
        out = w30.forward_staged_batched(model, in_ids, partition, detach_boundaries = True)
        h2 = out['stage_outputs'][2]
        h3_sg = mx.stop_gradient(out['stage_outputs'][3])
        loss, _ = d51_k._diffusion_bridge_loss_and_mse(bridge, h2, h3_sg, weights, tau, eps)
        return loss

    params = model.trainable_parameters()
    _, grads = mx.value_and_grad(stage2_bridge_loss)(params)
    model.update(params)
    mx.eval(grads)

    # Only stage 2 (blocks 2, 3) may receive gradients; stages 0, 1, 3 + encoder + decoder must be exact 0.0
    for _, g in util.tree_flatten(grads['encoder']):
        assert float(mx.max(mx.abs(g)).item()) == 0.0
    for blk_idx in (0, 1, 4, 5, 6, 7):
        for _, g in util.tree_flatten(grads['blocks'][blk_idx]):
            assert float(mx.max(mx.abs(g)).item()) == 0.0
    for _, g in util.tree_flatten(grads['decoder']):
        assert float(mx.max(mx.abs(g)).item()) == 0.0
    s2_norm = sum(
        float(mx.sum(g * g).item())
        for blk_idx in (2, 3)
        for _, g in util.tree_flatten(grads['blocks'][blk_idx])
    )
    assert s2_norm > 0.0


# ---------------------------------------------------------------------------
# 3. Parameter-Count Parity (<= 2%) & Exact Match with Instantiated Model
# ---------------------------------------------------------------------------


def test_parameter_parity_and_exact_model_count():
    hp = w30.W30Hyperparams()
    configs = w30.build_backbone_configs(hp)
    actual_counts: dict[str, int] = {}
    for backbone, cfg in configs.items():
        est = w30.estimate_params(cfg)
        model = build_stack_model(cfg, model_seed = 11)
        actual = model.count()
        assert actual == est, f'{backbone}: model.count()={actual} != estimate_params={est}'
        actual_counts[backbone] = actual

    spread = (max(actual_counts.values()) - min(actual_counts.values())) / float(min(actual_counts.values()))
    assert spread <= 0.02, f'parameter spread {spread:.4f} exceeds 2%: {actual_counts}'


def test_focused_cell_matrix_integrity():
    assert len(w30.FOCUSED_CELL_PAIRS) == 12
    assert len(set(w30.FOCUSED_CELL_PAIRS)) == 12
    for b, r in w30.FOCUSED_CELL_PAIRS:
        assert b in w30.BACKBONE_STACKS
        assert r in w30.REGIME_SPECS
    # Both backbones have e2e_k1, local_ce (K=2 & K=4), and align (K=2 & K=4)
    for b in w30.BACKBONE_ORDER:
        for r in ('e2e_k1', 'local_ce_k2_35_tau1', 'local_ce_k4_1124_tau1', 'align_k2_35_tau1', 'align_k4_1124_tau1'):
            assert (b, r) in w30.FOCUSED_CELL_PAIRS
    # Rear salience_kv backbone also includes diffusion (K=2 & K=4)
    assert (w30.BACKBONE_SALIENCE, 'diffusion_k2_35_tau1') in w30.FOCUSED_CELL_PAIRS
    assert (w30.BACKBONE_SALIENCE, 'diffusion_k4_1124_tau1') in w30.FOCUSED_CELL_PAIRS


# ---------------------------------------------------------------------------
# 4. Checkpoint Round-Trip on tmt0x6+swa_rear_salience_kv
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip_salience_kv_stack(tmp_path: Path):
    hp = w30.W30Hyperparams(base_dim = 24, updates = 4, swa_heads = 2, swa_head_dim = 4, swa_window = 6, kv_slots = 4)
    cfg = w30.build_backbone_configs(hp, (w30.BACKBONE_SALIENCE,))[w30.BACKBONE_SALIENCE]
    model = build_stack_model(cfg, model_seed = 23)

    ckpt_path = tmp_path / 'w30_salience_kv.safetensors'
    checkpoint.save(ckpt_path, model, cfg, None)
    loaded, loaded_cfg = checkpoint.load(ckpt_path)
    assert loaded_cfg['block_stack'] == cfg['block_stack']

    tokens = mx.array([[12, 34, 56, 78, 90, 12, 34, 56, 78, 90, 11, 22]], dtype = mx.int32)
    lg_orig = w30.forward_staged_batched(model, tokens, (1, 1, 2, 4), detach_boundaries = True)['logits']
    lg_load = w30.forward_staged_batched(loaded, tokens, (1, 1, 2, 4), detach_boundaries = True)['logits']
    mx.eval(lg_orig, lg_load)

    assert float(mx.max(mx.abs(lg_orig - lg_load)).item()) == 0.0
    assert loaded.count() == model.count()


# ---------------------------------------------------------------------------
# 5. Disjoint Seed Cohorts & Atomic O_EXCL Lock
# ---------------------------------------------------------------------------


def test_seed_cohorts_disjoint_and_guards():
    assert w30.DEV_SEEDS == (11, 22, 33)
    assert w30.HELDOUT_SEEDS == (28401, 28412, 28423, 28434, 28445)
    assert set(w30.DEV_SEEDS).isdisjoint(w30.HELDOUT_SEEDS)
    assert w30.PRIOR_HELDOUT_SEEDS.isdisjoint(w30.HELDOUT_SEEDS)

    assert w30.verify_seed_split(w30.DEV_SEEDS, 'dev') == w30.DEV_SEEDS
    assert w30.verify_seed_split(w30.HELDOUT_SEEDS, 'held_out') == w30.HELDOUT_SEEDS

    with pytest.raises(ValidationError, match = 'forbidden in dev'):
        w30.verify_seed_split((11, w30.HELDOUT_SEEDS[0]), 'dev')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        w30.verify_seed_split(w30.HELDOUT_SEEDS[:3], 'held_out')
    with pytest.raises(ValidationError, match = 'exact frozen seed cohort'):
        w30.verify_seed_split(tuple(reversed(w30.HELDOUT_SEEDS)), 'held_out')
    with pytest.raises(ValidationError, match = 'duplicate'):
        w30.verify_seed_split((11, 11), 'dev')


def test_atomic_o_excl_heldout_lock(tmp_path: Path):
    lock = tmp_path / 'held_out_w30.lock'
    assert w30.acquire_heldout_lock(lock) == lock
    meta = json.loads(lock.read_text(encoding = 'utf-8'))
    assert meta['seeds'] == list(w30.HELDOUT_SEEDS)
    with pytest.raises(ValidationError, match = 'lock already exists'):
        w30.acquire_heldout_lock(lock)


def test_output_path_refuses_overwrite(tmp_path: Path):
    existing = tmp_path / 'already_exists.json'
    existing.write_text('{}\n', encoding = 'utf-8')
    with pytest.raises(FileExistsError, match = 'will not be overwritten'):
        w30.run_benchmark(
            mode = 'dev',
            seeds = (11,),
            cell_pairs = ((w30.BACKBONE_SWA, 'e2e_k1'),),
            workers = 1,
            output_path = existing,
            verbose = False,
        )


# ---------------------------------------------------------------------------
# 6. Analytic Memory & Simulated tau = 1 Bubble Elimination
# ---------------------------------------------------------------------------


def test_memory_accounting_and_tau1_bubble_elimination():
    mem_ce = w30.stage_mem_bytes((1, 1, 2, 4), 8, 64, 48, has_bridge = False, has_local_ce = True, stale_tau = 1)
    mem_diff = w30.stage_mem_bytes((1, 1, 2, 4), 8, 64, 48, has_bridge = True, has_local_ce = True, stale_tau = 1)
    mem_align = w30.stage_mem_bytes(
        (1, 1, 2, 4), 8, 64, 48, has_bridge = False, has_local_ce = True, has_align_next = True, stale_tau = 1
    )
    assert max(mem_ce) <= max(mem_align) <= max(mem_diff)

    for part in ((3, 5), (1, 1, 2, 4)):
        for uses_bridge in (False, True):
            sim = d51_w29.simulated_pipeline_metrics(part, steps = 120, tau = 1, uses_bridge = uses_bridge)
            assert sim['sim_sync_bubble_c0'] == pytest.approx(0.0, abs = 1e-6)
            assert sim['sim_bubble_eliminated_c0'] == pytest.approx(1.0, abs = 1e-6)
            assert sim['sim_speedup_vs_tau0_c0'] > 1.0


# ---------------------------------------------------------------------------
# 7. Smoke Test + Report Formatting (Standard 95% Paired CI, No Holm-Adjusted CI)
# ---------------------------------------------------------------------------


def test_dev_runner_smoke_and_report_no_holm_adjusted_ci(tmp_path: Path):
    hp = w30.W30Hyperparams(
        base_dim = 20,
        swa_heads = 2,
        swa_head_dim = 4,
        swa_window = 6,
        kv_slots = 4,
        updates = 2,
        batch_mult = 1,
        train_span_min = 4,
        train_span_max = 24,
        eval_spans = (16, 48, 80),
        eval_per_span = 4,
        eval_prose_docs = 2,
        eval_prose_sentences = 2,
    )
    out_file = tmp_path / 'smoke.json'
    payload = w30.run_benchmark(
        mode = 'dev',
        seeds = (11, 22),
        hp = hp,
        backbones = w30.BACKBONE_ORDER,
        regimes = ('e2e_k1', 'local_ce_k4_1124_tau1', 'align_k4_1124_tau1'),
        workers = 1,
        output_path = out_file,
        verbose = False,
    )
    assert out_file.exists()
    assert len(payload['runs']) == 2 * 2 * 3

    md = w30_cli.format_report_markdown(payload)
    assert '95% Paired CI' in md
    assert 'Holm-Adjusted CI' not in md
    assert 'holm_ci_low' not in json.dumps(payload['summary'])
