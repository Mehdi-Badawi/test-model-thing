# Wave 30 Partner (`D#51 × D#52`) Pre-Registration: Rear `SalienceKVSWABlock` in Decoupled Async Pipelines

Request `R-W30-NEON-D51-D52-HYBRID-SWA-PIPELINE-RECALL`. Built cleanly on `origin/mehdi/research-showcase` @ `35c8e37e` (which includes audited `SalienceKVSWABlock` and `BackendOps`). All frozen Wave 26/27/28/29 files and showcase modules remain strictly untouched. All Wave 30 code lives in `src/tmt/runtime/w30_salience_kv_pipeline.py`, `scripts/run_w30_salience_kv_pipeline.py`, and `test/runtime/test_w30_salience_kv_pipeline.py`.

This pre-registration is committed inside the freeze commit **before** any held-out seed is executed.

## Motivation & Research Question

Wave 29 Partner `D#51` (`f17275b5`) showed that greedy `local_ce` beat `diffusion_blocks` in `8/9` `(arch, partition)` prose BPB cells at `37.5%` lower peak stage hidden memory with `100%` simulated `tau = 1` synchronization bubble elimination, **but** decoupled `K = 4` training degraded 8-layer hybrid `tmt0x7+swa` (`W = 24`) associative recall by `−7.7%` to `−10.6%` vs `e2e_k1` across `45/45` seed-cell pairs (`3/9` Holm-significant), and rear-to-front logit distillation did not recover it. Meanwhile, Wave 29 `I#48 × D#52` (`3f988770`, in `35c8e37e`) proved `SalienceKVSWABlock` (`W = 24 + M = 16`, `<= 40` keys/step) breaks the beyond-window recall wall (`99.7%` at `@48/80/128`, `100%` at `@16`).

**Question:** Does placing `SalienceKVSWABlock` in the heavy rear stage of decoupled `tau = 1` async pipelines (`K = 4 [1,1,2,4]` and `K = 2 [3,5]`), with exact stop-gradient cross-stage boundaries and optional lightweight stop-gradient boundary hidden feature alignment (zero cross-stage backward pass), recover decoupled pipeline associative recall (in-window `@16` and beyond-window `@48/@80`) while preserving `tau = 1` simulated bubble elimination and compact rear-stage memory?

## Architectures & Parameter Parity (`<= 2%`)

Both backbones are 8-layer multiscale recurrent-attention hybrids (`TMT0` `spread = 96`, `W = 24`, `swa_heads = 2`, `swa_head_dim = 8`):

| Backbone | Block stack | `dim` | Trainable params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `7 × tmt0 + swa` | 32 | 28,305 | +0.00% | 0.00 KB |
| `tmt0x6+swa_rear_salience_kv` | `6 × tmt0 + swa + salience_kv` | 30 | 28,616 | +1.10% | 2.19 KB |

Parameter spread is **`1.10%`** (`<= 2.00%`, unit-tested against instantiated `model.count()`). Under both `K = 4 [1,1,2,4]` (rear stage = layers `4..7`) and `K = 2 [3,5]` (rear stage = layers `3..7`), the `swa` and `salience_kv` layers reside strictly inside the heavy rear stage.

## Focused 12-Cell Experimental Matrix

| Backbone | Regimes (`12` cells total, `60` held-out cell-seeds across `n = 5`) |
| --- | --- |
| `tmt0x7+swa` (5 cells) | `e2e_k1 [8]`, `local_ce_k2_35_tau1 [3,5]`, `local_ce_k4_1124_tau1 [1,1,2,4]`, `align_k2_35_tau1 [3,5]`, `align_k4_1124_tau1 [1,1,2,4]` |
| `tmt0x6+swa_rear_salience_kv` (7 cells) | `e2e_k1 [8]`, `local_ce_k2_35_tau1 [3,5]`, `local_ce_k4_1124_tau1 [1,1,2,4]`, `diffusion_k2_35_tau1 [3,5]`, `diffusion_k4_1124_tau1 [1,1,2,4]`, `align_k2_35_tau1 [3,5]`, `align_k4_1124_tau1 [1,1,2,4]` |

Training budget: `updates = 200`, `batch_mult = 2`, `lr = 8e-3` (linear decay from step `140` to `200`), `grad_clip = 2.0`, `train_span_min = 8`, `train_span_max = 84`, `curriculum_frac = 0.4`, `train_queries = 4`, `assoc_pairs = 4`, `context_loss_weight = 0.05`, `prose_train_sentences = 2`. Evaluation: exact-span 4-choice associative recall (`chance = 25%`) at `@16`, `@48`, `@80` (`96` balanced probes per span) plus batched templated prose BPB (`8` eval docs, `3` sentences each).

## Memory & Pipeline Metric Scope (Analytic vs Measured)

- **`stage_mem_bytes` / `stage_mem_peak_bytes` (`stage_mem_kind = 'analytic_full_inventory'`):** deterministic analytic `(B, T, D)` fp32 activation-tensor inventory (`(1 + P_s + aux + stale_ring) × B × T × D × 4` bytes; vocab-wide logits `(B, T, V)` excluded consistently). Aux tensors on non-final decoupled stages: `+1` for `LocalCEHead`, `+3` for `DiffusionBridgeHead`, `+1` for detached `h_{s+1}` target in `local_ce_boundary_align`. Receiving stages `s > 0` add `+tau` (`+1` at `tau = 1`) for the stale boundary ring buffer.
- **`kv_bank_mem_bytes`:** deterministic fp32 per-sequence KV bank state (`2.19 KB` for `M = 16`, `inner = 16`).
- **`peak_rss_mb`:** measured process `ru_maxrss`, reported separately.
- **`sim_*`:** deterministic discrete-event DAG schedule simulation (`fwd = P_s`, `bwd = 2 * P_s`, decoupled local backward) at `comm_lat = 0` and `comm_lat = 4`. Analytic schedule model, never a multi-GPU measurement.

## Dev Calibration (`DEV_SEEDS = (11, 22, 33)` ONLY)

### 1. Stop-Gradient Boundary Feature Alignment Sweep (`tmt0x6+swa_rear_salience_kv`, `K = 4 [1,1,2,4]`, `tau = 1`, `220` updates)

All 6 alignment candidates enforce exact `0.0` cross-stage gradients (unit-tested for every `(mode, target)` pair). Artifact: `runs/dev_sweep_w30_align.json` (gitignored).

| Candidate (`mode`, `target`, `weight`) | Recall `@16` | Beyond (`@48/@80`) | Prose BPB | Wall |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`local_ce_k4_1124_tau1`) | 31.2% | 26.0% | 0.750 | 73.1s |
| `cosine`, `next_stage`, `w = 0.05` | 32.6% (+1.4 pp) | 26.9% (+0.9 pp) | 0.758 (+0.008) | 98.9s |
| `cosine`, `next_stage`, `w = 0.15` | 30.2% (−1.0 pp) | 27.6% (+1.6 pp) | 0.836 (+0.086) | 95.2s |
| `cosine`, `next_stage`, `w = 0.30` | 33.7% (+2.4 pp) | 27.8% (+1.7 pp) | 0.787 (+0.037) | 104.7s |
| **`norm_mse`, `next_stage`, `w = 0.10`** | **32.3% (+1.0 pp)** | **29.3% (+3.3 pp)** | **0.760 (+0.011)** | **89.0s** |
| `cosine`, `enc`, `w = 0.10` | 30.9% (−0.3 pp) | 26.4% (+0.3 pp) | 0.766 (+0.016) | 84.2s |
| `cosine`, `both`, `w = 0.15` | 31.2% (+0.0 pp) | 25.2% (−0.9 pp) | 0.793 (+0.043) | 94.6s |

**Frozen alignment setting:** `align_mode = 'norm_mse'`, `align_target = 'next_stage'`, `align_weight = 0.10` (highest beyond-window recall gain `+3.3 pp` with minimal BPB delta `+0.011` and lowest wall-clock among `next_stage` candidates).

### 2. Full 12-Cell Dev Calibration (`DEV_SEEDS = (11, 22, 33)`, `updates = 200`)

Artifact: `runs/dev_w30_salience_kv_pipeline.json` (gitignored; wall `928.9 s` = `15.5 min` at `workers = 3`, `nice -n 10`, while running concurrently with the full test suite). Projected held-out wall (`n = 5`, `60` cells, `workers = 3`, `nice -n 10`): `~18–23 min` (`<= 25 min`).

| Backbone | Regime | Partition | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Peak Stage Mem | Sim Bubble (c=0/4) | Sim Speedup (c=0/4) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | 36.81 ± 2.41% | 30.90 ± 8.42% | 26.39 ± 3.18% | 28.65 ± 5.51% | 0.714 ± 0.055 | n/a | 477.0 KB | 0.0% / 0.0% | 1.00× / 1.00× |
| `tmt0x7+swa` | `local_ce_k2_35_tau1` | `[3,5]` | 36.11 ± 7.32% | 29.51 ± 3.18% | 26.39 ± 6.94% | 27.95 ± 2.96% | 0.761 ± 0.062 | n/a | 371.0 KB | 0.0% / 0.0% | 1.00× / 1.00× |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 33.33 ± 6.34% | 32.99 ± 3.35% | 29.51 ± 3.01% | 31.25 ± 3.17% | 0.879 ± 0.017 | n/a | 318.0 KB | 0.0% / 0.0% | 1.00× / 1.01× |
| `tmt0x7+swa` | `align_k2_35_tau1` | `[3,5]` | 30.21 ± 5.21% | 31.60 ± 3.94% | 25.00 ± 1.04% | 28.30 ± 2.41% | 0.728 ± 0.005 | n/a | 371.0 KB | 0.0% / 0.0% | 1.00× / 1.47× |
| `tmt0x7+swa` | `align_k4_1124_tau1` | `[1,1,2,4]` | 35.07 ± 4.92% | 34.03 ± 2.41% | 31.25 ± 3.76% | 32.64 ± 2.46% | 0.907 ± 0.051 | n/a | 318.0 KB | 0.0% / 0.0% | 1.00× / 1.50× |
| `tmt0x6+swa_rear_salience_kv` | `e2e_k1` | `[8]` | 41.32 ± 8.67% | 36.81 ± 9.68% | 33.68 ± 8.74% | 35.24 ± 9.20% | 0.833 ± 0.154 | 34.7% / 18.4% | 447.2 KB | 0.0% / 0.0% | 1.00× / 1.00× |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k2_35_tau1` | `[3,5]` | 32.64 ± 3.18% | 28.12 ± 1.04% | 29.86 ± 0.60% | 28.99 ± 0.80% | 0.773 ± 0.026 | 47.2% / 18.1% | 347.8 KB | 0.0% / 0.0% | 1.00× / 1.00× |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 37.85 ± 8.86% | 33.33 ± 3.61% | 31.60 ± 2.62% | 32.47 ± 2.35% | 0.840 ± 0.100 | 48.6% / 36.5% | 298.1 KB | 0.0% / 0.0% | 1.00× / 1.01× |
| `tmt0x6+swa_rear_salience_kv` | `align_k2_35_tau1` | `[3,5]` | 37.50 ± 6.25% | 34.72 ± 4.34% | 31.94 ± 5.24% | 33.33 ± 2.76% | 0.793 ± 0.083 | 62.5% / 48.3% | 347.8 KB | 0.0% / 0.0% | 1.00× / 1.47× |
| `tmt0x6+swa_rear_salience_kv` | `align_k4_1124_tau1` | `[1,1,2,4]` | 35.42 ± 5.80% | 29.86 ± 1.59% | 31.60 ± 3.01% | 30.73 ± 2.27% | 0.886 ± 0.159 | 39.6% / 17.4% | 298.1 KB | 0.0% / 0.0% | 1.00× / 1.50× |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k2_35_tau1` | `[3,5]` | 29.51 ± 5.24% | 24.31 ± 3.01% | 29.51 ± 3.35% | 26.91 ± 2.87% | 0.990 ± 0.028 | 21.9% / 4.9% | 397.5 KB | 0.0% / 0.0% | 1.00× / 1.47× |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k4_1124_tau1` | `[1,1,2,4]` | 29.86 ± 1.59% | 29.51 ± 2.17% | 22.92 ± 2.76% | 26.22 ± 0.80% | 0.912 ± 0.061 | 59.7% / 38.2% | 397.5 KB | 0.0% / 0.0% | 1.00× / 1.50× |

**Dev verdict stated before held-out:** On `DEV_SEEDS`, `tmt0x6+swa_rear_salience_kv` improves `e2e_k1` beyond-window recall (`35.24%` vs `28.65%`) at a modest prose BPB cost (`0.833` vs `0.714`), and under decoupled `tau = 1` training both `local_ce_k4_1124_tau1` (`37.85%` `@16`, `32.47%` beyond, `298.1 KB` peak stage memory) and `align_k2_35_tau1` (`37.50%` `@16`, `33.33%` beyond, `0.793` BPB, `62.5%/48.3%` bank hits) substantially outperform `diffusion_tau1` (`29.5–29.9%` `@16`, `26.2–26.9%` beyond, `0.912–0.990` BPB, `397.5 KB`). Held-out `n = 5` (`df = 4`) will test whether these gains hold with Holm significance.

## Seed Freshness & Held-Out Protocol

- **Held-out cohort:** `HELDOUT_SEEDS = (28401, 28412, 28423, 28434, 28445)` (`n = 5`, `df = 4`).
- **Freshness verification:** `git log --all --oneline -G '(^|[^0-9])(28401|28412|28423|28434|28445)([^0-9]|$)'` returns zero matches across the entire repository history. Programmatically verified disjoint from `DEV_SEEDS` and all prior-wave held-out cohorts (`i48`, `w26`, `w27`, `w28`, `w29_d51`, `w29_kv`).
- **Single-attempt lock:** `runs/held_out_w30_d51_d52_salience_kv_pipeline.lock` created atomically with `os.O_CREAT | os.O_EXCL`.
- **Execution:** `nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py held_out runs/held_out_w30_salience_kv_pipeline.json --workers 3` (frozen defaults only; no tuning flags accepted).

## Pre-Registered Statistical Plan & Hypotheses (`n = 5`, `df = 4`)

All contrasts use exact `df = 4` paired Student-*t* tests with Holm–Bonferroni multiplicity adjustment (`p_holm`, `alpha = 0.05`) within each pre-declared family, reporting **standard `95% Paired CI`** (never non-simultaneous "Holm-Adjusted CI").

1. **Family A (`decoupled − e2e_k1` within each backbone):** Quantify the recall and prose BPB cost of `K = 2 [3,5]` and `K = 4 [1,1,2,4]` decoupled `tau = 1` training relative to `e2e_k1` on both `tmt0x7+swa` and `tmt0x6+swa_rear_salience_kv`.
2. **Family B (`tmt0x6+swa_rear_salience_kv − tmt0x7+swa` at matched regime):** Test whether upgrading the rear stage with `SalienceKVSWABlock` improves `@16`, `@48`, `@80`, and beyond-window recall under `e2e_k1`, `local_ce_tau1` (`K = 2`, `K = 4`), and `align_tau1` (`K = 2`, `K = 4`), and quantify any prose BPB tradeoff.
3. **Family C (Objective contrasts at matched `(backbone, partition)`):** Test whether `local_ce_boundary_align_tau1` (`norm_mse`, `next_stage`, `w = 0.10`) recovers recall vs `local_ce_tau1` and `diffusion_tau1`, and compare `local_ce_tau1` vs `diffusion_tau1` on recall and BPB.
4. **Family D (`K = 4 [1,1,2,4] − K = 2 [3,5]` partition scaling):** Quantify the tradeoff between steeper `K = 4` pipeline partitioning (lower peak stage memory, higher simulated parallelism) and `K = 2 [3,5]` (larger rear stage, fewer stop-gradient boundaries).

Honest null or negative outcomes (e.g., if rear `SalienceKVSWABlock` or stop-grad boundary alignment fails to recover decoupled recall under `K = 4 [1,1,2,4]`) will be reported directly.
