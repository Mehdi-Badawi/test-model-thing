# Wave 31 Partner (`D#51 × D#52`) Pre-Registration: Early-Stage `SalienceKVSWABlock` & Periodic Retrieval Feedback in Decoupled `K = 4 [1,1,2,4]` Async Pipelines

Request `R-W31-NEON-D51-D52-EARLY-STAGE-SALIENCE-KV-PIPELINE`. Built cleanly on `origin/mehdi/research-showcase` @ `35c8e37e84f9339961542de6dbbe96ca80f8270f` with **0 bytes diff** on all showcase and prior-wave files. All Wave 31 code lives strictly in:
- `src/tmt/runtime/w31_early_kv_pipeline.py`
- `scripts/run_w31_early_kv_pipeline.py`
- `test/runtime/test_w31_early_kv_pipeline.py`

This pre-registration is committed inside the freeze commit **before** any held-out seed is executed.

## Motivation & Research Question

Wave 30 (`5ddc8c92`) proved that placing `SalienceKVSWABlock` (`W = 24, M = 16`, `<= 40` keys/step) in the heavy rear stage (`layer 7`) boosts end-to-end (`e2e_k1`) beyond-window associative recall by `+14.27 pp` (`38.96%` vs `24.69%`, `p_holm = 0.00676`, `5/0/0` wins) at zero prose BPB cost, **but collapses to `25.00–29.06%` under stop-gradient `tau = 1` pipeline decoupling** despite achieving `69.8%` `@48` bank hit (`46.0%` `@80`). Without cross-stage gradients from the rear associative retrieval loss into the upstream trunk (`stages 0..2`), the upstream stages optimize only next-token local CE and fail to organize key-addressable representations for the rear KV bank.

**Question:** On 8-layer `K = 4 [1,1,2,4]` (`tau = 1`) pipelines at matched parameter budget (`<= 2.00%` spread vs `tmt0x7+swa`), can decoupled beyond-window associative recall be recovered via:
1. **`early_stage_kv` (Stage-0 `SalienceKVSWABlock` before the first stop-gradient boundary, exact `0.0` cross-stage gradients on `100%` of steps):** Placing `SalienceKVSWABlock` in Stage 0 (`layer 0`, directly on top of `encoder.embed`) so key-addressable writes and queries form directly under Stage 0's `LocalCEHead` before any stop-gradient boundary, tested both plain (`local_ce_k4_1124_tau1`) and paired with stop-gradient Stage-0 boundary forwarding (`h0_fwd_k4_1124_tau1`, `rear_residual`, `alpha = 0.5`, exact `0.0` cross-stage gradients).
2. **`periodic_feedback_kv` (`1`-in-`8` sparse end-to-end retrieval feedback alongside `7/8` purely decoupled `local_ce` `tau = 1` steps):** Keeping `87.5%` (`175/200`) of steps purely stage-local (`exact 0.0` cross-stage gradients) while allowing periodic (`12.5%`, `25/200`, at `(step_idx + 1) % 8 == 0`) synchronous cross-stage E2E updates, tested on `rear_salience_kv`, `early_stage_kv`, and `tmt0x7+swa` control.

## Architectures & Parameter Parity (`<= 2.00%`)

All three backbones are 8-layer multiscale recurrent-attention hybrids (`TMT0` `spread = 96`, `W = 24`, `swa_heads = 2`, `swa_head_dim = 8`, `kv_slots = 16`, `kv_mode = MODE_SALIENCE`):

| Backbone | Block stack | `dim` | Trainable params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `7 × tmt0 + swa` | 32 | 28,305 | +0.00% | 0.00 KB |
| `rear_salience_kv` | `6 × tmt0 + swa + salience_kv` | 30 | 28,616 | +1.10% | 2.19 KB |
| `early_stage_kv` | `salience_kv + 6 × tmt0 + swa` | 30 | 28,616 | +1.10% | 2.19 KB |

Parameter spread is **`1.10%`** (`<= 2.00%`), verified against both `estimate_params` and instantiated `model` trainable parameter counts.

## Focused 10-Cell Experimental Matrix

| Backbone | Regimes (`10` cells total, `50` held-out cell-seeds across `n = 5`) |
| --- | --- |
| `tmt0x7+swa` (3 cells) | `e2e_k1 [8]`, `local_ce_k4_1124_tau1 [1,1,2,4]`, `periodic_fb_k4_1124_tau1 [1,1,2,4]` |
| `rear_salience_kv` (3 cells) | `e2e_k1 [8]`, `local_ce_k4_1124_tau1 [1,1,2,4]`, `periodic_fb_k4_1124_tau1 [1,1,2,4]` |
| `early_stage_kv` (4 cells) | `e2e_k1 [8]`, `local_ce_k4_1124_tau1 [1,1,2,4]`, `h0_fwd_k4_1124_tau1 [1,1,2,4]`, `periodic_fb_k4_1124_tau1 [1,1,2,4]` |

Training budget (identical to Wave 30): `updates = 200`, `batch_mult = 2`, `lr = 8e-3` (linear decay from step `140` to `200`), `grad_clip = 2.0`, `train_span_min = 8`, `train_span_max = 84`, `curriculum_frac = 0.4`, `train_queries = 4`, `assoc_pairs = 4`, `context_loss_weight = 0.05`, `prose_train_sentences = 2`. Evaluation: exact-span 4-choice associative recall (`chance = 25.0%`) at `@16`, `@48`, `@80` (`96` balanced probes per span) plus batched templated prose BPB (`8` eval docs, `3` sentences each).

## Explicit Trainer Lag Implementation vs Discrete-Event DAG Schedule Scope

- **Single-process CPU trainer lag emulation (`trainer_lag_impl = 'lagged_weight_recomputation'`):** To emulate `tau = 1` stale boundary activations in a single-process CPU trainer without multi-device async queues, `_run_decoupled_or_periodic` maintains a `tau = 1` snapshot of prior weights `theta_{t-1}` (`param_history`) and **recomputes** the upstream forward pass on the current batch `x_t` using `theta_{t-1}`. Consequently, single-process CPU `train_tokens_per_sec` reflects this extra lagged forward pass and is NOT a multi-device throughput measurement.
- **Analytic discrete-event DAG schedule (`sim_schedule_kind = 'analytic_discrete_event_dag'`):** `sim_*` metrics (`sim_sync_bubble_c0/c4`, `sim_speedup_vs_tau0_c0/c4`) model a multi-device discrete-event DAG schedule (`fwd = P_s`, `bwd = 2 * P_s`) with `tau = 1` cached boundary activation ring buffers (no recomputation). They are deterministic analytic schedule models, never multi-GPU wall-clock measurements.
- **Separate disclosure for `periodic_fb_k4_1124_tau1` (`sync_fraction = 0.125`, `25/200` sync steps, `175/200` decoupled steps):**
  - On the `87.5%` decoupled steps, cross-stage gradients are **exact `0.0`**, peak stage activation inventory is `decoupled_step_mem_peak_bytes` (`298.1 KB` for `dim = 30`, `318.0 KB` for `dim = 32`), and pure-decoupled DAG sync bubble is `0.0%` (`sim_decoupled_*`).
  - On the `12.5%` periodic synchronous E2E steps, all `K = 4` stages synchronize through a full 8-layer forward + backward flush (`sync_step_mem_peak_bytes = 447.2 KB` for `dim = 30`, `477.0 KB` for `dim = 32`). Worst-case peak memory (`stage_mem_peak_bytes = max(decoupled_step_mem_peak_bytes, sync_step_mem_peak_bytes)`) and mixed-schedule effective DAG metrics (`sim_sync_bubble_c0/c4`, `sim_speedup_vs_tau0_c0/c4`) are reported explicitly alongside the pure-decoupled metrics.
- **Measured process memory:** `peak_rss_mb` (`ru_maxrss`) is reported separately from analytic activation inventories (`stage_mem_kind = 'analytic_full_inventory'`, vocab-wide logits `(B, T, V)` excluded consistently).

## Dev Calibration (`DEV_SEEDS = (11, 22, 33)` ONLY)

### 1. Stage-0 Boundary Forwarding Sweep (`early_stage_kv::h0_fwd_k4_1124_tau1`, `DEV_SEEDS = (11, 22, 33)`)

| `h0_fwd_mode` | `h0_fwd_alpha` | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Peak Stage Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rear_residual` *(selected)* | `0.5` | 63.19% | 66.67% | 63.19% | **64.93%** | **1.358** | 91.3% / 86.1% | 347.8 KB |
| `skip_anchor` | `0.0` | 61.81% | 64.58% | 63.54% | 64.06% | 1.728 | 91.3% / 86.1% | 298.1 KB |
| `both` | `0.5` | 61.81% | 61.46% | 62.85% | 62.15% | 1.662 | 91.3% / 86.1% | 298.1 KB |
| `rear_residual` | `1.0` | 63.54% | 63.54% | 60.07% | 61.81% | 1.367 | 91.3% / 86.1% | 347.8 KB |
| `both` | `1.0` | 61.11% | 62.15% | 60.07% | 61.11% | 1.691 | 91.3% / 86.1% | 298.1 KB |

**Frozen `h0_fwd` choice:** `h0_fwd_mode = 'rear_residual'`, `h0_fwd_alpha = 0.5` (best beyond-window recall `64.93%` AND best prose BPB `1.358`, while keeping `100%` exact `0.0` cross-stage gradients and `22.2%` lower peak stage memory than `e2e_k1`).

### 2. Full 10-Cell Dev Calibration (`DEV_SEEDS = (11, 22, 33)`, `wall = 394.2s`, `workers = 3`)

| Backbone | Regime | Sync Frac | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Decoupled / Peak Mem | Eff Sim Bubble (c=0/4) | Eff Sim Speedup (c=0/4) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | 100.0% | 36.81 ± 2.41% | 30.90 ± 8.42% | 26.39 ± 3.18% | 28.65 ± 5.51% | 0.714 ± 0.055 | n/a | 477.0 KB | 0.0% / 0.0% | 1.00x / 1.00x |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | 0.0% | 33.33 ± 6.34% | 32.99 ± 3.35% | 29.51 ± 3.01% | 31.25 ± 3.17% | 0.879 ± 0.017 | n/a | 318.0 KB | 0.0% / 0.0% | 1.00x / 1.01x |
| `tmt0x7+swa` | `periodic_fb_k4_1124_tau1` | 12.5% | 33.68 ± 5.35% | 30.90 ± 1.59% | 25.35 ± 4.21% | 28.12 ± 2.90% | 0.996 ± 0.050 | n/a | 318.0 / 477.0 KB | 9.4% / 10.9% | 0.89x / 0.73x |
| `rear_salience_kv` | `e2e_k1` | 100.0% | 41.32 ± 8.67% | 36.81 ± 9.68% | 33.68 ± 8.74% | 35.24 ± 9.20% | 0.833 ± 0.154 | 34.7% / 18.4% | 447.2 KB | 0.0% / 0.0% | 1.00x / 1.00x |
| `rear_salience_kv` | `local_ce_k4_1124_tau1` | 0.0% | 37.85 ± 8.86% | 33.33 ± 3.61% | 31.60 ± 2.62% | 32.47 ± 2.35% | 0.840 ± 0.100 | 48.6% / 36.5% | 298.1 KB | 0.0% / 0.0% | 1.00x / 1.01x |
| `rear_salience_kv` | `periodic_fb_k4_1124_tau1` | 12.5% | 31.25 ± 5.80% | 25.69 ± 3.66% | 30.90 ± 6.28% | 28.30 ± 4.37% | 0.985 ± 0.104 | 56.2% / 42.7% | 298.1 / 447.2 KB | 9.4% / 10.9% | 0.89x / 0.73x |
| `early_stage_kv` | `e2e_k1` | 100.0% | 48.26 ± 5.74% | 47.57 ± 11.47% | 42.36 ± 11.43% | 44.97 ± 11.44% | 0.684 ± 0.041 | 85.8% / 67.0% | 447.2 KB | 0.0% / 0.0% | 1.00x / 1.00x |
| `early_stage_kv` | `local_ce_k4_1124_tau1` | 0.0% | 67.01 ± 32.18% | 65.97 ± 33.89% | 60.07 ± 37.52% | 63.02 ± 35.70% | 1.365 ± 0.272 | 91.3% / 86.1% | 298.1 KB | 0.0% / 0.0% | 1.00x / 1.01x |
| `early_stage_kv` | `h0_fwd_k4_1124_tau1` | 0.0% | 63.19 ± 34.08% | 66.67 ± 32.82% | 63.19 ± 33.86% | 64.93 ± 33.34% | 1.358 ± 0.317 | 91.3% / 86.1% | 347.8 KB | 0.0% / 0.0% | 1.00x / 1.01x |
| `early_stage_kv` | `periodic_fb_k4_1124_tau1` | 12.5% | 62.15 ± 34.55% | 61.11 ± 36.70% | 60.42 ± 38.58% | 60.76 ± 37.62% | 1.586 ± 0.353 | 77.1% / 68.1% | 298.1 / 447.2 KB | 9.4% / 10.9% | 0.89x / 0.73x |

**Dev verdict stated before held-out:** On `DEV_SEEDS = (11, 22, 33)`, `early_stage_kv` (`salience_kv` in Stage 0) strongly improves beyond-window recall under `e2e_k1` (`44.97%` vs `35.24%` `rear_salience_kv` and `28.65%` `tmt0x7+swa`, `3/0/0` wins) with the lowest prose BPB (`0.684`). Under purely decoupled `K = 4 [1,1,2,4]` `tau = 1` (`0.0%` cross-stage gradients), `early_stage_kv` achieves `63.02%` (`local_ce_k4_1124_tau1`, `298.1 KB`) and `64.93%` (`h0_fwd_k4_1124_tau1`, `347.8 KB`) beyond-window recall with `91.3%/86.1%` bank hit, though with high inter-seed variance (seeds `11/22` at `65–98%`, seed `33` at `27–31%`) and a substantial prose BPB cost (`1.358–1.365` vs `0.840`). Meanwhile, `1`-in-`8` `periodic_fb_k4_1124_tau1` (`12.5%` sync) fails to rescue `rear_salience_kv` on dev (`28.30%` beyond-window, `0.985` BPB) while incurring full sync-step memory (`447.2 KB`) and `9.4%/10.9%` effective sync bubble. Held-out `n = 5` (`df = 4`) will test whether `early_stage_kv` decoupling recovery and its prose BPB tradeoff hold with Holm significance, and whether `periodic_fb_k4_1124_tau1` remains negative/null.

## Seed Freshness & Single-Attempt Held-Out Protocol

- **Held-out cohort:** `HELDOUT_SEEDS = (33201, 33212, 33223, 33234, 33245)` (`n = 5`, `df = 4`).
- **Freshness verification:** `git log --all --oneline -G '(^|[^0-9])(33201|33212|33223|33234|33245)([^0-9]|$)'` returns **zero matches** across the entire repository history. Programmatically verified disjoint from `DEV_SEEDS` and all prior-wave held-out cohorts (`i48`, `w26`, `w27`, `w28`, `w29_d51`, `w29_kv`, `w30`).
- **Single-attempt lock & atomic output:** `out_path.exists()` is checked before lock acquisition; `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` is created atomically with `os.O_CREAT | os.O_EXCL` before training starts; final JSON is written atomically with `os.O_CREAT | os.O_EXCL` (`write_json_excl`).
- **Execution:** `nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py held_out runs/held_out_w31_early_kv_pipeline.json --workers 3` (frozen defaults only; no tuning flags accepted).

## Pre-Registered Statistical Plan & Exact Holm Family Sizes (`n = 5`, `df = 4`)

All contrasts use exact `df = 4` paired Student-*t* tests with Holm–Bonferroni multiplicity adjustment (`p_holm`, `alpha = 0.05`) within each pre-declared family, reporting **standard `95% Paired CI`** (never non-simultaneous adjusted intervals). Primary metrics evaluated per family: `HOLM_METRICS = ('recall_span16', 'recall_span48', 'recall_span80', 'recall_beyond', 'prose_bpb')`.

Every family size `m` below matches `EXPECTED_FAMILY_SIZES` in `src/tmt/runtime/w31_early_kv_pipeline.py` (enforced by unit test `test_mini_end_to_end_smoke_and_exact_holm_family_sizes`):

1. **Family A (`family_a_decoupling_recovery`, exact `m = 5` contrasts per metric):** Decoupling recovery on `K = 4 [1,1,2,4]` (`tau = 1`):
   1. `early_stage_kv::local_ce_k4_1124_tau1 − rear_salience_kv::local_ce_k4_1124_tau1`
   2. `early_stage_kv::h0_fwd_k4_1124_tau1 − rear_salience_kv::local_ce_k4_1124_tau1`
   3. `early_stage_kv::h0_fwd_k4_1124_tau1 − early_stage_kv::local_ce_k4_1124_tau1`
   4. `rear_salience_kv::periodic_fb_k4_1124_tau1 − rear_salience_kv::local_ce_k4_1124_tau1`
   5. `early_stage_kv::periodic_fb_k4_1124_tau1 − early_stage_kv::local_ce_k4_1124_tau1`
2. **Family B (`family_b_gap_to_e2e`, exact `m = 6` contrasts per metric):** Retention / gap relative to `e2e_k1` within each backbone:
   1. `rear_salience_kv::local_ce_k4_1124_tau1 − rear_salience_kv::e2e_k1`
   2. `rear_salience_kv::periodic_fb_k4_1124_tau1 − rear_salience_kv::e2e_k1`
   3. `early_stage_kv::local_ce_k4_1124_tau1 − early_stage_kv::e2e_k1`
   4. `early_stage_kv::h0_fwd_k4_1124_tau1 − early_stage_kv::e2e_k1`
   5. `early_stage_kv::periodic_fb_k4_1124_tau1 − early_stage_kv::e2e_k1`
   6. `tmt0x7+swa::periodic_fb_k4_1124_tau1 − tmt0x7+swa::e2e_k1`
3. **Family C (`family_c_kv_vs_swa`, exact `m = 6` contrasts per metric):** `SalienceKVSWABlock` placement upgrade vs `tmt0x7+swa` baseline:
   1. `rear_salience_kv::e2e_k1 − tmt0x7+swa::e2e_k1`
   2. `early_stage_kv::e2e_k1 − tmt0x7+swa::e2e_k1`
   3. `early_stage_kv::local_ce_k4_1124_tau1 − tmt0x7+swa::local_ce_k4_1124_tau1`
   4. `early_stage_kv::h0_fwd_k4_1124_tau1 − tmt0x7+swa::local_ce_k4_1124_tau1`
   5. `rear_salience_kv::periodic_fb_k4_1124_tau1 − tmt0x7+swa::periodic_fb_k4_1124_tau1`
   6. `early_stage_kv::periodic_fb_k4_1124_tau1 − tmt0x7+swa::periodic_fb_k4_1124_tau1`

Honest null, partial, or negative outcomes (including any prose BPB tradeoff of `early_stage_kv` or `h0_fwd_k4_1124_tau1`, or any sync-memory/bubble cost of `periodic_fb_k4_1124_tau1`) will be reported directly.
