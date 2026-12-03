# Wave 31 Partner (`D#51 × D#52`): Early-Stage `SalienceKVSWABlock` & Periodic Retrieval Feedback in Decoupled `K = 4 [1,1,2,4]` Async Pipelines

Request `R-W31-NEON-D51-D52-EARLY-STAGE-SALIENCE-KV-PIPELINE`. Built cleanly on `origin/mehdi/research-showcase` @ `35c8e37e84f9339961542de6dbbe96ca80f8270f` with **0 bytes diff** on all showcase and prior-wave files. Protocol: dev calibration & Stage-0 forwarding sweep on `DEV_SEEDS = (11, 22, 33)` → pre-registration (`docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md`) committed inside the freeze (`f870fe932cf820ee2cff566034b867da25e2352c`) → one `O_EXCL`-locked held-out run on fresh verified-unused seeds `(33201, 33212, 33223, 33234, 33245)` behind `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` (`wall = 359.5 s`, `workers = 3`, `nice -n 10`).

> **Metric & Schedule Scope.**
> - **Analytic activation memory (`stage_mem_kind = 'analytic_full_inventory'`):** `decoupled_step_mem_peak_bytes`, `sync_step_mem_peak_bytes`, and `stage_mem_peak_bytes` are deterministic analytic `(B, T, D)` fp32 activation-tensor ceilings (`(1 + P_s + aux + stale_ring) × B × T × D × 4` bytes; vocab-wide logits `(B, T, V)` excluded consistently). `kv_bank_mem_bytes` is deterministic per-sequence fp32 KV bank state (`2.19 KB` for `M = 16`, `inner = 16`). Neither is a runtime allocation. Measured process memory is `Peak RSS` (`ru_maxrss`), reported separately (`163.6–183.2 MB` across all 50 held-out runs).
> - **Trainer lag emulation vs discrete-event DAG schedule:** The single-process CPU trainer emulates `tau = 1` staleness via **lagged-weight recomputation** (`trainer_lag_impl = 'lagged_weight_recomputation'`), re-evaluating upstream stages on the current batch using `tau = 1`-lagged weights `theta_{t-1}`; consequently, single-process CPU `train_tokens_per_sec` reflects this extra lagged forward pass and is NOT a multi-device throughput measurement. By contrast, `sim_*` metrics (`sim_schedule_kind = 'analytic_discrete_event_dag'`) model a multi-device discrete-event DAG schedule with `tau = 1` cached boundary activation ring buffers (no recomputation). They are deterministic analytic schedule models, never multi-GPU measurements.
> - **Separate disclosure for `periodic_fb_k4_1124_tau1` (`sync_fraction = 12.5%`, `25/200` sync steps, `175/200` purely decoupled steps):** Worst-case peak memory (`sync_step_mem_peak_bytes = 452.2 KB` / `482.4 KB`) and mixed-schedule effective DAG overhead (`9.4% / 10.9%` bubble, `0.89x / 0.73x` speedup at `c = 0 / 4`) are disclosed explicitly alongside the `87.5%` decoupled-step ceiling (`301.5 KB` / `321.6 KB`, `0.0%` bubble).
> - **Statistics:** Exact `df = 4` paired Student-*t* tests with Holm–Bonferroni `p_holm` (`alpha = 0.05`) within each pre-registered family (`m = 5` Family A, `m = 6` Family B, `m = 6` Family C, matching `EXPECTED_FAMILY_SIZES`) and standard **`95% Paired CI`** (no non-simultaneous adjusted intervals).

## Executive Summary

**Research question:** Wave 30 (`5ddc8c92`) reported that rear `SalienceKVSWABlock` (`layer 7`) boosts `e2e_k1` beyond-window recall (`+14.27 pp`, `p_holm = 0.00676`) but collapses to near-chance (`25.00–29.06%`) under stop-gradient `tau = 1` pipeline decoupling. On 8-layer `K = 4 [1,1,2,4]` (`tau = 1`) pipelines at matched parameter budget (`1.10% <= 2.00%`), can decoupled beyond-window recall be recovered by (1) **`early_stage_kv`** (moving `SalienceKVSWABlock` to Stage 0 before the first stop-gradient boundary, preserving exact `0.0` cross-stage gradients on `100%` of steps, with or without stop-gradient Stage-0 boundary forwarding `h0_fwd_k4_1124_tau1`), or (2) **`periodic_fb_k4_1124_tau1`** (`1`-in-`8`, `12.5%` sparse synchronous E2E feedback alongside `87.5%` purely decoupled `local_ce` steps)?

**Held-out verdict (`n = 5`, `df = 4`, chance = `25.0%`): a large, seed-heterogeneous `+54.17 pp` (`82.50 ± 23.86%`) beyond-window recall gain for Stage-0 `early_stage_kv` over rear KV under the preregistered per-metric Holm correction (`p_holm = 0.03571`; `0` contrasts survive the stricter pooled Holm across metrics), with exact `0.0` cross-stage gradients and a documented prose BPB tradeoff. Superiority over `early_stage_kv::e2e_k1` (`p_holm = 0.37092`), harm from `periodic_fb_k4_1124_tau1` (`p_holm = 0.29718`), and the Stage-0 gradient-path mechanism remain unestablished hypotheses. A later fresh-seed Wave 32 run (`f01d8a2`, seeds `33401..33478`) observed `43.62%`, consistent with bimodal cohort sensitivity.**

1. **Large, seed-heterogeneous decoupled recall gain — `early_stage_kv` (`Stage 0` `SalienceKVSWABlock`, exact `0.0` cross-stage gradients) vs the `K = 4 [1,1,2,4]` `tau = 1` rear-KV recall floor (`n = 5`):**
   * **`early_stage_kv::local_ce_k4_1124_tau1`** (`0.0%` sync, `301.5 KB` peak stage memory, `0.0%` simulated sync bubble, **`100.0% / 100.0%` bank hit `@48/@80` on all 5 seeds**):
     * **Beyond-window recall (`@48/@80`):** **`82.50 ± 23.86%`** vs `rear_salience_kv::local_ce_k4_1124_tau1` `28.33 ± 3.62%` (**`+54.17 pp`**, 95% Paired CI `[+24.36, +83.97]`, `t_4 = +5.05`, `p_raw = 0.00725`, **`p_holm = 0.03571`**, **`5/0/0`** wins, **Holm-significant**).
     * **Recall `@80`:** **`82.92 ± 23.58%`** vs `rear_local_ce` `27.71 ± 3.34%` (**`+55.21 pp`**, 95% Paired CI `[+27.60, +82.81]`, `t_4 = +5.55`, `p_raw = 0.00515`, **`p_holm = 0.02574`**, **`5/0/0`**) and vs `tmt0x7+swa::local_ce_k4` `27.50 ± 3.73%` (**`+55.42 pp`**, 95% Paired CI `[+25.05, +85.78]`, `t_4 = +5.07`, `p_raw = 0.00715`, **`p_holm = 0.04232`**, **`5/0/0`**, **Holm-significant in both Family A and Family C**).
     * **Recall `@48`:** **`82.08 ± 24.15%`** vs `rear_local_ce` `28.96 ± 4.50%` (**`+53.12 pp`**, 95% Paired CI `[+21.11, +85.14]`, `t_4 = +4.61`, `p_raw = 0.00997`, **`p_holm = 0.04760`**, **`5/0/0`**, **Holm-significant**).
     * Three of five held-out seeds reach **`98.4–100.0%`** beyond-window recall (`33212: 100.0%`, `33223: 100.0%`, `33234: 98.4%`), and the remaining two reach `49.5%` (`33201`) and `64.6%` (`33245`) — **numerically exceeding even `early_stage_kv::e2e_k1` (`58.96%`) by `+23.54 pp` (`4/1/0`; not significant, `p_holm = 0.37092`)**, possibly because Stage 0's `LocalCEHead` delivers direct, undiluted query-position CE gradients straight into `SalienceKVSWABlock` and `encoder.embed`.
   * **Ablation — Stage-0 boundary forwarding (`h0_fwd_k4_1124_tau1`, `rear_residual`, `alpha = 0.5`, exact `0.0` cross-stage gradients):**
     * Observed beyond-window recall **`82.40 ± 23.69%`** (`−0.10 pp` vs `local_ce_k4_1124_tau1`, 95% Paired CI `[-1.06, +0.86] pp`, `p_holm = 0.95324`; non-significant, equivalence not established; Holm-significant vs `rear_local_ce` on `@48` `p_holm = 0.04760`, `@80` `p_holm = 0.02574`, and beyond-window `p_holm = 0.03571`, plus `@80` vs `tmt0x7+swa` `p_holm = 0.04232`). Whether Stage-0 placement itself accounts for the recall gain remains an untested hypothesis.
     * Consistently trims the prose BPB cost by **`−0.0685`** across all 5 seeds (`1.109` vs `1.177`, `0/5/0`, `p_raw = 0.04591`, `p_holm = 0.13772`) and nudges `@16` up by `+1.46 pp` (`80.42%` vs `78.96%`), at `+50.3 KB` analytic rear-stage memory (`351.8 KB` vs `301.5 KB`).
2. **Honest tradeoff — decoupled `early_stage_kv` incurs a significant prose BPB penalty vs `e2e_k1`:**
   * Under `e2e_k1`, `early_stage_kv` achieves the **best prose BPB of all 10 cells** (`0.700 ± 0.070`, `−0.0523` vs `tmt0x7+swa` `0.752` and `−0.079` vs `rear_salience_kv` `0.779`) with `58.96 ± 21.82%` beyond-window recall (`+26.77 pp` vs `tmt0x7+swa`, `4/1/0`).
   * Under decoupled `local_ce_k4_1124_tau1`, `early_stage_kv` prose BPB rises to `1.177 ± 0.169` (**`+0.4776` vs `early_stage_kv::e2e_k1`**, 95% Paired CI `[+0.2099, +0.7453]`, `t_4 = +4.95`, `p_raw = 0.00774`, **`p_holm = 0.04646`**, `5/0/0`, **Holm-significant in Family B**), and `+0.3042` vs `rear_local_ce` (`0.873 ± 0.067`, `p_raw = 0.01359`, `p_holm = 0.06794`). `h0_fwd_k4_1124_tau1` reduces this gap to `1.109 ± 0.152` (`+0.4091` vs `e2e_k1`, `p_holm = 0.05424`). One untested hypothesis is that Stage 0's single `SalienceKVSWABlock` specializes for key-addressable local CE so that downstream `TMT0` stages receive a sparser, retrieval-dominated representation; no ablation here isolates this account.
3. **Honest negative/null — `1`-in-`8` `periodic_fb_k4_1124_tau1` (`12.5%` sync) does not rescue `rear_salience_kv`, and shows a directional, non-significant recall decrease for `early_stage_kv`:**
   * On `rear_salience_kv`, `periodic_fb_k4_1124_tau1` yields `27.71 ± 4.04%` beyond-window recall (`−0.62 pp` vs `rear_local_ce` `28.33%`, `p_holm = 0.95324`), still losing significantly to `rear_salience_kv::e2e_k1` at `@16` (`−7.71 pp`, `p_holm = 0.04592`, `0/5/0`) and `@80` (`−7.71 pp`, `p_holm = 0.04749`, `0/5/0`), while worsening prose BPB (`0.949` vs `0.873`, `5/0/0`), inflating worst-case memory to the full `452.2 KB` E2E ceiling (`+50.0%` vs `301.5 KB` decoupled step), and adding `9.4% / 10.9%` effective simulated sync bubble (`0.89x / 0.73x` speedup).
   * On `early_stage_kv`, `periodic_fb_k4_1124_tau1` shows a directional, statistically non-significant `−19.48 pp` per-metric difference in beyond-window recall vs pure decoupled `local_ce_k4_1124_tau1` (`63.02%` vs `82.50%`, `1/4/0`, `p_raw = 0.09906`, `p_holm = 0.29718`; harm from periodic feedback is **not** established) while only modestly improving prose BPB (`1.084` vs `1.177`, `−0.0938`).

## Parameter Parity

| Backbone | Block stack | `dim` | Params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `7 × tmt0 + swa` | 32 | 28,305 | +0.00% | 0.00 KB |
| `rear_salience_kv` | `6 × tmt0 + swa + salience_kv` | 30 | 28,616 | +1.10% | 2.19 KB |
| `early_stage_kv` | `salience_kv + 6 × tmt0 + swa` | 30 | 28,616 | +1.10% | 2.19 KB |

Parameter spread: **1.10%** (`<= 2.00%`), verified on both analytic estimator and instantiated `model` parameter counts.

## Held-Out Results (`HELDOUT_SEEDS = [33201, 33212, 33223, 33234, 33245]`, `n = 5`, `df = 4`, `wall = 359.5s`, `workers = 3`)

### Aggregate Performance, Analytic Stage Memory & Discrete-Event DAG Metrics

| Backbone | Regime | Sync Frac | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Decoupled / Peak Mem | Eff Sim Bubble (c=0/4) | Eff Sim Speedup (c=0/4) | Peak RSS | Train tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | 100.0% | 37.29 ± 7.16% | 35.42 ± 4.10% | 28.96 ± 8.15% | 32.19 ± 5.75% | 0.752 ± 0.089 | n/a | 482.4 KB | 0.0% / 0.0% | 1.00x / 1.00x | 169.9 MB | 3,787 ± 215 |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | 0.0% | 33.33 ± 3.45% | 29.38 ± 3.24% | 27.50 ± 3.73% | 28.44 ± 2.70% | 0.894 ± 0.079 | n/a | 321.6 KB | 0.0% / 0.0% | 1.00x / 1.01x | 163.6 MB | 2,253 ± 152 |
| `tmt0x7+swa` | `periodic_fb_k4_1124_tau1` | 12.5% | 30.83 ± 2.72% | 33.12 ± 5.48% | 25.62 ± 7.71% | 29.38 ± 5.76% | 0.974 ± 0.081 | n/a | 321.6 / 482.4 KB | 9.4% / 10.9% | 0.89x / 0.73x | 167.8 MB | 2,380 ± 104 |
| `rear_salience_kv` | `e2e_k1` | 100.0% | 40.62 ± 5.05% | 36.46 ± 4.54% | 35.42 ± 4.29% | 35.94 ± 4.36% | 0.779 ± 0.090 | 50.4% / 39.4% | 452.2 KB | 0.0% / 0.0% | 1.00x / 1.00x | 170.6 MB | 3,944 ± 77 |
| `rear_salience_kv` | `local_ce_k4_1124_tau1` | 0.0% | 33.75 ± 5.08% | 28.96 ± 4.50% | 27.71 ± 3.34% | 28.33 ± 3.62% | 0.873 ± 0.067 | 74.6% / 57.7% | 301.5 KB | 0.0% / 0.0% | 1.00x / 1.01x | 170.0 MB | 2,357 ± 16 |
| `rear_salience_kv` | `periodic_fb_k4_1124_tau1` | 12.5% | 32.92 ± 2.91% | 27.71 ± 8.16% | 27.71 ± 2.16% | 27.71 ± 4.04% | 0.949 ± 0.074 | 67.3% / 43.8% | 301.5 / 452.2 KB | 9.4% / 10.9% | 0.89x / 0.73x | 167.2 MB | 2,460 ± 24 |
| `early_stage_kv` | `e2e_k1` | 100.0% | 62.29 ± 23.19% | 60.83 ± 20.91% | 57.08 ± 22.78% | 58.96 ± 21.82% | **0.700 ± 0.070** | 82.1% / 60.0% | 452.2 KB | 0.0% / 0.0% | 1.00x / 1.00x | 183.1 MB | 3,995 ± 16 |
| `early_stage_kv` | `local_ce_k4_1124_tau1` | 0.0% | 78.96 ± 26.71% | **82.08 ± 24.15%** | **82.92 ± 23.58%** | **82.50 ± 23.86%** | 1.177 ± 0.169 | **100.0% / 100.0%** | **301.5 KB** | **0.0% / 0.0%** | **1.00x / 1.01x** | 183.1 MB | 2,368 ± 20 |
| `early_stage_kv` | `h0_fwd_k4_1124_tau1` | 0.0% | **80.42 ± 25.21%** | 81.88 ± 23.84% | **82.92 ± 23.63%** | 82.40 ± 23.69% | 1.109 ± 0.152 | **100.0% / 100.0%** | 351.8 KB | **0.0% / 0.0%** | **1.00x / 1.01x** | 183.2 MB | 2,362 ± 32 |
| `early_stage_kv` | `periodic_fb_k4_1124_tau1` | 12.5% | 63.33 ± 30.42% | 64.38 ± 30.44% | 61.67 ± 31.38% | 63.02 ± 30.82% | 1.084 ± 0.219 | 98.3% / 94.0% | 301.5 / 452.2 KB | 9.4% / 10.9% | 0.89x / 0.73x | 183.1 MB | 2,498 ± 28 |

### Per-Seed Breakdown for `early_stage_kv` (`HELDOUT_SEEDS`)

| Seed | `e2e_k1` Bey / BPB | `local_ce_k4` Bey / BPB | `h0_fwd_k4` Bey / BPB | `periodic_fb_k4` Bey / BPB | `rear_local_ce_k4` Bey / BPB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `33201` | 52.6% / 0.638 | 49.5% / 1.317 | 49.0% / 1.300 | 24.0% / 1.152 | 31.2% / 0.847 |
| `33212` | 52.6% / 0.817 | **100.0%** / 0.979 | **100.0%** / 0.943 | 88.0% / 0.874 | 31.8% / 0.869 |
| `33223` | 68.2% / 0.674 | **100.0%** / 1.251 | **100.0%** / 1.162 | 48.4% / 1.419 | 29.7% / 0.986 |
| `33234` | 90.1% / 0.662 | **98.4%** / 1.013 | **97.4%** / 0.964 | **100.0%** / 0.907 | 25.0% / 0.808 |
| `33245` | 31.2% / 0.708 | 64.6% / 1.328 | 65.6% / 1.176 | 54.7% / 1.068 | 24.0% / 0.856 |

### Family A — Decoupling Recovery on `K = 4 [1,1,2,4]` (`tau = 1`) (`m = 5` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=4) | p_raw | p_holm | W/L/T | Sig |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `early_local_ce - rear_local_ce` | +45.21 pp | [+13.77, +76.65] | +3.99 | 0.01623 | 0.06492 | 5/0/0 | no |
| `recall_span16` | `early_h0_fwd - rear_local_ce` | +46.67 pp | [+17.04, +76.29] | +4.37 | 0.01194 | 0.05969 | 5/0/0 | no |
| `recall_span16` | `early_h0_fwd - early_local_ce` | +1.46 pp | [-0.89, +3.81] | +1.72 | 0.15993 | 0.31987 | 3/1/1 | no |
| `recall_span16` | `rear_periodic_fb - rear_local_ce` | -0.83 pp | [-4.76, +3.09] | -0.59 | 0.58705 | 0.58705 | 2/2/1 | no |
| `recall_span16` | `early_periodic_fb - early_local_ce` | -15.62 pp | [-36.24, +4.99] | -2.10 | 0.10312 | 0.30937 | 1/4/0 | no |
| `recall_span48` | `early_local_ce - rear_local_ce` | **+53.12 pp** | [+21.11, +85.14] | +4.61 | 0.00997 | **0.04760** | 5/0/0 | **YES** |
| `recall_span48` | `early_h0_fwd - rear_local_ce` | **+52.92 pp** | [+21.45, +84.38] | +4.67 | 0.00952 | **0.04760** | 5/0/0 | **YES** |
| `recall_span48` | `early_h0_fwd - early_local_ce` | -0.21 pp | [-1.29, +0.87] | -0.53 | 0.62131 | 1.00000 | 1/2/2 | no |
| `recall_span48` | `rear_periodic_fb - rear_local_ce` | -1.25 pp | [-6.04, +3.54] | -0.72 | 0.50862 | 1.00000 | 1/3/1 | no |
| `recall_span48` | `early_periodic_fb - early_local_ce` | -17.71 pp | [-44.84, +9.42] | -1.81 | 0.14418 | 0.43253 | 1/4/0 | no |
| `recall_span80` | `early_local_ce - rear_local_ce` | **+55.21 pp** | [+27.60, +82.81] | +5.55 | 0.00515 | **0.02574** | 5/0/0 | **YES** |
| `recall_span80` | `early_h0_fwd - rear_local_ce` | **+55.21 pp** | [+27.33, +83.08] | +5.50 | 0.00533 | **0.02574** | 5/0/0 | **YES** |
| `recall_span80` | `early_h0_fwd - early_local_ce` | -0.00 pp | [-2.42, +2.42] | -0.00 | 1.00000 | 1.00000 | 1/2/2 | no |
| `recall_span80` | `rear_periodic_fb - rear_local_ce` | +0.00 pp | [-4.57, +4.57] | +0.00 | 1.00000 | 1.00000 | 1/3/1 | no |
| `recall_span80` | `early_periodic_fb - early_local_ce` | -21.25 pp | [-44.99, +2.49] | -2.49 | 0.06780 | 0.20341 | 1/4/0 | no |
| `recall_beyond` | `early_local_ce - rear_local_ce` | **+54.17 pp** | [+24.36, +83.97] | +5.05 | 0.00725 | **0.03571** | 5/0/0 | **YES** |
| `recall_beyond` | `early_h0_fwd - rear_local_ce` | **+54.06 pp** | [+24.44, +83.68] | +5.07 | 0.00714 | **0.03571** | 5/0/0 | **YES** |
| `recall_beyond` | `early_h0_fwd - early_local_ce` | -0.10 pp | [-1.06, +0.86] | -0.30 | 0.77805 | 0.95324 | 1/2/2 | no |
| `recall_beyond` | `rear_periodic_fb - rear_local_ce` | -0.62 pp | [-2.84, +1.59] | -0.78 | 0.47662 | 0.95324 | 2/3/0 | no |
| `recall_beyond` | `early_periodic_fb - early_local_ce` | -19.48 pp | [-44.75, +5.79] | -2.14 | 0.09906 | 0.29718 | 1/4/0 | no |
| `prose_bpb` | `early_local_ce - rear_local_ce` | +0.3042 | [+0.1036, +0.5049] | +4.21 | 0.01359 | 0.06794 | 5/0/0 | no |
| `prose_bpb` | `early_h0_fwd - rear_local_ce` | +0.2358 | [+0.0487, +0.4229] | +3.50 | 0.02491 | 0.09965 | 5/0/0 | no |
| `prose_bpb` | `early_h0_fwd - early_local_ce` | -0.0685 | [-0.1349, -0.0020] | -2.86 | 0.04591 | 0.13772 | 0/5/0 | no |
| `prose_bpb` | `rear_periodic_fb - rear_local_ce` | +0.0756 | [-0.0369, +0.1881] | +1.87 | 0.13551 | 0.27101 | 5/0/0 | no |
| `prose_bpb` | `early_periodic_fb - early_local_ce` | -0.0938 | [-0.2916, +0.1041] | -1.32 | 0.25872 | 0.27101 | 1/4/0 | no |

### Family B — Retention / Gap Relative to `e2e_k1` (`m = 6` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=4) | p_raw | p_holm | W/L/T | Sig |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `rear: local_ce_k4 - e2e_k1` | **-6.88 pp** | [-9.85, -3.90] | -6.41 | 0.00304 | **0.01825** | 0/5/0 | **YES** |
| `recall_span16` | `rear: periodic_fb_k4 - e2e_k1` | **-7.71 pp** | [-12.24, -3.17] | -4.72 | 0.00918 | **0.04592** | 0/5/0 | **YES** |
| `recall_span16` | `early: local_ce_k4 - e2e_k1` | +16.67 pp | [-10.01, +43.35] | +1.73 | 0.15786 | 0.38761 | 4/1/0 | no |
| `recall_span16` | `early: h0_fwd_k4 - e2e_k1` | +18.12 pp | [-8.26, +44.51] | +1.91 | 0.12920 | 0.38761 | 4/1/0 | no |
| `recall_span16` | `early: periodic_fb_k4 - e2e_k1` | +1.04 pp | [-27.69, +29.77] | +0.10 | 0.92467 | 0.92467 | 3/2/0 | no |
| `recall_span16` | `swa: periodic_fb_k4 - e2e_k1` | -6.46 pp | [-14.76, +1.84] | -2.16 | 0.09690 | 0.38761 | 1/4/0 | no |
| `recall_span48` | `rear: local_ce_k4 - e2e_k1` | -7.50 pp | [-18.02, +3.02] | -1.98 | 0.11897 | 0.48543 | 1/4/0 | no |
| `recall_span48` | `rear: periodic_fb_k4 - e2e_k1` | -8.75 pp | [-23.71, +6.21] | -1.62 | 0.17974 | 0.53922 | 1/4/0 | no |
| `recall_span48` | `early: local_ce_k4 - e2e_k1` | +21.25 pp | [-4.17, +46.67] | +2.32 | 0.08106 | 0.48543 | 4/1/0 | no |
| `recall_span48` | `early: h0_fwd_k4 - e2e_k1` | +21.04 pp | [-4.11, +46.19] | +2.32 | 0.08091 | 0.48543 | 4/1/0 | no |
| `recall_span48` | `early: periodic_fb_k4 - e2e_k1` | +3.54 pp | [-31.05, +38.13] | +0.28 | 0.79032 | 1.00000 | 3/2/0 | no |
| `recall_span48` | `swa: periodic_fb_k4 - e2e_k1` | -2.29 pp | [-12.03, +7.45] | -0.65 | 0.54921 | 1.00000 | 2/3/0 | no |
| `recall_span80` | `rear: local_ce_k4 - e2e_k1` | -7.71 pp | [-15.50, +0.08] | -2.75 | 0.05157 | 0.24313 | 0/4/1 | no |
| `recall_span80` | `rear: periodic_fb_k4 - e2e_k1` | **-7.71 pp** | [-12.06, -3.36] | -4.92 | 0.00792 | **0.04749** | 0/5/0 | **YES** |
| `recall_span80` | `early: local_ce_k4 - e2e_k1` | +25.83 pp | [+0.25, +51.42] | +2.80 | 0.04863 | 0.24313 | 4/1/0 | no |
| `recall_span80` | `early: h0_fwd_k4 - e2e_k1` | +25.83 pp | [-1.49, +53.15] | +2.63 | 0.05848 | 0.24313 | 4/1/0 | no |
| `recall_span80` | `early: periodic_fb_k4 - e2e_k1` | +4.58 pp | [-29.25, +38.42] | +0.38 | 0.72593 | 0.75197 | 3/2/0 | no |
| `recall_span80` | `swa: periodic_fb_k4 - e2e_k1` | -3.33 pp | [-12.63, +5.97] | -1.00 | 0.37599 | 0.75197 | 1/3/1 | no |
| `recall_beyond` | `rear: local_ce_k4 - e2e_k1` | -7.60 pp | [-16.69, +1.48] | -2.32 | 0.08076 | 0.37092 | 1/4/0 | no |
| `recall_beyond` | `rear: periodic_fb_k4 - e2e_k1` | -8.23 pp | [-17.78, +1.32] | -2.39 | 0.07503 | 0.37092 | 1/4/0 | no |
| `recall_beyond` | `early: local_ce_k4 - e2e_k1` | +23.54 pp | [-1.87, +48.95] | +2.57 | 0.06182 | 0.37092 | 4/1/0 | no |
| `recall_beyond` | `early: h0_fwd_k4 - e2e_k1` | +23.44 pp | [-2.59, +49.46] | +2.50 | 0.06674 | 0.37092 | 4/1/0 | no |
| `recall_beyond` | `early: periodic_fb_k4 - e2e_k1` | +4.06 pp | [-30.12, +38.24] | +0.33 | 0.75797 | 0.87584 | 3/2/0 | no |
| `recall_beyond` | `swa: periodic_fb_k4 - e2e_k1` | -2.81 pp | [-11.88, +6.26] | -0.86 | 0.43792 | 0.87584 | 2/3/0 | no |
| `prose_bpb` | `rear: local_ce_k4 - e2e_k1` | +0.0946 | [-0.0428, +0.2321] | +1.91 | 0.12852 | 0.12852 | 3/2/0 | no |
| `prose_bpb` | `rear: periodic_fb_k4 - e2e_k1` | +0.1702 | [+0.0416, +0.2988] | +3.68 | 0.02129 | 0.06966 | 4/1/0 | no |
| `prose_bpb` | `early: local_ce_k4 - e2e_k1` | **+0.4776** | [+0.2099, +0.7453] | +4.95 | 0.00774 | **0.04646** | 5/0/0 | **YES** |
| `prose_bpb` | `early: h0_fwd_k4 - e2e_k1` | +0.4091 | [+0.1565, +0.6617] | +4.50 | 0.01085 | 0.05424 | 5/0/0 | no |
| `prose_bpb` | `early: periodic_fb_k4 - e2e_k1` | +0.3838 | [+0.0585, +0.7092] | +3.28 | 0.03062 | 0.06966 | 5/0/0 | no |
| `prose_bpb` | `swa: periodic_fb_k4 - e2e_k1` | +0.2223 | [+0.0644, +0.3803] | +3.91 | 0.01741 | 0.06966 | 5/0/0 | no |

### Family C — `SalienceKVSWABlock` Placement Upgrade vs `tmt0x7+swa` Baseline (`m = 6` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=4) | p_raw | p_holm | W/L/T | Sig |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `e2e_k1: rear_kv - swa` | +3.33 pp | [-3.72, +10.38] | +1.31 | 0.25945 | 0.51890 | 4/1/0 | no |
| `recall_span16` | `e2e_k1: early_kv - swa` | +25.00 pp | [-10.22, +60.22] | +1.97 | 0.12006 | 0.36018 | 4/1/0 | no |
| `recall_span16` | `local_ce_k4: early_kv - swa` | +45.62 pp | [+11.42, +79.83] | +3.70 | 0.02076 | 0.10382 | 5/0/0 | no |
| `recall_span16` | `h0_fwd_k4 vs local_ce_k4: early_kv - swa` | +47.08 pp | [+14.73, +79.44] | +4.04 | 0.01560 | 0.09358 | 5/0/0 | no |
| `recall_span16` | `periodic_fb_k4: rear_kv - swa` | +2.08 pp | [-3.55, +7.72] | +1.03 | 0.36289 | 0.51890 | 4/1/0 | no |
| `recall_span16` | `periodic_fb_k4: early_kv - swa` | +32.50 pp | [-4.10, +69.10] | +2.47 | 0.06928 | 0.27712 | 4/1/0 | no |
| `recall_span48` | `e2e_k1: rear_kv - swa` | +1.04 pp | [-7.09, +9.17] | +0.36 | 0.73997 | 0.73997 | 3/2/0 | no |
| `recall_span48` | `e2e_k1: early_kv - swa` | +25.42 pp | [-4.87, +55.70] | +2.33 | 0.08025 | 0.24074 | 4/1/0 | no |
| `recall_span48` | `local_ce_k4: early_kv - swa` | +52.71 pp | [+19.00, +86.42] | +4.34 | 0.01224 | 0.07167 | 5/0/0 | no |
| `recall_span48` | `h0_fwd_k4 vs local_ce_k4: early_kv - swa` | +52.50 pp | [+19.16, +85.84] | +4.37 | 0.01194 | 0.07167 | 5/0/0 | no |
| `recall_span48` | `periodic_fb_k4: rear_kv - swa` | -5.42 pp | [-18.81, +7.97] | -1.12 | 0.32427 | 0.64854 | 2/3/0 | no |
| `recall_span48` | `periodic_fb_k4: early_kv - swa` | +31.25 pp | [-1.69, +64.19] | +2.63 | 0.05793 | 0.23172 | 4/1/0 | no |
| `recall_span80` | `e2e_k1: rear_kv - swa` | +6.46 pp | [-3.99, +16.90] | +1.72 | 0.16113 | 0.32226 | 4/1/0 | no |
| `recall_span80` | `e2e_k1: early_kv - swa` | +28.12 pp | [-8.26, +64.51] | +2.15 | 0.09843 | 0.29528 | 4/1/0 | no |
| `recall_span80` | `local_ce_k4: early_kv - swa` | **+55.42 pp** | [+25.05, +85.78] | +5.07 | 0.00715 | **0.04232** | 5/0/0 | **YES** |
| `recall_span80` | `h0_fwd_k4 vs local_ce_k4: early_kv - swa` | **+55.42 pp** | [+25.16, +85.67] | +5.09 | 0.00705 | **0.04232** | 5/0/0 | **YES** |
| `recall_span80` | `periodic_fb_k4: rear_kv - swa` | +2.08 pp | [-4.88, +9.05] | +0.83 | 0.45297 | 0.45297 | 3/2/0 | no |
| `recall_span80` | `periodic_fb_k4: early_kv - swa` | +36.04 pp | [-1.75, +73.83] | +2.65 | 0.05711 | 0.22845 | 5/0/0 | no |
| `recall_beyond` | `e2e_k1: rear_kv - swa` | +3.75 pp | [-4.55, +12.05] | +1.25 | 0.27796 | 0.55593 | 3/1/1 | no |
| `recall_beyond` | `e2e_k1: early_kv - swa` | +26.77 pp | [-6.36, +59.90] | +2.24 | 0.08825 | 0.26475 | 4/1/0 | no |
| `recall_beyond` | `local_ce_k4: early_kv - swa` | +54.06 pp | [+22.11, +86.02] | +4.70 | 0.00933 | 0.05473 | 5/0/0 | no |
| `recall_beyond` | `h0_fwd_k4 vs local_ce_k4: early_kv - swa` | +53.96 pp | [+22.27, +85.65] | +4.73 | 0.00912 | 0.05473 | 5/0/0 | no |
| `recall_beyond` | `periodic_fb_k4: rear_kv - swa` | -1.67 pp | [-10.07, +6.73] | -0.55 | 0.61102 | 0.61102 | 2/3/0 | no |
| `recall_beyond` | `periodic_fb_k4: early_kv - swa` | +33.65 pp | [-1.38, +68.67] | +2.67 | 0.05599 | 0.22395 | 5/0/0 | no |
| `prose_bpb` | `e2e_k1: rear_kv - swa` | +0.0264 | [-0.1543, +0.2071] | +0.41 | 0.70587 | 1.00000 | 4/1/0 | no |
| `prose_bpb` | `e2e_k1: early_kv - swa` | -0.0523 | [-0.2227, +0.1181] | -0.85 | 0.44203 | 1.00000 | 2/3/0 | no |
| `prose_bpb` | `local_ce_k4: early_kv - swa` | +0.2830 | [+0.0912, +0.4748] | +4.10 | 0.01490 | 0.08942 | 5/0/0 | no |
| `prose_bpb` | `h0_fwd_k4 vs local_ce_k4: early_kv - swa` | +0.2145 | [+0.0402, +0.3888] | +3.42 | 0.02687 | 0.13436 | 4/1/0 | no |
| `prose_bpb` | `periodic_fb_k4: rear_kv - swa` | -0.0257 | [-0.2091, +0.1577] | -0.39 | 0.71687 | 1.00000 | 2/3/0 | no |
| `prose_bpb` | `periodic_fb_k4: early_kv - swa` | +0.1092 | [-0.1721, +0.3905] | +1.08 | 0.34183 | 1.00000 | 4/1/0 | no |

## Mechanistic Analysis & Caveats

1. **Hypothesized account of Stage-0 `SalienceKVSWABlock` recall under decoupling (not established; `e2e_k1` comparison is non-significant, `p_holm = 0.37092`):**
   One hypothesis (untested; no ablation here isolates it) is that in Wave 30, placing `SalienceKVSWABlock` in Stage 3 (`layer 7`) isolated `encoder.embed` and Stages `0..2` behind stop-gradient boundaries, so upstream representations may not have organized key-addressable subspaces for the rear bank. Moving `SalienceKVSWABlock` to Stage 0 (`layer 0`) places `encoder.embed`, `SalienceKVSWABlock`, and Stage 0's `LocalCEHead` in a single unblocked 1-layer gradient path, where query-position CE gradients could reach the KV salience scorer and key/value projections without traversing 7 recurrent `TMT0` blocks. Observed outcomes at this placement, which do not by themselves establish that mechanism: bank hits of **`100.0% / 100.0%` across all 5 held-out seeds** and beyond-window recall of **`82.50%`** (`+54.17 pp` vs `rear_local_ce`, `p_holm = 0.03571`) with **exact `0.0` cross-stage gradients**, `301.5 KB` peak stage memory (`−33.3%` vs `e2e_k1`), and `0.0%` simulated sync bubble.
2. **Prose BPB tradeoff under decoupled `early_stage_kv`:**
   A possible (untested) explanation is that Stage 0's 1-layer `SalienceKVSWABlock` optimizes local CE for sparse retrieval so that its output `h_0` shifts away from smooth local byte modeling; the observed Stage 3 prose BPB is `1.177` (`+0.4776` vs `early_stage_kv::e2e_k1` `0.700`, `p_holm = 0.04646`). Stop-gradient Stage-0 residual forwarding (`h0_fwd_k4_1124_tau1`, `rear_residual`, `alpha = 0.5`) consistently reduces this penalty (`1.109`, `−0.0685`, `0/5/0` seeds) with an observed −0.10 pp beyond-window recall difference (`82.40%` vs `82.50%`, 95% Paired CI [-1.06, +0.86] pp, `p_holm = 0.95324`; non-significant, equivalence not established). Future work targeting *simultaneous* decoupled recall and `0.70` prose BPB should investigate pairing a `TMT0` block alongside `SalienceKVSWABlock` inside Stage 0 (e.g., `K = 4 [2,1,2,3]`) or tuning the multi-task context/prose loss weight on Stage 0.
3. **Hypotheses for `1`-in-`8` `periodic_fb_k4_1124_tau1` outcomes (not established):**
   On `rear_salience_kv`, `25` E2E steps interleaved with `175` decoupled `local_ce` steps may be overwritten by the `7×` more frequent stage-local updates (observed `27.71%` beyond-window recall), while still forcing full-stack sync-step memory (`452.2 KB`) and `9.4%/10.9%` effective sync bubble. On `early_stage_kv`, periodic E2E steps could disrupt Stage 0's local-CE retrieval basin (`63.02%` vs `82.50%`, non-significant, `p_holm = 0.29718`).
4. **Synthetic benchmark & analytic models:**
   Associative recall is 4-choice synthetic key-value retrieval (`4` pairs, `M = 16` slots) and prose BPB is templated prose. `stage_mem_peak_bytes` and `sim_*` are deterministic analytic models, not multi-GPU measurements; single-process CPU `train_tokens_per_sec` reflects `lagged_weight_recomputation`.

## Reproducibility

```bash
# WSL1 Ubuntu CPU environment
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONPATH=src

# Full test suite (pre-freeze and post-report: 734 passed, 0 failed, 0 skipped; 21 new Wave 31 tests)
/root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev-only Stage-0 forwarding sweep and 10-cell dev calibration (DEV_SEEDS = (11, 22, 33))
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py dev_sweep runs/dev_sweep_w31_h0_fwd.json --workers 3
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py dev runs/dev_w31_early_kv_pipeline.json --workers 3

# Single O_EXCL-locked held-out run (HELDOUT_SEEDS = (33201, 33212, 33223, 33234, 33245))
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py held_out runs/held_out_w31_early_kv_pipeline.json --workers 3

# Regenerate report tables and verify LF-normalized freeze digests
/root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py report runs/held_out_w31_early_kv_pipeline.json
/root/tmt-venv-cpu/bin/python scripts/run_w31_early_kv_pipeline.py digests
```

## Frozen Artifacts & LF-Normalized SHA-256 Digests

* **Freeze commit:** `f870fe932cf820ee2cff566034b867da25e2352c` (**`0` bytes** post-freeze diff on `src/`, `test/`, `scripts/`, and `docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md`; **`0` bytes** diff on all `35c8e37e` showcase files).
* **Pre-freeze `pytest -q -p no:cacheprovider`:** `734 passed in 341.05s (0:05:41)` (`0` failed, `0` skipped).
* **Post-report `pytest -q -p no:cacheprovider`:** `734 passed in 310.35s (0:05:10)` (`0` failed, `0` skipped).
* **Single-attempt held-out lock:** `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` (`pid = 9`, `seeds = [33201, 33212, 33223, 33234, 33245]`).

| File | SHA-256 (LF-normalized for tracked freeze files) |
| --- | --- |
| `src/tmt/runtime/w31_early_kv_pipeline.py` | `3052eef92f74a19f5583384d01c0becc96ee4f5702a3726aca0b444ba7d166d4` |
| `scripts/run_w31_early_kv_pipeline.py` | `19e661378039369bf2d0cf53d7679ad12688aeaa9e8a680b87b2c7eb5f6fc287` |
| `test/runtime/test_w31_early_kv_pipeline.py` | `3b24b5f8ba656a6e7982457c279609686b298fb631d49dd670621ef6887f25fe` |
| `docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` | `b6492858540961379d5e85bcab0810769eb50cf161e9ed663ff1daee51acd491` |
| `runs/held_out_w31_early_kv_pipeline.json` *(gitignored)* | `cb11c247208588be4681bf3d7d78518383acb0885669fd543fd2a667a025e4f0` |
| `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` *(gitignored)* | `69ed8e0ecaecdb68fd1cdf341984d8ba72c7e356efe527a7685f955c88efda91` |
| `runs/dev_w31_early_kv_pipeline.json` *(gitignored)* | `c7dbba4b48056df61c0027f11ed3b2526d82bf04c391c6e10536950dbc3bdb26` |
| `runs/dev_sweep_w31_h0_fwd.json` *(gitignored)* | `282dd47a9a424a355b91b140f9b38ed5d238b11ccc3f76a914c9d2e3c5732579` |

## Post-Audit Remediation Note (`VPS-AUDIT-CODEX-W31-D51-D52-EARLY-KV`: `0 Crit / 2 High / 3 Med / 3 Low`)

Everything above this heading is unchanged except the inline `M3` headline/verdict wording, which `Post-Audit Remediation Note 2` below rewrites in place. This note only adds disclosures and tightens the CLI. **No held-out number, table row, seed, hyperparameter, or analysis was re-run or altered.** `src/tmt/runtime/w31_early_kv_pipeline.py` and `docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` have a **`0` byte** diff against freeze `f870fe932cf820ee2cff566034b867da25e2352c`. The held-out run is not repeated: the single-attempt lock is spent.

**Integrity record (LF-normalized SHA-256):**

| File | SHA-256 |
| --- | --- |
| `docs/w31-d51-d52-early-stage-kv-pipeline.md` *(before this note, `4fc2db84`)* | `e065aa88718c28aed7679ad8ff66c251c689c10d833e0b0d3cffe2d99ea1d578` |
| `scripts/run_w31_early_kv_pipeline.py` *(updated)* | `42894c74b735922fab4da2a02fb3ef7cf91d0d7037a6034d6d7450b45689bcdb` |
| `test/runtime/test_w31_early_kv_pipeline.py` *(updated)* | `d2f61d73ae2898f5344ac3c3a59ece10b8aa11554fe80e6973420bd15c1a47d3` |

The `Frozen Artifacts` digests above for the script and test describe the freeze; the two rows here supersede them for the current tree. The `src/` and prereg digests there are still correct.

### H2 — Held-out lock override and non-atomic output (`scripts/run_w31_early_kv_pipeline.py`)

* **Before:** `held_out --lock <any path>` was accepted, so a caller could point at a fresh lock file and re-run the identical `HELDOUT_SEEDS` cohort, bypassing single-attempt exclusivity.
* **Now:** `held_out` pins the lock to the canonical `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` (resolved against the repo root, so it is independent of the working directory). Any `--lock` that does not resolve to that path exits with code `2` before the benchmark, the lock, or the output is touched.
* **Tests:** `test_cli_heldout_rejects_noncanonical_lock_override` covers absolute and relative custom paths, the exit code, and that no lock or output file is created and `run_benchmark` is never reached.

### L1 — Partial JSON on held-out output

`write_json_excl` in `src/` (unchanged, by constraint) opens the final path with `O_EXCL` and then streams JSON into it, so a crash mid-write could leave a partial file. The CLI no longer relies on it: it calls `run_benchmark(..., out_path = None)` and publishes via `write_json_atomic_excl`. That function writes a temp file in the same directory, `fsync`s it, and publishes with an atomic no-overwrite `os.link`, so the final path is either absent or complete, and an existing output is never overwritten. `test_cli_atomic_json_publish_leaves_no_partial_or_temp_file` covers success, refusal to overwrite, and a serialization failure leaving neither a final nor a temp file. **Scope:** this guard is script-level only. Calling `tmt.runtime.w31_early_kv_pipeline.run_benchmark(mode = 'held_out', out_path = ...)` directly still uses the non-staged `src/` writer, and the lock itself is still only `O_EXCL` (a deleted lock file re-opens the attempt).

### H1 — Dev calibration cross-platform drift

* **Host R (WSL1 `Ubuntu`, this remediation):** `dev` and `dev_sweep` on `DEV_SEEDS = (11, 22, 33)`, written to `/var/tmp/` (nothing under `runs/` and nothing tracked). **All 10 rows of the dev calibration table and all 5 rows of the Stage-0 forwarding sweep reproduce the preregistered tables exactly** (compared on every column except process-dependent `Peak RSS` and `train tok/s`). `early_stage_kv::local_ce_k4_1124_tau1` = `63.02%` and `periodic_fb_k4_1124_tau1` = `60.76%` beyond-window, so the frozen `rear_residual`, `alpha = 0.5` choice is reproduced (`64.93%`). On the same host the preregistered numbers are self-deterministic.
* **VPS Linux x86_64, MLX `0.32.5` (audit observation, not re-run here):** the same dev procedure gave `68.75%` (`local_ce`) and `69.27%` (`periodic_fb`). That reverses the Host R ordering of those two cells, by about `+5.7 pp` and `+8.5 pp`. Host R and VPS therefore disagree on the dev numbers even though each is internally reproducible. `rear_residual`, `alpha = 0.5` still ranked `#1` on both platforms.
* **Interpretation:** dev calibration is platform-sensitive. With three seeds and per-seed beyond-window recall ranging from about `25%` to `98%`, small floating-point differences can move a seed between basins. The dev-set ordering of `local_ce` vs `periodic_fb` is not portable. The held-out run was executed on Host R only (`wall = 359.5 s`) and has not been cross-platform replicated; its numbers should be read as Host R MLX results.

### M1 — Mixed-schedule bubble definition

The `9.4% / 10.9%` effective bubble (`0.89x / 0.73x`) for `periodic_fb_k4_1124_tau1` weights the decoupled critical-path ratio and the flush idle ratio separately. Applying the inherited critical-path definition to the mixed schedule gives **`11.1% / 27.3%`** (`c = 0 / 4`). Treat `9.4% / 10.9%` as a weighted-mix figure, and `11.1% / 27.3%` as the number comparable to earlier waves. The qualitative conclusion (periodic feedback adds bubble and is slower than pure decoupling) is unchanged and, under this definition, stronger.

### M2 — Memory aggregation

* `452.2 / 482.4 KB` (`sync_step_mem_peak_bytes`, `rear_salience_kv` / `tmt0x7+swa`) is the **mean over seeds of per-seed analytic ceilings**, not a single measured allocation. The seed maximum is `455.6 / 486.0 KB`, and the sync-step maximum is `443.0 / 472.5 KB`.
* `Peak RSS` (`ru_maxrss`) is a process-lifetime high-water mark. Reused `spawn` pool workers carry the peak of earlier cells into later ones, so per-cell `Peak RSS` values are upper bounds and are not independent across cells. The `163.6–183.2 MB` range is therefore not a per-cell footprint comparison.

### M3 — Strength of conclusions and multiplicity sensitivity

* **Tested contrast:** `early_stage_kv::local_ce` vs `rear_salience_kv::local_ce` beyond-window, `+54.17 pp`, `p_holm = 0.03571`. This is the supported result: one pre-registered Holm-significant contrast at `n = 5` seeds, with very large inter-seed variance (`82.50 ± 23.86%`).
* **Not established:** `early_local` vs `early_e2e` (`p_holm = 0.37092`) and `periodic` vs `local` (`p_holm = 0.29718`) are not significant. So "exceeds `e2e_k1`" and "periodic feedback hurts `early_stage_kv`" are directional observations, not tested findings. The Stage-0 gradient-path account, the "Stage-0 placement is the primary mechanism" claim from the `h0_fwd` ablation, and the equivalence of `h0_fwd` and `local_ce` (`p_holm = 0.95324` is absence of evidence, not equivalence) remain **hypotheses**. No ablation here isolates the mechanism.
* **Multiplicity sensitivity:** significance depends on how the metrics are corrected. With Holm applied **per metric** within each family (`m = 5 / 6 / 6`), `12` contrasts are significant. With Holm applied **pooled across the five metrics** (`m = 25 / 30 / 30`), **`0`** are significant. The per-metric correction is the pre-registered one and every headline above uses it, but the `+54.17 pp` effect does not survive the stricter pooled correction.
* **Reading:** the evidence supports "large, seed-heterogeneous recall improvement for Stage-0 KV placement over the rear placement at `n = 5`", not a decisive or mechanistic claim. The inline verdict wording that originally said "Decisive", "shatters" and "proving" was rewritten in place by Note 2 below.

### L2 — Parameter parity scope

The `1.10%` spread is the backbone parameter spread. Including the training-only `LocalCEHead` parameters, the totals are `52,697` and `53,940` across the compared local-CE configurations, a **`2.36%`** spread. Those heads are discarded at inference, but they are trained, so training-compute parity is looser than the `<= 2.00%` target stated for the backbone.

### L3 — Seed-freshness check cutoff

The preregistered freshness check (`git log --all --oneline -G '...'` over `33201/33212/33223/33234/33245`) was made against history up to the historical cutoff `f870fe93~1`, so it excludes the freeze commit and everything after it, including this remediation. Seeds are only known fresh as of that cutoff.

### Verification

* Held-out table rows, seeds, and analysis: **`0`** altered. `git diff f870fe93 -- src/tmt/runtime/w31_early_kv_pipeline.py docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` is **`0` bytes**.
* Dev reproduction on Host R: 10/10 calibration rows and 5/5 sweep rows identical to the prereg tables. Outputs are in `/var/tmp/w31-hostR/` (not tracked).
* No tracked `runs/` files and no `.local` author emails (checked at commit time). The commit was made by `Mehdi-Badawi`'s noreply address.
* Pytest results are in the commit message and the PR/hand-off report.

## Post-Audit Remediation Note 2 (`VPS-REAUDIT-CODEX-W31-D51-D52-EARLY-KV` `ba93aa7e`: `1 Med / 1 Low` closed)

* **M3 (inline wording):** the re-audit judged `M3` open because the executive-summary headline, finding 1 heading and the `h0_fwd` bullet still said "Decisive", "shatters" and "proving". Those sentences were edited **in place** (headline, finding 1 heading, the `h0_fwd` ablation sentence, and the causal "because" on the `e2e_k1` comparison). They now state the supported claim: a large, seed-heterogeneous `+54.17 pp` (`82.50 ± 23.86%`) beyond-window gain for Stage-0 KV over rear KV at `n = 5` under preregistered per-metric Holm (`p_holm = 0.03571`, `0` contrasts under pooled Holm). Superiority over `e2e_k1` (`p_holm = 0.37092`), harm from `periodic_fb` (`p_holm = 0.29718`) and the gradient-path mechanism are unestablished. Wave 32 (`f01d8a2`, fresh seeds `33401..33478`) observed `43.62%`, consistent with bimodal cohort sensitivity. **Every held-out numeric table row is byte-identical; no experiment was re-run.**
* **L1 (cyclic `--lock`):** `resolve_heldout_lock` now wraps `Path.resolve()` in `try/except (RuntimeError, OSError)` and raises a `ValidationError`, so a cyclic `--lock` symlink prints an error to stderr and exits with code `2` before the benchmark, lock or output is touched. Covered by `test_cli_heldout_cyclic_lock_symlink_exits_2`.
* **Hash boundary (LF-normalized SHA-256):** this document before Note 2 and before the inline M3 edits (`c8bf55bc`): `fb4f33df3db0d0e6d0718d0de69483bc3822d4c80924221c3bacd6c440f89f2f`. This document through the final newline of Note 1 and the inline edits, **excluding** the single blank separator line that precedes the `## Post-Audit Remediation Note 2` heading (the literal prefix with its trailing `\n\n` cut back to one `\n`): `c8a7b068e5b6bbbdf3de4b7dc46222fd76544145537d4f1b1d250b1a4c0a0b62`. The literal prefix **including** that blank line (everything above the `## Post-Audit Remediation Note 2` heading) hashes to `e474354f577e09ad7fd48f72cd9e25e7322239f23c05a6e33423d01b27a91079`. The `Integrity record` rows in Note 1 and the `Frozen Artifacts` digests for the script and test are superseded by the current tree. `src/tmt/runtime/w31_early_kv_pipeline.py` and the prereg file remain a `0` byte diff vs `f870fe93`.

## Post-Audit Remediation Note 3 (`VPS-REAUDIT2-CODEX-W31-D51-D52-EARLY-KV` `e607c6f6`: `1 Med / 1 Low` closed, docs-only)

* **M3 (remaining prose):** Finding 3 and the Mechanistic discussion were rewritten in place. Finding 3 no longer says periodic feedback "degrades" `early_stage_kv` recall: it now reports a directional, statistically non-significant `-19.48 pp` per-metric difference (`p_holm = 0.29718`) and states that harm from periodic feedback is not established. The Mechanistic discussion no longer says Stage-0 KV "beats `e2e_k1`" (`p_holm = 0.37092`, non-significant) or "solves" the Wave 30 collapse, and the gradient-path, prose-BPB and periodic-feedback accounts are now explicitly framed as untested hypotheses, consistent with Note 1 and the Verdict. A scan of the whole document for `beats`, `degrades`, `proves`, `proving`, `shatters`, `decisive`, `clearly outperforms` and similar causal or superiority verbs found no remaining inconsistent sentence outside the quoted audit-history lines in Notes 1 to 3. **Every held-out numeric table row (`|` line) is byte-identical (`0` changed table lines); no experiment was re-run.**
* **L1 (hash boundary):** Note 2's `c8a7b068...` hash excludes the blank separator line before its heading; `e474354f...` is the literal prefix including it. Both were reproduced from the `c834d60c` blob with Python (`hashlib.sha256` over the LF-normalized text, cut at the offset of `## Post-Audit Remediation Note 2`, with and without the one preceding `\n`). Note 2's boundary sentence was reworded to state this cut.
* **Hash boundary (LF-normalized SHA-256):** this document in full at `c834d60c`: `efecd85634fa20e0d3e29837fc85dea5c4dd0cc379b0d9f3ef1a7dc1a95b013a`. The literal byte prefix immediately before the `## Post-Audit Remediation Note 3` heading, including the blank separator line before it and including the Note 2 reword above: `891072b9165e45cf422d82bcff9e18e4f6517002b8b60d1b3bc723a3ca6b4539`. Reproduce with `sha256(text[:text.index("## Post-Audit Remediation Note 3")].encode())` on LF-normalized text. `src/`, `test/`, `scripts/` and the prereg file are a `0` byte diff vs `c834d60c` (and the runtime and prereg files vs `f870fe93`).

## Post-Audit Remediation Note 4 (docs-only numeric typo fix)

* **Numeric typo (Finding 3 and Note 3):** the beyond-window recall difference for `early_periodic_fb - early_local_ce` was written with a stale magnitude in Finding 3 (Unicode minus) and in Note 3's M3 bullet (ASCII hyphen). Both now read `-19.48 pp` (`63.02% - 82.50%`), matching the frozen table row `| recall_beyond | early_periodic_fb - early_local_ce | -19.48 pp | [-44.75, +5.79] | -2.14 | 0.09906 | 0.29718 | 1/4/0 | no |`. The sign character in each location was kept. Notes 1 to 3 are otherwise unaltered. A scan of the whole document finds no remaining occurrence of the stale figure. **Every held-out numeric table row (`|` line) is byte-identical (`0` changed table lines); no experiment was re-run.**
* **Hash boundary (LF-normalized SHA-256):** this document in full at `9d1d7c1e63dd20efd8c63a4d57f2fa25c6498735`: `392e54951511041c4a060ec22563104a7e49d105956005b833f17c24833eeed2`. The literal prefix immediately before the `## Post-Audit Remediation Note 4` heading (including the blank separator line before it and the two typo fixes above): `f912fca057d99b3c080839d56ad7475350fa9a6a0f0505e3bc4178a0d0770ed6`. Reproduce with `hashlib.sha256(text[:text.index("## Post-Audit Remediation Note 4")].encode()).hexdigest()` on LF-normalized text (`text` read as UTF-8 with the CR-LF line endings replaced by LF). This host has no Python interpreter, so the digests were computed with the byte-equivalent Node `crypto.createHash('sha256')` over the same UTF-8 slice. `src/`, `test/`, `scripts/` and the prereg file are a `0` byte diff vs `9d1d7c1e`.

## Post-Audit Remediation Note 5 (docs-only final M3 phrase fix)

* **Final M3 phrase (`VPS-REAUDIT3-CODEX-W31-D51-D52-EARLY-KV` `f71292d5`):** in **Mechanistic Analysis & Caveats** the `h0_fwd_k4_1124_tau1` sentence no longer says "without hurting recall (82.40%)". It now reports an observed −0.10 pp beyond-window recall difference (`82.40%` vs `82.50%`, 95% Paired CI [-1.06, +0.86] pp, `p_holm = 0.95324`; non-significant, equivalence not established). A scan of the document outside the quoted audit-history summaries in Notes 1 to 4 for `without hurting`, `preserves`, `no degradation`, `matches`, `beats`, `degrades`, `solves`, `proves`, `proving`, `shatters`, `decisive` and `clearly outperforms` found no other occurrence. Notes 1 to 4 are unaltered. **Every Markdown table `|` line is byte-identical (`130/130`); no experiment was rerun and no held-out data was touched.**
* **Hash boundary (LF-normalized SHA-256):** this document in full at `dc9e455aa99042730ce56d33127d2618b3e82e70`: `1dec0eb7fd941adc0e9a6e3475c198f7dd82b0df4d413e388e3118a1af260017`. The literal prefix immediately before the `## Post-Audit Remediation Note 5` heading (including the blank separator line before it and the phrase fix above): `070cc0fcd402a9ffd5b3e1ced9eaf56f2f99ffa8007ecf3a83ece46391a0325e`. Reproduce with `hashlib.sha256(text[:text.index("## Post-Audit Remediation Note 5")].encode()).hexdigest()` on LF-normalized text (`text` read as UTF-8 with CR-LF line endings replaced by LF). This host has no Python interpreter, so the digests were computed with the byte-equivalent Node `crypto.createHash('sha256')` over the same UTF-8 slice. `src/`, `test/`, `scripts/` and the prereg file are a `0` byte diff vs `dc9e455a` (and the runtime and prereg files vs `f870fe93`).

## Post-Audit Remediation Note 6 (docs-only executive-summary line 24 M3 fix)

* **Line 24 M3 (`VPS-REAUDIT4-CODEX-W31-D51-D52-EARLY-KV` `8ef7bbe0`):** Note 5's scan missed the capitalized `Matches` and the "primary recovery mechanism" clause on Executive Summary line 24. That bullet now reports an observed −0.10 pp beyond-window recall difference vs `local_ce_k4_1124_tau1` (95% Paired CI `[-1.06, +0.86] pp`, `p_holm = 0.95324`; non-significant, equivalence not established) and states that whether Stage-0 placement itself accounts for the recall gain remains an untested hypothesis. A **case-insensitive** scan of lines 1 to 222 (everything before Note 1) for `without hurting`, `preserves`, `no degradation`, `matches`, `beats`, `degrades`, `solves`, `proves`, `proving`, `shatters`, `decisive`, `clearly outperforms` and `primary recovery mechanism` now finds `0` occurrences as whole words or phrases. The only raw substring hit is `proving` inside the unrelated word "improving" on line 31 ("only modestly improving prose BPB"), which is not a claim and was left unchanged. Notes 1 to 5 are unaltered. **Every Markdown table `|` line is byte-identical (`130/130`); no experiment was rerun and no held-out data was touched.**
* **Hash boundary (LF-normalized SHA-256):** this document in full at `449c47fb89f2af032f9c44875767a80af0cfbebd`: `043ba2e0b7d85041124a7f81402bc409e3983dd121eaa115fd5dc82e2935c705`. The literal prefix immediately before the `## Post-Audit Remediation Note 6` heading (including the blank separator line before it and the line 24 fix above): `001fe53eaae20d03fc58cac6d66a3c2af58f7a09e84e5ebc9da3d96e4758450e`. Reproduce with `hashlib.sha256(text[:text.index("## Post-Audit Remediation Note 6")].encode()).hexdigest()` on LF-normalized text (`text` read as UTF-8 with CR-LF line endings replaced by LF). This host has no Python interpreter, so the digests were computed with the byte-equivalent Node `crypto.createHash('sha256')` over the same UTF-8 slice. `src/`, `test/`, `scripts/` and the prereg file are a `0` byte diff vs `449c47fb` (and the runtime and prereg files vs `f870fe93`).
