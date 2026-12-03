# Wave 30 Partner (`D#51 × D#52`): Rear `SalienceKVSWABlock` and Stop-Gradient Boundary Alignment in Decoupled Async Pipelines

Request `R-W30-NEON-D51-D52-HYBRID-SWA-PIPELINE-RECALL`. Built cleanly on `origin/mehdi/research-showcase` @ `35c8e37e` without modifying any frozen Wave 26/27/28/29 files. Protocol: dev calibration & alignment sweep on `DEV_SEEDS = (11, 22, 33)` → pre-registration (`docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md`) committed inside the freeze (`bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085`) → one `O_EXCL`-locked held-out run on fresh seeds `(28401, 28412, 28423, 28434, 28445)` behind `runs/held_out_w30_d51_d52_salience_kv_pipeline.lock` (`wall = 952.8 s`, `workers = 3`, `nice -n 10`).

> **Metric scope.** `stage_mem_bytes` / `stage_mem_peak_bytes` (`stage_mem_kind = 'analytic_full_inventory'`) are deterministic analytic `(B, T, D)` fp32 activation-tensor inventories (`(1 + P_s + aux + stale_ring) × B × T × D × 4` bytes; vocab-wide logits `(B, T, V)` excluded consistently). `kv_bank_mem_bytes` is deterministic per-sequence fp32 KV bank state (`2.19 KB` for `M = 16`, `inner = 16`). Neither is a runtime allocation. Measured process memory is `Peak RSS` (`ru_maxrss`), reported separately (`94.3–180.3 MB` across all 60 held-out runs). Throughput (`train_tokens_per_sec`, `eval_tokens_per_sec`) is single-process sequential CPU execution. Pipeline bubble elimination (`sim_*`) is a deterministic discrete-event DAG schedule model, never a multi-GPU measurement. All statistical tables report exact `df = 4` paired Student-*t* tests with Holm–Bonferroni `p_holm` (`alpha = 0.05`) and standard **`95% Paired CI`** (no non-simultaneous adjusted intervals).

## Executive Summary

**Research question:** Does placing `SalienceKVSWABlock` (`W = 24, M = 16`) in the heavy rear stage of decoupled `tau = 1` async pipelines (`K = 4 [1,1,2,4]` and `K = 2 [3,5]`), with exact stop-gradient cross-stage boundaries and optional lightweight stop-gradient boundary hidden feature alignment (`norm_mse`, `next_stage`, `w = 0.10`, exact `0.0` cross-stage backward pass), recover decoupled pipeline associative recall (`@16`, `@48`, `@80`) while preserving `tau = 1` simulated bubble elimination and compact rear-stage memory?

**Held-out verdict (`n = 5`, `df = 4`, chance = `25.0%`): No for decoupled pipelines — decisive yes for end-to-end (`e2e_k1`), honest negative/null under stop-gradient pipeline decoupling.**

1. **End-to-end (`e2e_k1`) rear `SalienceKVSWABlock` delivers a decisive, Holm-significant beyond-window recall gain with a near-zero prose BPB point estimate (`−0.0003` BPB, 95% CI `[−0.2119, +0.2114]`, with substantial uncertainty regarding equivalence) (`1.10%` parameter spread):**
   * **Beyond-window recall (`@48/@80`):** **`38.96 ± 4.22%`** vs `24.69 ± 1.20%` (`+14.27 pp`, 95% Paired CI `[+9.29, +19.25]`, `t_4 = +7.96`, `p_raw = 0.00135`, **`p_holm = 0.00676`**, **`5/0/0`** wins).
   * **Recall `@80`:** **`41.25 ± 6.28%`** vs `23.54 ± 2.51%` (`+17.71 pp`, 95% Paired CI `[+10.17, +25.25]`, `t_4 = +6.52`, `p_raw = 0.00286`, **`p_holm = 0.01429`**, **`5/0/0`**).
   * **Recall `@48`:** **`36.67 ± 3.99%`** vs `25.83 ± 3.99%` (`+10.83 pp`, 95% Paired CI `[+4.59, +17.08]`, `t_4 = +4.82`, `p_raw = 0.00854`, **`p_holm = 0.04269`**, **`5/0/0`**).
   * **Recall `@16`:** `38.33 ± 5.18%` vs `28.96 ± 5.12%` (`+9.38 pp`, 95% Paired CI `[+2.17, +16.58]`, `t_4 = +3.61`, `p_raw = 0.02247`, `p_holm = 0.08987`, `5/0/0` — consistent across all 5 seeds, misses `m = 5` Holm).
   * **Prose BPB:** `0.719 ± 0.079` vs `0.719 ± 0.130` (`−0.0003`, `p_holm = 1.00000`; near-zero point estimate, 95% CI `[−0.2119, +0.2114]`, so equivalence is not established).
   * **Holm scope (post-audit `M1`):** The reported `p_holm` values (`+14.27 pp` beyond-window `0.00676`, `@80` `0.01429`, `@48` `0.04269`, and the `13` Family A hits) come from the frozen code's *per-metric* Holm adjustment. A more conservative pooled-metric family sensitivity (pooling metrics within each of the four named families) leaves the headline beyond-window gain significant at `p ≈ 0.0338`, renders `@48` and `@80` nonsignificant, and drops Family A from `13` to `0` of `50`. The preregistration left the metric splits implicit; no reported number was changed.
2. **Honest negative — decoupled `tau = 1` training erases the `SalienceKVSWABlock` recall advantage across both `K = 2 [3,5]` and `K = 4 [1,1,2,4]`:**
   * Every decoupled regime on `tmt0x6+swa_rear_salience_kv` collapses back to near-chance (`25.00–29.06%` beyond-window, `25.42–30.00%` `@16`), dropping **`−9.90 pp` to `−13.96 pp`** beyond-window relative to `e2e_k1` (`0/5/0` losses in all `6/6` decoupled cells; **`4/6` Holm-significant** on `recall_beyond`, `p_holm ≤ 0.04193`, and **`5/6` Holm-significant** on `recall_span80`, `−13.33` to `−16.88 pp`, `p_holm ≤ 0.04208`).
   * At matched decoupled regimes (Family B), `tmt0x6+swa_rear_salience_kv − tmt0x7+swa` is **null / slightly negative (`0/4` significant on any recall metric):** `−0.52 pp` (`local_ce_k2`), `−3.02 pp` (`local_ce_k4`, `p_raw = 0.03528`, `p_holm = 0.14113`), `−1.67 pp` (`align_k2`), and `−1.98 pp` (`align_k4`) on `recall_beyond`.
3. **Mechanistic diagnostic — write-availability vs retrieval decoupling:**
   * On `local_ce_k4_1124_tau1`, rear `SalienceKVSWABlock` still achieves **`69.8%` mean bank hit at `@48`** and **`46.0%` at `@80`** (reaching `95–100%` at `@48` on seeds `28412` and `28423`), yet beyond-window recall sits at **`25.00 ± 1.77%`** (exact 4-choice chance).
   * Hypothesis (not isolated by this design): this would separate *write selection* from *content-addressed retrieval*: the rear stage can still learn high salience scores for value tokens from its own local CE loss, but exact stop-gradient cross-stage boundaries block rear retrieval gradients from shaping the upstream `TMT0` trunk (`stages 0..2`) to produce key-value-discriminative hidden codes that the rear KV bank can address at query time.
4. **Honest null on stop-gradient boundary hidden feature alignment (`norm_mse`, `next_stage`, `w = 0.10`):**
   * Across all `8` objective contrasts in Family C (`align − local_ce`, `local_ce − diffusion`, `align − diffusion`), **`0/40` metric-contrasts are Holm-significant** (`p_holm ≥ 0.23277`).
   * On `tmt0x6+swa_rear_salience_kv`, `align_k4_1124_tau1 − local_ce_k4_1124_tau1` yields a small non-significant `+2.60 pp` beyond-window point estimate (`95% Paired CI [−0.53, +5.74]`, `p_raw = 0.08236`, `p_holm = 0.57655`, `4/0/1`), while `align_k2 − local_ce_k2` is `+0.00 pp` (`p_holm = 1.00000`). Lightweight stop-gradient feature alignment preserves exact `0.0` cross-stage gradients and `302.6 KB` peak stage memory (`−33.3%` vs `e2e_k1`), but cannot substitute for cross-stage credit assignment on associative recall.
5. **Memory, simulated `tau = 1` bubble elimination, and prose BPB:**
   * All decoupled `tau = 1` regimes eliminate **`100%` of simulated cross-stage synchronization bubbles** (`0.0%` sync bubble at `c = 0` and `c = 4`; simulated speedup `1.47×` at `K = 2` and `1.50×` at `K = 4` for `align`/`diffusion` at `c = 4`, vs `1.00–1.01×` for `local_ce`). **Scope (post-audit `M2`):** the trainer recomputes current-batch activations using older lagged weights (`src/tmt/runtime/w30_salience_kv_pipeline.py:604`), whereas the discrete-event DAG simulator (`src/tmt/runtime/d51_heavy_rear_k4_eager.py:259`) models earlier-step activation dependencies without that recomputation. The `0.0%` synchronization bubble and `1.47×` / `1.50×` simulated speedups at `c = 4` therefore describe that idealized simulated DAG, not the trainer's recomputation schedule.
   * Analytic full-inventory peak stage memory drops from `453.9 KB` (`e2e_k1`) to **`302.6 KB`** (`−33.3%`) under `local_ce_k4` and `align_k4` (`+2.19 KB` KV bank state), beating `diffusion_k4` (`403.5 KB`) by `−25.0%`.
   * On prose BPB, `K = 2 [3,5]` (`0.766–0.819`) remains statistically indistinguishable from `e2e_k1` (`0.719`, `p_holm ≥ 0.763`), whereas `K = 4 [1,1,2,4]` pays `+0.152` (`local_ce`, **`p_holm = 0.01990`**, `5/0/0`) to `+0.266` (`diffusion`, `p_raw = 0.00652`, `p_holm = 0.05872`, `5/0/0`) on `tmt0x6+swa_rear_salience_kv`. `local_ce_k4` and `align_k4` maintain lower prose BPB point estimates than `diffusion_k4` (`0.871` / `0.884` vs `0.985`, `4/5` seeds each, n.s. after Holm).

## Held-Out Results (`n = 5`, `df = 4`)

Generated verbatim by `scripts/run_w30_salience_kv_pipeline.py report runs/held_out_w30_salience_kv_pipeline.json`.

Seeds: `[28401, 28412, 28423, 28434, 28445]` (`n = 5`, `df = 4`), wall `952.8s`, workers `3`.

### Parameter Parity

| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa | 32 | 28,305 | +0.00% | 0.00 KB |
| `tmt0x6+swa_rear_salience_kv` | tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa + salience_kv | 30 | 28,616 | +1.10% | 2.19 KB |

Parameter spread: **1.10%** (`<= 2.00%`).

### Aggregate Performance, Stage Memory & Simulated Pipeline Metrics

| Backbone | Regime | Partition | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Peak Stage Mem | Sim Bubble (c=0/4) | Sim Speedup (c=0/4) | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | 28.96 ± 5.12% | 25.83 ± 3.99% | 23.54 ± 2.51% | 24.69 ± 1.20% | 0.719 ± 0.130 | n/a | 484.2 KB | 0.0% / 0.0% | 1.00x / 1.00x | 1,925 ± 284 |
| `tmt0x7+swa` | `local_ce_k2_35_tau1` | `[3,5]` | 30.63 ± 5.87% | 29.79 ± 2.16% | 25.42 ± 1.40% | 27.60 ± 1.47% | 0.766 ± 0.065 | n/a | 376.6 KB | 0.0% / 0.0% | 1.00x / 1.00x | 1,373 ± 188 |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 33.96 ± 3.65% | 26.88 ± 2.80% | 29.17 ± 2.21% | 28.02 ± 0.44% | 0.835 ± 0.092 | n/a | 322.8 KB | 0.0% / 0.0% | 1.00x / 1.01x | 1,140 ± 156 |
| `tmt0x7+swa` | `align_k2_35_tau1` | `[3,5]` | 30.63 ± 3.09% | 28.12 ± 5.85% | 29.38 ± 4.56% | 28.75 ± 4.82% | 0.819 ± 0.095 | n/a | 376.6 KB | 0.0% / 0.0% | 1.00x / 1.47x | 1,141 ± 103 |
| `tmt0x7+swa` | `align_k4_1124_tau1` | `[1,1,2,4]` | 32.29 ± 4.10% | 28.33 ± 2.38% | 30.83 ± 4.97% | 29.58 ± 2.37% | 0.847 ± 0.080 | n/a | 322.8 KB | 0.0% / 0.0% | 1.00x / 1.50x | 1,003 ± 94 |
| `tmt0x6+swa_rear_salience_kv` | `e2e_k1` | `[8]` | 38.33 ± 5.18% | 36.67 ± 3.99% | 41.25 ± 6.28% | 38.96 ± 4.22% | 0.719 ± 0.079 | 76.5% / 69.2% | 453.9 KB | 0.0% / 0.0% | 1.00x / 1.00x | 1,905 ± 193 |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k2_35_tau1` | `[3,5]` | 30.00 ± 5.38% | 27.92 ± 3.07% | 26.25 ± 2.98% | 27.08 ± 2.27% | 0.767 ± 0.097 | 32.5% / 15.0% | 353.1 KB | 0.0% / 0.0% | 1.00x / 1.00x | 1,374 ± 144 |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 28.12 ± 3.29% | 25.00 ± 7.22% | 25.00 ± 4.83% | 25.00 ± 1.77% | 0.871 ± 0.074 | 69.8% / 46.0% | 302.6 KB | 0.0% / 0.0% | 1.00x / 1.01x | 1,201 ± 110 |
| `tmt0x6+swa_rear_salience_kv` | `align_k2_35_tau1` | `[3,5]` | 29.79 ± 4.52% | 27.29 ± 5.23% | 26.88 ± 2.98% | 27.08 ± 3.29% | 0.770 ± 0.054 | 48.1% / 36.7% | 353.1 KB | 0.0% / 0.0% | 1.00x / 1.47x | 1,209 ± 119 |
| `tmt0x6+swa_rear_salience_kv` | `align_k4_1124_tau1` | `[1,1,2,4]` | 29.58 ± 3.26% | 27.29 ± 3.41% | 27.92 ± 4.13% | 27.60 ± 3.19% | 0.884 ± 0.091 | 43.3% / 26.3% | 302.6 KB | 0.0% / 0.0% | 1.00x / 1.50x | 1,093 ± 134 |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k2_35_tau1` | `[3,5]` | 25.42 ± 4.64% | 27.08 ± 3.53% | 24.38 ± 2.28% | 25.73 ± 1.45% | 0.821 ± 0.087 | 47.9% / 20.8% | 403.5 KB | 0.0% / 0.0% | 1.00x / 1.47x | 1,154 ± 99 |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k4_1124_tau1` | `[1,1,2,4]` | 27.29 ± 4.50% | 27.92 ± 5.02% | 30.21 ± 2.33% | 29.06 ± 2.13% | 0.985 ± 0.074 | 49.0% / 18.1% | 403.5 KB | 0.0% / 0.0% | 1.00x / 1.50x | 955 ± 89 |

### Runtime & Per-Stage Memory Diagnostics

Across all 60 held-out runs, measured process `Peak RSS` (`ru_maxrss`) stayed between **`94.3 MB` and `180.3 MB`**. Stale boundary drift MSE (`tau = 1`) was `0.00186–0.00258` at `K = 2 [3,5]` and `0.00125–0.00150` at `K = 4 [1,1,2,4]` (`0.0` for `e2e_k1`). Batched eval throughput was `5,246–5,662 tok/s` (`tmt0x7+swa`) and `6,022–6,558 tok/s` (`tmt0x6+swa_rear_salience_kv`, slightly faster due to `dim = 30` vs `32`). Per-stage analytic full-inventory memory (seed `28401` sequence length):

| Backbone | Regime | Per-Stage Analytic Inventory (`KB`) | Rear-Stage Peak (`KB`) | KV Bank State (`KB`) |
| --- | --- | --- | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | `[481.5]` | 481.5 | 0.00 |
| `tmt0x7+swa` | `local_ce_k2_35_tau1` / `align_k2_35_tau1` | `[267.5, 374.5]` / `[321.0, 374.5]` | 374.5 | 0.00 |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` / `align_k4_1124_tau1` | `[160.5, 214.0, 267.5, 321.0]` / `[214.0, 267.5, 321.0, 321.0]` | 321.0 | 0.00 |
| `tmt0x6+swa_rear_salience_kv` | `e2e_k1` | `[451.4]` | 451.4 | 2.19 |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k2_35_tau1` / `align_k2_35_tau1` | `[250.8, 351.1]` / `[300.9, 351.1]` | 351.1 | 2.19 |
| `tmt0x6+swa_rear_salience_kv` | `local_ce_k4_1124_tau1` / `align_k4_1124_tau1` | `[150.5, 200.6, 250.8, 300.9]` / `[200.6, 250.8, 300.9, 300.9]` | 300.9 | 2.19 |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k2_35_tau1` | `[401.2, 351.1]` | 351.1 (front peak 401.2) | 2.19 |
| `tmt0x6+swa_rear_salience_kv` | `diffusion_k4_1124_tau1` | `[300.9, 351.1, 401.2, 300.9]` | 300.9 (stage 2 peak 401.2) | 2.19 |

### Family A — Decoupled Regimes vs `e2e_k1` Baseline (Within Backbone)

| Metric | Contrast | Mean Diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | Sig | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `tmt0x7+swa: local_ce_k2_35_tau1 - e2e_k1` | +1.67 pp | [-9.81, +13.15] | +0.40 | 0.70754 | 1.00000 | No | 3/2/0 |
| `recall_span16` | `tmt0x7+swa: local_ce_k4_1124_tau1 - e2e_k1` | +5.00 pp | [-2.34, +12.34] | +1.89 | 0.13153 | 0.52611 | No | 4/1/0 |
| `recall_span16` | `tmt0x7+swa: align_k2_35_tau1 - e2e_k1` | +1.67 pp | [-8.08, +11.41] | +0.47 | 0.65975 | 1.00000 | No | 3/1/1 |
| `recall_span16` | `tmt0x7+swa: align_k4_1124_tau1 - e2e_k1` | +3.33 pp | [-7.27, +13.94] | +0.87 | 0.43200 | 1.00000 | No | 4/1/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - e2e_k1` | -8.33 pp | [-14.33, -2.34] | -3.86 | 0.01818 | 0.12725 | No | 0/5/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - e2e_k1` | -10.21 pp | [-18.76, -1.66] | -3.31 | 0.02952 | 0.15424 | No | 1/4/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - e2e_k1` | -8.54 pp | [-12.13, -4.95] | -6.61 | 0.00272 | 0.02447 | **Yes** | 0/5/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - e2e_k1` | -8.75 pp | [-13.97, -3.53] | -4.65 | 0.00964 | 0.07716 | No | 0/5/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: diffusion_k2_35_tau1 - e2e_k1` | -12.92 pp | [-17.72, -8.11] | -7.46 | 0.00172 | 0.01722 | **Yes** | 0/5/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - e2e_k1` | -11.04 pp | [-19.89, -2.19] | -3.46 | 0.02571 | 0.15424 | No | 0/5/0 |
| `recall_span48` | `tmt0x7+swa: local_ce_k2_35_tau1 - e2e_k1` | +3.96 pp | [-2.40, +10.32] | +1.73 | 0.15919 | 0.63676 | No | 3/0/2 |
| `recall_span48` | `tmt0x7+swa: local_ce_k4_1124_tau1 - e2e_k1` | +1.04 pp | [-5.02, +7.11] | +0.48 | 0.65843 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `tmt0x7+swa: align_k2_35_tau1 - e2e_k1` | +2.29 pp | [-7.36, +11.94] | +0.66 | 0.54582 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `tmt0x7+swa: align_k4_1124_tau1 - e2e_k1` | +2.50 pp | [-3.11, +8.11] | +1.24 | 0.28351 | 0.85053 | No | 3/2/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - e2e_k1` | -8.75 pp | [-13.47, -4.03] | -5.15 | 0.00674 | 0.06068 | No | 0/5/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - e2e_k1` | -11.67 pp | [-24.15, +0.82] | -2.59 | 0.06042 | 0.30210 | No | 1/4/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - e2e_k1` | -9.38 pp | [-17.50, -1.25] | -3.20 | 0.03284 | 0.22985 | No | 0/4/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - e2e_k1` | -9.38 pp | [-18.38, -0.37] | -2.89 | 0.04458 | 0.26745 | No | 0/5/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: diffusion_k2_35_tau1 - e2e_k1` | -9.58 pp | [-16.01, -3.16] | -4.14 | 0.01438 | 0.11508 | No | 0/5/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - e2e_k1` | -8.75 pp | [-13.29, -4.21] | -5.36 | 0.00586 | 0.05863 | No | 0/5/0 |
| `recall_span80` | `tmt0x7+swa: local_ce_k2_35_tau1 - e2e_k1` | +1.88 pp | [+0.19, +3.56] | +3.09 | 0.03668 | 0.11005 | No | 4/0/1 |
| `recall_span80` | `tmt0x7+swa: local_ce_k4_1124_tau1 - e2e_k1` | +5.63 pp | [+1.58, +9.67] | +3.86 | 0.01819 | 0.07277 | No | 5/0/0 |
| `recall_span80` | `tmt0x7+swa: align_k2_35_tau1 - e2e_k1` | +5.83 pp | [-0.41, +12.08] | +2.59 | 0.06042 | 0.11221 | No | 4/0/1 |
| `recall_span80` | `tmt0x7+swa: align_k4_1124_tau1 - e2e_k1` | +7.29 pp | [-0.31, +14.89] | +2.66 | 0.05611 | 0.11221 | No | 5/0/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - e2e_k1` | -15.00 pp | [-22.00, -8.00] | -5.95 | 0.00401 | 0.03606 | **Yes** | 0/5/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - e2e_k1` | -16.25 pp | [-23.54, -8.96] | -6.19 | 0.00347 | 0.03471 | **Yes** | 0/5/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - e2e_k1` | -14.37 pp | [-22.21, -6.54] | -5.09 | 0.00701 | 0.04208 | **Yes** | 0/5/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - e2e_k1` | -13.33 pp | [-19.89, -6.78] | -5.65 | 0.00485 | 0.03877 | **Yes** | 0/5/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: diffusion_k2_35_tau1 - e2e_k1` | -16.88 pp | [-25.33, -8.42] | -5.54 | 0.00518 | 0.03877 | **Yes** | 0/5/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - e2e_k1` | -11.04 pp | [-18.16, -3.92] | -4.31 | 0.01259 | 0.06293 | No | 0/5/0 |
| `recall_beyond` | `tmt0x7+swa: local_ce_k2_35_tau1 - e2e_k1` | +2.92 pp | [+0.19, +5.65] | +2.97 | 0.04123 | 0.08245 | No | 5/0/0 |
| `recall_beyond` | `tmt0x7+swa: local_ce_k4_1124_tau1 - e2e_k1` | +3.33 pp | [+1.92, +4.75] | +6.53 | 0.00284 | 0.02838 | **Yes** | 5/0/0 |
| `recall_beyond` | `tmt0x7+swa: align_k2_35_tau1 - e2e_k1` | +4.06 pp | [-2.92, +11.05] | +1.61 | 0.18171 | 0.18171 | No | 3/2/0 |
| `recall_beyond` | `tmt0x7+swa: align_k4_1124_tau1 - e2e_k1` | +4.90 pp | [+1.46, +8.34] | +3.95 | 0.01680 | 0.05730 | No | 5/0/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - e2e_k1` | -11.88 pp | [-17.56, -6.19] | -5.80 | 0.00439 | 0.03510 | **Yes** | 0/5/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - e2e_k1` | -13.96 pp | [-21.24, -6.68] | -5.32 | 0.00599 | 0.04193 | **Yes** | 0/5/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - e2e_k1` | -11.88 pp | [-19.32, -4.43] | -4.43 | 0.01146 | 0.05730 | No | 0/5/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - e2e_k1` | -11.35 pp | [-18.94, -3.77] | -4.15 | 0.01421 | 0.05730 | No | 0/5/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: diffusion_k2_35_tau1 - e2e_k1` | -13.23 pp | [-20.14, -6.32] | -5.31 | 0.00604 | 0.04193 | **Yes** | 0/5/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - e2e_k1` | -9.90 pp | [-14.19, -5.61] | -6.40 | 0.00305 | 0.02838 | **Yes** | 0/5/0 |
| `prose_bpb` | `tmt0x7+swa: local_ce_k2_35_tau1 - e2e_k1` | +0.0469 | [-0.0841, +0.1780] | +0.99 | 0.37631 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `tmt0x7+swa: local_ce_k4_1124_tau1 - e2e_k1` | +0.1157 | [-0.1000, +0.3315] | +1.49 | 0.21059 | 0.84235 | No | 3/2/0 |
| `prose_bpb` | `tmt0x7+swa: align_k2_35_tau1 - e2e_k1` | +0.0999 | [-0.0532, +0.2530] | +1.81 | 0.14431 | 0.76268 | No | 4/1/0 |
| `prose_bpb` | `tmt0x7+swa: align_k4_1124_tau1 - e2e_k1` | +0.1274 | [-0.0515, +0.3062] | +1.98 | 0.11913 | 0.76268 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - e2e_k1` | +0.0480 | [-0.1207, +0.2167] | +0.79 | 0.47367 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - e2e_k1` | +0.1520 | [+0.0932, +0.2108] | +7.18 | 0.00199 | 0.01990 | **Yes** | 5/0/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - e2e_k1` | +0.0507 | [-0.0905, +0.1920] | +1.00 | 0.37498 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - e2e_k1` | +0.1644 | [+0.0688, +0.2600] | +4.78 | 0.00880 | 0.07043 | No | 5/0/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: diffusion_k2_35_tau1 - e2e_k1` | +0.1022 | [-0.0358, +0.2403] | +2.06 | 0.10895 | 0.76268 | No | 5/0/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - e2e_k1` | +0.2662 | [+0.1240, +0.4084] | +5.20 | 0.00652 | 0.05872 | No | 5/0/0 |

### Family B — Rear `SalienceKVSWABlock` Upgrade (`tmt0x6+swa_rear_salience_kv - tmt0x7+swa`)

| Metric | Contrast | Mean Diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | Sig | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `e2e_k1: salience_kv - swa` | +9.38 pp | [+2.17, +16.58] | +3.61 | 0.02247 | 0.08987 | No | 5/0/0 |
| `recall_span16` | `local_ce_k2_35_tau1: salience_kv - swa` | -0.62 pp | [-7.13, +5.88] | -0.27 | 0.80286 | 1.00000 | No | 1/4/0 |
| `recall_span16` | `local_ce_k4_1124_tau1: salience_kv - swa` | -5.83 pp | [-9.78, -1.89] | -4.11 | 0.01478 | 0.07389 | No | 0/5/0 |
| `recall_span16` | `align_k2_35_tau1: salience_kv - swa` | -0.83 pp | [-8.62, +6.95] | -0.30 | 0.78103 | 1.00000 | No | 3/1/1 |
| `recall_span16` | `align_k4_1124_tau1: salience_kv - swa` | -2.71 pp | [-7.68, +2.27] | -1.51 | 0.20526 | 0.61578 | No | 1/3/1 |
| `recall_span48` | `e2e_k1: salience_kv - swa` | +10.83 pp | [+4.59, +17.08] | +4.82 | 0.00854 | 0.04269 | **Yes** | 5/0/0 |
| `recall_span48` | `local_ce_k2_35_tau1: salience_kv - swa` | -1.88 pp | [-6.11, +2.36] | -1.23 | 0.28594 | 1.00000 | No | 1/3/1 |
| `recall_span48` | `local_ce_k4_1124_tau1: salience_kv - swa` | -1.87 pp | [-11.17, +7.42] | -0.56 | 0.60550 | 1.00000 | No | 2/3/0 |
| `recall_span48` | `align_k2_35_tau1: salience_kv - swa` | -0.83 pp | [-6.43, +4.76] | -0.41 | 0.70033 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `align_k4_1124_tau1: salience_kv - swa` | -1.04 pp | [-8.13, +6.04] | -0.41 | 0.70400 | 1.00000 | No | 2/3/0 |
| `recall_span80` | `e2e_k1: salience_kv - swa` | +17.71 pp | [+10.17, +25.25] | +6.52 | 0.00286 | 0.01429 | **Yes** | 5/0/0 |
| `recall_span80` | `local_ce_k2_35_tau1: salience_kv - swa` | +0.83 pp | [-2.76, +4.42] | +0.64 | 0.55426 | 0.74028 | No | 2/2/1 |
| `recall_span80` | `local_ce_k4_1124_tau1: salience_kv - swa` | -4.17 pp | [-9.01, +0.67] | -2.39 | 0.07513 | 0.23460 | No | 1/4/0 |
| `recall_span80` | `align_k2_35_tau1: salience_kv - swa` | -2.50 pp | [-9.38, +4.38] | -1.01 | 0.37014 | 0.74028 | No | 1/3/1 |
| `recall_span80` | `align_k4_1124_tau1: salience_kv - swa` | -2.92 pp | [-6.00, +0.17] | -2.62 | 0.05865 | 0.23460 | No | 0/4/1 |
| `recall_beyond` | `e2e_k1: salience_kv - swa` | +14.27 pp | [+9.29, +19.25] | +7.96 | 0.00135 | 0.00676 | **Yes** | 5/0/0 |
| `recall_beyond` | `local_ce_k2_35_tau1: salience_kv - swa` | -0.52 pp | [-4.03, +2.99] | -0.41 | 0.70167 | 0.95076 | No | 1/3/1 |
| `recall_beyond` | `local_ce_k4_1124_tau1: salience_kv - swa` | -3.02 pp | [-5.70, -0.34] | -3.13 | 0.03528 | 0.14113 | No | 1/4/0 |
| `recall_beyond` | `align_k2_35_tau1: salience_kv - swa` | -1.67 pp | [-7.55, +4.21] | -0.79 | 0.47538 | 0.95076 | No | 2/3/0 |
| `recall_beyond` | `align_k4_1124_tau1: salience_kv - swa` | -1.98 pp | [-6.33, +2.37] | -1.26 | 0.27492 | 0.82475 | No | 1/4/0 |
| `prose_bpb` | `e2e_k1: salience_kv - swa` | -0.0003 | [-0.2119, +0.2114] | -0.00 | 0.99731 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `local_ce_k2_35_tau1: salience_kv - swa` | +0.0008 | [-0.0640, +0.0656] | +0.03 | 0.97437 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `local_ce_k4_1124_tau1: salience_kv - swa` | +0.0360 | [-0.0761, +0.1481] | +0.89 | 0.42309 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `align_k2_35_tau1: salience_kv - swa` | -0.0494 | [-0.1550, +0.0561] | -1.30 | 0.26333 | 1.00000 | No | 1/4/0 |
| `prose_bpb` | `align_k4_1124_tau1: salience_kv - swa` | +0.0368 | [-0.0968, +0.1704] | +0.76 | 0.48732 | 1.00000 | No | 4/1/0 |

### Family C — Decoupled Objectives (`align`, `local_ce`, `diffusion`) at Matched Partition

| Metric | Contrast | Mean Diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | Sig | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `tmt0x7+swa: align_k2_35_tau1 - local_ce_k2_35_tau1` | +0.00 pp | [-7.97, +7.97] | +0.00 | 1.00000 | 1.00000 | No | 2/2/1 |
| `recall_span16` | `tmt0x7+swa: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | -1.67 pp | [-9.46, +6.13] | -0.59 | 0.58459 | 1.00000 | No | 2/3/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - local_ce_k2_35_tau1` | -0.21 pp | [-3.01, +2.60] | -0.21 | 0.84664 | 1.00000 | No | 1/2/2 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +1.46 pp | [-3.17, +6.09] | +0.88 | 0.43097 | 1.00000 | No | 3/2/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - diffusion_k2_35_tau1` | +4.58 pp | [-2.05, +11.22] | +1.92 | 0.12749 | 0.89245 | No | 3/1/1 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - diffusion_k4_1124_tau1` | +0.83 pp | [-7.86, +9.53] | +0.27 | 0.80333 | 1.00000 | No | 4/1/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - diffusion_k2_35_tau1` | +4.37 pp | [-0.67, +9.42] | +2.41 | 0.07365 | 0.58916 | No | 4/1/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - diffusion_k4_1124_tau1` | +2.29 pp | [-4.70, +9.28] | +0.91 | 0.41413 | 1.00000 | No | 4/1/0 |
| `recall_span48` | `tmt0x7+swa: align_k2_35_tau1 - local_ce_k2_35_tau1` | -1.67 pp | [-8.42, +5.09] | -0.68 | 0.53113 | 1.00000 | No | 1/3/1 |
| `recall_span48` | `tmt0x7+swa: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +1.46 pp | [-1.52, +4.44] | +1.36 | 0.24549 | 1.00000 | No | 3/1/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - local_ce_k2_35_tau1` | -0.62 pp | [-6.00, +4.75] | -0.32 | 0.76318 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +2.29 pp | [-4.64, +9.22] | +0.92 | 0.41044 | 1.00000 | No | 3/2/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - diffusion_k2_35_tau1` | +0.83 pp | [-3.95, +5.62] | +0.48 | 0.65415 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - diffusion_k4_1124_tau1` | -2.92 pp | [-13.56, +7.73] | -0.76 | 0.48908 | 1.00000 | No | 1/3/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - diffusion_k2_35_tau1` | +0.21 pp | [-6.66, +7.08] | +0.08 | 0.93693 | 1.00000 | No | 2/2/1 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - diffusion_k4_1124_tau1` | -0.62 pp | [-10.02, +8.77] | -0.18 | 0.86250 | 1.00000 | No | 3/1/1 |
| `recall_span80` | `tmt0x7+swa: align_k2_35_tau1 - local_ce_k2_35_tau1` | +3.96 pp | [-2.47, +10.39] | +1.71 | 0.16250 | 0.97499 | No | 4/1/0 |
| `recall_span80` | `tmt0x7+swa: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +1.67 pp | [-4.16, +7.49] | +0.79 | 0.47161 | 1.00000 | No | 3/2/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - local_ce_k2_35_tau1` | +0.62 pp | [-3.32, +4.57] | +0.44 | 0.68271 | 1.00000 | No | 3/2/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +2.92 pp | [-4.70, +10.54] | +1.06 | 0.34775 | 1.00000 | No | 4/1/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - diffusion_k2_35_tau1` | +1.88 pp | [-2.45, +6.20] | +1.20 | 0.29542 | 1.00000 | No | 3/2/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - diffusion_k4_1124_tau1` | -5.21 pp | [-11.48, +1.06] | -2.31 | 0.08236 | 0.57655 | No | 1/4/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - diffusion_k2_35_tau1` | +2.50 pp | [-1.85, +6.85] | +1.60 | 0.18562 | 0.97499 | No | 3/1/1 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - diffusion_k4_1124_tau1` | -2.29 pp | [-4.78, +0.20] | -2.56 | 0.06281 | 0.50246 | No | 1/4/0 |
| `recall_beyond` | `tmt0x7+swa: align_k2_35_tau1 - local_ce_k2_35_tau1` | +1.15 pp | [-5.31, +7.60] | +0.49 | 0.64806 | 1.00000 | No | 3/2/0 |
| `recall_beyond` | `tmt0x7+swa: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +1.56 pp | [-1.29, +4.42] | +1.52 | 0.20336 | 1.00000 | No | 4/1/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - local_ce_k2_35_tau1` | +0.00 pp | [-4.34, +4.34] | +0.00 | 1.00000 | 1.00000 | No | 3/2/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +2.60 pp | [-0.53, +5.74] | +2.31 | 0.08236 | 0.57655 | No | 4/0/1 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - diffusion_k2_35_tau1` | +1.35 pp | [-2.26, +4.97] | +1.04 | 0.35741 | 1.00000 | No | 3/2/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - diffusion_k4_1124_tau1` | -4.06 pp | [-8.03, -0.09] | -2.84 | 0.04684 | 0.37472 | No | 1/4/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - diffusion_k2_35_tau1` | +1.35 pp | [-3.16, +5.87] | +0.83 | 0.45207 | 1.00000 | No | 4/1/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - diffusion_k4_1124_tau1` | -1.46 pp | [-6.41, +3.50] | -0.82 | 0.45970 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `tmt0x7+swa: align_k2_35_tau1 - local_ce_k2_35_tau1` | +0.0530 | [+0.0088, +0.0971] | +3.33 | 0.02910 | 0.23277 | No | 4/1/0 |
| `prose_bpb` | `tmt0x7+swa: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +0.0116 | [-0.0464, +0.0697] | +0.56 | 0.60727 | 1.00000 | No | 4/1/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - local_ce_k2_35_tau1` | +0.0027 | [-0.0823, +0.0877] | +0.09 | 0.93288 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - local_ce_k4_1124_tau1` | +0.0124 | [-0.0445, +0.0693] | +0.61 | 0.57680 | 1.00000 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: local_ce_k2_35_tau1 - diffusion_k2_35_tau1` | -0.0542 | [-0.2415, +0.1331] | -0.80 | 0.46667 | 1.00000 | No | 1/4/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - diffusion_k4_1124_tau1` | -0.1142 | [-0.2720, +0.0435] | -2.01 | 0.11475 | 0.80324 | No | 1/4/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k2_35_tau1 - diffusion_k2_35_tau1` | -0.0515 | [-0.1934, +0.0905] | -1.01 | 0.37106 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - diffusion_k4_1124_tau1` | -0.1018 | [-0.2957, +0.0922] | -1.46 | 0.21881 | 1.00000 | No | 1/4/0 |

### Family D — Partition Scaling (`K=4 [1,1,2,4] - K=2 [3,5]`)

| Metric | Contrast | Mean Diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | Sig | W/L/T |
| --- | --- | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `tmt0x7+swa: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | +3.33 pp | [-4.97, +11.64] | +1.11 | 0.32741 | 1.00000 | No | 4/1/0 |
| `recall_span16` | `tmt0x7+swa: align_k4_1124_tau1 - align_k2_35_tau1` | +1.67 pp | [-4.09, +7.42] | +0.80 | 0.46645 | 1.00000 | No | 3/2/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | -1.88 pp | [-9.87, +6.12] | -0.65 | 0.55043 | 1.00000 | No | 2/3/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - diffusion_k2_35_tau1` | +1.87 pp | [-3.57, +7.32] | +0.96 | 0.39290 | 1.00000 | No | 3/2/0 |
| `recall_span16` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - align_k2_35_tau1` | -0.21 pp | [-3.43, +3.01] | -0.18 | 0.86619 | 1.00000 | No | 1/3/1 |
| `recall_span48` | `tmt0x7+swa: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | -2.92 pp | [-4.60, -1.23] | -4.80 | 0.00864 | 0.04318 | **Yes** | 0/5/0 |
| `recall_span48` | `tmt0x7+swa: align_k4_1124_tau1 - align_k2_35_tau1` | +0.21 pp | [-9.49, +9.90] | +0.06 | 0.95529 | 1.00000 | No | 2/3/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | -2.92 pp | [-13.36, +7.53] | -0.78 | 0.48140 | 1.00000 | No | 2/3/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - diffusion_k2_35_tau1` | +0.83 pp | [-5.72, +7.39] | +0.35 | 0.74200 | 1.00000 | No | 3/2/0 |
| `recall_span48` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - align_k2_35_tau1` | +0.00 pp | [-7.81, +7.81] | +0.00 | 1.00000 | 1.00000 | No | 2/3/0 |
| `recall_span80` | `tmt0x7+swa: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | +3.75 pp | [+0.26, +7.24] | +2.98 | 0.04076 | 0.16306 | No | 4/0/1 |
| `recall_span80` | `tmt0x7+swa: align_k4_1124_tau1 - align_k2_35_tau1` | +1.46 pp | [-8.25, +11.16] | +0.42 | 0.69794 | 1.00000 | No | 3/2/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | -1.25 pp | [-3.74, +1.24] | -1.39 | 0.23550 | 0.70649 | No | 1/4/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - diffusion_k2_35_tau1` | +5.83 pp | [+3.67, +8.00] | +7.48 | 0.00171 | 0.00853 | **Yes** | 5/0/0 |
| `recall_span80` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - align_k2_35_tau1` | +1.04 pp | [-6.33, +8.42] | +0.39 | 0.71489 | 1.00000 | No | 1/3/1 |
| `recall_beyond` | `tmt0x7+swa: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | +0.42 pp | [-1.06, +1.89] | +0.78 | 0.47662 | 1.00000 | No | 3/2/0 |
| `recall_beyond` | `tmt0x7+swa: align_k4_1124_tau1 - align_k2_35_tau1` | +0.83 pp | [-7.29, +8.96] | +0.28 | 0.78993 | 1.00000 | No | 3/2/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | -2.08 pp | [-6.17, +2.01] | -1.41 | 0.23020 | 0.92080 | No | 2/3/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - diffusion_k2_35_tau1` | +3.33 pp | [-0.34, +7.01] | +2.52 | 0.06549 | 0.32746 | No | 4/1/0 |
| `recall_beyond` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - align_k2_35_tau1` | +0.52 pp | [-6.75, +7.79] | +0.20 | 0.85211 | 1.00000 | No | 2/3/0 |
| `prose_bpb` | `tmt0x7+swa: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | +0.0688 | [-0.0291, +0.1667] | +1.95 | 0.12280 | 0.29573 | No | 3/2/0 |
| `prose_bpb` | `tmt0x7+swa: align_k4_1124_tau1 - align_k2_35_tau1` | +0.0275 | [-0.0655, +0.1204] | +0.82 | 0.45787 | 0.45787 | No | 3/2/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: local_ce_k4_1124_tau1 - local_ce_k2_35_tau1` | +0.1040 | [-0.0306, +0.2386] | +2.14 | 0.09858 | 0.29573 | No | 4/1/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: diffusion_k4_1124_tau1 - diffusion_k2_35_tau1` | +0.1640 | [+0.0100, +0.3180] | +2.96 | 0.04168 | 0.20841 | No | 5/0/0 |
| `prose_bpb` | `tmt0x6+swa_rear_salience_kv: align_k4_1124_tau1 - align_k2_35_tau1` | +0.1137 | [-0.0060, +0.2333] | +2.64 | 0.05770 | 0.23082 | No | 5/0/0 |

## Pre-Registration Scorecard

| Pre-Registered Family | Outcome |
| --- | --- |
| **Family A** (`decoupled − e2e_k1` within backbone) | **Decoupling severely degrades `tmt0x6+swa_rear_salience_kv` recall** (`−9.90` to `−13.96 pp` beyond-window, `4/6` Holm-sig; `−13.33` to `−16.88 pp` at `@80`, `5/6` Holm-sig; `0/5/0` losses across all 6 cells). On `tmt0x7+swa`, `e2e_k1` itself sat at chance (`24.69%` beyond), so `local_ce_k4` was `+3.33 pp` higher (`p_holm = 0.02838`). `K = 4` `local_ce` adds `+0.152` BPB (`p_holm = 0.01990`) on `salience_kv`; `K = 2` BPB cost is n.s. (`+0.048`, `p_holm = 1.000`). |
| **Family B** (`salience_kv − swa` at matched regime) | **Splits cleanly between `e2e_k1` (strong win) and decoupled `tau = 1` (null / negative).** Under `e2e_k1`: **`+14.27 pp` beyond-window** (`p_holm = 0.00676`, `5/0/0`), **`+17.71 pp` `@80`** (`p_holm = 0.01429`, `5/0/0`), **`+10.83 pp` `@48`** (`p_holm = 0.04269`, `5/0/0`), `−0.0003` BPB. Under decoupled `K = 2`/`K = 4` (`local_ce` and `align`): **`0/4` significant** (`−0.52` to `−3.02 pp` beyond-window). |
| **Family C** (Objective contrasts at matched partition) | **Null (`0/40` Holm-significant).** Stop-gradient boundary alignment (`norm_mse`, `next_stage`, `w = 0.10`) did not significantly improve recall over `local_ce` (`+0.00 pp` at `K = 2`, `+2.60 pp` at `K = 4`, `p_holm ≥ 0.577`). `local_ce` and `align` retained lower prose BPB point estimates than `diffusion` (`−0.052` to `−0.114`, `4/5` seeds, n.s. after Holm) at `25%` lower peak stage memory. |
| **Family D** (`K = 4 [1,1,2,4] − K = 2 [3,5]` scaling) | **Memory–BPB tradeoff with mostly flat recall.** `K = 4` cuts peak stage memory from `353.1 KB` to `302.6 KB` (`−14.3%`) at `+0.069` to `+0.164` prose BPB (`5/0/0` higher on `salience_kv` `align`/`diffusion`, n.s. after Holm). Recall differences are largely null (`2/20` significant: `tmt0x7+swa` `local_ce` `−2.92 pp` at `@48`, `p_holm = 0.04318`; `salience_kv` `diffusion` `+5.83 pp` at `@80`, `p_holm = 0.00853`). |

## Caveats & Limitations

1. **Why rear `SalienceKVSWABlock` fails under exact stop-gradient decoupling (hypothesis, not isolated):** Bank presence alone was insufficient — even when `local_ce_k4_1124_tau1` achieves `69.8%` bank hit at `@48` (`95–100%` on individual seeds), its beyond-window recall is `25.00%` (chance). One hypothesis is that, without cross-stage backward gradients from the rear associative retrieval loss into the upstream `TMT0` layers (`stages 0..2`), the upstream trunk is trained only for next-token local CE (or local MSE alignment) and does not organize key-addressable representations for the rear KV bank; this was not tested directly, and which component of the decoupled training recipe (stop-gradient boundaries, local objectives, partitioning, or the `tau = 1` lag) caused the retrieval drop remains open. Future work attempting decoupled long-range retrieval will likely need either (a) placing a `SalienceKVSWABlock` or explicit key-value encoder *inside* the early stage(s) before the first stop-gradient boundary, or (b) sparse/periodic cross-stage retrieval feedback rather than pure stop-gradient boundaries.
2. **Budget and scale vs Wave 29 `I#48 × D#52`:** Wave 30 trains 8-layer `dim = 30/32` pipelines for `200` updates (`batch_mult = 2`) under the frozen `w26` normalized multi-task objective, so even `e2e_k1` `tmt0x6+swa_rear_salience_kv` reaches `38.96%` beyond-window recall (vs `99.7%` for 4-layer `dim = 48` at much larger update budgets in Wave 29 `I#48 × D#52`). The clean `+14.27 pp` (`5/0/0`, `p_holm = 0.00676`) `e2e_k1` separation confirms the budget is sufficient to reveal `SalienceKVSWABlock`'s recall advantage under end-to-end training while cleanly exposing its collapse under stop-gradient decoupling.
3. **Synthetic benchmark & analytic pipeline model:** Associative recall is 4-choice synthetic key-value retrieval (`4` pairs, `M = 16` slots) and prose BPB is templated prose. `stage_mem_peak_bytes` and `sim_*` bubble elimination are deterministic analytic models, not multi-GPU measurements.
4. **Dev-to-held-out shrinkage:** On `DEV_SEEDS = (11, 22, 33)`, `align_k2_35_tau1` on `tmt0x6+swa_rear_salience_kv` showed `37.50%` `@16` and `33.33%` beyond-window; on fresh `HELDOUT_SEEDS`, it regressed to `29.79%` `@16` and `27.08%` beyond-window (`+0.00 pp` vs `local_ce_k2`), underscoring the necessity of single-attempt locked held-out evaluation.

## Reproducibility

```bash
# WSL1 Ubuntu CPU environment
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONPATH=src

# Full test suite (735 passed, 0 failed, 0 skipped; 22 new Wave 30 tests)
/root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev-only alignment sweep and 12-cell dev calibration (DEV_SEEDS = (11, 22, 33))
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py dev_sweep runs/dev_sweep_w30_align.json --workers 3
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py dev runs/dev_w30_salience_kv_pipeline.json --workers 3

# Single O_EXCL-locked held-out run (HELDOUT_SEEDS = (28401, 28412, 28423, 28434, 28445))
nice -n 10 /root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py held_out runs/held_out_w30_salience_kv_pipeline.json --workers 3

# Regenerate report tables and verify LF-normalized freeze digests
/root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py report runs/held_out_w30_salience_kv_pipeline.json
/root/tmt-venv-cpu/bin/python scripts/run_w30_salience_kv_pipeline.py digests
```

## Frozen Artifacts & LF-Normalized SHA-256 Digests

* **Freeze commit:** `bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085` (`0` bytes post-freeze diff on `src/`, `test/`, `scripts/`, and pre-registration).
* **Pre-freeze `pytest -q -p no:cacheprovider`:** `735 passed in 548.12s (0:09:08)` (`0` failed, `0` skipped).
* **Single-attempt held-out lock:** `runs/held_out_w30_d51_d52_salience_kv_pipeline.lock` (`pid = 11491`, `seeds = [28401, 28412, 28423, 28434, 28445]`).

| File | SHA-256 (LF-normalized for tracked freeze files) |
| --- | --- |
| `src/tmt/runtime/w30_salience_kv_pipeline.py` | `8d7bf14302cb75ff33b7a8172aaff1badcd6cf283b5c51b3aa6bf92c89af40c0` |
| `scripts/run_w30_salience_kv_pipeline.py` | `4ba9c56ea84cca769931d7e633dbb40165ee52a8e135b7462ea0408f15860e59` |
| `test/runtime/test_w30_salience_kv_pipeline.py` | `2e2b2f2cfd0d4eb9b5e2cf24a824a190f48b47b1d6c85765a44fda8e816f8331` |
| `docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md` | `ec4637684d9732da88b8585f9a64c226265e07546174ff3d8a49bb0c6f3f4bee` |
| `runs/held_out_w30_salience_kv_pipeline.json` *(gitignored)* | `b37693775ba8fc2cb039fdfbc77875972af89dd5d75a83164984e2ec7c9ef32c` |
| `runs/held_out_w30_d51_d52_salience_kv_pipeline.lock` *(gitignored)* | `68fe0411003c5698fafbb7623ec4cc89480c7c98a8bdc6b5cae8a6b903638c81` |
| `runs/dev_w30_salience_kv_pipeline.json` *(gitignored)* | `1a885f8e7e7651892f9d1fc2723de244cdcde8468058cf40e9068140ac926357` |
| `runs/dev_sweep_w30_align.json` *(gitignored)* | `e7d43d927201273660f38c46dadaface2a32ae9cb80d33aeaba2abc2a4bc77e8` |

## Post-Audit Disclosure Note

Docs-only remediation of `VPS-AUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL` findings `M1`, `M2`, `L1`, `L2`. No held-out number or table row was changed. `git diff --binary bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085..HEAD -- src/ test/ scripts/ docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md` is `0` bytes. LF-normalized SHA-256 of this document immediately before this note was appended: `670f1978a3547bff31ef198c1878d7eac61ac32351fa7a10307006628920137d`.
