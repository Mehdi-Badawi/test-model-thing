# Wave 29 Partner (`D#51`): `local_ce` & `local_ce_boundary_distill` `K = 4` Async (`tau = 1`) Pipeline Scaling

Follow-up to Wave 29 `D#51` (`1ed10eb2`). Builds on frozen Wave 26/27/28/29 modules without modifying any prior-wave files. Protocol: dev-only distillation sweep and full dev calibration on `DEV_SEEDS = (11, 22, 33)` -> pre-registration inside the freeze (`382917ef482d1357424ef7b659239031ef286fdd`) -> one uninterrupted `O_EXCL`-locked held-out run on fresh disjoint seeds `(27801, 27812, 27823, 27834, 27845)` behind `runs/held_out_w29_d51_local_ce_async_pipeline.lock`. The pre-registration (`docs/w29-d51-local-ce-async-pipeline-scaling-prereg.md`) was committed before any held-out number existed.

> **Metric scope.** `stage_mem_bytes` / `stage_mem_peak_bytes` (`stage_mem_kind = 'analytic_full_inventory'`) are deterministic analytic `(B, T, D)` activation-tensor inventories (`(1 + P_s + aux + stale_ring) * B * T * D * 4` bytes, vocab-wide logits `(B, T, V)` excluded consistently across all regimes). They are not runtime allocations. `teacher_logit_payload_bytes` (`359.8 KB` full fp32 `(B, T, 257)`) and `teacher_topk8_payload_bytes` (`22.4 KB` sparse top-8 `(idx, prob)`) are disclosed separately for `local_ce_boundary_distill`. Measured process memory is `Peak RSS` (`ru_maxrss`, `86–97 MB`). Throughput (`train_tokens_per_sec`) is single-process sequential CPU training. Pipeline bubble elimination (`sim_*`) is a deterministic discrete-event DAG schedule model, never a multi-GPU measurement.

## Executive summary

### Q1: Does `local_ce` beat `diffusion` across `tmt0`, `gdn`, and `tmt0x7+swa` (`W = 24`), and does decoupled training degrade `tmt0x7+swa` associative recall?

1. **`local_ce` beats `diffusion` in `8/9` `(arch, partition)` prose BPB point estimates at `37.5%` lower peak stage hidden memory (on `[2,2,2,2]` and `[1,2,2,3]`), but `0/9` contrasts clear `m = 9` Holm-Bonferroni at `n = 5` (`df = 4`).**
   * Strongest wins occur at mild heavy-rear `[1,2,2,3]`: **`−0.494` BPB** on `tmt0` (`0/5` worse, `t_4 = −3.52`, `p_raw = 0.02453`, `p_holm = 0.19622`) and **`−0.721` BPB** on `gdn` (`0/5` worse, `t_4 = −3.48`, `p_raw = 0.02538`, `p_holm = 0.22845`).
   * On 8-layer hybrid **`tmt0x7+swa` (`W = 24`, exact `0.0` causality verified)**, `local_ce` lowers mean prose BPB on all `3/3` partitions (`−0.545` on `[2,2,2,2]`, `−0.046` on `[1,2,2,3]`, `−0.119` on `[1,1,2,4]`), with `ce_k4_1124_tau1` reaching **`3.253 ± 0.203`** BPB — only `+0.421` BPB above `e2e_k1` (`2.832`, `p_holm = 0.08995`) — while reducing full-inventory peak stage hidden memory from `481.6 KB` (`diffusion`) to **`301.0 KB`** (`[2,2,2,2]`, `[1,2,2,3]`, `< 320 KB`) and `361.2 KB` (`[1,1,2,4]`).
   * Sole exception cell: `gdn [2,2,2,2]`, where `local_ce` is `+0.399` BPB higher than `diffusion` (`5.876` vs `5.477`, `p_raw = 0.599`).
2. **Honest critical finding — decoupled `K = 4` training DOES degrade `tmt0x7+swa`'s associative recall relative to `e2e_k1`:**
   * `tmt0x7+swa` `e2e_k1` achieves **`40.6%` 1-hop / `34.7%` 2-hop (`37.7%` live recall)** because end-to-end gradients coordinate the 7 early `tmt0` layers with the final `W = 24` causal SWA layer.
   * Under `K = 4` decoupled training (`tau = 1`), `tmt0x7+swa` loses **`−7.7%` to `−10.6%` live recall on `5/5` seeds across ALL `9/9` decoupled regimes (`45/45` seed-cell losses)**, with **`3/9` Holm-significant** (`diff_k4_2222`: `−9.1%`, `p_holm = 0.02747`; `diff_k4_1124`: `−10.6%`, `p_holm = 0.00876`; `distill_k4_1223`: `−10.2%`, `p_holm = 0.02000`; `ce_k4_1223` borderline at `−7.7%`, `p_raw = 0.00855`, `p_holm = 0.05127`). Both 1-hop (`−10.0%` to `−15.3%`) and 2-hop (`−4.7%` to `−8.1%`) recall drop consistently.
   * By contrast, `gdn` (`e2e_k1` `25.0%` live) suffers **zero recall penalty** under decoupled `local_ce` / `distill` (`25.6%–28.6%` live), and on `tmt0` (`e2e_k1` `33.1%` live), `ce_k4_1223` (`30.6%`) and `distill_k4_1223` (`31.6%`) stay within `−1.6%` to `−2.5%` of `e2e_k1` (`p_holm = 0.8996`), whereas `diff_k4_1124` incurs a Holm-significant `−8.6%` drop (`p_holm = 0.00129`).

### Q2: Can `local_ce_boundary_distill` close more of the remaining gap to `e2e_k1`?

* **Honest negative/null on prose BPB vs `local_ce`; marginal/mixed on recall.**
  * Dev tuning (`DEV_SEEDS = (11, 22, 33)`) showed that stronger distillation (`w >= 0.15`, `T >= 1.5`) monotonically degrades BPB (`3.716 -> 10.449`) because the rear-block teacher distribution is untrained/noisy during early steps of short 120-step from-scratch runs; only lightweight `w = 0.02, T = 1.0` stayed near `local_ce`.
  * On held-out (`n = 5`, `m = 9`), **`distill − ce` is `0/9` Holm-significant on prose BPB and `0/9` Holm-significant on 1-hop, 2-hop, or live recall across all three architectures.**
  * `distill` slightly trails `local_ce` in prose BPB in `8/9` cells (`+0.005` to `+0.190` BPB), improving only on `gdn [1,1,2,4]` (`3.954` vs `4.090`, `−0.136` BPB, `p_raw = 0.260`, lowest decoupled `gdn` BPB overall).
  * On recall, `distill` beats **`diffusion`** with Holm significance on `gdn [2,2,2,2]` live recall (`+3.9%`, `p_holm = 0.01900`, `5/5` seeds, `28.6%` vs `24.7%`), and achieves the highest decoupled live recall on `tmt0 [1,2,2,3]` (`31.6%`) and `gdn [1,1,2,4]` (`27.7%`, `31.6%` 1-hop), but **fails to recover `tmt0x7+swa`'s `−8.8%` to `−10.2%` live-recall drop vs `e2e_k1`**.
  * **Memory & schedule summary:** `local_ce` and `local_ce_boundary_distill` both eliminate `100%` of simulated sync bubbles at `tau = 1` (`sim_sync_bubble_c0 = 0.0`, `sim_sync_bubble_c4 = 0.0`; `4.00× / 5.33× / 8.00×` vs naive synchronous `e2e_k1` at `comm_lat = 4`; `2.17× / 2.89× / 4.67×` vs synchronous `tau = 0` `distill`). Full-inventory hidden peak memory stays `< 320 KB` on `[2,2,2,2]` and `[1,2,2,3]` for `gdn` (`273.0 KB`) and `tmt0x7+swa` (`301.0 KB`), sits slightly above `320 KB` on `tmt0` `dim = 48` (`336.0 KB`, `5` units), and reaches `327.6–403.2 KB` (`6` units) on the 4-layer rear stage of `[1,1,2,4]`. `distill` additionally requires a rear-to-front teacher-logit payload (`359.8 KB` full fp32 `(B, T, 257)` or `22.4 KB` sparse top-8) and reduces single-process CPU `tok/s` by `~10–20%`.

## Held-out aggregate results (mean ± SD, `n = 5`, `df = 4`, `tau = 1` async)

| Arch | Regime | Partition | Params | Prose BPB ↓ | 1-hop ↑ | 2-hop ↑ | Live ↑ | Drift MSE | Distill KL | Full-inv peak | Peak RSS | Sim spd (`c4` / `e2e`) | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[8]` | 44,513 | **2.607 ± 0.104** | **31.2%** | **35.0%** | **33.1%** | 0.0000 | 0.000 | 604.8 KB | 86.2 MB | 1.00× / 1.00× | **2,326** |
| `tmt0` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 6.259 ± 0.979 | 25.9% | 27.5% | 26.7% | 0.0006 | 0.000 | 537.6 KB | 88.2 MB | 2.68× / 8.00× | 891 |
| `tmt0` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 4.400 ± 0.209 | 28.4% | 31.6% | 30.0% | 0.0003 | 0.000 | 537.6 KB | 94.4 MB | 1.90× / 5.33× | 802 |
| `tmt0` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | 3.742 ± 0.451 | 22.8% | 26.2% | 24.5% | 0.0002 | 0.000 | 537.6 KB | 94.5 MB | 1.51× / 4.00× | 789 |
| `tmt0` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 5.175 ± 1.101 | 24.1% | 26.2% | 25.2% | 0.0006 | 0.000 | **336.0 KB** | 95.2 MB | 1.03× / 8.00× | 988 |
| `tmt0` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 3.907 ± 0.202 | **30.6%** | 30.6% | 30.6% | 0.0003 | 0.000 | **336.0 KB** | 95.2 MB | 1.02× / 5.33× | 994 |
| `tmt0` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | **3.508 ± 0.139** | 23.4% | 33.4% | 28.4% | 0.0002 | 0.000 | 403.2 KB | 95.2 MB | 1.01× / 4.00× | 1,044 |
| `tmt0` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 5.357 ± 1.306 | 24.1% | 29.4% | 26.7% | 0.0007 | 0.423 | **336.0 KB** | 95.2 MB | **4.67×** / 8.00× | 911 |
| `tmt0` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 3.919 ± 0.143 | 28.4% | **34.7%** | **31.6%** | 0.0004 | 0.360 | **336.0 KB** | 95.2 MB | **2.89×** / 5.33× | 899 |
| `tmt0` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | 3.547 ± 0.160 | 23.8% | 30.0% | 26.9% | 0.0002 | 0.304 | 403.2 KB | 95.2 MB | **2.17×** / 4.00× | 923 |
| `gdn` | `e2e_k1` | `[8]` | 44,359 | **2.252 ± 0.244** | 24.1% | 25.9% | 25.0% | 0.0000 | 0.000 | 491.4 KB | 95.2 MB | 1.00× / 1.00× | **430** |
| `gdn` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 5.477 ± 0.783 | 23.1% | 26.2% | 24.7% | 0.0022 | 0.000 | 436.8 KB | 95.2 MB | 2.68× / 8.00× | 265 |
| `gdn` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | 5.238 ± 0.143 | 27.2% | 23.1% | 25.2% | 0.0020 | 0.000 | 436.8 KB | 95.2 MB | 1.90× / 5.33× | 234 |
| `gdn` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | 4.314 ± 0.349 | 23.1% | 25.0% | 24.1% | 0.0010 | 0.000 | 436.8 KB | 95.2 MB | 1.51× / 4.00× | 292 |
| `gdn` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 5.876 ± 1.168 | 24.4% | 30.6% | 27.5% | 0.0036 | 0.000 | **273.0 KB** | 95.2 MB | 1.03× / 8.00× | 318 |
| `gdn` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | 4.517 ± 0.363 | 26.6% | 24.7% | 25.6% | 0.0020 | 0.000 | **273.0 KB** | 95.2 MB | 1.02× / 5.33× | 334 |
| `gdn` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | 4.090 ± 0.332 | 29.4% | 24.4% | 26.9% | 0.0011 | 0.000 | 327.6 KB | 95.2 MB | 1.01× / 4.00× | 353 |
| `gdn` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 6.066 ± 1.208 | 23.8% | **33.4%** | **28.6%** | 0.0036 | 0.651 | **273.0 KB** | 95.2 MB | **4.67×** / 8.00× | 350 |
| `gdn` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | 4.694 ± 0.623 | 26.6% | 25.9% | 26.3% | 0.0022 | 0.564 | **273.0 KB** | 95.2 MB | **2.89×** / 5.33× | 338 |
| `gdn` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | **3.954 ± 0.376** | **31.6%** | 23.8% | 27.7% | 0.0017 | 0.449 | 327.6 KB | 95.2 MB | **2.17×** / 4.00× | 311 |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | 45,202 | **2.832 ± 0.176** | **40.6%** | **34.7%** | **37.7%** | 0.0000 | 0.000 | 541.8 KB | 95.2 MB | 1.00× / 1.00× | **2,357** |
| `tmt0x7+swa` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 4.794 ± 1.156 | 30.6% | 26.6% | 28.6% | 0.0006 | 0.000 | 481.6 KB | 97.4 MB | 2.68× / 8.00× | 890 |
| `tmt0x7+swa` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.646 ± 0.667 | 26.6% | 29.1% | 27.8% | 0.0003 | 0.000 | 481.6 KB | 97.4 MB | 1.90× / 5.33× | 806 |
| `tmt0x7+swa` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | 3.371 ± 0.413 | 27.2% | 26.9% | 27.0% | 0.0002 | 0.000 | 481.6 KB | 97.4 MB | 1.51× / 4.00× | 988 |
| `tmt0x7+swa` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 4.249 ± 0.767 | 26.6% | **30.0%** | 28.3% | 0.0007 | 0.000 | **301.0 KB** | 97.4 MB | 1.03× / 8.00× | 1,174 |
| `tmt0x7+swa` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.600 ± 0.139 | **30.6%** | 29.4% | **30.0%** | 0.0003 | 0.000 | **301.0 KB** | 97.4 MB | 1.02× / 5.33× | 1,136 |
| `tmt0x7+swa` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | **3.253 ± 0.203** | 25.3% | 29.7% | 27.5% | 0.0002 | 0.000 | 361.2 KB | 97.4 MB | 1.01× / 4.00× | 1,148 |
| `tmt0x7+swa` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 4.404 ± 0.780 | 30.0% | 27.8% | 28.9% | 0.0007 | 0.317 | **301.0 KB** | 97.4 MB | **4.67×** / 8.00× | 917 |
| `tmt0x7+swa` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.604 ± 0.152 | 27.8% | 27.2% | 27.5% | 0.0003 | 0.308 | **301.0 KB** | 97.4 MB | **2.89×** / 5.33× | 931 |
| `tmt0x7+swa` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | 3.324 ± 0.189 | 27.5% | 29.7% | 28.6% | 0.0002 | 0.264 | 361.2 KB | 97.4 MB | **2.17×** / 4.00× | 884 |

## Key paired Student-t + Holm-Bonferroni contrasts (`df = 4`, `m = 9` per arch × family)

### Family A — Objective comparisons (`ce` vs `diff`, `distill` vs `ce`, `distill` vs `diff`, `m = 9`)

| Arch | Metric | Contrast | Mean diff | 95% CI | Holm CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | Prose BPB | `ce_k4_2222 − diff_k4_2222` | −1.084 | `[−2.827, +0.658]` | `[−4.129, +1.960]` | −1.73 | 0.15912 | 0.95469 | No | 1/4/0 |
| `tmt0` | Prose BPB | `ce_k4_1223 − diff_k4_1223` | −0.494 | `[−0.883, −0.104]` | `[−1.232, +0.245]` | −3.52 | 0.02453 | 0.19622 | No | 0/5/0 |
| `tmt0` | Prose BPB | `ce_k4_1124 − diff_k4_1124` | −0.234 | `[−0.949, +0.480]` | `[−1.254, +0.785]` | −0.91 | 0.41399 | 1.00000 | No | 2/3/0 |
| `tmt0` | Prose BPB | `distill_k4_1223 − ce_k4_1223` | +0.012 | `[−0.094, +0.118]` | `[−0.094, +0.118]` | +0.32 | 0.76708 | 1.00000 | No | 2/3/0 |
| `tmt0` | Prose BPB | `distill_k4_1124 − ce_k4_1124` | +0.039 | `[+0.001, +0.077]` | `[−0.030, +0.108]` | +2.86 | 0.04614 | 0.32299 | No | 5/0/0 |
| `tmt0` | Prose BPB | `distill_k4_1223 − diff_k4_1223` | −0.481 | `[−0.836, −0.126]` | `[−1.177, +0.214]` | −3.76 | 0.01969 | 0.17724 | No | 0/5/0 |
| `gdn` | Prose BPB | `ce_k4_2222 − diff_k4_2222` | +0.399 | `[−1.545, +2.343]` | `[−1.545, +2.343]` | +0.57 | 0.59943 | 1.00000 | No | 2/3/0 |
| `gdn` | Prose BPB | `ce_k4_1223 − diff_k4_1223` | −0.721 | `[−1.296, −0.146]` | `[−1.847, +0.406]` | −3.48 | 0.02538 | 0.22845 | No | 0/5/0 |
| `gdn` | Prose BPB | `ce_k4_1124 − diff_k4_1124` | −0.224 | `[−0.829, +0.381]` | `[−1.228, +0.779]` | −1.03 | 0.36139 | 1.00000 | No | 1/4/0 |
| `gdn` | Prose BPB | `distill_k4_1124 − ce_k4_1124` | −0.136 | `[−0.424, +0.152]` | `[−0.640, +0.367]` | −1.31 | 0.25984 | 1.00000 | No | 2/3/0 |
| `gdn` | Prose BPB | `distill_k4_1124 − diff_k4_1124` | −0.360 | `[−0.784, +0.063]` | `[−1.164, +0.443]` | −2.36 | 0.07754 | 0.62029 | No | 1/4/0 |
| `gdn` | Live recall | `distill_k4_2222 − diff_k4_2222` | **+3.9%** | `[+2.4%, +5.4%]` | `[+0.9%, +6.9%]` | +7.07 | 0.00211 | **0.01900** | **Yes** | 5/0/0 |
| `tmt0x7+swa` | Prose BPB | `ce_k4_2222 − diff_k4_2222` | −0.545 | `[−1.698, +0.607]` | `[−2.649, +1.558]` | −1.31 | 0.25927 | 1.00000 | No | 2/3/0 |
| `tmt0x7+swa` | Prose BPB | `ce_k4_1223 − diff_k4_1223` | −0.046 | `[−0.776, +0.685]` | `[−1.088, +0.996]` | −0.17 | 0.87048 | 1.00000 | No | 3/2/0 |
| `tmt0x7+swa` | Prose BPB | `ce_k4_1124 − diff_k4_1124` | −0.119 | `[−0.462, +0.225]` | `[−0.688, +0.451]` | −0.96 | 0.39244 | 1.00000 | No | 2/3/0 |
| `tmt0x7+swa` | Prose BPB | `distill_k4_1223 − ce_k4_1223` | +0.005 | `[−0.127, +0.136]` | `[−0.127, +0.136]` | +0.09 | 0.92898 | 1.00000 | No | 2/3/0 |
| `tmt0x7+swa` | Prose BPB | `distill_k4_1124 − ce_k4_1124` | +0.072 | `[+0.023, +0.121]` | `[−0.024, +0.168]` | +4.06 | 0.01540 | 0.13864 | No | 5/0/0 |

### Family B — Heavy-rear partition scaling at `tau = 1` (`m = 9`, notable contrasts)

| Arch | Metric | Contrast | Mean diff | 95% CI | Holm CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | Prose BPB | `diff: [1,1,2,4] − [2,2,2,2]` | −2.517 | `[−3.980, −1.053]` | `[−5.290, +0.257]` | −4.77 | 0.00882 | 0.07056 | No | 0/5/0 |
| `tmt0` | Prose BPB | `ce: [1,1,2,4] − [2,2,2,2]` | −1.667 | `[−2.874, −0.459]` | `[−3.776, +0.443]` | −3.83 | 0.01857 | 0.11144 | No | 0/5/0 |
| `tmt0` | Prose BPB | `distill: [1,1,2,4] − [1,2,2,3]` | −0.372 | `[−0.570, −0.174]` | `[−0.759, +0.015]` | −5.23 | 0.00639 | 0.05749 | No | 0/5/0 |
| `tmt0` | 1-hop recall | `ce: [1,2,2,3] − [2,2,2,2]` | **+6.6%** | `[+3.4%, +9.8%]` | `[+0.3%, +12.8%]` | +5.72 | 0.00464 | **0.04172** | **Yes** | 5/0/0 |
| `tmt0` | Live recall | `ce: [1,2,2,3] − [2,2,2,2]` | **+5.5%** | `[+3.9%, +7.0%]` | `[+2.5%, +8.5%]` | +9.90 | 0.00058 | **0.00526** | **Yes** | 5/0/0 |
| `gdn` | Prose BPB | `diff: [1,1,2,4] − [1,2,2,3]` | **−0.924** | `[−1.320, −0.527]` | `[−1.700, −0.148]` | −6.47 | 0.00294 | **0.02647** | **Yes** | 0/5/0 |
| `gdn` | Prose BPB | `ce: [1,1,2,4] − [2,2,2,2]` | −1.786 | `[−2.979, −0.593]` | `[−3.964, +0.391]` | −4.16 | 0.01418 | 0.09929 | No | 0/5/0 |
| `gdn` | Prose BPB | `distill: [1,1,2,4] − [2,2,2,2]` | −2.113 | `[−3.441, −0.784]` | `[−4.629, +0.404]` | −4.42 | 0.01155 | 0.09237 | No | 0/5/0 |
| `gdn` | 2-hop recall | `distill: [1,2,2,3] − [2,2,2,2]` | **−7.5%** | `[−10.4%, −4.6%]` | `[−13.1%, −1.9%]` | −7.24 | 0.00194 | **0.01742** | **Yes** | 0/5/0 |
| `tmt0x7+swa` | Prose BPB | `ce: [1,1,2,4] − [1,2,2,3]` | **−0.347** | `[−0.507, −0.188]` | `[−0.650, −0.045]` | −6.05 | 0.00377 | **0.03018** | **Yes** | 0/5/0 |
| `tmt0x7+swa` | Prose BPB | `distill: [1,1,2,4] − [1,2,2,3]` | **−0.280** | `[−0.338, −0.222]` | `[−0.394, −0.166]` | −13.39 | 0.00018 | **0.00162** | **Yes** | 0/5/0 |

### Family C — Selected `tmt0x7+swa` (`W = 24`) contrasts against `e2e_k1`

The table shows a subset of the Family C tests and includes prose BPB and live recall. The full family also tests 1-hop and 2-hop recall, with `m = 9` comparisons per metric and architecture.

| Metric | Contrast | Mean diff | 95% CI | Holm CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Prose BPB | `diff_k4_1124_tau1 − e2e_k1` | +0.539 | `[−0.013, +1.092]` | `[−0.013, +1.092]` | +2.71 | 0.05347 | 0.08995 | No | 4/1/0 |
| Prose BPB | `ce_k4_1223_tau1 − e2e_k1` | **+0.768** | `[+0.540, +0.996]` | `[+0.321, +1.215]` | +9.35 | 0.00073 | **0.00656** | **Yes** | 5/0/0 |
| Prose BPB | `ce_k4_1124_tau1 − e2e_k1` | +0.421 | `[+0.067, +0.775]` | `[−0.085, +0.926]` | +3.30 | 0.02998 | 0.08995 | No | 5/0/0 |
| Prose BPB | `distill_k4_1223_tau1 − e2e_k1` | **+0.773** | `[+0.462, +1.084]` | `[+0.184, +1.362]` | +6.90 | 0.00231 | **0.01850** | **Yes** | 5/0/0 |
| Prose BPB | `distill_k4_1124_tau1 − e2e_k1` | +0.492 | `[+0.131, +0.854]` | `[−0.069, +1.054]` | +3.78 | 0.01937 | 0.07747 | No | 5/0/0 |
| Live recall | `diff_k4_2222_tau1 − e2e_k1` | **−9.1%** | `[−13.3%, −4.9%]` | `[−16.7%, −1.4%]` | −5.98 | 0.00392 | **0.02747** | **Yes** | 0/5/0 |
| Live recall | `diff_k4_1223_tau1 − e2e_k1` | −9.8% | `[−17.4%, −2.3%]` | `[−20.6%, +0.9%]` | −3.61 | 0.02249 | 0.08504 | No | 0/5/0 |
| Live recall | `diff_k4_1124_tau1 − e2e_k1` | **−10.6%** | `[−14.0%, −7.2%]` | `[−17.3%, −4.0%]` | −8.67 | 0.00097 | **0.00876** | **Yes** | 0/5/0 |
| Live recall | `ce_k4_2222_tau1 − e2e_k1` | −9.4% | `[−17.0%, −1.8%]` | `[−19.0%, +0.2%]` | −3.42 | 0.02674 | 0.08504 | No | 0/5/0 |
| Live recall | `ce_k4_1223_tau1 − e2e_k1` | −7.7% | `[−12.1%, −3.2%]` | `[−15.4%, +0.1%]` | −4.82 | 0.00855 | 0.05127 | No | 0/5/0 |
| Live recall | `ce_k4_1124_tau1 − e2e_k1` | −10.2% | `[−17.8%, −2.5%]` | `[−22.1%, +1.8%]` | −3.68 | 0.02126 | 0.08504 | No | 0/5/0 |
| Live recall | `distill_k4_2222_tau1 − e2e_k1` | −8.8% | `[−18.6%, +1.1%]` | `[−18.6%, +1.1%]` | −2.48 | 0.06841 | 0.08504 | No | 0/5/0 |
| Live recall | `distill_k4_1223_tau1 − e2e_k1` | **−10.2%** | `[−14.3%, −6.0%]` | `[−18.1%, −2.3%]` | −6.76 | 0.00250 | **0.02000** | **Yes** | 0/5/0 |
| Live recall | `distill_k4_1124_tau1 − e2e_k1` | −9.1% | `[−14.7%, −3.4%]` | `[−18.4%, +0.3%]` | −4.46 | 0.01115 | 0.05574 | No | 0/5/0 |

*(On `tmt0` and `gdn`, `9/9` prose BPB gaps vs `e2e_k1` are Holm-significant, `p_holm <= 0.01562`; on `tmt0` live recall, only `diff_k4_1124_tau1 − e2e_k1` is Holm-significant at `−8.6%`, `p_holm = 0.00129`; on `gdn` live recall, `0/9` are negative-significant.)*

## Pre-registration scorecard

| Hypothesis | Outcome |
| --- | --- |
| **H1** `local_ce` beats `diffusion` across `tmt0`, `gdn`, `tmt0x7+swa` at `tau = 1` | **Directionally holds (`8/9` cells lower BPB; `37.5%` lower peak stage hidden memory on `[2,2,2,2]`/`[1,2,2,3]`), underpowered for `m = 9` Holm (`0/9` Holm-sig; raw-sig at `[1,2,2,3]` on `tmt0` `p_raw=0.025` and `gdn` `p_raw=0.025`)** |
| **H2** `local_ce_boundary_distill` improves BPB & recall over `local_ce` | **Fails / Null (`0/9` Holm-sig across all 3 arches on BPB and recall; slightly higher BPB in `8/9` cells; only `gdn [1,1,2,4]` improves BPB point estimate `−0.136`)** |
| **H3** `local_ce_boundary_distill` beats `diffusion` at lower stage hidden memory | **Mixed: lower BPB in `8/9` cells (`0/9` Holm-sig; raw-sig `−0.481` on `tmt0 [1,2,2,3]`) and Holm-sig `+3.9%` live recall win on `gdn [2,2,2,2]` (`p_holm = 0.01900`, `5/5`)** |
| **H4** heavy-rear `[1,1,2,4]` & `[1,2,2,3]` beat `[2,2,2,2]` across all objectives | **Holds monotonically in `9/9` `(arch, objective)` means**; `[1,1,2,4] − [1,2,2,3]` Holm-sig on `tmt0x7+swa` (`ce` `p_holm = 0.03018`, `distill` `p_holm = 0.00162`) and `gdn` (`diff` `p_holm = 0.02647`); `tmt0 ce [1,2,2,3] − [2,2,2,2]` Holm-sig on 1-hop (`+6.6%`) and live recall (`+5.5%`) |
| **H5** `tmt0x7+swa` recall audit vs `e2e_k1` | **Decoupled training degrades recall:** `45/45` seed-cell losses (`−7.7%` to `−10.6%` live recall), `3/9` Holm-significant (`p_holm <= 0.02747`) |
| **H6** remaining prose BPB gap to `e2e_k1` | **`tmt0x7+swa [1,1,2,4]` comes closest (`+0.421` BPB for `ce`, `+0.492` for `distill`, `+0.539` for `diff`, `0/3` Holm-sig vs `e2e_k1`), whereas `tmt0` (`+0.901` to `+3.652`) and `gdn` (`+1.701` to `+3.814`) remain `9/9` Holm-significant** |

## Honest negatives and tradeoffs

1. **Decoupled pipelines hurt hybrid `tmt0x7+swa` associative recall (`−7.7%` to `−10.6%` live recall, `45/45` seed-cell losses).** Even when heavy-rear `[1,1,2,4]` closes `tmt0x7+swa`'s prose BPB gap to within `+0.421` BPB of `e2e_k1`, cutting cross-stage gradients prevents early `tmt0` stages from co-adapting representations for the final `W = 24` SWA layer.
2. **Stop-gradient rear-teacher KL distillation (`local_ce_boundary_distill`) does NOT beat plain `local_ce` in short 120-step from-scratch runs.** High weights (`w >= 0.15`) or `T >= 1.5` severely harm BPB (`3.716 -> 10.449` on dev) because the rear teacher is initially random; lightweight `w = 0.02, T = 1.0` preserves BPB within `+0.005` to `+0.190` of `local_ce` without closing the `e2e_k1` gap, while adding a `359.8 KB` full-logit (or `22.4 KB` top-8) transfer payload and `~10–20%` single-process CPU overhead. (Warmup-gated distillation or longer pretraining horizons remain open future work.)
3. **`< 320 KB` full-inventory peak stage memory boundary:** At `tau = 1`, `local_ce` and `local_ce_boundary_distill` satisfy `< 320 KB` on `[2,2,2,2]` and `[1,2,2,3]` for `gdn` (`273.0 KB`) and `tmt0x7+swa` (`301.0 KB`), sit slightly above `320 KB` on `tmt0` (`336.0 KB`, `5` units at `dim = 48`), and exceed `320 KB` on `[1,1,2,4]` (`327.6–403.2 KB`, `6` units) because the 4-layer rear stage holds `1 enc + 4 layers + 1 stale ring`.
4. **Throughput and simulated overlap.** Reported `distill` `tok/s` reflects the cost of executing stages sequentially in a single CPU process. Multi-node asynchronous overlap at `tau = 1` is modeled by the discrete-event simulator (`sim_*`).

The reported `273.0–336.0 KB` for `local_ce` and `distill` versus `436.8–537.6 KB` for `diffusion` on `[2,2,2,2]` and `[1,2,2,3]` measures the peak stage hidden-activation inventory. This analytic count excludes `LocalCE` output-logit tensor allocations.

## Reproducibility

```bash
# Host R WSL1 Ubuntu CPU
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev calibration only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src nice -n 10 /root/tmt-venv-cpu/bin/python -u \
  scripts/run_d51_local_ce_async_pipeline.py --mode dev --workers 3 \
  --out runs/dev_w29_d51_local_ce_async_pipeline.json

# Single held-out attempt (O_EXCL locked)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src nice -n 10 /root/tmt-venv-cpu/bin/python -u \
  scripts/run_d51_local_ce_async_pipeline.py --mode held_out --workers 3 \
  --lock runs/held_out_w29_d51_local_ce_async_pipeline.lock \
  --out runs/held_out_w29_d51_local_ce_async_pipeline_382917e.json
```

Held-out wall clock: `3,248.6 s` (`54.1 min`, `workers = 3`, `nice -n 10`, `150` runs on shared Host R).

## Frozen artifacts and LF SHA-256

* **Freeze commit:** `382917ef482d1357424ef7b659239031ef286fdd`.
* **Pytest before freeze:** `202 passed`, `0` failed, `0` skipped.
* **Digest convention:** `git cat-file blob 382917e:<path>` then SHA-256. All frozen blobs are LF (`0` CR bytes).

| File | SHA-256 |
| --- | --- |
| `src/tmt/runtime/d51_local_ce_async_pipeline.py` | `443f8fec85e5527335ddc3ec5a171782a75fe6b124c088f9ce401688a43761bb` |
| `scripts/run_d51_local_ce_async_pipeline.py` | `1f1d07057c11453a72e84bff07810e032b65ef677c6394e899eac899225bb081` |
| `test/runtime/test_d51_local_ce_async_pipeline.py` | `7a6e3da52ea790acc4983af8dd0af86023b2604d8a11c8329ff06bb12de1f5b2` |
| `docs/w29-d51-local-ce-async-pipeline-scaling-prereg.md` | `d24bee6cd1f1ce581255eb781c668cb3e027bc7b647f2780123851d768c98815` |
| `runs/held_out_w29_d51_local_ce_async_pipeline_382917e.json` *(gitignored)* | `218a79f1d2d5df0a6487b5064d151c896a2be256205f5a650fa526bcba8875cd` |
| `runs/held_out_w29_d51_local_ce_async_pipeline.lock` *(gitignored)* | `3e7de7d46bdaea9cc26eaa36d45bd336996358e22fc9ede7801d6b45b1dff610` |
| `runs/dev_w29_d51_local_ce_async_pipeline.json` *(gitignored)* | `00166bb9534ef37bfd8717c90ad2eb0ff1b6a307f354fa3bb4639e1a2c81ddce` |

## Post-Audit Remediation Note

Commit `bc551ad286079b757a6b8f8b63d6751d5e2ffe47` addresses M1 and L1–L3 from `VPS-AUDIT-CLAUDE-W29-D51-LOCAL-CE-ASYNC`. The remediation changes output-file handling, regression coverage, and report wording. It makes zero changes to `docs/w29-d51-local-ce-async-pipeline-scaling-prereg.md`, model/training/evaluation math, held-out metrics, or results tables.

LF SHA-256 digests come from `git cat-file blob bc551ad286079b757a6b8f8b63d6751d5e2ffe47:<path> | sha256sum`. The report digest covers the committed version before this note was added.

- `src/tmt/runtime/d51_local_ce_async_pipeline.py` — `fb359d51c6f41a550d3babe228dea7f4d23abc0bfe8018c06d7fab8da02f3caf`
- `scripts/run_d51_local_ce_async_pipeline.py` — `7dfe776c0f0c8a8d1b302fcca188b5149b9e0a8710002ec8386dddd44f548a18`
- `test/runtime/test_d51_local_ce_async_pipeline.py` — `7a1c5bdc3fae0da17f43f44d9becf9c4ece8f8f20414ab60dac6f61fa1a24faa`
- `docs/w29-d51-local-ce-async-pipeline-scaling.md` — `a17642159a95bdb9771c1c63b2c10613c4a9119adbf7e3d93515619536cf8998`
- `docs/w29-d51-local-ce-async-pipeline-scaling-prereg.md` — `d24bee6cd1f1ce581255eb781c668cb3e027bc7b647f2780123851d768c98815`
