# Wave 26 (`D#51`): Block-Count Scaling (`K = 1, 2, 3, 4, 6`) & Asymmetric H-Net Symmetrical-I/O Workarounds for DiffusionBlocks

## Executive Summary

This benchmark answers the two follow-up `D#51` questions raised on upstream regarding DiffusionBlocks (arXiv:2506.14202):

1. **(Q1) Block-Count Scaling (`K != 3`):** *Why did DiffusionBlocks target `K = 3`, and how does behavior/scaling change at `K = 1` (E2E), `K = 2`, `K = 3`, `K = 4`, and `K = 6`?*
2. **(Q2) Symmetrical-I/O Limitation vs Asymmetric H-Net:** *How can we work around DiffusionBlocks' per-stage symmetrical I/O constraint to support H-Net-style downsampling/chunking (`T -> T/2 -> T`)?*

Following a strict **Dev (`(11, 22, 33)`) → Freeze (`f636048`) → Single Held-Out (`(26401, 26412, 26423, 26434, 26445)`)** protocol with an `O_EXCL` single-attempt lock (`runs/held_out_w26_d51_k_hnet.lock`) on Host R WSL1 CPU (MLX `0.32.5`), we evaluate:
- **Part 1 (`140` held-out runs):** Iso-parameter 6-layer stacks (`0.0%` backbone parameter difference across `K = 1, 2, 3, 4, 6`; `2.82%` spread across `tmt0`, `gdn`, `tmt0x5+swa`, and `swax6`) across 7 regimes (`e2e_k1`, `diff_k2`, `diff_k3`, `diff_k4`, `diff_k6`, `local_ce_k3`, `local_ce_k6`).
- **Part 2 (`15` held-out runs):** Strictly causal H-Net (`T -> T/2 -> T`, verified `0.0` future-token leakage at both even and odd positions) comparing `hnet_e2e` (BPTT baseline), `hnet_env_adapter_k3` (Symmetric-Boundary Envelope Adapter), and `hnet_latent_bridge_k3` (Latent-Space Diffusion Bridge) within `1.90%` parameter spread (`65,257–66,497` trainable parameters).

### Direct Answers to `D#51` Questions

> **Memory-metric scope note (Analytic Proxy vs. Measured RSS):** All headline memory percentages below (`33.3%`, `16.7%`, `-52.7%`, `-50.0%`) report deterministic **analytic activation-memory proxy formulas (`act_mem_proxy_bytes`)**, *not* runtime-measured RSS. At this small test scale (`dim <= 48`), runtime-measured process peak RSS (`ru_maxrss`) stayed flat at ~`85.7 MB` (`76.1–85.7 MB`) across regimes due to fixed Python + MLX runtime overhead.

#### Answer to Q1 (`K = 1, 2, 3, 4, 6` Scaling on `L = 6` Layers)
- **Why `K = 3` (`[2, 2, 2]`) sits at the practical knee and `K = 4` (`[2, 1, 1, 2]`) is dominated on the analytic memory proxy + throughput trade-off:** Under the analytic per-stage activation-memory proxy (`act_mem_proxy_bytes = max(P) * B * T * D * 4`, scaling as $\max(P)/L$), splitting `L = 6` into `K = 3` cuts the **analytic activation-memory proxy** to **`33.3%`** (`3×` formula reduction vs `K = 1`; runtime peak RSS stayed flat at ~`85.7 MB`). Splitting further to `K = 4` (`[2, 1, 1, 2]`) yields **zero additional analytic activation-memory proxy savings** (`max(2,1,1,2) = 2`, still `33.3%`), while adding a third `stop_gradient` boundary and incurring a Holm-significant throughput drop on every architecture (`tmt0`: `-336.0 tok/s`, `p_holm = 0.00001`; `tmt0x5+swa`: `-227.2 tok/s`, `p_holm = 0.00025`; `swax6`: `-57.6 tok/s`, `p_holm = 0.00266`; `gdn`: `-11.3 tok/s`, `p_holm = 0.00075`). This knee/dominance framing rests specifically on the **analytic memory proxy + throughput** trade-off rather than uniform dominance on every metric: on `tmt0`, `K = 2` (`842.0 tok/s`) was slightly faster than `K = 3` (`826.1 tok/s`) (and `K = 2` was also faster on `tmt0x5+swa` and `swax6` at `50.0%` analytic proxy), and on held-out prose BPB `diff_k6` beat `diff_k3` (achieving the lowest decoupled `diff_k*` BPB on 3 of 4 architectures — `tmt0` `4.379`, `tmt0x5+swa` `3.442`, `swax6` `5.360` — and also slightly below `diff_k3` on `gdn` at `4.951` vs `5.092`, where `diff_k2` was `4.807`).
- **Sequential-Recurrence Throughput Peak at `K = 3` (`gdn`):** On sequential-scan `gdn`, decoupling at `K = 3` **more than doubles training throughput** (`439.9` vs `211.8 tok/s`, `+228.1 tok/s`, `Holm CI [+214.8, +241.5]`, `p_holm < 0.00001`, `5/5` seeds) by shortening the sequential autograd graph by `3×`, then declines at `K = 4` (`428.6`) and `K = 6` (`388.7`) as per-stage auxiliary bridge overhead overtakes graph savings.
- **Why `K = 6` (`[1]*6`) degrades throughput and recall despite lower prose BPB:** Cutting depth per stage to `1` lowers the **analytic activation-memory proxy (`act_mem_proxy_bytes`)** to **`16.7%`** (`6×` formula reduction; runtime peak RSS remained flat at `85.7 MB`), and `diff_k6` achieved lower held-out prose BPB than `diff_k3` across architectures (clearly lower on 3 of 4 architectures — `tmt0`: `4.379` vs `4.751`; `tmt0x5+swa`: `3.442` vs `3.880`; `swax6`: `5.360` vs `7.158` — plus `gdn`: `4.951` vs `5.092`). However, `K = 6` slashes throughput by `-63%` to `-72%` on fast stacks (`tmt0`: `364.5` vs `1,240.1 tok/s`; `tmt0x5+swa`: `815.2` vs `2,884.6 tok/s`, `p_holm < 0.00001`) and causes the **only Holm-significant live associative recall collapse** on `tmt0x5+swa` (`27.66%` vs `37.97%`, `-10.31 pp`, `Holm CI [-19.99, -0.64]`, `p_holm = 0.03973`, `0/5` wins).
- **Honest Decoupling Penalty:** End-to-end BPTT (`e2e_k1`) leads every decoupled `K >= 2` regime on held-out prose BPB in raw paired win/loss counts across all 4 architectures (`5/5` seeds everywhere; e.g., `gdn` `2.156` vs `4.807–5.092`, all `p_holm <= 0.01376`), because `stop_gradient` inflates step-to-step gradient-norm variance by `6×–45×`. Importantly, `5/5` seeds is a win/loss count and not every contrast is Holm-significant at `df = 4`, `m = 8` — specifically `tmt0` `diff_k3 - e2e_k1` (`p_holm = 0.08707`, `p_raw = 0.01451`) and `tmt0x5+swa` `diff_k3 - e2e_k1` (`p_holm = 0.18603`, `p_raw = 0.03721`). On `swax6`, however, DiffusionBlocks' noise-bridge regularizer (`7.158 ± 1.577`) prevents the severe instability seen in greedy `local_ce_k3` (`11.153 ± 10.732`).

#### Answer to Q2 (Asymmetric H-Net Symmetrical-I/O Workarounds)
- **Raw shape-mismatched stages break DiffusionBlocks:** Passing a compressed `(B, T/2, D)` stage output into a symmetric `(B, T, D)` DiffusionBlocks bridge or noise schedule fails shape/sharing invariants (`validate_symmetric_stage_io` raises `ValidationError`, verified by unit test).
- **Workaround 1 — Symmetric-Boundary Envelope Adapter (`hnet_env_adapter_k3`) wins on quality (width-confounded analytic memory proxy):** Wrapping each compressed `T -> T/2 -> T` stage inside an identical causal `(B, T, D)` boundary reduces the **analytic activation-memory proxy (`act_mem_proxy_bytes`, not runtime-measured RSS; peak RSS stayed flat at `85.7 MB`)** by **`-52.7%`** (`160.6` vs `339.6 KB`) and delivers the best decoupled H-Net quality: **`3.339 ± 0.488` prose BPB** (`+0.519` vs `hnet_e2e`, `p_holm = 0.04748`) and **`31.56 ± 6.60%` live recall** (`+3.28 pp` over `hnet_e2e` on `4/5` seeds, NS; `+6.88 pp` over `hnet_latent_bridge_k3` on `4/5` seeds). **Dim `38` vs `48` confound:** matching parameter count (`65,257` vs `66,497`) required narrowing `hnet_env_adapter_k3` to `dim = 38` vs `48` in `hnet_e2e`, which contributes a `38/48 ≈ 0.79×` factor on its own, leaving **`~40%`** (`(2T + 2T_c)/(2T + 6T_c) ≈ 3/5`) attributable to structural `K = 3` partitioning.
- **Workaround 2 — Latent-Space Diffusion Bridge (`hnet_latent_bridge_k3`) wins on speed & bridge smoothness, but exposes a latent-collapse trap:** Running `K = 3` DiffusionBlocks directly inside the compressed `(B, T/2, D)` chunk space keeps `0.0%` backbone parameter difference and identical `dim = 48` vs `hnet_e2e`, cuts the **analytic activation-memory proxy (`act_mem_proxy_bytes`, purely structural; runtime peak RSS stayed flat at `85.7 MB`)** by **`-50.0%`** (`169.8` vs `339.6 KB`), runs **Holm-significantly faster** than `hnet_env_adapter_k3` (`1,528.1` vs `1,423.3 tok/s`, `+104.8 tok/s`, `p_holm = 0.04435`, `5/5`), and achieves **`7.4×` lower bridge MSE** (`0.0228` vs `0.1685`, `p_holm = 0.00992`, `5/5`) and `7.5×` lower gradient variance (`5.55` vs `41.40`). **Yet** it degrades held-out prose BPB to `3.887 ± 0.221` (`+1.066` vs `hnet_e2e`, `p_holm = 0.00274`; `+0.547` vs `hnet_env_adapter_k3`, `p_raw = 0.05131`) and drops recall to chance (`24.69%`), because denoising purely in compressed `T/2` space rewards overly smooth chunk features that lose fine-grained byte alignment.

---

## Architecture, Causality & Parameter Parity

### Part 1: Iso-Parameter 6-Layer Stacks (`0.0%` Diff Across `K`; `2.82%` Across Architectures)

| Architecture | 6-Layer Stack | Hidden `dim` | Trainable Params | Delta vs Min | Diff Across `K = 1,2,3,4,6` |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0` | `tmt0 × 6` | 48 | 39,617 | +1.49% | **0.00%** |
| `gdn` | `gdn × 6` | 40 | 39,561 | +1.34% | **0.00%** |
| `tmt0x5+swa` | `tmt0 × 5 + swa` | 42 | 40,139 | +2.82% | **0.00%** |
| `swax6` | `swa × 6` | 23 | 39,037 | +0.00% | **0.00%** |

Unit tests (`test/runtime/test_d51_k_scaling_hnet.py`) verify:
- **Exact `0.0` causal invariance** across all 4 architectures and all `K` partitions, plus `< 1e-4` equivalence with step-by-step `Model.step(..., frozen=True)`.
- **Exact `0.0` inter-stage gradient flow** (`max(abs(grad[earlier_stage])) == 0.0`) across every decoupled boundary for `K = 2, 3, 4, 6`.

### Part 2: Strictly Causal H-Net (`T -> T/2 -> T`, `1.90%` Parameter Spread)

To guarantee exact `0.0` future-token leakage under stride-2 chunking (`CausalStridedDownsample` + `CausalStridedUpsample`), chunk `c` aggregates `(2c, 2c+1)`, and during causal dechunking:
- Even byte `2c` reads shifted chunk `c - 1` (depends strictly on tokens `<= 2c - 1`).
- Odd byte `2c + 1` reads chunk `c` (depends strictly on tokens `<= 2c + 1`).

Unit tests verify exact `0.0` future-token delta when perturbing **both** odd (`idx=5`) and even (`idx=6`) positions across all three modes, exact `0.0` inter-stage gradient flow across `K = 3` boundaries, and `ValidationError` rejection on naive shape-mismatched `(B, T, D)` vs `(B, T/2, D)` DiffusionBlocks inputs.

| H-Net Mode | `K` | Bridge Space | Hidden `dim` | Trainable Params | Delta vs Min |
| --- | ---: | --- | ---: | ---: | ---: |
| `hnet_e2e` | 1 | None (E2E BPTT) | 48 | 66,497 | +1.90% |
| `hnet_env_adapter_k3` | 3 | Full `(B, T, D)` envelope | 38 | 65,257 | +0.00% |
| `hnet_latent_bridge_k3` | 3 | Compressed `(B, T/2, D)` latent | 48 | 66,497 | +1.90% |

---

## Dev Calibration Summary (`DEV_SEEDS = (11, 22, 33)`)

All hyperparameter selection was performed exclusively on `DEV_SEEDS = (11, 22, 33)` on `tmt0x5+swa` + all 3 H-Net modes before freezing:

| Dev Run | Setting | `e2e_k1` BPB | `diff_k3` BPB | `diff_k6` BPB | `hnet_e2e` BPB | `hnet_env_k3` BPB | `hnet_lat_k3` BPB | Finding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dev_cal_v1` | Raw target, `lr=5e-3, bw=1.0, lce=0.25, u=120` | 2.621 | 3.822 | 3.742 | 2.500 | 4.487 | 4.071 | Unnormalized target scale inflated bridge MSE (`1.39–2.24`), drowning CE |
| **`dev_cal_v2` (Selected)** | **Unit-var target norm, `lr=8e-3, bw=0.5, lce=0.5`** | **2.533** | **3.379** | **3.768** | **2.367** | **2.936** | **3.721** | **Target standardization cut bridge MSE `5–10×` and improved `hnet_env_k3` by `-1.551` BPB** |

Frozen held-out configuration (`f636048`): unit-variance per-token bridge target standardization, `lr = 8e-3`, `updates = 120`, `batch_mult = 2`, `diff_bridge_weight = 0.5`, `diff_local_ce_weight = 0.5`, `diff_noise_min = 0.05`, `diff_noise_max = 0.95`.

---

## Frozen Held-Out Results (`HELDOUT_SEEDS = (26401, 26412, 26423, 26434, 26445)`)

Executed **once** on frozen commit `f636048fec6f4df7832ac36f2250fb821d3275c7` (`wall = 1,404.0s`, `workers = 5`, `O_EXCL` lock `runs/held_out_w26_d51_k_hnet.lock`, `140` Part 1 runs + `15` Part 2 runs).

### Part 1: Aggregate 5-Seed `K`-Scaling Table (Mean ± SD)

*Memory-column note:* `Act Mem Proxy (Analytic)` is a deterministic formula (`act_mem_proxy_bytes = max(P) * B * T * D * 4`, scaling to `33.3%` at `K = 3, 4` and `16.7%` at `K = 6` vs `K = 1`), **not** runtime-measured memory; runtime-measured `Peak RSS` (`ru_maxrss`) stayed flat around `85.7 MB` (`76.1–85.7 MB`) at this small test scale (`dim <= 48`).

| Arch | Regime | `K` | Partition | Params | Prose BPB ↓ | Live Recall ↑ | 1-Hop / 2-Hop | Bridge MSE | Grad Var | Act Mem Proxy (Analytic) | Peak RSS (Measured) | Train tok/s ↑ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | 1 | `[6]` | 39,617 | **2.729 ± 0.161** | **33.59 ± 3.83%** | 35.0 / 32.2% | 0.0000 | 6.41 | 403.2 KB | 76.1 MB | **1,240.1** |
| `tmt0` | `diff_k2` | 2 | `[3, 3]` | 39,617 | 4.695 ± 0.696 | 32.03 ± 4.38% | 31.9 / 32.2% | 0.1470 | 162.39 | 201.6 KB | 79.0 MB | 842.0 |
| `tmt0` | `diff_k3` | 3 | `[2, 2, 2]` | 39,617 | 4.751 ± 1.019 | 27.34 ± 3.71% | 22.8 / 31.9% | 0.1383 | 208.41 | 134.4 KB | 85.3 MB | 826.1 |
| `tmt0` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 39,617 | 4.935 ± 1.142 | 30.47 ± 8.32% | 28.1 / 32.8% | 0.1455 | 158.31 | 134.4 KB | 85.7 MB | 490.1 |
| `tmt0` | `diff_k6` | 6 | `[1]*6` | 39,617 | 4.379 ± 0.173 | 25.62 ± 6.52% | 25.9 / 25.3% | 0.1790 | 185.87 | **67.2 KB** | 85.7 MB | 364.5 |
| `tmt0` | `local_ce_k3` | 3 | `[2, 2, 2]` | 39,617 | 3.893 ± 0.681 | 26.09 ± 5.86% | 26.2 / 25.9% | 0.0000 | 186.51 | 134.4 KB | 85.7 MB | 638.9 |
| `tmt0` | `local_ce_k6` | 6 | `[1]*6` | 39,617 | 4.109 ± 0.371 | 30.16 ± 4.51% | 30.3 / 30.0% | 0.0000 | 181.94 | **67.2 KB** | 85.7 MB | 554.3 |
| `gdn` | `e2e_k1` | 1 | `[6]` | 39,561 | **2.156 ± 0.189** | 22.03 ± 1.69% | 21.2 / 22.8% | 0.0000 | 3.83 | 336.0 KB | 85.7 MB | 211.8 |
| `gdn` | `diff_k2` | 2 | `[3, 3]` | 39,561 | 4.807 ± 0.745 | 24.06 ± 4.70% | 26.6 / 21.6% | 0.1672 | 100.33 | 168.0 KB | 85.7 MB | 231.9 |
| `gdn` | `diff_k3` | 3 | `[2, 2, 2]` | 39,561 | 5.092 ± 0.910 | **28.75 ± 4.98%** | 25.6 / 31.9% | 0.1785 | 131.23 | 112.0 KB | 85.7 MB | 439.9 |
| `gdn` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 39,561 | 4.993 ± 0.778 | 27.19 ± 2.89% | 25.0 / 29.4% | 0.1460 | 193.19 | 112.0 KB | 85.7 MB | 428.6 |
| `gdn` | `diff_k6` | 6 | `[1]*6` | 39,561 | 4.951 ± 0.358 | 26.25 ± 3.65% | 24.7 / 27.8% | 0.1513 | 128.19 | **56.0 KB** | 85.7 MB | 388.7 |
| `gdn` | `local_ce_k3` | 3 | `[2, 2, 2]` | 39,561 | 4.859 ± 1.252 | 28.59 ± 3.61% | 27.5 / 29.7% | 0.0000 | 118.56 | 112.0 KB | 85.7 MB | **465.3** |
| `gdn` | `local_ce_k6` | 6 | `[1]*6` | 39,561 | 4.365 ± 0.754 | 25.47 ± 3.93% | 22.5 / 28.4% | 0.0000 | 150.15 | **56.0 KB** | 85.7 MB | 361.0 |
| `tmt0x5+swa` | `e2e_k1` | 1 | `[6]` | 40,139 | **2.873 ± 0.234** | **37.97 ± 4.54%** | 45.0 / 30.9% | 0.0000 | 7.43 | 352.8 KB | 85.7 MB | **2,884.6** |
| `tmt0x5+swa` | `diff_k2` | 2 | `[3, 3]` | 40,139 | 3.955 ± 0.332 | 32.97 ± 6.62% | 31.9 / 34.1% | 0.2960 | 46.68 | 176.4 KB | 85.7 MB | 1,734.3 |
| `tmt0x5+swa` | `diff_k3` | 3 | `[2, 2, 2]` | 40,139 | 3.880 ± 0.597 | 31.56 ± 7.71% | 32.5 / 30.6% | 0.2613 | 69.60 | 117.6 KB | 85.7 MB | 1,480.2 |
| `tmt0x5+swa` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 40,139 | 3.873 ± 0.514 | 35.16 ± 6.25% | 37.2 / 33.1% | 0.2013 | 53.77 | 117.6 KB | 85.7 MB | 1,253.0 |
| `tmt0x5+swa` | `diff_k6` | 6 | `[1]*6` | 40,139 | 3.442 ± 0.174 | 27.66 ± 2.95% | 27.5 / 27.8% | 0.2362 | 57.11 | **58.8 KB** | 85.7 MB | 815.2 |
| `tmt0x5+swa` | `local_ce_k3` | 3 | `[2, 2, 2]` | 40,139 | 3.560 ± 0.352 | 32.50 ± 2.51% | 34.7 / 30.3% | 0.0000 | 76.92 | 117.6 KB | 85.7 MB | 1,469.3 |
| `tmt0x5+swa` | `local_ce_k6` | 6 | `[1]*6` | 40,139 | 4.016 ± 0.548 | 29.06 ± 2.89% | 26.2 / 31.9% | 0.0000 | 77.48 | **58.8 KB** | 85.7 MB | 1,277.2 |
| `swax6` | `e2e_k1` | 1 | `[6]` | 39,037 | **3.473 ± 0.306** | **33.12 ± 6.50%** | 41.6 / 24.7% | 0.0000 | 8.62 | 193.2 KB | 85.7 MB | **2,803.6** |
| `swax6` | `diff_k2` | 2 | `[3, 3]` | 39,037 | 9.011 ± 3.454 | 25.47 ± 2.32% | 25.0 / 25.9% | 0.3207 | 355.66 | 96.6 KB | 85.7 MB | 1,527.8 |
| `swax6` | `diff_k3` | 3 | `[2, 2, 2]` | 39,037 | 7.158 ± 1.577 | 26.41 ± 5.34% | 27.5 / 25.3% | 0.2269 | 292.28 | 64.4 KB | 85.7 MB | 1,308.3 |
| `swax6` | `diff_k4` | 4 | `[2, 1, 1, 2]` | 39,037 | 7.088 ± 1.078 | 31.56 ± 4.96% | 34.1 / 29.1% | 0.2061 | 387.55 | 64.4 KB | 85.7 MB | 1,250.7 |
| `swax6` | `diff_k6` | 6 | `[1]*6` | 39,037 | 5.360 ± 0.708 | 27.50 ± 3.96% | 27.5 / 27.5% | 0.1504 | 205.94 | **32.2 KB** | 85.7 MB | 1,040.5 |
| `swax6` | `local_ce_k3` | 3 | `[2, 2, 2]` | 39,037 | 11.153 ± 10.732 | 28.59 ± 8.09% | 31.9 / 25.3% | 0.0000 | 450.38 | 64.4 KB | 85.7 MB | 1,485.2 |
| `swax6` | `local_ce_k6` | 6 | `[1]*6` | 39,037 | 6.860 ± 0.890 | 30.47 ± 6.20% | 33.1 / 27.8% | 0.0000 | 672.43 | **32.2 KB** | 85.7 MB | 1,275.2 |

### Part 1: Key Holm-Bonferroni Paired Student-$t$ Contrasts (`df = 4`, `m = 8` per Arch/Metric Family)

*Table traceability note:* Each Part 1 `(arch, metric)` Holm-Bonferroni family consists of `m = 8` paired contrasts (`diff_k2 - e2e_k1`, `diff_k3 - e2e_k1`, `diff_k4 - e2e_k1`, `diff_k6 - e2e_k1`, `diff_k4 - diff_k3`, `diff_k6 - diff_k3`, `diff_k3 - local_ce_k3`, and `diff_k6 - local_ce_k6`). The tables below present the primary contrast subset; the complete `m = 8` family rows — including all `diff_k3 vs local_ce_k3` rows (`p_holm >= 0.49` on recurrent stacks) — come from the gitignored held-out JSON artifact (`runs/held_out_w26_d51_k_hnet_f636048.json`, SHA-256 listed below).

#### Prose BPB (`prose_bpb`, lower is better)

| Arch | Contrast | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `diff_k2 - e2e_k1` | **+1.966** | `[+1.133, +2.799]` | `[+0.445, +3.487]` | +6.551 | 0.00281 | **0.01966** | Yes | 5/0/0 |
| `tmt0` | `diff_k3 - e2e_k1` | +2.022 | `[+0.662, +3.382]` | `[-0.354, +4.398]` | +4.128 | 0.01451 | 0.08707 | No | 5/0/0 |
| `tmt0` | `diff_k4 - diff_k3` | +0.184 | `[-0.769, +1.137]` | `[-0.769, +1.137]` | +0.536 | 0.62007 | 0.97067 | No | 2/3/0 |
| `tmt0` | `diff_k6 - e2e_k1` | **+1.650** | `[+1.424, +1.875]` | `[+1.222, +2.077]` | +20.292 | 0.00003 | **0.00028** | Yes | 5/0/0 |
| `gdn` | `diff_k2 - e2e_k1` | **+2.651** | `[+1.587, +3.716]` | `[+0.791, +4.511]` | +6.916 | 0.00229 | **0.01376** | Yes | 5/0/0 |
| `gdn` | `diff_k3 - e2e_k1` | **+2.936** | `[+1.738, +4.133]` | `[+0.950, +4.921]` | +6.807 | 0.00243 | **0.01376** | Yes | 5/0/0 |
| `gdn` | `diff_k4 - e2e_k1` | **+2.836** | `[+1.932, +3.741]` | `[+1.186, +4.487]` | +8.706 | 0.00096 | **0.00671** | Yes | 5/0/0 |
| `gdn` | `diff_k6 - e2e_k1` | **+2.794** | `[+2.452, +3.136]` | `[+2.146, +3.442]` | +22.686 | 0.00002 | **0.00018** | Yes | 5/0/0 |
| `tmt0x5+swa` | `diff_k2 - e2e_k1` | **+1.082** | `[+0.740, +1.424]` | `[+0.434, +1.730]` | +8.782 | 0.00093 | **0.00742** | Yes | 5/0/0 |
| `tmt0x5+swa` | `diff_k3 - e2e_k1` | +1.007 | `[+0.097, +1.917]` | `[-0.502, +2.517]` | +3.072 | 0.03721 | 0.18603 | No | 5/0/0 |
| `tmt0x5+swa` | `diff_k6 - e2e_k1` | **+0.569** | `[+0.315, +0.824]` | `[+0.105, +1.034]` | +6.209 | 0.00342 | **0.02397** | Yes | 5/0/0 |
| `tmt0x5+swa` | `diff_k6 - local_ce_k6` | -0.574 | `[-1.327, +0.178]` | `[-1.743, +0.594]` | -2.120 | 0.10130 | 0.40520 | No | 0/5/0 |
| `swax6` | `diff_k3 - e2e_k1` | **+3.685** | `[+2.019, +5.350]` | `[+0.774, +6.595]` | +6.142 | 0.00356 | **0.02138** | Yes | 5/0/0 |
| `swax6` | `diff_k4 - e2e_k1` | **+3.615** | `[+2.331, +4.899]` | `[+1.272, +5.958]` | +7.818 | 0.00144 | **0.01011** | Yes | 5/0/0 |
| `swax6` | `diff_k6 - e2e_k1` | **+1.887** | `[+1.297, +2.476]` | `[+0.769, +3.004]` | +8.882 | 0.00089 | **0.00710** | Yes | 5/0/0 |

#### Live Recall (`live_recall_choice`, percentage points) & Throughput (`train_tokens_per_sec`)

| Metric | Arch | Contrast | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Recall | `tmt0x5+swa` | `diff_k6 - e2e_k1` | **-10.31 pp** | `[-15.42, -5.21]` | `[-19.99, -0.64]` | -5.608 | 0.00497 | **0.03973** | Yes | 0/5/0 |
| Recall | `tmt0` | `diff_k3 - e2e_k1` | -6.25 pp | `[-11.61, -0.89]` | `[-16.40, +3.90]` | -3.239 | 0.03170 | 0.25361 | No | 0/5/0 |
| Recall | `gdn` | `diff_k3 - e2e_k1` | +6.72 pp | `[+1.42, +12.01]` | `[-2.95, +16.38]` | +3.523 | 0.02439 | 0.17073 | No | 4/1/0 |
| tok/s | `gdn` | `diff_k3 - e2e_k1` | **+228.1** | `[+221.1, +235.2]` | `[+214.8, +241.5]` | +89.726 | <0.00001 | **<0.00001** | Yes | 5/0/0 |
| tok/s | `gdn` | `diff_k4 - diff_k3` | **-11.3** | `[-13.9, -8.8]` | `[-15.0, -7.7]` | -12.331 | 0.00025 | **0.00075** | Yes | 0/5/0 |
| tok/s | `gdn` | `diff_k6 - diff_k3` | **-51.2** | `[-60.0, -42.3]` | `[-64.9, -37.5]` | -16.082 | 0.00009 | **0.00041** | Yes | 0/5/0 |
| tok/s | `tmt0` | `diff_k4 - diff_k3` | **-336.0** | `[-357.4, -314.7]` | `[-369.2, -302.8]` | -43.710 | <0.00001 | **0.00001** | Yes | 0/5/0 |
| tok/s | `tmt0x5+swa` | `diff_k4 - diff_k3` | **-227.2** | `[-266.0, -188.4]` | `[-282.5, -171.9]` | -16.271 | 0.00008 | **0.00025** | Yes | 0/5/0 |
| tok/s | `tmt0x5+swa` | `diff_k6 - diff_k3` | **-665.0** | `[-685.4, -644.6]` | `[-702.3, -627.8]` | -90.461 | <0.00001 | **<0.00001** | Yes | 0/5/0 |
| tok/s | `swax6` | `diff_k4 - diff_k3` | **-57.6** | `[-81.6, -33.5]` | `[-81.6, -33.5]` | -6.646 | 0.00266 | **0.00266** | Yes | 0/5/0 |

---

### Part 2: Aggregate 5-Seed Asymmetric H-Net Table (Mean ± SD)

| Mode | `K` | Dim | Params | Prose BPB ↓ | Live Recall ↑ | Bridge MSE | Grad Var | Act Mem Proxy (Analytic) | Peak RSS (Measured) | Train tok/s ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 1 | 48 | 66,497 | **2.821 ± 0.235** | 28.28 ± 3.47% | 0.0000 | 3.50 | 339.6 KB | 85.7 MB | **2,544.4** |
| `hnet_env_adapter_k3` | 3 | 38 | 65,257 | 3.339 ± 0.488 | **31.56 ± 6.60%** | 0.1685 | 41.40 | **160.6 KB** | 85.7 MB | 1,423.3 |
| `hnet_latent_bridge_k3` | 3 | 48 | 66,497 | 3.887 ± 0.221 | 24.69 ± 4.01% | **0.0228** | **5.55** | 169.8 KB | 85.7 MB | 1,528.1 |

*Part 2 analytic memory proxy & width-confound breakout:* `Act Mem Proxy (Analytic)` is a deterministic formula (`act_mem_proxy_bytes`), **not** runtime-measured memory: `(2T + 6T_c) * B * D * 4` for `hnet_e2e` (`339.6 KB`, `D = 48`), `(2T + 2T_c) * B * D * 4` for `hnet_env_adapter_k3` (`160.6 KB`, `D = 38`, `-52.7%`), and `(T + 3T_c) * B * D * 4` for `hnet_latent_bridge_k3` (`169.8 KB`, `D = 48`, `-50.0%`), where `T_c = (T + 1) // 2`. Runtime-measured `Peak RSS` (`ru_maxrss`) stayed flat at `85.7 MB` across all three modes. Crucially, the `-52.7%` analytic proxy reduction for `hnet_env_adapter_k3` is confounded by hidden width: `D = 38` vs `48` contributes a `38/48 ≈ 0.79×` factor on its own, leaving **`~40%`** (`(2T + 2T_c)/(2T + 6T_c) ≈ 3/5`) attributable to structural `K = 3` partitioning, whereas `hnet_latent_bridge_k3` achieves its `-50.0%` analytic proxy reduction purely from structural partitioning at matched `D = 48`.

### Part 2: Complete Holm-Bonferroni Paired Student-$t$ Contrasts (`df = 4`, `m = 3` per Metric Family)

| Metric | Contrast | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `prose_bpb` | `hnet_env_adapter_k3 - hnet_e2e` | **+0.519** | `[+0.113, +0.924]` | `[+0.008, +1.029]` | +3.553 | 0.02374 | **0.04748** | Yes | 5/0/0 |
| `prose_bpb` | `hnet_latent_bridge_k3 - hnet_e2e` | **+1.066** | `[+0.730, +1.402]` | `[+0.587, +1.545]` | +8.814 | 0.00091 | **0.00274** | Yes | 5/0/0 |
| `prose_bpb` | `hnet_latent_bridge_k3 - hnet_env_adapter_k3` | +0.547 | `[-0.005, +1.100]` | `[-0.005, +1.100]` | +2.751 | 0.05131 | 0.05131 | No | 4/1/0 |
| `live_recall` | `hnet_env_adapter_k3 - hnet_e2e` | +3.28 pp | `[-4.15, +10.71]` | `[-4.15, +10.71]` | +1.226 | 0.28751 | 0.32189 | No | 4/1/0 |
| `live_recall` | `hnet_latent_bridge_k3 - hnet_e2e` | -3.59 pp | `[-7.80, +0.61]` | `[-9.59, +2.41]` | -2.372 | 0.07663 | 0.22989 | No | 1/4/0 |
| `live_recall` | `hnet_latent_bridge_k3 - hnet_env_adapter_k3` | -6.88 pp | `[-17.99, +4.24]` | `[-20.86, +7.11]` | -1.718 | 0.16094 | 0.32189 | No | 1/4/0 |
| `bridge_mse` | `hnet_env_adapter_k3 - hnet_e2e` | **+0.168** | `[+0.085, +0.252]` | `[+0.064, +0.273]` | +5.610 | 0.00496 | **0.00992** | Yes | 5/0/0 |
| `bridge_mse` | `hnet_latent_bridge_k3 - hnet_e2e` | **+0.023** | `[+0.018, +0.028]` | `[+0.016, +0.030]` | +12.513 | 0.00023 | **0.00070** | Yes | 5/0/0 |
| `bridge_mse` | `hnet_latent_bridge_k3 - hnet_env_adapter_k3` | **-0.146** | `[-0.233, -0.059]` | `[-0.233, -0.059]` | -4.642 | 0.00972 | **0.00992** | Yes | 0/5/0 |
| `grad_norm_var` | `hnet_env_adapter_k3 - hnet_e2e` | +37.898 | `[+3.712, +72.085]` | `[-10.871, +86.668]` | +3.078 | 0.03701 | 0.11102 | No | 5/0/0 |
| `grad_norm_var` | `hnet_latent_bridge_k3 - hnet_e2e` | +2.048 | `[-0.506, +4.602]` | `[-0.506, +4.602]` | +2.226 | 0.09000 | 0.11102 | No | 4/1/0 |
| `grad_norm_var` | `hnet_latent_bridge_k3 - hnet_env_adapter_k3` | -35.850 | `[-69.093, -2.607]` | `[-77.702, +6.001]` | -2.994 | 0.04017 | 0.11102 | No | 0/5/0 |
| `train_tok/s` | `hnet_env_adapter_k3 - hnet_e2e` | **-1,121.2** | `[-1,314.5, -927.8]` | `[-1,397.0, -845.3]` | -16.099 | 0.00009 | **0.00026** | Yes | 0/5/0 |
| `train_tok/s` | `hnet_latent_bridge_k3 - hnet_e2e` | **-1,016.4** | `[-1,249.2, -783.6]` | `[-1,309.5, -723.3]` | -12.122 | 0.00027 | **0.00053** | Yes | 0/5/0 |
| `train_tok/s` | `hnet_latent_bridge_k3 - hnet_env_adapter_k3` | **+104.8** | `[+4.3, +205.3]` | `[+4.3, +205.3]` | +2.895 | 0.04435 | **0.04435** | Yes | 5/0/0 |

---

## Honest Negatives, Nulls & Trade-Offs

1. **Decoupled training does not match E2E BPTT quality at ~40K–66K scale:** Across all 4 Part 1 architectures and both Part 2 H-Net workarounds, `e2e_k1` / `hnet_e2e` remains the prose BPB leader in raw paired win/loss counts (`5/5` seeds everywhere, though not every Part 1 contrast reaches Holm significance at `df = 4`, `m = 8` — e.g., `tmt0 diff_k3 - e2e_k1` `p_holm = 0.08707` and `tmt0x5+swa diff_k3 - e2e_k1` `p_holm = 0.18603`). Decoupling is strictly a **memory / pipeline-parallelism / sequential-scan-speed trade-off**, not a free quality win.
2. **Short update budget (`120` updates, `batch_mult = 2`) keeps live recall below saturation (`22%–38%`):** At `120` updates (~36K tokens), even `e2e_k1` on `tmt0x5+swa` (`37.97%`, 1-hop `45.0%`) has not yet crossed the sharp induction phase transition seen at `260 × 3` updates in Wave 25. Recall contrasts beyond `tmt0x5+swa diff_k6 - e2e_k1` (`-10.31 pp`, `p_holm = 0.03973`) are mostly null (`p_holm > 0.14`) and should not be over-interpreted.
3. **DiffusionBlocks vs Greedy Local-CE:** On recurrent stacks (`tmt0`, `gdn`, `tmt0x5+swa`), `diff_k3` did not outperform `local_ce_k3` on prose BPB (`p_holm >= 0.49`, null — from the complete `m = 8` Part 1 Holm family in the gitignored held-out JSON artifact `runs/held_out_w26_d51_k_hnet_f636048.json`, while the tables above show the primary contrast subset). DiffusionBlocks' clearest stabilization advantage appeared on pure-attention `swax6`, where `local_ce_k3` suffered a catastrophic outlier (`11.153 ± 10.732`) while `diff_k3` stayed bounded (`7.158 ± 1.577`).
4. **Measured Peak RSS vs Analytic Activation-Memory Proxy & H-Net Width Confound:** Process-level `ru_maxrss` (`76–86 MB`, flat around `85.7 MB`) is dominated by Python + MLX runtime overhead at `dim <= 48` and stays flat across `K` and H-Net modes; the `act_mem_proxy_bytes` metric (Part 1: `max(P) * B * T * D * 4`; Part 2: `(2T + 6T_c)`, `(2T + 2T_c)`, and `(T + 3T_c)` times `B * D * 4`) is a deterministic analytic formula rather than runtime-measured memory. In Part 2, the `-52.7%` analytic proxy drop for `hnet_env_adapter_k3` includes a `dim = 38` vs `48` (`~0.79×`) width confound leaving `~40%` attributable to structural partitioning, whereas `hnet_latent_bridge_k3` (`dim = 48`) gets `-50.0%` purely structurally.
5. **Latent-Space Bridge MSE Paradox:** Low latent denoising MSE (`0.0228` in `hnet_latent_bridge_k3`) is **not** a sufficient proxy for downstream byte-level BPB (`3.887`); bridging directly in compressed `T/2` space without periodic full-resolution byte-boundary alignment underperforms `hnet_env_adapter_k3` (`3.339` BPB).

---

## Reproducibility Commands

```bash
# 1. Environment (Host R WSL1 CPU)
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp

# 2. Full unit test suite
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# 3. Dev calibration (DEV_SEEDS = 11,22,33)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_k_scaling_hnet.py \
  --mode dev --out runs/dev_cal_v2.json --workers 3 --arches tmt0x5+swa \
  --updates 160 --lr 0.008 --diff-bridge-weight 0.5 --diff-local-ce-weight 0.5

# 4. Single-attempt frozen held-out run (HELDOUT_SEEDS = 26401,26412,26423,26434,26445)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_k_scaling_hnet.py \
  --mode held_out --out runs/held_out_w26_d51_k_hnet_f636048.json \
  --lock runs/held_out_w26_d51_k_hnet.lock --workers 5
```

---

## Frozen Artifacts & LF-Normalized SHA-256 Digests

- **Freeze commit SHA:** `f636048fec6f4df7832ac36f2250fb821d3275c7`
- **Post-freeze code/test diff:** `git diff --binary f636048fec6f4df7832ac36f2250fb821d3275c7..HEAD -- src/ test/` is strictly **`0` bytes**.
- **Digest convention:** Tracked source/test/script digests are LF-normalized git-blob SHA-256s (`git show f636048fec6f4df7832ac36f2250fb821d3275c7:<path> | sha256sum`).

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/runtime/d51_k_scaling_hnet.py` | `c7f13eb7f1e4a2475f3a3e2a47ab1f088e3ff7a38db13d88eacc14d156f46b9b` |
| `scripts/run_d51_k_scaling_hnet.py` | `5ef331d97a7123e991558bc1e963aa287a8912a036296b65f2288bc4c51abf03` |
| `test/runtime/test_d51_k_scaling_hnet.py` | `084e89e3252f1ff458b421aa0593d18c8dcf8b3e151563b0955f5ddc5e67a27e` |
| `runs/held_out_w26_d51_k_hnet_f636048.json` *(gitignored)* | `1a901a3b4b3944b54283de43d57d3d679970c4120398923f6b84f29638092614` |
| `runs/held_out_w26_d51_k_hnet.lock` *(gitignored)* | `cd3fbca694d6183096af0d8d6f8ea3c3bb53546a06e866c9ea570fbc68fe2881` |
| `runs/dev_cal_v1.json` *(gitignored)* | `41fb56141ec33cccb4bd033c87a8c820f267caf7051994cc5438f04997bd468f` |
| `runs/dev_cal_v2.json` *(gitignored)* | `2e73717ffe1646f56316cda10cad4545527fadc931fc2f951538ec48f2b86711` |
