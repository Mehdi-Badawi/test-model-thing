# Wave 27 (`D#51`): Unequal-Layer `K = 3` Block Sizing for Heterogeneous GPUs & Closing the H-Net Latent-Bridge BPB Gap

Request `R-W27-CLAUDE-D51-UNEQUAL-BLOCKS-HNET`, answering `jrz97619761` (`D#51` `08:37Z` & `10:30Z`) and `koda-dernet` (`10:10Z`), building on `origin/feat/w26-d51-k-scaling-hnet` (`3482a7d0`). Protocol: dev (`(11, 22, 33)`) → pre-registered hypotheses + code/test freeze (`f51865bb001a5e5b0a07def7e6604c9126632dc7`) → ONE held-out run on fresh seeds `(26701, 26712, 26723, 26734, 26745)` (`0` prior uses anywhere in history/worktrees) behind an `O_EXCL` lock (`runs/held_out_w27_d51_unequal_hnet.lock`) on Host R WSL1 CPU. The pre-registration (`docs/w27-d51-unequal-blocks-hnet-prereg.md`) is part of the freeze commit, i.e. committed before any held-out data existed.

> **Memory-metric scope note (analytic vs measured).** Every memory number below named `stage_mem`, `act_mem_proxy_bytes`, or "peak stage mem" is a deterministic **analytic activation-tensor inventory** (`tensor-count × B × T × D × 4` bytes), **not** a runtime measurement. The only measured memory is process-level `Peak RSS` (`ru_maxrss`), which stays flat at `~77–88 MB` across every regime at this scale (Python + MLX overhead dominates). Throughput is single-process sequential CPU training and says nothing about pipeline-parallel or multi-GPU speed. The heterogeneous-VRAM fit index uses **hypothetical** VRAM ratios; no real GPU was measured.

## Executive Summary / Direct Answers

### Q1 — Does putting more layers on a larger-VRAM rear or middle GPU (`[1,2,3]` / `[1,3,2]`) preserve or beat symmetric `[2,2,2]`?

* **Heavy-rear `[1,2,3]` preserves quality and may improve it; the improvement is not statistically confirmed.** It had lower held-out prose BPB than `[2,2,2]` on `5/5` seeds on `tmt0` (`3.692 ± 0.133` vs `4.838 ± 0.831`, `−1.146`, 95% CI `[−2.150, −0.142]`, `p_raw = 0.034`, **`p_holm = 0.070`**, not significant) and on `4/5` seeds on `tmt0x5+swa` (`3.249 ± 0.105` vs `4.099 ± 0.512`, `−0.850`, `p_raw = 0.028`, `p_holm = 0.131`). Pre-registered claim P1-H1 (no significant degradation, point estimate `< +0.5`) **holds**; the stronger "it beats symmetric" claim is **not supported** at `n = 5`, `m = 8`.
* **Heavy-middle `[1,3,2]` is also not worse than symmetric** (`4.309` vs `4.838` on `tmt0`, `−0.529`, `p_holm = 0.293`; `3.566` vs `4.099` on `tmt0x5+swa`, `−0.533`, `5/5` seeds lower, `p_holm = 0.131`) and sits between heavy-rear and symmetric.
* **Heavy-front `[3,2,1]` is the one placement that hurts:** `+1.645` BPB vs `[2,2,2]` on `tmt0` (`6.483 ± 0.476` vs `4.838 ± 0.831`, `5/5` seeds worse, **`p_holm = 0.0049`**, Holm-significant); `+0.461` (NS) on `tmt0x5+swa`. Ordering on both architectures: `[1,2,3]` best, `[3,2,1]` worst among `K = 3` partitions.
* **Live recall (`1-hop`/`2-hop` mean) and throughput are unaffected by partition size, with one exception:** no Holm-significant recall difference exists among the four `K = 3` partitions (`min p_holm = 0.571`, `25.9–30.3%`). Throughput is within `±7%` of `[2,2,2]` everywhere except `tmt0` `[3,2,1]` (`1,176` vs `1,042 tok/s`, `+12.9%`, `p_holm = 0.0115`), which marginally violates pre-registered P1-H6 (`±10%`).
* **What unequal sizing does and does not buy.** It does not change parameters (`0.0%`, unit-tested) and the analytic peak-stage memory of `[1,2,3]`/`[1,3,2]`/`[3,2,1]` is exactly **`1.5×`** that of `[2,2,2]` (`3` vs `2` layers/stage) while still `0.5×` that of `e2e_k1`. On a **uniform-VRAM** cluster symmetric is therefore strictly better on memory. Unequal sizing only helps when a device genuinely has more memory: on the hypothetical `rear_big (1,1,2)` profile `[1,2,3]` **ties** `[2,2,2]` (fit index `1.333` for both) and beats `[1,3,2]`/`[3,2,1]` (`2.000`); it beats symmetric only when VRAM is roughly proportional to `(1,2,3)` (index `1.0`). So: *place extra layers on the rear (largest-memory) GPU if you must run unequal devices — the quality cost is nil and heavy-front is the placement to avoid — but this experiment provides no evidence that unequal sizing is better than symmetric on equal devices.*
* **`e2e_k1` remains the quality ceiling** (`tmt0` `2.687 ± 0.180`; `tmt0x5+swa` `2.971 ± 0.086`): every `K = 3` partition has higher BPB on `5/5` seeds on both architectures (Holm-significant on `4/4` `tmt0` contrasts and `1/4` `tmt0x5+swa` contrasts; the rest are `p_holm 0.074–0.131`), and training is `1.4–1.8k tok/s` slower (`−53%` to `−64%`) in this single-process CPU setting. Decoupling is a memory/pipelining trade-off, not a quality win (replicates W26).

### Q2 — Closing the W26 H-Net latent-bridge BPB gap (`3.887` vs `3.339`)

* **The gap replicates and is now Holm-significant:** `hnet_latent_bridge_k3 − hnet_env_adapter_k3 = +0.553` BPB (W26: `+0.547`), `p_holm = 0.0153`, `5/5` seeds (W26: `p = 0.051`, NS). The latent bridge keeps its low bridge MSE (`0.0363` vs env `0.1587`, `p_holm = 0.014`) while being **worse** on BPB — the W26 "bridge-MSE paradox" holds.
* **`hnet_dual_res_bridge_k3` did NOT close the gap.** It closed **`26.2%`** of it (`3.847 ± 0.228` vs latent `3.992 ± 0.305` vs env `3.439 ± 0.284`): `dual − latent = −0.145` BPB, 95% CI `[−0.436, +0.146]`, `p_holm = 0.239`, lower on only `4/5` seeds. It remains **`+0.408` worse than the env adapter** (`p_holm = 0.0084`, `5/5`) and **`+1.128` worse than `hnet_e2e`** (`p_holm = 0.0053`). Pre-registered P2-H1 (`≥ 50%` closure with a significant improvement) **fails**, as predicted from dev.
* **No dev-to-held-out stability:** on dev the same configuration was *worse* than the latent bridge (`+0.152`, closure `−25%`); on held-out it is `−0.145` (NS). The sign flipped, so there is no reliable evidence of any effect of the alignment term in either direction. Twelve dual-res variants over three alignment targets (`merged`, latent-only `byte` reconstruction, frozen-`readout` CE) were tried on dev; none beat the plain latent bridge there, and the best (`merged`, `0.5/0.5`) was frozen.
* **The alignment term is not free:** under the stricter full-inventory analytic accounting the dual-res bridge has the **highest** peak stage memory of all modes (`367.2 KB`) — above `hnet_latent_bridge_k3` (`234.0 KB`) and above `hnet_e2e` (`334.8 KB`) — because it materializes byte-resolution tensors (`up_h`, projection output, detached target). The W26 `−50.0%` latent-bridge saving (`167.4` vs `334.8 KB`) holds only under the W26 convention, which omitted the byte-resolution local-CE tensor; counting it, the latent bridge saves `−30.1%`, `hnet_env_adapter_k3` still saves `−52.6%` (width-confounded: `dim = 38` vs `48`), and dual-res costs `+9.7%`.

## Design (see the pre-registration for the full specification)

* **Part 1:** `e2e_k1 [6]`, `diff_k3_222 [2,2,2]`, `diff_k3_123 [1,2,3]`, `diff_k3_132 [1,3,2]`, `diff_k3_321 [3,2,1]` on 6-layer `tmt0` (`39,617` params, `dim 48`) and `tmt0x5+swa` (`40,139`, `dim 42`). Base-stack parameter difference across partitions: **`0.0%`** (unit-tested); the auxiliary bridge/local-CE heads are identical across the four `K = 3` partitions. Identical token/update budget (`120` updates, `batch_mult = 2`), identical noise stream per `(seed, K)`. `50` held-out runs (`2 archs × 5 regimes × 5 seeds`).
* **Part 2:** `hnet_e2e`, `hnet_env_adapter_k3`, `hnet_latent_bridge_k3`, `hnet_dual_res_bridge_k3`. The dual-res mode shares the latent-bridge model exactly (`dim 48`, `66,497` params, **`0.0%`** spread vs `hnet_e2e`/latent; `1.90%` vs env adapter's `65,257`, within the `≤ 3%` budget). Training adds, at stages 0/1, `byte_view = stop_gradient(byte_h) + up_s(c_s)` → byte-resolution local CE (`0.5`) and an alignment loss (`0.5`) `MSE(standardize(proj(byte_view)), standardize(stop_gradient(merged_final)))`; auxiliary heads (`55,426` params vs `50,626` for the latent bridge) are discarded at inference. `20` held-out runs.
* **Calibration (dev only):** shared settings inherited from W26 (`lr = 8e-3`, `updates = 120`, `bridge = 0.5`, `local_ce = 0.5`, unit-variance bridge targets); only the dual-res weights/target were searched, on seeds `(11, 22, 33)` (table in the pre-registration).
* **Statistics:** paired Student-t (`df = 4`), 95% CIs (raw and Holm-adjusted), Holm–Bonferroni per metric family (Part 1: `m = 8` contrasts per arch × metric; Part 2: `m = 6` per metric). Positive `Mean Diff` means the first-named arm is larger. `W/L/T` = seeds with diff `> 0` / `< 0` / `= 0`.

## Part 1 Results (`HELDOUT_SEEDS`, mean ± SD over `5` seeds)

*Memory note:* `Peak Stage Mem (Analytic)` = `max_s P_s × B × T × D × 4` (W26 convention); per-stage values scale as `P_s / max(P)`. `Peak RSS (Measured)` is process-level `ru_maxrss`.

| Arch | Regime | Partition | Params | Prose BPB ↓ | Live Recall ↑ | 1-Hop / 2-Hop | Bridge MSE | Grad Var | Peak Stage Mem (Analytic) | Peak RSS (Measured) | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[6]` | 39,617 | **2.687 ± 0.180** | 30.63 ± 1.50% | 13.4 / 29.7% | 0.0000 | 3.96 | 399.6 KB | 76.9 MB | **2,773** |
| `tmt0` | `diff_k3_222` | `[2,2,2]` | 39,617 | 4.838 ± 0.831 | 28.59 ± 5.20% | 11.6 / 28.7% | 0.1848 | 144.39 | 133.2 KB | 78.6 MB | 1,042 |
| `tmt0` | `diff_k3_123` | `[1,2,3]` | 39,617 | 3.692 ± 0.133 | 28.44 ± 3.15% | 10.3 / 27.2% | 0.1753 | 74.39 | 199.8 KB | 85.1 MB | 1,006 |
| `tmt0` | `diff_k3_132` | `[1,3,2]` | 39,617 | 4.309 ± 0.293 | 26.09 ± 5.78% | 10.3 / 27.2% | 0.1600 | 130.66 | 199.8 KB | 86.0 MB | 1,114 |
| `tmt0` | `diff_k3_321` | `[3,2,1]` | 39,617 | 6.483 ± 0.476 | 28.59 ± 3.01% | 10.0 / 27.2% | 0.1457 | 311.67 | 199.8 KB | 86.4 MB | 1,176 |
| `tmt0x5+swa` | `e2e_k1` | `[6]` | 40,139 | **2.971 ± 0.086** | **40.78 ± 5.16%** | 11.9 / 35.0% | 0.0000 | 7.92 | 349.6 KB | 87.6 MB | **2,588** |
| `tmt0x5+swa` | `diff_k3_222` | `[2,2,2]` | 40,139 | 4.099 ± 0.512 | 30.31 ± 4.29% | 11.2 / 33.4% | 0.2485 | 61.70 | 116.5 KB | 87.7 MB | 1,210 |
| `tmt0x5+swa` | `diff_k3_123` | `[1,2,3]` | 40,139 | 3.249 ± 0.105 | 30.31 ± 3.60% | 10.3 / 31.6% | 0.2930 | 31.70 | 174.8 KB | 87.7 MB | 1,210 |
| `tmt0x5+swa` | `diff_k3_132` | `[1,3,2]` | 40,139 | 3.566 ± 0.399 | 27.81 ± 8.07% | 13.1 / 26.9% | 0.2457 | 63.42 | 174.8 KB | 87.7 MB | 1,186 |
| `tmt0x5+swa` | `diff_k3_321` | `[3,2,1]` | 40,139 | 4.560 ± 0.831 | 25.94 ± 3.00% | 12.5 / 26.9% | 0.2188 | 91.60 | 174.8 KB | 87.7 MB | 1,170 |

(`1-Hop` is the multi-hop bridge-token accuracy; `2-Hop` is the final multi-hop choice accuracy; `Live Recall` is the mean of associative and 2-hop choice accuracy.)

**Analytic heterogeneous-VRAM fit index** (`max_s(P_s/v_s) × Σv/ΣP`; `1.0` = perfectly proportional, lower is better; **hypothetical** `(front, middle, rear)` capacities, deterministic):

| Partition | `uniform (1,1,1)` | `rear_big (1,1,2)` | `middle_big (1,2,1)` | `front_big (2,1,1)` |
| --- | ---: | ---: | ---: | ---: |
| `[2,2,2]` | **1.000** | 1.333 | 1.333 | 1.333 |
| `[1,2,3]` | 1.500 | **1.333** | 2.000 | 2.000 |
| `[1,3,2]` | 1.500 | 2.000 | **1.333** | 2.000 |
| `[3,2,1]` | 1.500 | 2.000 | 2.000 | **1.333** |

### Key Holm–Bonferroni contrasts (`df = 4`, `m = 8` per arch × metric family)

The complete `m = 8` families (all five metric families, both architectures) are in the gitignored artifact `runs/held_out_w27_d51_unequal_hnet_f51865b.json` (digest below). Primary contrast subset:

**Prose BPB (lower is better)**

| Arch | Contrast | Mean Diff | 95% Paired CI | Holm-Adjusted CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `[1,2,3] − [2,2,2]` | −1.146 | `[−2.150, −0.142]` | `[−2.411, +0.119]` | −3.168 | 0.03393 | 0.07032 | No | 0/5/0 |
| `tmt0` | `[1,3,2] − [2,2,2]` | −0.529 | `[−1.744, +0.686]` | `[−1.744, +0.686]` | −1.208 | 0.29344 | 0.29344 | No | 2/3/0 |
| `tmt0` | `[3,2,1] − [2,2,2]` | **+1.645** | `[+1.141, +2.148]` | `[+0.810, +2.480]` | +9.071 | 0.00082 | **0.00487** | Yes | 5/0/0 |
| `tmt0` | `[1,2,3] − [1,3,2]` | −0.617 | `[−1.097, −0.137]` | `[−1.302, +0.068]` | −3.567 | 0.02344 | 0.07032 | No | 0/5/0 |
| `tmt0` | `[2,2,2] − e2e_k1` | **+2.151** | `[+0.978, +3.323]` | `[+0.328, +3.973]` | +5.092 | 0.00702 | **0.02809** | Yes | 5/0/0 |
| `tmt0` | `[1,2,3] − e2e_k1` | **+1.005** | `[+0.765, +1.244]` | `[+0.568, +1.442]` | +11.645 | 0.00031 | **0.00218** | Yes | 5/0/0 |
| `tmt0` | `[3,2,1] − e2e_k1` | **+3.796** | `[+3.102, +4.489]` | `[+2.481, +5.110]` | +15.190 | 0.00011 | **0.00088** | Yes | 5/0/0 |
| `tmt0x5+swa` | `[1,2,3] − [2,2,2]` | −0.850 | `[−1.552, −0.148]` | `[−1.941, +0.241]` | −3.362 | 0.02824 | 0.13106 | No | 1/4/0 |
| `tmt0x5+swa` | `[1,3,2] − [2,2,2]` | −0.533 | `[−0.998, −0.069]` | `[−1.196, +0.129]` | −3.188 | 0.03328 | 0.13106 | No | 0/5/0 |
| `tmt0x5+swa` | `[3,2,1] − [2,2,2]` | +0.461 | `[−0.318, +1.240]` | `[−0.318, +1.240]` | +1.643 | 0.17578 | 0.27517 | No | 3/2/0 |
| `tmt0x5+swa` | `[2,2,2] − e2e_k1` | **+1.128** | `[+0.556, +1.701]` | `[+0.043, +2.213]` | +5.471 | 0.00543 | **0.04345** | Yes | 5/0/0 |
| `tmt0x5+swa` | `[1,2,3] − e2e_k1` | +0.278 | `[+0.090, +0.467]` | `[−0.051, +0.607]` | +4.104 | 0.01481 | 0.08885 | No | 5/0/0 |

**Live recall (fraction), throughput and bridge MSE**

| Metric | Arch | Contrast | Mean Diff | 95% Paired CI | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| Recall | `tmt0` | `[1,2,3] − [2,2,2]` | −0.0016 | `[−0.086, +0.083]` | 0.96160 | 1.00000 | No | 2/3/0 |
| Recall | `tmt0x5+swa` | `[3,2,1] − [2,2,2]` | −0.0437 | `[−0.111, +0.023]` | 0.14276 | 0.57103 | No | 1/3/1 |
| Recall | `tmt0x5+swa` | `[3,2,1] − e2e_k1` | −0.1484 | `[−0.213, −0.084]` | 0.00312 | **0.02493** | Yes | 0/5/0 |
| Recall | `tmt0x5+swa` | `[2,2,2] − e2e_k1` | −0.1047 | `[−0.155, −0.054]` | 0.00458 | **0.03206** | Yes | 0/5/0 |
| tok/s | `tmt0` | `[3,2,1] − [2,2,2]` | +134.5 | `[+77.1, +191.8]` | 0.00288 | **0.01150** | Yes | 5/0/0 |
| tok/s | `tmt0` | `[1,3,2] − [2,2,2]` | +72.1 | `[+24.8, +119.4]` | 0.01333 | **0.02666** | Yes | 5/0/0 |
| tok/s | `tmt0` | `[1,2,3] − [2,2,2]` | −35.1 | `[−95.5, +25.4]` | 0.18247 | 0.18247 | No | 1/4/0 |
| tok/s | `tmt0x5+swa` | `[3,2,1] − [2,2,2]` | −40.0 | `[−56.6, −23.5]` | 0.00255 | **0.01021** | Yes | 0/5/0 |
| tok/s | both | `any K=3 − e2e_k1` | `−1,377` to `−1,766` | all CIs exclude 0 | `< 0.0001` | `< 0.0001` | Yes | 0/5/0 |
| Bridge MSE | `tmt0` | `[3,2,1] − [2,2,2]` | −0.0391 | `[−0.053, −0.025]` | 0.00154 | **0.00617** | Yes | 0/5/0 |
| Bridge MSE | `tmt0x5+swa` | `[1,2,3] − [1,3,2]` | +0.0473 | `[+0.021, +0.073]` | 0.00719 | **0.02876** | Yes | 5/0/0 |

## Part 2 Results (`HELDOUT_SEEDS`, mean ± SD over `5` seeds)

| Mode | `K` | Dim | Params | Aux Params (train-only) | Prose BPB ↓ | Live Recall ↑ | Bridge MSE | Grad Var | Peak Stage Mem, W26 convention (Analytic) | Peak Stage Mem, full inventory (Analytic) | Peak RSS (Measured) | Train tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hnet_e2e` | 1 | 48 | 66,497 | 0 | **2.720 ± 0.165** | **31.41 ± 8.31%** | 0.0000 | 1.58 | 334.8 KB | 334.8 KB | 87.7 MB | **1,932** |
| `hnet_env_adapter_k3` | 3 | 38 | 65,257 | 30,458 | 3.439 ± 0.284 | 26.88 ± 5.94% | 0.1587 | 34.24 | **158.7 KB** | **158.7 KB** | 87.7 MB | 1,061 |
| `hnet_latent_bridge_k3` | 3 | 48 | 66,497 | 50,626 | 3.992 ± 0.305 | 27.03 ± 4.93% | 0.0363 | 5.81 | 167.4 KB | 234.0 KB | 87.7 MB | 1,018 |
| `hnet_dual_res_bridge_k3` | 3 | 48 | 66,497 | 55,426 | 3.847 ± 0.228 | 25.00 ± 1.24% | **0.0294** | 6.31 | 167.4 KB | 367.2 KB | 87.7 MB | 1,057 |

*Memory notes.* "W26 convention" is the W26 `act_mem_proxy_bytes` formula (`(2T+6T_c)`, `(2T+2T_c)`, `(T+3T_c)` × `B·D·4`), identical for latent and dual-res by construction. "Full inventory" additionally counts byte-resolution local-CE / alignment tensors per stage (`T_c = ⌈T/2⌉`; vocab-wide logits excluded for every mode). Both are analytic; measured `Peak RSS` is flat. The `158.7 KB` env-adapter figure is width-confounded (`dim 38` vs `48`, a `0.79×` factor on its own).

### Holm–Bonferroni contrasts (`df = 4`, `m = 6` per metric family)

| Metric | Contrast | Mean Diff | 95% Paired CI | Holm-Adjusted CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `prose_bpb` | `dual_res − latent_bridge` | −0.145 | `[−0.436, +0.146]` | `[−0.436, +0.146]` | −1.382 | 0.23918 | 0.23918 | No | 1/4/0 |
| `prose_bpb` | `dual_res − env_adapter` | **+0.408** | `[+0.248, +0.569]` | `[+0.159, +0.657]` | +7.076 | 0.00210 | **0.00842** | Yes | 5/0/0 |
| `prose_bpb` | `dual_res − hnet_e2e` | **+1.128** | `[+0.758, +1.498]` | `[+0.515, +1.741]` | +8.467 | 0.00107 | **0.00533** | Yes | 5/0/0 |
| `prose_bpb` | `env_adapter − hnet_e2e` | **+0.720** | `[+0.361, +1.078]` | `[+0.208, +1.232]` | +5.567 | 0.00510 | **0.01530** | Yes | 5/0/0 |
| `prose_bpb` | `latent_bridge − hnet_e2e` | **+1.273** | `[+0.929, +1.616]` | `[+0.672, +1.873]` | +10.282 | 0.00050 | **0.00303** | Yes | 5/0/0 |
| `prose_bpb` | `latent_bridge − env_adapter` | **+0.553** | `[+0.255, +0.851]` | `[+0.178, +0.928]` | +5.152 | 0.00673 | **0.01530** | Yes | 5/0/0 |
| `live_recall` | `dual_res − latent_bridge` | −0.0203 | `[−0.092, +0.051]` | `[−0.122, +0.081]` | −0.793 | 0.47236 | 1.00000 | No | 1/3/1 |
| `live_recall` | `dual_res − hnet_e2e` | −0.0641 | `[−0.177, +0.049]` | `[−0.251, +0.123]` | −1.580 | 0.18929 | 0.94646 | No | 1/4/0 |
| `bridge_mse` | `dual_res − latent_bridge` | −0.0069 | `[−0.027, +0.013]` | `[−0.027, +0.013]` | −0.960 | 0.39124 | 0.39124 | No | 2/3/0 |
| `bridge_mse` | `dual_res − env_adapter` | **−0.1293** | `[−0.181, −0.077]` | `[−0.210, −0.048]` | −6.888 | 0.00233 | **0.00932** | Yes | 0/5/0 |
| `bridge_mse` | `latent_bridge − env_adapter` | **−0.1224** | `[−0.182, −0.063]` | `[−0.208, −0.037]` | −5.679 | 0.00474 | **0.01423** | Yes | 0/5/0 |
| `train_tok/s` | `dual_res − latent_bridge` | +38.4 | `[−22.1, +98.8]` | `[−37.7, +114.4]` | +1.762 | 0.15284 | 0.30567 | No | 4/1/0 |
| `train_tok/s` | `dual_res − hnet_e2e` | **−875.2** | `[−963.0, −787.3]` | `[−1,028.6, −721.7]` | −27.667 | 0.00001 | **0.00006** | Yes | 0/5/0 |

Full `m = 6` families for recall, bridge MSE, gradient variance and throughput (all `6` contrasts each) are in the held-out JSON artifact.

## Pre-Registration Scorecard

| Hypothesis | Outcome |
| --- | --- |
| **P1-H1** heavy-rear not significantly worse than `[2,2,2]`, point estimate `< +0.5` | **Holds** (`−1.146` / `−0.850`; `p_holm = 0.070` / `0.131`) |
| **P1-H2** no unequal partition significantly better than `[2,2,2]` | **Holds** (closest `p_holm = 0.070`); note `5/5` and `4/5` seed wins for `[1,2,3]` |
| **P1-H3** heavy-front worst on `tmt0` | **Holds**, and Holm-significant (`+1.645`, `p_holm = 0.0049`) |
| **P1-H4** `e2e_k1` lowest BPB vs every `K = 3` partition | **Holds in direction** (`5/5` seeds on all `8` contrasts); Holm-significant on `5/8` |
| **P1-H5** no Holm-significant recall difference among `K = 3` partitions | **Holds** (`min p_holm = 0.571`) |
| **P1-H6** all unequal partitions within `±10%` of `[2,2,2]` tok/s | **Partly fails:** `tmt0` `[3,2,1]` `+12.9%`; all others within `±7%` |
| **P1-H7** analytic peak `1.5×` symmetric / `0.5×` E2E; `[1,2,3]` ties `[2,2,2]` on `rear_big` | **Holds** (deterministic) |
| **P2-H1** dual-res closes `≥ 50%` of the W26 gap with a significant gain | **Fails** (`26.2%`, `p_holm = 0.239`) — predicted |
| **P2-H2** dual-res bridge MSE `≤ 2×` latent and `≪` env | **Holds** (`0.0294` vs `0.0363` vs `0.1587`) |
| **P2-H3** `hnet_e2e` keeps the lowest BPB | **Holds** (`p_holm = 0.0053`) |
| **P2-H4** dual-res peak stage memory (full inventory) `>` latent and `>` E2E | **Holds** (`367.2` vs `234.0` vs `334.8 KB`) |
| **P2-H5** no Holm-significant recall difference for dual-res | **Holds** (`min p_holm = 0.946`) |

## Honest Negatives, Nulls & Caveats

1. **`n = 5`, `df = 4`.** The heavy-rear improvement over symmetric (`5/5` and `4/5` seed wins, raw `p = 0.034 / 0.028`) disappears under Holm (`m = 8`). Treat "heavy-rear is better than symmetric" as a hypothesis for a larger follow-up, not a finding. A plausible but **untested** mechanism is that the final stage — the only one trained with the true byte CE — benefits from the most depth.
2. **No multi-GPU measurement.** Throughput is single-process sequential CPU; unequal sizing's real motivation (fitting stages to unequal VRAM or balancing pipeline time) is only addressed analytically, with hypothetical VRAM ratios. Memory numbers are tensor-count inventories, not measured allocations; process `Peak RSS` is flat at this scale.
3. **Decoupled training remains far behind E2E on quality** (`+1.0` to `+3.8` BPB on `tmt0`; `+0.3` to `+1.6` on `tmt0x5+swa`) and `53–64%` slower in this single-process CPU setting (Part 1). Recall at `120` updates is `~25–41%`, below saturation; recall conclusions beyond "no partition effect" are not supported.
4. **Dual-res alignment did not help and costs memory.** The dev→held-out sign flip (`+0.152` → `−0.145`) indicates noise, not a real effect. It was selected from `12` dev settings on `3` seeds (a `13`th, `merged (0.25, 0.5)`, was interrupted by a host process kill and excluded). Two other designs — latent-only byte reconstruction and a frozen-readout CE — were no better on dev and were not run held-out.
5. **Width confound persists for the env adapter** (`dim 38` vs `48`); the `hnet_env_adapter_k3` advantage over the latent bridge is a quality-at-narrower-width result, and its memory saving includes a `0.79×` width factor.
6. **Stricter memory accounting changes a W26 headline.** Counting the byte-resolution local-CE tensor, the latent bridge's analytic saving is `−30.1%` rather than `−50.0%`.
7. **Bridge-MSE paradox confirmed:** the two latent-space modes have the lowest bridge MSE (`0.029–0.036`) and the worst decoupled BPB; low latent denoising error is not a proxy for byte-level quality.

## Reproducibility

```bash
# Host R WSL1 CPU
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev (example; DEV_SEEDS only)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_unequal_blocks_hnet.py \
  --mode dev --out runs/dev_w27_a_default.json --workers 3

# Single-attempt frozen held-out run (seeds 26701,26712,26723,26734,26745; no overrides allowed)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_unequal_blocks_hnet.py \
  --mode held_out --out runs/held_out_w27_d51_unequal_hnet_f51865b.json \
  --lock runs/held_out_w27_d51_unequal_hnet.lock --workers 5
```

Held-out wall time `363.5 s` (`workers = 5`, `50` Part 1 + `20` Part 2 runs). Unit tests (`test/runtime/test_d51_unequal_blocks_hnet.py`, `30` collected tests): exact `0.0` logit invariance of the staged forward across all partitions (with and without `stop_gradient` boundaries); exact `0.0` future-token leakage for all partitions on both architectures and for the dual-res byte view and alignment target at odd and even positions; exact `0.0` cross-stage gradients for every unequal partition and for all `3` dual-res stages under all `3` alignment targets; `0.0%` parameter difference across partitions and `≤ 3%` H-Net spread; stage-memory and heterogeneous-fit accounting; seed-cohort disjointness (dev, W26 held-out) and `O_EXCL` single-attempt lock (a second held-out attempt is rejected before any work); end-to-end smoke runs.

## Frozen Artifacts & LF-Normalized SHA-256 Digests

* **Freeze commit SHA:** `f51865bb001a5e5b0a07def7e6604c9126632dc7`.
* **Post-freeze code/test diff:** `git diff --binary f51865bb001a5e5b0a07def7e6604c9126632dc7..HEAD -- src/ test/` is strictly **`0` bytes** (also `0` bytes for the worktree vs the freeze at run time).
* **Full compiled CPU `pytest`:** `175 passed`, `0` failed, `0` skipped, both before the freeze and again after the held-out run (verbatim host command above).
* **Digest convention:** tracked files are LF-normalized git-blob SHA-256s (`git show f51865bb…:<path> | sha256sum`).

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/runtime/d51_unequal_blocks_hnet.py` | `4480b6c75c5eec7a3d9ba2f528ebed4f4af323f956b91aaf644878057573ea2f` |
| `scripts/run_d51_unequal_blocks_hnet.py` | `87775bd4ab3ea54899c914e9859723c4d09cc8f721d8b409914758eae4d08f81` |
| `test/runtime/test_d51_unequal_blocks_hnet.py` | `2647f1be1cad8f79d6e3fde13c7be15b93aa5ac2110c770d7c7d2d506db6649e` |
| `docs/w27-d51-unequal-blocks-hnet-prereg.md` (in freeze commit) | `e1b9b9e5f9b18a96c23c47119b31e43d36e1ea1c0d5e03f2116567340ae1adea` |
| `runs/held_out_w27_d51_unequal_hnet_f51865b.json` *(gitignored)* | `6c65ea56fd3915cbcea73ffdf8dd10593b5a8063dfa25db20ffad35194cd4963` |
| `runs/held_out_w27_d51_unequal_hnet.lock` *(gitignored)* | `61824ee6ce045ec2f3000182cee7a09e48d2d7b94af5bcd5083df32066c0adff` |
| `runs/dev_w27_a_default.json` *(gitignored)* | `e4051a519ce4f72af7cf5bc1c27ae03f7233e6cf82b5c2161d01079b0317fca6` |
| `runs/dev_w27_dual_a0.5_c0.0.json` *(gitignored)* | `821b5c0c9c9cd2447edc74f893aa1b0e80a8dc2e71abfcc9ceb9ad8a51c628c0` |
| `runs/dev_w27_dual_a1.0_c0.5.json` *(gitignored)* | `a5d1ef41ac4cb311678194d16da4975435455b224ddbeca4a963e6864d6d2141` |
| `runs/dev_w27_dual_a1.0_c0.0.json` *(gitignored)* | `128c2a821771e62c3f255fc6ed4dcdab0666d4d0bef66546865c75695d3b4b88` |
| `runs/dev_w27_byte_a0.5_c0.5.json` *(gitignored)* | `4f9ee8fae421a0ba6c6f5b01e9e82c3fa3b62540be2dbb27aad18bc40231fa04` |
| `runs/dev_w27_readout_a0.5_c0.5.json` *(gitignored)* | `a49b0dcdbaea5f41cb4c2b89aa594796369b156f32e7719bb52bec344b8402e0` |
