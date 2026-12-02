# Wave 29 (`D#51`): `K = 4` 8-Layer Heavy-Rear Depth Scaling and Eager/Stale Overlapped Pipeline Updates

Request `R-W29-NEON-D51-HEAVY-REAR-K4-BATCH-SCALING`. Builds on the audited Wave 28 commit `2e096553` without modifying any frozen Wave 26/27/28 files. Protocol: dev seeds `(11, 22, 33)` → pre-registration inside the freeze (`3f41a453c2e899d3805d19ab45acd8fefa776390`) → one `O_EXCL`-locked held-out run on fresh seeds `(27501, 27512, 27523, 27534, 27545)` behind `runs/held_out_w29_d51_heavy_rear_k4_eager.lock`. The pre-registration (`docs/w29-d51-heavy-rear-k4-batch-scaling-prereg.md`) was committed before any held-out number existed.

> **Metric scope.** `stage_mem_bytes` / `stage_mem_peak_bytes` (`stage_mem_kind = 'analytic_full_inventory'`) are deterministic analytic activation-tensor inventories (`(1 + P_s + aux + stale_ring) × B × T × D × 4` bytes, vocab-wide logits excluded). They are not runtime allocations. Measured process memory is `Peak RSS` (`ru_maxrss`), reported separately (`89–95 MB`). Throughput (`train_tokens_per_sec`) is single-process sequential CPU training. Pipeline bubble elimination (`sim_*`) is a deterministic discrete-event DAG schedule model, never a multi-GPU measurement.

## Executive summary

### Part 1: Does the heavy-rear rule generalize beyond `K = 3` to `K = 4` (8 layers)?

**Yes — decisively on `tmt0` (`9/9` prose BPB contrasts Holm-significant, `5/5` seeds each), and directionally identical on `gdn` (`5/9` Holm-significant at `n = 5`, `df = 4`, `m = 9`).**

* **`tmt0` (`44,513` params, `0.0%` param diff across partitions):**
  * Mild heavy-rear `[1,2,2,3] − [2,2,2,2]`: **`−1.936` BPB**, 95% CI `[−2.554, −1.318]`, Holm CI `[−3.064, −0.808]`, `t_4 = −8.70`, `p_raw = 0.00096`, **`p_holm = 0.00674`**, lower on **`5/5`** seeds.
  * Steep heavy-rear `[1,1,2,4] − [2,2,2,2]`: **`−2.678` BPB**, Holm CI `[−4.272, −1.085]`, `t_4 = −8.15`, `p_raw = 0.00123`, **`p_holm = 0.00739`**, **`5/5`** seeds.
  * Steep vs mild `[1,1,2,4] − [1,2,2,3]`: **`−0.743` BPB**, Holm CI `[−1.399, −0.087]`, `t_4 = −3.96`, **`p_holm = 0.04516`**, **`5/5`** seeds. Pushing more depth into the final stage continues to improve BPB beyond `[1,2,2,3]`.
  * Reversed heavy-front `[4,2,1,1] − [2,2,2,2]`: **`+1.678` BPB** worse, Holm CI `[+0.006, +3.350]`, **`p_holm = 0.04947`**, worse on **`5/5`** seeds. Directionality is confirmed.
* **`gdn` (`44,359` params, `0.0%` param diff across partitions):**
  * Same strict mean ordering: `e2e [8]` (`2.157`) < `[1,1,2,4]` (`3.995`) < `[1,2,2,3]` (`4.543`) < `[2,2,2,2]` (`5.412`) < `[4,2,1,1]` (`7.233`).
  * Both heavy-rear partitions beat heavy-front `[4,2,1,1]` with Holm significance (`−2.691`, `p_holm = 0.03183`, `5/5`; `−3.238`, `p_holm = 0.01227`, `5/5`).
  * Versus symmetric `[2,2,2,2]`, `[1,1,2,4]` is `−1.416` BPB (`4/5`, `p_raw = 0.02857`, `p_holm = 0.08572`) and `[1,2,2,3]` is `−0.869` BPB (`4/5`, `p_raw = 0.10547`, `p_holm = 0.20942`) — consistent with `tmt0`, but underpowered for `m = 9` Holm at `n = 5`.
* **Recall and memory:** Zero Holm-significant associative or live recall penalties across all `K = 4` contrasts on both architectures. Under the full-inventory analytic model, `[2,2,2,2]`, `[1,2,2,3]`, and `[1,1,2,4]` all share the exact same peak stage activation memory (`470.4 KB` on `tmt0`, `382.2 KB` on `gdn` — `0.778×` `e2e_k1`) because the rear stage carries no auxiliary bridge or local-CE heads; heavy-front `[4,2,1,1]` hits the `e2e_k1` ceiling (`604.8 KB` / `491.4 KB`). Under layer-only accounting (`P_s × unit`), peak scales as `2 : 3 : 4 : 8`.

### Part 2: Eager/stale overlapped pipeline (`tau in {0, 1, 2}`) and DiffusionBlocks vs greedy local CE

* **Staleness tolerance is high (practical win for eager updates):** Despite monotonically rising boundary drift MSE (`0.0000 → 0.0003–0.0006 → 0.0013–0.0026`), **`0/12`** staleness degradation contrasts (`tau1 − tau0`, `tau2 − tau0`, `tau2 − tau1`) are Holm-significant. On `k4_1223`, `tau = 1` costs `+0.026` BPB (`diffusion`, `p_holm = 1.000`) / `+0.232` BPB (`local_ce`, `p_holm = 1.000`) while eliminating `100%` of simulated cross-node synchronization bubbles (`1.90×` simulated speedup at `comm_lat = 4`; `1.34×` at `comm_lat = 0` and `2.68×` at `comm_lat = 4` on `k4_2222`).
* **Honest null/negative on DiffusionBlocks staleness regularization vs greedy local CE:** Paired difference-in-differences `DiD(tau) = (BPB(diff, tau) − BPB(diff, 0)) − (BPB(local_ce, tau) − BPB(local_ce, 0))` is **null (`0/4` significant, `p_holm ≥ 0.299`)**. Furthermore, greedy `local_ce` achieved a **lower absolute prose BPB point estimate than `diffusion` in all `6/6` `(partition, tau)` cells** (`diffusion − local_ce = +0.536` to `+1.248` BPB, `0/6` Holm-significant at `n = 5`, `m = 6`) while using `43%` less full-inventory peak stage memory at `tau = 0` (`268.8 KB` vs `470.4 KB`).
* **Heavy-rear `[1,2,2,3]` beats `[2,2,2,2]` under staleness (`4/6` Holm-significant, `29/30` seed-cell wins):** `−1.936` (`tau=0`, `p_holm = 0.00482`), `−2.062` (`tau=1`, `p_holm = 0.03095`), `−1.214` (`tau=2`, `p_holm = 0.00320`) under `diffusion`, and `−1.349` (`tau=1`, `p_holm = 0.04598`, `5/5`) under `local_ce`.

## Part 1 results (mean ± SD, `n = 5`, `df = 4`)

| Arch | Regime | Partition | Params | Prose BPB ↓ | Assoc recall ↑ | Live recall ↑ | Full-inv peak | Layer-only peak | Peak RSS | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[8]` | 44,513 | **2.807 ± 0.137** | **34.7%** | **32.8%** | 604.8 KB | 537.6 KB | 89.0 MB | **4,256** |
| `tmt0` | `diff_k4_2222` | `[2,2,2,2]` | 44,513 | 6.565 ± 0.740 | 32.2% | 31.4% | **470.4 KB** | **134.4 KB** | 89.5 MB | 1,687 |
| `tmt0` | `diff_k4_1223` | `[1,2,2,3]` | 44,513 | 4.629 ± 0.495 | 29.4% | 30.6% | **470.4 KB** | 201.6 KB | 93.9 MB | 1,600 |
| `tmt0` | `diff_k4_1124` | `[1,1,2,4]` | 44,513 | **3.887 ± 0.617** | 31.6% | 31.1% | **470.4 KB** | 268.8 KB | 94.4 MB | 1,577 |
| `tmt0` | `diff_k4_4211` | `[4,2,1,1]` | 44,513 | 8.243 ± 1.541 | 28.1% | 29.2% | 604.8 KB | 268.8 KB | 95.1 MB | 1,658 |
| `gdn` | `e2e_k1` | `[8]` | 44,359 | **2.157 ± 0.102** | 27.5% | 26.9% | 491.4 KB | 436.8 KB | 95.3 MB | **760** |
| `gdn` | `diff_k4_2222` | `[2,2,2,2]` | 44,359 | 5.412 ± 0.497 | 24.4% | 26.6% | **382.2 KB** | **109.2 KB** | 95.3 MB | 480 |
| `gdn` | `diff_k4_1223` | `[1,2,2,3]` | 44,359 | 4.543 ± 0.471 | 25.9% | 26.9% | **382.2 KB** | 163.8 KB | 95.3 MB | 478 |
| `gdn` | `diff_k4_1124` | `[1,1,2,4]` | 44,359 | **3.995 ± 0.611** | **30.3%** | **27.8%** | **382.2 KB** | 218.4 KB | 95.3 MB | 455 |
| `gdn` | `diff_k4_4211` | `[4,2,1,1]` | 44,359 | 7.233 ± 1.109 | 24.4% | 25.0% | 491.4 KB | 218.4 KB | 95.3 MB | 484 |

### Part 1 Prose BPB contrasts (`df = 4`, `m = 9` per architecture)

| Arch | Contrast | Mean diff | 95% CI | Holm CI | `t_4` | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0` | `[1,2,2,3] − [2,2,2,2]` | **−1.936** | `[−2.554, −1.318]` | `[−3.064, −0.808]` | −8.70 | 0.00096 | **0.00674** | Yes | 0/5/0 |
| `tmt0` | `[1,1,2,4] − [2,2,2,2]` | **−2.678** | `[−3.590, −1.766]` | `[−4.272, −1.085]` | −8.15 | 0.00123 | **0.00739** | Yes | 0/5/0 |
| `tmt0` | `[1,1,2,4] − [1,2,2,3]` | **−0.743** | `[−1.264, −0.222]` | `[−1.399, −0.087]` | −3.96 | 0.01671 | **0.04516** | Yes | 0/5/0 |
| `tmt0` | `[4,2,1,1] − [2,2,2,2]` | **+1.678** | `[+0.006, +3.350]` | `[+0.006, +3.350]` | +2.79 | 0.04947 | **0.04947** | Yes | 5/0/0 |
| `tmt0` | `[1,2,2,3] − [4,2,1,1]` | **−3.614** | `[−5.112, −2.115]` | `[−5.943, −1.284]` | −6.69 | 0.00259 | **0.01037** | Yes | 0/5/0 |
| `tmt0` | `[1,1,2,4] − [4,2,1,1]` | **−4.356** | `[−5.549, −3.164]` | `[−6.617, −2.096]` | −10.14 | 0.00053 | **0.00426** | Yes | 0/5/0 |
| `tmt0` | `[2,2,2,2] − e2e` | **+3.758** | `[+2.788, +4.728]` | `[+1.859, +5.657]` | +10.76 | 0.00042 | **0.00381** | Yes | 5/0/0 |
| `tmt0` | `[1,2,2,3] − e2e` | **+1.822** | `[+1.147, +2.497]` | `[+0.703, +2.942]` | +7.49 | 0.00170 | **0.00848** | Yes | 5/0/0 |
| `tmt0` | `[1,1,2,4] − e2e` | **+1.079** | `[+0.346, +1.813]` | `[+0.032, +2.126]` | +4.08 | 0.01505 | **0.04516** | Yes | 5/0/0 |
| `gdn` | `[1,2,2,3] − [2,2,2,2]` | −0.869 | `[−2.027, +0.288]` | `[−2.027, +0.288]` | −2.08 | 0.10547 | 0.20942 | No | 1/4/0 |
| `gdn` | `[1,1,2,4] − [2,2,2,2]` | −1.416 | `[−2.590, −0.242]` | `[−3.091, +0.258]` | −3.35 | 0.02857 | 0.08572 | No | 1/4/0 |
| `gdn` | `[1,1,2,4] − [1,2,2,3]` | −0.547 | `[−1.274, +0.179]` | `[−1.462, +0.368]` | −2.09 | 0.10471 | 0.20942 | No | 1/4/0 |
| `gdn` | `[4,2,1,1] − [2,2,2,2]` | +1.821 | `[+0.489, +3.154]` | `[−0.250, +3.893]` | +3.79 | 0.01919 | 0.07678 | No | 5/0/0 |
| `gdn` | `[1,2,2,3] − [4,2,1,1]` | **−2.691** | `[−4.118, −1.263]` | `[−5.057, −0.324]` | −5.23 | 0.00637 | **0.03183** | Yes | 0/5/0 |
| `gdn` | `[1,1,2,4] − [4,2,1,1]` | **−3.238** | `[−4.448, −2.028]` | `[−5.447, −1.029]` | −7.43 | 0.00175 | **0.01227** | Yes | 0/5/0 |
| `gdn` | `[2,2,2,2] − e2e` | **+3.255** | `[+2.528, +3.982]` | `[+1.877, +4.632]` | +12.43 | 0.00024 | **0.00193** | Yes | 5/0/0 |
| `gdn` | `[1,2,2,3] − e2e` | **+2.385** | `[+1.923, +2.848]` | `[+1.479, +3.292]` | +14.31 | 0.00014 | **0.00125** | Yes | 5/0/0 |
| `gdn` | `[1,1,2,4] − e2e` | **+1.838** | `[+1.150, +2.527]` | `[+0.635, +3.041]` | +7.41 | 0.00177 | **0.01227** | Yes | 5/0/0 |

## Part 2 results (8-layer `tmt0`, mean ± SD, `n = 5`, `df = 4`)

| Mode | Partition | Objective | `tau` | Prose BPB ↓ | Assoc recall ↑ | Stale drift MSE | Sim speedup (`c0` / `c4`) | Full-inv peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `k4_2222_diffusion_tau0` | `[2,2,2,2]` | `diffusion` | 0 | 6.565 ± 0.740 | 32.2% | 0.0000 | 1.00× / 1.00× | 470.4 KB |
| `k4_2222_diffusion_tau1` | `[2,2,2,2]` | `diffusion` | 1 | 6.717 ± 1.297 | 30.6% | 0.0006 | **1.34× / 2.68×** | 537.6 KB |
| `k4_2222_diffusion_tau2` | `[2,2,2,2]` | `diffusion` | 2 | 6.184 ± 0.714 | 32.5% | 0.0021 | **1.34× / 2.68×** | 604.8 KB |
| `k4_2222_local_ce_tau0` | `[2,2,2,2]` | `local_ce` | 0 | 5.331 ± 0.508 | 29.7% | 0.0000 | 1.00× / 1.00× | **268.8 KB** |
| `k4_2222_local_ce_tau1` | `[2,2,2,2]` | `local_ce` | 1 | 5.469 ± 0.427 | 26.9% | 0.0006 | 1.01× / 1.02× | 336.0 KB |
| `k4_2222_local_ce_tau2` | `[2,2,2,2]` | `local_ce` | 2 | 5.473 ± 0.338 | 28.7% | 0.0026 | 1.01× / 1.02× | 403.2 KB |
| `k4_1223_diffusion_tau0` | `[1,2,2,3]` | `diffusion` | 0 | 4.629 ± 0.495 | 29.4% | 0.0000 | 1.00× / 1.00× | 470.4 KB |
| `k4_1223_diffusion_tau1` | `[1,2,2,3]` | `diffusion` | 1 | 4.655 ± 0.660 | 28.4% | 0.0003 | 1.00× / **1.90×** | 537.6 KB |
| `k4_1223_diffusion_tau2` | `[1,2,2,3]` | `diffusion` | 2 | 4.970 ± 0.682 | 29.7% | 0.0013 | 1.00× / **1.90×** | 604.8 KB |
| `k4_1223_local_ce_tau0` | `[1,2,2,3]` | `local_ce` | 0 | **3.888 ± 0.785** | 29.1% | 0.0000 | 1.00× / 1.00× | **268.8 KB** |
| `k4_1223_local_ce_tau1` | `[1,2,2,3]` | `local_ce` | 1 | 4.120 ± 0.539 | 26.6% | 0.0004 | 1.00× / 1.02× | 336.0 KB |
| `k4_1223_local_ce_tau2` | `[1,2,2,3]` | `local_ce` | 2 | 4.152 ± 0.620 | 30.6% | 0.0014 | 1.00× / 1.02× | 403.2 KB |

### Part 2 key Holm-Bonferroni families (`df = 4`, prose BPB)

| Family | Contrast | Mean diff | 95% CI | `p_raw` | `p_Holm` | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| Staleness (`m = 12`) | `k4_2222_diffusion: tau2 − tau0` | −0.381 | `[−0.668, −0.094]` | 0.02118 | 0.25415 | No | 0/5/0 |
| Staleness (`m = 12`) | `k4_1223_diffusion: tau1 − tau0` | +0.026 | `[−0.374, +0.426]` | 0.86670 | 1.00000 | No | 2/3/0 |
| Staleness (`m = 12`) | `k4_1223_diffusion: tau2 − tau0` | +0.341 | `[−0.354, +1.036]` | 0.24458 | 1.00000 | No | 4/1/0 |
| Staleness (`m = 12`) | `k4_1223_local_ce: tau1 − tau0` | +0.232 | `[−0.195, +0.659]` | 0.20609 | 1.00000 | No | 4/1/0 |
| Staleness (`m = 12`) | `k4_1223_local_ce: tau2 − tau0` | +0.265 | `[−0.146, +0.675]` | 0.14778 | 1.00000 | No | 4/1/0 |
| Objective (`m = 6`) | `k4_2222 tau=0: diff − local_ce` | +1.234 | `[+0.226, +2.243]` | 0.02734 | 0.16404 | No | 5/0/0 |
| Objective (`m = 6`) | `k4_1223 tau=0: diff − local_ce` | +0.742 | `[−0.465, +1.949]` | 0.16310 | 0.36769 | No | 4/1/0 |
| Objective (`m = 6`) | `k4_1223 tau=1: diff − local_ce` | +0.536 | `[−0.326, +1.397]` | 0.15941 | 0.36769 | No | 4/1/0 |
| Objective (`m = 6`) | `k4_1223 tau=2: diff − local_ce` | +0.818 | `[−0.124, +1.761]` | 0.07354 | 0.36769 | No | 4/1/0 |
| Partition (`m = 6`) | `diffusion tau=0: 1223 − 2222` | **−1.936** | `[−2.554, −1.318]` | 0.00096 | **0.00482** | Yes | 0/5/0 |
| Partition (`m = 6`) | `diffusion tau=1: 1223 − 2222` | **−2.062** | `[−3.218, −0.906]` | 0.00774 | **0.03095** | Yes | 0/5/0 |
| Partition (`m = 6`) | `diffusion tau=2: 1223 − 2222` | **−1.214** | `[−1.546, −0.882]` | 0.00053 | **0.00320** | Yes | 0/5/0 |
| Partition (`m = 6`) | `local_ce tau=1: 1223 − 2222` | **−1.349** | `[−2.272, −0.427]` | 0.01533 | **0.04598** | Yes | 0/5/0 |
| DiD (`m = 4`) | `k4_2222: (diff_1−diff_0) − (ce_1−ce_0)` | +0.014 | `[−1.399, +1.427]` | 0.97923 | 1.00000 | No | 2/3/0 |
| DiD (`m = 4`) | `k4_2222: (diff_2−diff_0) − (ce_2−ce_0)` | −0.523 | `[−1.129, +0.083]` | 0.07471 | 0.29882 | No | 1/4/0 |
| DiD (`m = 4`) | `k4_1223: (diff_1−diff_0) − (ce_1−ce_0)` | −0.206 | `[−0.986, +0.573]` | 0.50321 | 1.00000 | No | 1/4/0 |
| DiD (`m = 4`) | `k4_1223: (diff_2−diff_0) − (ce_2−ce_0)` | +0.076 | `[−0.978, +1.131]` | 0.85038 | 1.00000 | No | 2/3/0 |

## Pre-registration scorecard

| Hypothesis | Outcome |
| --- | --- |
| **P1-H1** mild heavy-rear `[1,2,2,3]` beats `[2,2,2,2]` | **Confirmed on `tmt0`** (`−1.936`, `p_holm = 0.00674`, `5/5`). Directional on `gdn` (`−0.869`, `4/5`, `p_holm = 0.209`) |
| **P1-H2** steep heavy-rear `[1,1,2,4]` beats `[2,2,2,2]` | **Confirmed on `tmt0`** (`−2.678`, `p_holm = 0.00739`, `5/5`; also beats `[1,2,2,3]` by `−0.743`, `p_holm = 0.04516`). Raw-significant on `gdn` (`−1.416`, `p_raw = 0.0286`, `p_holm = 0.0857`) |
| **P1-H3** heavy-front `[4,2,1,1]` degrades vs `[2,2,2,2]` and heavy-rear | **Holds** (`+1.678` on `tmt0`, `p_holm = 0.04947`, `5/5`; `+1.821` on `gdn`, `p_raw = 0.019`, `5/5`; beaten by both heavy-rear partitions on both arches, all `p_holm ≤ 0.032`) |
| **P1-H4** `e2e_k1` lowest BPB and fastest tok/s | **Holds** (`p_holm ≤ 0.045` on all `6` non-front `K = 4 − e2e` BPB and tok/s contrasts) |
| **P1-H5** recall tradeoff audit | **No Holm-significant recall penalty** on either architecture (`p_holm ≥ 0.081`) |
| **P1-H6** full-inventory peak below E2E; RSS flat | **Holds** (`470.4` vs `604.8 KB` on `tmt0`; `382.2` vs `491.4 KB` on `gdn`; RSS `89–95 MB`) |
| **P2-H1** staleness drift > 0, bubble elimination, BPB cost | **Holds**: drift increases monotonically, `100%` of sync bubbles eliminated at `tau ≥ 1`, and `0/12` staleness BPB degradations are Holm-significant |
| **P2-H2** DiffusionBlocks regularizes stale inputs better than local CE | **Null / Fails**: `DiD` `0/4` significant (`p_holm ≥ 0.299`), and `local_ce` had lower absolute BPB point estimates in all `6/6` cells |
| **P2-H3** `[1,2,2,3]` retains advantage over `[2,2,2,2]` under staleness | **Holds**: `4/6` Holm-significant (`diffusion` at all `tau`, `local_ce` at `tau = 1`), `29/30` seed-cell wins |

## Caveats

1. **`gdn` vs `[2,2,2,2]` is underpowered at `n = 5`, `m = 9`.** The point estimates (`−0.869` and `−1.416` BPB) and `4/5` win rates match `tmt0`, and both heavy-rear partitions beat `[4,2,1,1]` with Holm significance, but `gdn` vs `[2,2,2,2]` would need `n = 10` (as in Wave 28) to clear `m = 9` Holm.
2. **Greedy `local_ce` outperformed DiffusionBlocks in absolute BPB on 8-layer `tmt0`** across all `6/6` Part 2 cells (not Holm-significant at `n = 5`, `m = 6`, but `25/30` seed-cell wins) at `43%` lower full-inventory stage memory. Do not claim DiffusionBlocks noise injection beats greedy local CE for stale-boundary regularization.
3. **Eager/stale ring buffer adds `+tau` boundary tensors per receiving stage** (`470.4 → 537.6 → 604.8 KB` for `diffusion` at `tau = 0, 1, 2`), putting `tau = 2` DiffusionBlocks back on the `e2e_k1` full-inventory ceiling (`604.8 KB`).
4. **No multi-GPU run.** Pipeline bubble elimination is a deterministic analytic DAG simulation; runtime throughput is single-process CPU.

## Reproducibility

```bash
# Host R WSL1 CPU
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider

# Dev only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_heavy_rear_k4_eager.py \
  --mode dev --workers 2 --out runs/dev_w29_d51_heavy_rear_k4_eager.json

# Single held-out attempt (O_EXCL locked)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/python -u scripts/run_d51_heavy_rear_k4_eager.py \
  --mode held_out --workers 2 \
  --lock runs/held_out_w29_d51_heavy_rear_k4_eager.lock \
  --out runs/held_out_w29_d51_heavy_rear_k4_eager_3f41a45.json
```

Held-out wall `1,759.1 s` (`29.3 min`, `workers = 2`, `50` Part 1 runs + `60` Part 2 runs).

## Frozen artifacts and LF SHA-256

* **Freeze commit:** `3f41a453c2e899d3805d19ab45acd8fefa776390`.
* **Pytest before freeze:** `196 passed`, `0` failed, `0` skipped.
* **Digest convention:** `git cat-file blob 3f41a45:<path>` then SHA-256. All frozen blobs are LF (`0` CR bytes).

| File | SHA-256 |
| --- | --- |
| `src/tmt/runtime/d51_heavy_rear_k4_eager.py` | `18ae2449ba5a083f8918aee7d9ca6d46c9ea67bb177fa1b902cb418e70cfb31a` |
| `scripts/run_d51_heavy_rear_k4_eager.py` | `57afd3a6a6e36523f850a3624770de78961906fe684705d5fc11983761e8819a` |
| `test/runtime/test_d51_heavy_rear_k4_eager.py` | `fbe29ed8c73fe5350d49d6db355e5e1ad059f32d8615c64a5646aa6f8b72cd7a` |
| `docs/w29-d51-heavy-rear-k4-batch-scaling-prereg.md` | `e9ef572fc645ee1eff00003350dad6134bc08ade841a5bd5235668f018f282ee` |
| `runs/held_out_w29_d51_heavy_rear_k4_eager_3f41a45.json` *(gitignored)* | `c83e307c3af2e841c7ff027f8337151964d2a50b4b420aa4241e8894997fd012` |
| `runs/held_out_w29_d51_heavy_rear_k4_eager.lock` *(gitignored)* | `d03c275767a63ed458af6acea5fc1a6ac51c647315e9dd5319b9cac3c074c97b` |
| `runs/dev_w29_d51_heavy_rear_k4_eager.json` *(gitignored)* | `012228adb4b02da418db702c2217563e34f39512ef619331b4498bfb3331fafe` |
