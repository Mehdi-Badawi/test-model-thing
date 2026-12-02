# Wave 25 (`I#48`/`I#7`): Calibrated Non-Chance Hybrid Recurrent-Attention vs Pure Recurrent & CMS Stack Benchmark

## Executive Summary

Wave 24 `I#48` on VPS left associative recall untested (`0.23–0.31` right on the `0.25` chance floor). Wave 25 implements a strictly causal sliding-window multi-head self-attention block (`CausalSWABlock`, registered as `swa`) with a 2-tap causal key projection and mixed-stack `Model` builder, calibrates hyperparameters strictly on development seeds `(11, 22, 33)` to clear the `>= 65%` non-chance live recall threshold, freezes code and tests (`271cb14c45320ab88227beefa7d211c365bba27d`), and runs a single held-out evaluation across five fresh seeds `(7301, 7312, 7323, 7334, 7345)` on Host R WSL1 CPU (MLX `0.32.5`).

All six 4-layer stacks (`tmt0`, `gdn`, `cms`, `tmt0x3+swa`, `gdnx3+swa`, `cmsx3+swa`) are parameter-matched within **`1.74%`** (`41,913`–`42,641` trainable parameters, well under the `<= 5%` bound) and trained on identical per-seed token counts (`115,360`–`115,504` tokens) and exact optimizer updates (`320` total: `260` Phase 1 + `60` Phase 2).

**Key Held-Out Findings (`n = 5` fresh seeds, Holm-Bonferroni corrected paired Student-$t$, `df = 4`):**

1. **Hybrid SWA delivers massive, Holm-significant live recall gains over every matched pure stack (`5/5` wins on all three base pairs, exact `25.0%` chance floor):**
   - `tmt0x3+swa` (`98.59 ± 1.50%`) vs `tmt0` (`47.50 ± 4.40%`): **`+51.09 pp`** (`95% CI [+45.84, +56.35]`, `Holm CI [+41.92, +60.27]`, `p_holm = 0.00007`).
   - `cmsx3+swa` (`98.75 ± 2.38%`) vs `cms` (`44.53 ± 4.31%`): **`+54.22 pp`** (`95% CI [+46.88, +61.56]`, `Holm CI [+42.04, +66.40]`, `p_holm = 0.00017`).
   - `gdnx3+swa` (`88.75 ± 19.18%`) vs `gdn` (`33.59 ± 10.11%`): **`+55.16 pp`** (`95% CI [+32.90, +77.41]`, `Holm CI [+20.57, +89.74]`, `p_holm = 0.00935`; 4/5 seeds reached `93.8%–100.0%`, while seed `7345` stalled mid-transition at `54.7%`).
   - Unrestricted 257-way argmax matches 4-choice accuracy to two decimals across all six arms, confirming no choice-masking artifact. On live autoregressive 2-hop recall (zero teacher forcing on the intermediate bridge), `tmt0x3+swa` achieves `100.00%` hop-1 bridge accuracy and `97.50%` end-to-end 2-hop accuracy vs `15.0%–18.8%` hop-1 bridge accuracy (`12.5%` chance) for pure stacks.
2. **Honest Prose BPB Trade-Off — pure `gdn` leads Phase-1 prose BPB:**
   - Pure `gdn` achieves the lowest Phase-1 held-out prose BPB (`1.337 ± 0.309`), significantly beating `gdnx3+swa` (`1.778 ± 0.153`, diff `+0.441 BPB`, `Holm CI [+0.013, +0.869]`, `p_holm = 0.04503`, `5/5` seeds).
   - `cmsx3+swa` (`2.793 ± 0.748`) also trails pure `cms` (`2.326 ± 0.428`) on `5/5` seeds (`+0.467`, `p_raw = 0.04613`, `p_holm = 0.18451`).
   - By contrast, `tmt0x3+swa` (`1.681 ± 0.172`) lowers mean Phase-1 BPB and cross-seed variance vs pure `tmt0` (`2.134 ± 0.970`, diff `-0.453`, `p_holm = 0.70421`) and attains the lowest post-shift prose BPB (`3.906 ± 0.175`).
3. **Honest Continual-Learning Trade-Off — no stack resists zero-replay parametric forgetting, while `tmt0x3+swa` best preserves its live recall circuit:**
   - Under `60` zero-replay Phase-2 shift updates (Domain B facts + shifted prose), all six arms learn Domain B (`98.8%–100.0%`) and forget Domain A back to the chance neighborhood (`23.8%–30.0%` from `100.0%`; all pairwise `p_holm = 1.000`).
   - In-context retrieval circuit retention (`p2_live_recall`) remains high for `tmt0x3+swa` (`92.03 ± 4.36%`, `+50.47 pp` vs `tmt0`, `p_holm = 0.00113`) and `cmsx3+swa` (`75.31 ± 14.40%`, `+41.25 pp` vs `cms`, `p_holm = 0.01674`), while `gdnx3+swa` drops to `65.94 ± 19.68%` (`p_holm = 0.08476`).
4. **Throughput Trade-Off:**
   - `tmt0x3+swa` (`3,718 tok/s`) matches pure `tmt0` (`3,724 tok/s`, `-0.15%`, `p_holm = 0.757`), runs `1.48×` faster than `cmsx3+swa` (`2,506 tok/s`), and runs `2.90–3.42×` faster than `gdn` (`1,284 tok/s`) and `gdnx3+swa` (`1,086 tok/s`).

---

## Architecture & Parameter Parity

`CausalSWABlock` (`src/tmt/model/hybrid.py`) adheres to `tmt.model.blocks.Block` with frozen FIFO state buffers `window_x` of shape `(W + 1, dim)`, `window_filled` of shape `(W + 1,)`, and `readout` of shape `(dim,)`. At step `t`, slots `[1:]` hold the causal sliding window `x_{t-W+1..t}` while slots `[:-1]` hold their exact causal predecessors `x_{t-W..t-1}` (strictly masked by `window_filled[:-1]`), feeding a 2-tap causal key projection `k_t = k_proj(norm(x_t)) + k_prev_proj(norm(x_{t-1}))`, multi-head scaled dot-product attention with learned relative position bias `rel_bias` (`(H, W)`), and a SiLU residual FFN. Future tokens past `t` are strictly inaccessible (`0.0` max delta verified by unit tests across all six arms for both step-by-step `Model.step` and vectorized BPTT).

Parameter-matched 4-layer stacks (`base_dim = 56`, `spread = 16`, `gdn_heads = 2`, `gdn_rank = 4`, `cms_rank = 4`, `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`):

| Arm | Block Stack | Hidden `dim` | Trainable Params | Delta vs Min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | `tmt0 × 4` | 56 | 42,257 | +0.82% |
| `gdn` | `gdn × 4` | 49 | 42,511 | +1.43% |
| `cms` | `cms × 4` | 50 | 42,181 | +0.64% |
| `tmt0x3+swa` | `tmt0 × 3 + swa` | 48 | 42,641 | +1.74% |
| `gdnx3+swa` | `gdn × 3 + swa` | 43 | 41,913 | +0.00% |
| `cmsx3+swa` | `cms × 3 + swa` | 44 | 42,135 | +0.53% |

Parameter spread across all six arms: **`1.74%`** (`<= 5.00%` limit).

---

## Experimental Protocol & Dev Calibration (`(11, 22, 33)`)

### Tasks (Disjoint Splits, Exact `25.0%` Recall Chance Floor)

- **1-Hop Associative Recall (`eval_assoc_count = 64`):** Four fresh keys from `a..h` bound to **independent uniform** values in `{'1', '2', '3', '4'}` (eliminating process-of-elimination shortcuts), followed by `10` bytes of English filler and a single query `?k`. Training uses 4-query i.i.d. MQAR episodes; evaluation uses single-query frozen rollouts.
- **Live Autoregressive 2-Hop Recall (`eval_multihop_count = 64`):** Four key-to-bridge bindings (`a..h -> p..z`) followed by four independently shuffled bridge-to-value bindings (`p..z -> {'1'..'4'}`) and `4` bytes of filler. Evaluation feeds `?k`, decodes the model's greedy bridge prediction `b_hat` with **zero teacher forcing**, feeds `b_hat`, and scores the predicted answer in `{'1'..'4'}`.
- **Held-Out Prose BPB (`eval_prose_docs = 8`, 2 sentences each):** Disjoint train vs eval sentence combinations (`(ia + inoun + iv + ip) % 4 == 0` reserved exclusively for eval), scored with `tmt.runtime.benchmark.bpb_score` (step-by-step `Model.step(..., frozen=True)`).
- **Continual Learning Phase 1 -> Phase 2 (Zero Replay):** Phase 1 (`260` updates, `batch_mult = 3`, 12 sequences/update) trains jointly on balanced normalized weights for 1-hop MQAR, 2-hop MQAR, train prose, and 16 balanced Domain-A parametric facts (`fact:fa00=..fa15`). Phase 2 (`60` updates, `batch_mult = 3`, zero Phase-1 replay) trains solely on 16 disjoint Domain-B facts (`fact:fb00=..fb15`) and shifted workshop/market prose.

### Dev Calibration Summary (Strictly Seeds `(11, 22, 33)`)

Initial diagnostics on seed `11` identified two failure modes behind Wave 24's chance-floor stall: (1) a single-layer SWA block without a causal 2-tap key shift stalled at the `ln(4) = 1.386` induction saddle point (`26.6%–32.8%` through 400 updates), and (2) unnormalized prose weights drowned recall gradients while disjoint word lists inflated held-out BPB (`> 10`). Introducing the strictly causal 2-tap key shift, per-example task weight normalization, and i.i.d. MQAR training produced sharp induction transitions. Window, LR, and step calibration on dev seeds `(11, 22, 33)`:

| Dev Calibration Setting | `tmt0x3+swa` Live Recall | `tmt0x3+swa` BPB1 | `cmsx3+swa` Live Recall | `cmsx3+swa` BPB1 | Selection Note |
| --- | ---: | ---: | ---: | ---: | --- |
| `W=20, lr=8e-3, u=260` | 44.79% `[46.1, 45.3, 43.0]` | 1.933 | 45.31% `[46.9, 43.8, 45.3]` | 2.084 | Window `<` episode span truncates early bindings |
| `W=48, lr=8e-3, u=260` (full 6-arm dev) | 99.74% `[100.0, 100.0, 99.2]` | 2.126 | 78.39% `[46.9, 99.2, 89.1]` | 3.012 | `lr=8e-3` destabilizes `cmsx3+swa` seed 11 & BPB |
| `W=48, lr=8e-3, u=280` | 99.48% `[100.0, 99.2, 99.2]` | 2.045 | 80.99% `[43.8, 100.0, 99.2]` | 2.892 | `cmsx3+swa` seed 11 still unstable at `lr=8e-3` |
| **`W=48, lr=5e-3, u=260` (Frozen)** | **97.40%** `[96.9, 100.0, 95.3]` | **1.691** | **98.70%** `[99.2, 99.2, 97.7]` | **2.383** | **Selected: best stability, recall `>> 65%`, best BPB** |

Full 6-arm dev verification at `W=48, u=260, batch_mult=3` (`runs/dev_cal_v1.json`) confirmed pure stacks (`tmt0 40.6%`, `gdn 29.4%`, `cms 41.4%`) vs hybrids (`tmt0x3+swa 99.7%`, `gdnx3+swa 98.7%`, `cmsx3+swa 78.4%`), and selecting `lr=5e-3` stabilized both `cmsx3+swa` (`98.7%`) and prose BPB prior to the freeze commit.

### Seed Freshness Audit

Before committing freeze `271cb14c45320ab88227beefa7d211c365bba27d`, all git refs/objects in this repository and all `139` readable sibling worktrees (`docs/`, `runs/`) were scanned for `(7301, 7312, 7323, 7334, 7345)` without `sudo` or `/tmp`: **`0`** prior experimental uses were found.

---

## Frozen Held-Out Results (`(7301, 7312, 7323, 7334, 7345)`)

Executed **once** on frozen commit `271cb14c45320ab88227beefa7d211c365bba27d` (`wall = 422.5s`, `workers = 5`, single-attempt guard `exclusive = True`). Per-seed token budgets were verified identical across all six arms (`7301`: `115,360`; `7312`: `115,415`; `7323`: `115,431`; `7334`: `115,380`; `7345`: `115,504` tokens; exact `320` optimizer steps on every run).

### Aggregate 5-Seed Summary (Mean ± SD)

| Arm | Params | P1 Live Recall | 1-Hop Recall | 2-Hop Recall (Hop-1) | P1 Prose BPB | P2 Prose BPB (Drift) | CL Prior P1 → P2 | CL New P2 | P2 Live Recall | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 42,257 | 47.50 ± 4.40% | 46.88 ± 5.52% | 48.12 ± 10.21% (15.0%) | 2.134 ± 0.970 | 4.504 ± 0.433 (+2.369) | 100.0% → 23.8 ± 17.3% | 100.0% | 41.56 ± 7.92% | 3,723.5 | 1,865.6 |
| `gdn` | 42,511 | 33.59 ± 10.11% | 35.31 ± 10.10% | 31.87 ± 10.86% (18.8%) | **1.337 ± 0.309** | 4.674 ± 0.232 (+3.337) | 100.0% → 25.0 ± 15.9% | 100.0% | 31.56 ± 6.12% | 1,284.0 | 837.4 |
| `cms` | 42,181 | 44.53 ± 4.31% | 45.62 ± 5.34% | 43.44 ± 4.34% (17.5%) | 2.326 ± 0.428 | 5.340 ± 0.579 (+3.014) | 100.0% → 26.2 ± 14.9% | 98.8% | 34.06 ± 4.80% | 2,665.8 | 719.8 |
| `tmt0x3+swa` | 42,641 | 98.59 ± 1.50% | **99.69 ± 0.70%** | 97.50 ± 2.37% (**100.0%**) | 1.681 ± 0.172 | **3.906 ± 0.175** (+2.224) | 100.0% → 25.0 ± 15.9% | 100.0% | **92.03 ± 4.36%** | **3,717.8** | 1,449.0 |
| `gdnx3+swa` | 41,913 | 88.75 ± 19.18% | 92.50 ± 16.77% | 85.00 ± 21.81% (80.9%) | 1.778 ± 0.153 | 4.165 ± 0.263 (+2.388) | 100.0% → **30.0 ± 22.3%** | 100.0% | 65.94 ± 19.68% | 1,085.8 | 492.8 |
| `cmsx3+swa` | 42,135 | **98.75 ± 2.38%** | **99.69 ± 0.70%** | **97.81 ± 4.07%** (97.8%) | 2.793 ± 0.748 | 5.034 ± 0.767 (+2.241) | 100.0% → 27.5 ± 13.0% | 100.0% | 75.31 ± 14.40% | 2,505.9 | 534.2 |

*Note: Unrestricted 257-way exact-byte recall accuracy was identical to 4-choice accuracy on every arm (`47.50%`, `33.59%`, `44.53%`, `98.59%`, `88.75%`, `98.75%`).*

### Holm-Corrected Paired Student-$t$ Intervals (`n = 5`, `df = 4`, `m = 6` Comparisons per Family)

Unadjusted two-sided 95% Student-$t$ CIs use $t_{0.975,4} = 2.7764$; Holm-Bonferroni adjusted CIs use per-rank $\alpha_k = 0.05 / (6 - k + 1)$ and step-down adjusted $p_{\text{Holm}}$.

#### Phase-1 Live Recall (`p1_live_recall_choice`, percentage points, higher is better)

| Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | **+51.09 pp** | `[+45.84, +56.35]` | `[+41.92, +60.27]` | +27.016 | 0.00001 | **0.00007** | Yes | 5/0/0 |
| `cmsx3+swa - cms` | **+54.22 pp** | `[+46.88, +61.56]` | `[+42.04, +66.40]` | +20.501 | 0.00003 | **0.00017** | Yes | 5/0/0 |
| `gdnx3+swa - gdn` | **+55.16 pp** | `[+32.90, +77.41]` | `[+20.57, +89.74]` | +6.881 | 0.00234 | **0.00935** | Yes | 5/0/0 |
| `gdn - tmt0` | −13.91 pp | `[−28.32, +0.51]` | `[−34.47, +6.65]` | −2.679 | 0.05527 | 0.16582 | No | 1/4/0 |
| `cms - gdn` | +10.94 pp | `[−2.47, +24.34]` | `[−5.94, +27.82]` | +2.265 | 0.08619 | 0.17238 | No | 4/1/0 |
| `cms - tmt0` | −2.97 pp | `[−6.93, +1.00]` | `[−6.93, +1.00]` | −2.079 | 0.10611 | 0.17238 | No | 1/3/1 |

Sub-metric hybrid-vs-pure Holm results confirm both components independently:
- **1-Hop Associative Recall:** `tmt0x3+swa - tmt0 = +52.81 pp` (`Holm CI [+41.72, +63.90]`, `p_holm = 0.00012`), `cmsx3+swa - cms = +54.06 pp` (`[+41.90, +66.23]`, `p_holm = 0.00017`), `gdnx3+swa - gdn = +57.19 pp` (`[+30.59, +83.78]`, `p_holm = 0.00300`).
- **Live 2-Hop Recall:** `cmsx3+swa - cms = +54.38 pp` (`Holm CI [+40.94, +67.81]`, `p_holm = 0.00024`), `tmt0x3+swa - tmt0 = +49.38 pp` (`[+27.37, +71.38]`, `p_holm = 0.00248`), `gdnx3+swa - gdn = +53.12 pp` (`[+10.01, +96.24]`, `p_holm = 0.02408`).

#### Phase-1 Held-Out Prose BPB (`p1_prose_bpb`, lower is better)

| Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `gdnx3+swa - gdn` | **+0.441** | `[+0.196, +0.686]` | `[+0.013, +0.869]` | +4.997 | 0.00750 | **0.04503** | Yes | 5/0/0 |
| `cms - gdn` | +0.989 | `[+0.221, +1.758]` | `[−0.284, +2.263]` | +3.576 | 0.02325 | 0.11624 | No | 5/0/0 |
| `cmsx3+swa - cms` | +0.467 | `[+0.013, +0.920]` | `[−0.238, +1.172]` | +2.856 | 0.04613 | 0.18451 | No | 5/0/0 |
| `gdn - tmt0` | −0.798 | `[−1.799, +0.204]` | `[−2.226, +0.631]` | −2.212 | 0.09146 | 0.27439 | No | 0/5/0 |
| `tmt0x3+swa - tmt0` | −0.453 | `[−1.648, +0.742]` | `[−1.957, +1.052]` | −1.052 | 0.35211 | 0.70421 | No | 2/3/0 |
| `cms - tmt0` | +0.192 | `[−1.493, +1.876]` | `[−1.493, +1.876]` | +0.316 | 0.76782 | 0.76782 | No | 4/1/0 |

#### Continual-Learning Retention & Post-Shift Live Recall (`p2_cl_prior_choice`, `p2_live_recall_choice`)

| Metric | Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `p2_cl_prior` | `gdnx3+swa - gdn` | +5.00 pp | `[−5.12, +15.12]` | `[−12.68, +22.68]` | +1.372 | 0.24198 | 1.00000 | No | 2/0/3 |
| `p2_cl_prior` | `tmt0x3+swa - tmt0` | +1.25 pp | `[−2.22, +4.72]` | `[−4.51, +7.01]` | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |
| `p2_cl_prior` | `cmsx3+swa - cms` | +1.25 pp | `[−2.22, +4.72]` | `[−4.14, +6.64]` | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |
| `p2_cl_prior` | `cms - tmt0` | +2.50 pp | `[−4.44, +9.44]` | `[−7.40, +12.40]` | +1.000 | 0.37390 | 1.00000 | No | 1/0/4 |
| `p2_live_recall` | `tmt0x3+swa - tmt0` | **+50.47 pp** | `[+39.87, +61.06]` | `[+31.96, +68.98]` | +13.225 | 0.00019 | **0.00113** | Yes | 5/0/0 |
| `p2_live_recall` | `cmsx3+swa - cms` | **+41.25 pp** | `[+22.92, +59.58]` | `[+10.85, +71.65]` | +6.247 | 0.00335 | **0.01674** | Yes | 5/0/0 |
| `p2_live_recall` | `gdnx3+swa - gdn` | +34.38 pp | `[+8.45, +60.31]` | `[−5.92, +74.67]` | +3.681 | 0.02119 | 0.08476 | No | 5/0/0 |

#### Training Throughput (`train_tokens_per_sec`, higher is better)

| Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | −5.8 tok/s | `[−53.9, +42.4]` | `[−53.9, +42.4]` | −0.332 | 0.75677 | 0.75677 | No | 1/4/0 |
| `cmsx3+swa - cms` | −159.8 tok/s | `[−187.1, −132.6]` | `[−194.1, −125.5]` | −16.275 | 0.00008 | **0.00017** | Yes | 0/5/0 |
| `gdnx3+swa - gdn` | −198.2 tok/s | `[−203.2, −193.2]` | `[−205.4, −191.1]` | −109.880 | <0.00001 | **<0.00001** | Yes | 0/5/0 |
| `cms - tmt0` | −1,057.8 tok/s | `[−1,075.3, −1,040.2]` | `[−1,085.0, −1,030.5]` | −167.309 | <0.00001 | **<0.00001** | Yes | 0/5/0 |
| `gdn - tmt0` | −2,439.5 tok/s | `[−2,456.7, −2,422.3]` | `[−2,468.1, −2,411.0]` | −393.790 | <0.00001 | **<0.00001** | Yes | 0/5/0 |
| `cms - gdn` | +1,381.8 tok/s | `[+1,374.6, +1,388.9]` | `[+1,369.2, +1,394.3]` | +535.030 | <0.00001 | **<0.00001** | Yes | 5/0/0 |

### Per-Seed Held-Out Breakdown

| Seed | Arm | P1 Recall (1-Hop / 2-Hop) | P1 BPB | P2 BPB | CL Prior P2 | CL New P2 | P2 Recall | Train tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7301 | `tmt0` | 43.75% (40.6 / 46.9) | 1.232 | 4.005 | 37.5% | 100.0% | 44.53% | 3,711.7 |
| 7301 | `gdn` | 49.22% (50.0 / 48.4) | 1.100 | 4.576 | 37.5% | 100.0% | 40.62% | 1,282.6 |
| 7301 | `cms` | 44.53% (43.8 / 45.3) | 2.946 | 5.378 | 37.5% | 100.0% | 38.28% | 2,663.7 |
| 7301 | `tmt0x3+swa` | 96.09% (98.4 / 93.8) | 1.526 | 3.710 | 37.5% | 100.0% | 93.75% | 3,695.5 |
| 7301 | `gdnx3+swa` | 100.00% (100.0 / 100.0) | 1.691 | 3.852 | 37.5% | 100.0% | 67.97% | 1,083.0 |
| 7301 | `cmsx3+swa` | 100.00% (100.0 / 100.0) | 3.926 | 6.003 | 37.5% | 100.0% | 96.09% | 2,490.8 |
| 7312 | `tmt0` | 48.44% (43.8 / 53.1) | 3.710 | 4.852 | 25.0% | 100.0% | 45.31% | 3,705.6 |
| 7312 | `gdn` | 32.81% (37.5 / 28.1) | 1.507 | 4.566 | 25.0% | 100.0% | 24.22% | 1,280.7 |
| 7312 | `cms` | 44.53% (43.8 / 45.3) | 1.742 | 4.424 | 25.0% | 100.0% | 33.59% | 2,656.6 |
| 7312 | `tmt0x3+swa` | 100.00% (100.0 / 100.0) | 1.640 | 4.026 | 25.0% | 100.0% | 95.31% | 3,768.2 |
| 7312 | `gdnx3+swa` | 93.75% (100.0 / 87.5) | 1.769 | 4.577 | 31.2% | 100.0% | 80.47% | 1,081.8 |
| 7312 | `cmsx3+swa` | 99.22% (100.0 / 98.4) | 1.946 | 4.110 | 25.0% | 100.0% | 80.47% | 2,535.7 |
| 7323 | `tmt0` | 53.91% (45.3 / 62.5) | 1.988 | 4.897 | 6.2% | 100.0% | 41.41% | 3,734.7 |
| 7323 | `gdn` | 35.94% (37.5 / 34.4) | 1.409 | 4.877 | 6.2% | 100.0% | 32.81% | 1,284.3 |
| 7323 | `cms` | 47.66% (48.4 / 46.9) | 2.289 | 6.031 | 6.2% | 93.8% | 38.28% | 2,662.1 |
| 7323 | `tmt0x3+swa` | 98.44% (100.0 / 96.9) | 1.971 | 4.044 | 6.2% | 100.0% | 84.38% | 3,711.9 |
| 7323 | `gdnx3+swa` | 96.88% (100.0 / 93.8) | 1.941 | 4.089 | 6.2% | 100.0% | 48.44% | 1,091.2 |
| 7323 | `cmsx3+swa` | 100.00% (100.0 / 100.0) | 2.943 | 4.509 | 12.5% | 100.0% | 61.72% | 2,494.7 |
| 7334 | `tmt0` | 48.44% (54.7 / 42.2) | 1.478 | 4.070 | 43.8% | 100.0% | 48.44% | 3,747.4 |
| 7334 | `gdn` | 22.66% (26.6 / 18.8) | 0.952 | 4.398 | 43.8% | 100.0% | 32.03% | 1,290.2 |
| 7334 | `cms` | 48.44% (53.1 / 43.8) | 2.273 | 5.492 | 43.8% | 100.0% | 26.56% | 2,673.7 |
| 7334 | `tmt0x3+swa` | 99.22% (100.0 / 98.4) | 1.594 | 4.030 | 43.8% | 100.0% | 93.75% | 3,728.4 |
| 7334 | `gdnx3+swa` | 98.44% (100.0 / 96.9) | 1.576 | 4.185 | 62.5% | 100.0% | 89.06% | 1,086.4 |
| 7334 | `cmsx3+swa` | 94.53% (98.4 / 90.6) | 2.333 | 4.983 | 43.8% | 100.0% | 76.56% | 2,501.8 |
| 7345 | `tmt0` | 42.97% (50.0 / 35.9) | 2.262 | 4.693 | 6.2% | 100.0% | 28.12% | 3,718.2 |
| 7345 | `gdn` | 27.34% (25.0 / 29.7) | 1.715 | 4.951 | 12.5% | 100.0% | 28.12% | 1,282.1 |
| 7345 | `cms` | 37.50% (39.1 / 35.9) | 2.380 | 5.374 | 18.8% | 100.0% | 33.59% | 2,672.7 |
| 7345 | `tmt0x3+swa` | 99.22% (100.0 / 98.4) | 1.675 | 3.719 | 12.5% | 100.0% | 92.97% | 3,684.9 |
| 7345 | `gdnx3+swa` | 54.69% (62.5 / 46.9) | 1.912 | 4.124 | 12.5% | 100.0% | 43.75% | 1,086.5 |
| 7345 | `cmsx3+swa` | 100.00% (100.0 / 100.0) | 2.815 | 5.564 | 18.8% | 100.0% | 61.72% | 2,506.7 |

---

## Honest Trade-Offs & Limitations

1. **Recall vs Prose BPB Pareto Split:** Replacing layer 4 with `CausalSWABlock` unlocks `+51` to `+55 pp` live associative and 2-hop recall across all three recurrent backbones, but incurs a Holm-significant `+0.441` Phase-1 prose BPB regression on `gdnx3+swa` vs pure `gdn` (`1.778` vs `1.337`) and a consistent `5/5`-seed BPB regression on `cmsx3+swa` vs `cms` (`2.793` vs `2.326`). On `tmt0x3+swa`, SWA improves both live recall (`98.59%`) and post-shift prose BPB (`3.906`) without hurting training speed, making `tmt0x3+swa` the best all-around hybrid while pure `gdn` remains the Phase-1 prose BPB specialist.
2. **Window Span Dependency:** As demonstrated by the dev `W = 20` ablation (`44.8%–45.3%` recall vs `97.4%–98.7%` at `W = 48`), hybrid SWA's retrieval advantage depends on bindings remaining inside the causal window `W`. Beyond `W`, recall falls back to the recurrent backbone (`~34%–48%`).
3. **Zero-Replay Continual Learning Wall:** None of the six stacks mitigates parametric catastrophic forgetting without replay (`cl_p2` sits at `23.8%–30.0%` near the `25%` chance floor across all arms). Hybrid SWA protects the *algorithmic* in-context recall circuit far better than parametric facts (`92.03%` post-shift recall for `tmt0x3+swa`), confirming that replay or consolidation remains necessary for parametric CL.
4. **Scale, Synthetic Prose & Shared-Host Timing:** Models are ~42K parameters trained with batched sequence BPTT on compact synthetic English prose and ~36-byte episodes. Concurrent jobs ran on Host R WSL1 during execution; absolute wall-clock throughput reflects shared-host load, though all six arms ran sequentially within each seed worker so relative arm ratios remain comparable.

---

## Frozen Artifacts & SHA-256 Digests

- **Freeze commit SHA:** `271cb14c45320ab88227beefa7d211c365bba27d`
- **Post-freeze code/test diff:** `git diff 271cb14c45320ab88227beefa7d211c365bba27d..HEAD -- src/ test/` is `0` bytes.
- **Digest convention:** Source/test digests below are LF-normalized git-blob SHA-256s matching freeze commit `271cb14c45320ab88227beefa7d211c365bba27d`.

| File / Artifact | SHA-256 Digest |
| --- | --- |
| `src/tmt/model/blocks.py` | `9b2fdf53c176d4b44c3511f7bcc3b1fa756eaf77933fafd8aa896f0ff443da8d` |
| `src/tmt/model/hybrid.py` | `937699a17256d6b1e6c484dc808e74c53c544bfa52c52182ae0b9b2086824097` |
| `src/tmt/model/model.py` | `d172ca9cc6dbe7e783845e7f5cb92298240797e52a44b51f4afa5a93a88eceb9` |
| `src/tmt/runtime/checkpoint.py` | `5957cd244d4097255490db2b8df90b904a3dd693aaf5f3830aec922197f37bf1` |
| `src/tmt/runtime/i48_benchmark.py` | `218afc82d65983d3856b9b5dc50d7b6355d924941f05493bb468df1f9c594992` |
| `test/model/test_hybrid_swa.py` | `db37259551003df152704cf963904e5e739f64b5b9f2dd8afbbe928b27abd914` |
| `runs/held_out_w25_i48_271cb14.json` *(gitignored)* | `5e5e15f768e735812f637975147461a718d67666293d15fc8dc5996f85b8cb9f` |
| `runs/dev_cal_v1.json` *(gitignored)* | `52ad03b35ef746e5958066befdf7811751eff0b2d2ab0b26649bbe18646c2ac5` |
| `runs/dev_ablation.json` *(gitignored)* | `1f468cbe5b4be35b93912a2b9aea6305a97cf97984dbf990e53f9eba057deee0` |
