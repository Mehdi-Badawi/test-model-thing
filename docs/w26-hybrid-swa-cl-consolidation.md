# Wave 26: Memory-Capped Continual-Learning Consolidation on Hybrid `tmt0x3+swa` vs `tmt0`

## Executive Summary

Wave 25 (`I#48`) demonstrated that replacing layer 4 of a 4-layer `tmt0` stack with `CausalSWABlock` (`tmt0x3+swa`) unlocks `98.59%` live associative/2-hop recall at `3,718 tok/s` speed parity with pure `tmt0`, yet collapsed `100.0% -> 25.0%` on Domain A under `60` Phase-2 zero-replay shift updates. Wave 26 evaluates **six matched-update, strict `<= 25,000 B` retained-state continual-learning (CL) strategies** across **both `tmt0` and `tmt0x3+swa`** (12 arms total, `42,257` vs `42,641` trainable parameters, **`0.91%` spread <= `3.00%`**) on a single held-out execution over five fresh seeds `(7701, 7712, 7723, 7734, 7745)` (`wall = 117.8s`, `workers = 5`, Host R WSL1 CPU).

**Key Held-Out Findings (`n = 5` fresh seeds, Holm-Bonferroni paired Student-$t$, `df = 4`):**

1. **Compact `<= 25,000 B` Replay Solves Wave 25's Domain-A Collapse While Boosting Live Recall:**
   - `tmt0x3+swa::ce_replay_25kb` (`24,994 B`) achieves **`98.75 ± 2.80%`** Domain-A retention vs `25.00 ± 8.84%` for `online_zero_replay` (**`+73.75 pp`**, `Holm CI [+54.58, +92.92]`, `p_holm = 0.00028`, `5/5` wins), **`100.00%`** Domain-B acquisition, **`98.91 ± 0.70%`** Phase-2 live recall (`+6.88 pp`, `p_holm = 0.02731`), and **`1.991 ± 0.166`** Phase-2 prose BPB (`-1.652`, `p_holm = 0.00025`).
   - `tmt0x3+swa::salience_micro_replay_25kb` (`24,999 B`, token-ID-agnostic Efraimidis-Spirakis surprise-weighted sampling) achieves **`86.25 ± 5.23%`** Domain-A retention (`+61.25 pp`, `p_holm = 0.00237`), `100.00%` Domain-B acquisition, and the **highest Phase-2 live recall** of all active CL arms (**`99.53 ± 0.70%`**, beating `ce_replay_25kb` by `+0.63 pp`, `p_holm = 0.04839`).
2. **Top-`K` `T0`-Logit Prose Anchor Achieves Best Post-Shift Prose BPB:**
   - `tmt0x3+swa::salience_kl_anchor_25kb` (`14,329 B` replay + `10,658 B` top-`8` `T0` prose anchor = `24,987 B`) achieves **`1.762 ± 0.155`** Phase-2 prose BPB — **`-1.881 BPB`** vs `online_zero_replay` (`3.643`, `p_holm = 0.00027`, `5/5` wins) and **`-0.229 BPB`** vs `ce_replay_25kb` (`1.991`, `Holm CI [-0.350, -0.109]`, `p_holm = 0.00480`, `5/5` wins) — alongside `99.38%` live recall and `77.50%` Domain-A retention (`p_holm = 0.00296`).
3. **Positive Architecture × CL Synergy (`tmt0x3+swa` vs `tmt0`):**
   - Every `<= 25,000 B` CL strategy retains substantially more Domain A and live recall on `tmt0x3+swa` than on `tmt0`: `ce_replay_25kb` (`98.75%` vs `82.50%`, `+16.25 pp`), `salience_micro_replay_25kb` (`86.25%` vs `65.00%`, `+21.25 pp`), and `salience_kl_anchor_25kb` (`77.50%` vs `48.75%`, `+28.75 pp`), while maintaining `+48.28` to `+51.41 pp` Holm-significant live recall superiority (`p_holm <= 0.00010`).
4. **Buffer-Free `selective_rolling_lwf` (`0 B` Replay, `21,529 B` `int4` Teacher):**
   - Without raw prior examples, conflict-masked `int4` LwF cuts post-shift prose BPB drift (`3.643 -> 2.395`, `-1.247 BPB`, `p_holm = 0.00027`) and preserves `93.75%` live recall, but cannot prevent parametric Domain-A forgetting (`27.50%` vs `25.00%`, `p_holm = 0.17781`).

---

## Experimental Protocol & Dev Calibration (`(11, 22, 33)`)

- **Shared Architecture & Parity:** `tmt0` (`dim = 56`, `42,257` params) vs `tmt0x3+swa` (`dim = 48`, `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`, `42,641` params), `0.91%` spread (`<= 3.00%`).
- **Matched Update Budget:** Every arm runs `260` Phase-1 updates (`batch_mult = 3`) followed by exactly `60` Phase-2 updates (`320` total optimizer steps).
- **6 CL Strategies (`<= 25,000 B` auxiliary state cap enforced by `validate_byte_budget`):**
  1. `online_zero_replay` (`0 B`): Phase-2 Domain B + shifted prose only.
  2. `format_control` (`0 B`): Fresh Phase-1-distribution stream only (zero Domain-B training).
  3. `ce_replay_25kb` (`<= 25,000 B`): Uncompressed packed Phase-1 replay buffer (`7 + len + 2*n_ans` B/record).
  4. `salience_micro_replay_25kb` (`<= 25,000 B`): Token-ID-agnostic Efraimidis-Spirakis surprise-weighted sampling (`w = clamp(ex_loss / ema_loss, 0.5, 2.0)`).
  5. `selective_rolling_lwf` (`0 B` replay, `<= 25,000 B` `int4` teacher): Conflict-masked KL on non-answer Phase-2 tokens (`weights <= 0.1`).
  6. `salience_kl_anchor_25kb` (`bytes_replay + bytes_anchor <= 25,000 B`): Salience micro-replay + frozen `T0` top-`8` logit prose anchor (`4 + len + 4*8*T` B/doc).

### Dev Calibration Grid (`seeds = (11, 22, 33)`)

| `p2_lr_scale` | `anchor_kl_weight` | `tmt0` `sal_kl` A_ret / BPB2 | `tmt0x3+swa` `sal_kl` A_ret / rec / BPB2 | `tmt0x3+swa` `ce_replay` A_ret / B_acq | Selection Note |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.5 | 0.25 | 68.75% / 2.307 | 87.50% / 98.96% / 1.901 | 97.92% / 100.00% | `tmt0` B_acq drops to 97.92% |
| **0.8** | **0.50** | **75.00% / 2.374** | **93.75% / 98.96% / 1.905** | **100.00% / 100.00%** | **Selected interior optimum** |
| 1.1 | 0.25 | 77.08% / 2.513 | 83.33% / 99.22% / 1.958 | 100.00% / 100.00% | Higher LR hurts `tmt0x3+swa` A_ret |
| 0.8 | 0.10 | 72.92% / 2.525 | 93.75% / 98.96% / 2.012 | 100.00% / 100.00% | Weak prose BPB anchoring |
| 0.8 | 0.25 | 72.92% / 2.420 | 93.75% / 98.96% / 1.950 | 100.00% / 100.00% | Suboptimal `tmt0` A_ret & BPB2 |
| 0.8 | 0.75 | 72.92% / 2.357 | 93.75% / 98.96% / 1.882 | 100.00% / 100.00% | Diminishing BPB2 vs `0.50` |
| 0.8 | 1.00 | 72.92% / 2.348 | 93.75% / 98.96% / 1.868 | 100.00% / 100.00% | Diminishing BPB2 vs `0.50` |

### Seed Freshness Audit

All `653` git refs and `146` worktree `docs/` & `runs/` directories were scanned with word-boundary regex `(?<![0-9.])(7701|7712|7723|7734|7745)(?![0-9.])`: **`0`** prior seed occurrences were found.

---

## Frozen Held-Out Results (`(7701, 7712, 7723, 7734, 7745)`)

Executed **once** on freeze commit `c90b4d3e043ff4017f37f3f10e99e11c00973f48` (`wall = 117.8s`, `workers = 5`, `O_EXCL` marker `runs/held_out_w26_cl_c90b4d3.lock`).

### Aggregate 5-Seed Summary (Mean ± SD)

| Arm | Domain-A Ret (`P2->A`) | Domain-B Acq (`P2->B`) | P2 Live Recall (1-Hop / 2-Hop) | P1 BPB | P2 BPB | Bytes (`Rep + Anc = Tot`) | Train tok/s | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0::online_zero_replay` | 20.00 ± 8.15% | 100.00 ± 0.00% | 41.72 ± 5.86% (40.9 / 42.5%) | 1.685 | 3.491 ± 0.197 | `0 + 0 = 0 B` | 7,146.7 | 87.0 MB |
| `tmt0::format_control` | 100.00 ± 0.00% | 20.00 ± 8.15% | 51.09 ± 4.01% (53.1 / 49.1%) | 1.685 | 1.728 ± 0.243 | `0 + 0 = 0 B` | 7,446.2 | 88.0 MB |
| `tmt0::ce_replay_25kb` | 82.50 ± 5.23% | 97.50 ± 5.59% | 50.62 ± 4.80% (50.9 / 50.3%) | 1.685 | 2.140 ± 0.145 | `24,994 + 0 = 24,994 B` | 6,093.7 | 94.1 MB |
| `tmt0::salience_micro_replay_25kb` | 65.00 ± 18.01% | 98.75 ± 2.80% | 48.28 ± 4.60% (49.4 / 47.2%) | 1.685 | 2.236 ± 0.101 | `24,996 + 0 = 24,996 B` | 5,992.7 | 94.5 MB |
| `tmt0::selective_rolling_lwf` | 21.25 ± 7.13% | 100.00 ± 0.00% | 42.34 ± 6.66% (41.6 / 43.1%) | 1.685 | 2.438 ± 0.114 | `0 + 21,281 = 21,281 B` | 6,445.9 | 94.5 MB |
| `tmt0::salience_kl_anchor_25kb` | 48.75 ± 16.77% | 98.75 ± 2.80% | 47.97 ± 1.80% (49.1 / 46.9%) | 1.685 | 1.939 ± 0.100 | `14,341 + 10,658 = 24,999 B` | 5,218.2 | 96.2 MB |
| `tmt0x3+swa::online_zero_replay` | 25.00 ± 8.84% | 100.00 ± 0.00% | 92.03 ± 3.19% (95.0 / 89.1%) | 1.597 | 3.643 ± 0.221 | `0 + 0 = 0 B` | 6,193.8 | 96.2 MB |
| `tmt0x3+swa::format_control` | 100.00 ± 0.00% | 20.00 ± 5.23% | 99.69 ± 0.43% (99.4 / 100.0%) | 1.597 | 1.470 ± 0.145 | `0 + 0 = 0 B` | 6,364.7 | 96.2 MB |
| `tmt0x3+swa::ce_replay_25kb` | **98.75 ± 2.80%** | **100.00 ± 0.00%** | 98.91 ± 0.70% (99.7 / 98.1%) | 1.597 | 1.991 ± 0.166 | `24,994 + 0 = 24,994 B` | 5,284.4 | 96.2 MB |
| `tmt0x3+swa::salience_micro_replay_25kb` | 86.25 ± 5.23% | **100.00 ± 0.00%** | **99.53 ± 0.70%** (99.7 / 99.4%) | 1.597 | 1.985 ± 0.205 | `24,999 + 0 = 24,999 B` | 5,245.4 | 96.2 MB |
| `tmt0x3+swa::selective_rolling_lwf` | 27.50 ± 7.13% | **100.00 ± 0.00%** | 93.75 ± 1.56% (97.2 / 90.3%) | 1.597 | 2.395 ± 0.229 | `0 + 21,529 = 21,529 B` | 5,632.4 | 96.2 MB |
| `tmt0x3+swa::salience_kl_anchor_25kb` | 77.50 ± 9.48% | **100.00 ± 0.00%** | 99.38 ± 0.65% (99.7 / 99.1%) | 1.597 | **1.762 ± 0.155** | `14,329 + 10,658 = 24,987 B` | 4,651.4 | 96.7 MB |

### Holm-Bonferroni Paired Student-$t$ Intervals (`n = 5`, `df = 4`, `m = 8` Comparisons per Family)

| Metric | Comparison | Mean Diff | 95% Paired CI | Holm-Adjusted CI | $t_4$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig | W/L/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `p2_cl_prior` | `swa::ce_replay_25kb - swa::online_zero` | **+73.75 pp** | `[+63.63, +83.87]` | `[+54.58, +92.92]` | +20.237 | 0.00004 | **0.00028** | Yes | 5/0/0 |
| `p2_cl_prior` | `swa::salience_micro - swa::online_zero` | **+61.25 pp** | `[+46.32, +76.18]` | `[+34.00, +88.50]` | +11.392 | 0.00034 | **0.00237** | Yes | 5/0/0 |
| `p2_cl_prior` | `swa::salience_kl - swa::online_zero` | **+52.50 pp** | `[+38.40, +66.60]` | `[+27.87, +77.13]` | +10.340 | 0.00049 | **0.00296** | Yes | 5/0/0 |
| `p2_cl_prior` | `swa::salience_micro - swa::ce_replay` | −12.50 pp | `[−17.99, −7.01]` | `[−21.60, −3.40]` | −6.325 | 0.00320 | **0.01599** | Yes | 0/5/0 |
| `p2_cl_prior` | `swa::salience_kl - swa::ce_replay` | −21.25 pp | `[−33.02, −9.48]` | `[−39.54, −2.96]` | −5.013 | 0.00742 | **0.02969** | Yes | 0/5/0 |
| `p2_cl_prior` | `swa::salience_kl - tmt0::salience_kl` | +28.75 pp | `[+7.08, +50.42]` | `[−2.17, +59.67]` | +3.683 | 0.02115 | 0.06345 | No | 5/0/0 |
| `p2_cl_prior` | `swa::salience_micro - tmt0::salience_micro` | +21.25 pp | `[+0.28, +42.22]` | `[−5.15, +47.65]` | +2.814 | 0.04813 | 0.09626 | No | 4/0/1 |
| `p2_cl_prior` | `swa::selective_lwf - swa::online_zero` | +2.50 pp | `[−1.75, +6.75]` | `[−1.75, +6.75]` | +1.633 | 0.17781 | 0.17781 | No | 2/0/3 |
| `p2_live_recall` | `swa::salience_kl - tmt0::salience_kl` | **+51.41 pp** | `[+49.30, +53.51]` | `[+47.42, +55.39]` | +67.868 | <0.00001 | **<0.00001** | Yes | 5/0/0 |
| `p2_live_recall` | `swa::salience_micro - tmt0::salience_micro` | **+51.25 pp** | `[+45.65, +56.85]` | `[+41.03, +61.47]` | +25.419 | 0.00001 | **0.00010** | Yes | 5/0/0 |
| `p2_live_recall` | `swa::salience_kl - swa::online_zero` | **+7.34 pp** | `[+3.87, +10.81]` | `[+1.28, +13.41]` | +5.875 | 0.00419 | **0.02516** | Yes | 5/0/0 |
| `p2_live_recall` | `swa::salience_micro - swa::online_zero` | **+7.50 pp** | `[+3.90, +11.10]` | `[+1.52, +13.48]` | +5.779 | 0.00445 | **0.02516** | Yes | 5/0/0 |
| `p2_live_recall` | `swa::ce_replay - swa::online_zero` | **+6.88 pp** | `[+3.16, +10.59]` | `[+1.10, +12.65]` | +5.132 | 0.00683 | **0.02731** | Yes | 5/0/0 |
| `p2_live_recall` | `swa::salience_micro - swa::ce_replay` | **+0.63 pp** | `[+0.19, +1.06]` | `[+0.01, +1.24]` | +4.000 | 0.01613 | **0.04839** | Yes | 4/0/1 |
| `p2_prose_bpb` | `swa::salience_micro - swa::online_zero` | **−1.658** | `[−1.856, −1.459]` | `[−2.034, −1.282]` | −23.191 | 0.00002 | **0.00016** | Yes | 0/5/0 |
| `p2_prose_bpb` | `swa::ce_replay - swa::online_zero` | **−1.652** | `[−1.879, −1.425]` | `[−2.066, −1.237]` | −20.184 | 0.00004 | **0.00025** | Yes | 0/5/0 |
| `p2_prose_bpb` | `swa::salience_kl - swa::online_zero` | **−1.881** | `[−2.160, −1.602]` | `[−2.344, −1.418]` | −18.706 | 0.00005 | **0.00027** | Yes | 0/5/0 |
| `p2_prose_bpb` | `swa::selective_lwf - swa::online_zero` | **−1.247** | `[−1.430, −1.065]` | `[−1.567, −0.928]` | −18.955 | 0.00005 | **0.00027** | Yes | 0/5/0 |
| `p2_prose_bpb` | `swa::salience_kl - swa::ce_replay` | **−0.229** | `[−0.307, −0.152]` | `[−0.350, −0.109]` | −8.210 | 0.00120 | **0.00480** | Yes | 0/5/0 |

---

## Honest Trade-Offs & Limitations

1. **Retention vs Prose-BPB Pareto Split:** `ce_replay_25kb` maximizes Domain-A retention (`98.75%`), `salience_micro_replay_25kb` maximizes Phase-2 live recall (`99.53%`), and `salience_kl_anchor_25kb` minimizes post-shift prose BPB (`1.762`, `-0.229` vs `ce_replay_25kb`) because reserving `10,658 B` for the top-`8` `T0` prose anchor leaves `14,329 B` for replay.
2. **Buffer-Free LwF Cannot Recover Unseen Parametric Facts:** `selective_rolling_lwf` (`0 B` replay, `21,529 B` `int4` teacher) reduces prose drift (`-1.247 BPB`) but remains near chance on Domain A (`27.50%`), confirming that compact replay is required for disjoint parametric facts.
3. **Scale:** Experiments use ~42K-parameter models on compact synthetic English prose and 16-fact domains.

---

## Frozen Artifacts & LF-Normalized SHA-256 Digests

- **Freeze commit SHA:** `c90b4d3e043ff4017f37f3f10e99e11c00973f48`
- **Post-freeze code/test diff:** `git diff --binary c90b4d3e043ff4017f37f3f10e99e11c00973f48..HEAD -- src/ test/` is `0` bytes.

| File / Artifact | LF-Normalized SHA-256 Digest |
| --- | --- |
| `src/tmt/runtime/hybrid_swa_cl.py` | `671c90ba63a6e3c445056e16c33ba15d1fb893c7acc9a9c7bffb3b7692443595` |
| `test/runtime/test_hybrid_swa_cl.py` | `34334bef1a4abd80e227f6d39c71caedf7d3befa44be35c8973d2583682ee1e3` |
| `scripts/run_hybrid_swa_cl.py` | `d4c4d67ad7f54dc29b0288d4df74f458869593f329543f1d2fc63f2295e67214` |
| `runs/held_out_w26_cl_c90b4d3.json` *(gitignored)* | `8f57594b907ee1d7037684bb4e3fdfc25f1a9e37b9893f72cd5ba9a4fe4a3edb` |
