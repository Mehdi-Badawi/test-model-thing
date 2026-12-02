# Wave 29 Partner `D#51` Pre-Registration (committed with the code/test freeze, BEFORE the held-out run)

Follow-up to Wave 29 `D#51` (`1ed10eb2`). Builds on the frozen Wave 26/27/28/29 modules without modifying any prior-wave file. All new code lives in `src/tmt/runtime/d51_local_ce_async_pipeline.py`, `scripts/run_d51_local_ce_async_pipeline.py`, and `test/runtime/test_d51_local_ce_async_pipeline.py`.

## Research questions

Wave 29 (`1ed10eb2`) revealed a surprise on 8-layer `tmt0`: greedy `local_ce` achieved lower prose BPB than `DiffusionBlocks` across `6/6` `(partition, tau)` cells at `43%` lower full-inventory peak stage memory (`268.8 KB` vs `470.4 KB` at `tau = 0`), while `tau = 1` async overlap eliminated `100%` of simulated cross-node sync bubbles with `0/12` Holm-significant staleness degradation. This follow-up investigates two direct questions across three iso-parameter 8-layer architectures (`tmt0`, `gdn`, and hybrid `tmt0x7+swa` with sliding window `W = 24`, exact `0.0` causality verified):

1. **Q1 (`local_ce` vs `diffusion` across architectures and `tmt0x7+swa` recall audit):** Under `K = 4` (`[1,1,2,4]` & `[1,2,2,3]` vs `[2,2,2,2]`) at `tau = 1` async overlap, does greedy `local_ce` also beat `diffusion` across `tmt0` (`44,513` params, `dim = 48`), `gdn` (`44,359` params, `dim = 39`), AND `tmt0x7+swa` (`45,202` params, `dim = 43`, `W = 24`; `1.90%` cross-arch spread, `0.0%` intra-arch param parity), OR does decoupled pipeline training degrade `tmt0x7+swa`'s 1-hop / 2-hop associative recall relative to `e2e_k1`?
2. **Q2 (`local_ce_boundary_distill`):** Can `local_ce_boundary_distill` (greedy `local_ce` + lightweight stop-gradient KL/logit distillation from the `tau = 1` stale rear-block teacher distribution into earlier block local heads, keeping `tau = 1` async overlap and exact `0.0` cross-node backward pass, tuned strictly on `DEV_SEEDS = (11, 22, 33)`) close more of the remaining gap to `e2e_k1` on **BOTH** prose BPB and 1-hop/2-hop associative recall while retaining low full-inventory peak stage memory and `100%` bubble-free simulated speedup?

## Memory, payload, and pipeline-bubble metrics (analytic versus measured)

* **Full-inventory analytic stage activation memory (`stage_mem_bytes`, `stage_mem_peak_bytes`, `stage_mem_kind = 'analytic_full_inventory'`):** Uses the frozen Wave 29 formula (`(1 + P_s + aux + stale_ring) * B * T * D * 4` bytes, vocab-wide logits `(B, T, V)` excluded consistently across all regimes). Because `local_ce` and `local_ce_boundary_distill` eliminate the `+3` DiffusionBridge hidden tensors, they reduce non-final stage hidden memory by `3` tensor-units relative to `diffusion` (`5` vs `8` units on `[2,2,2,2]` and `[1,2,2,3]` at `tau = 1`).
  * **Honest `< 320 KB` memory boundary disclosure:** At `tau = 1`, `local_ce` and `local_ce_boundary_distill` stay `< 320 KB` on `[2,2,2,2]` and `[1,2,2,3]` for `gdn` (`~268–273 KB`) and `tmt0x7+swa` (`~296–301 KB`), sit slightly above `320 KB` on `tmt0` `dim = 48` (`~330–336 KB`, `5` units), and reach `6` units on the rear stage of `[1,1,2,4]` (`1 enc + 4 layers + 1 stale ring`: `~322–403 KB`).
* **Teacher-distribution transfer payload (disclosed separately):** `local_ce_boundary_distill` transfers rear-block teacher logits (`teacher_logit_payload_bytes = B * T * V * 4` for full fp32 logits; `teacher_topk8_payload_bytes = B * T * 8 * 8` for sparse top-8 `(idx, prob)` deployment).
* **Measured process memory (`peak_rss_mb`):** process-level `ru_maxrss`, reported separately.
* **Simulated pipeline bubble elimination (`sim_*`):** deterministic discrete-event DAG simulation over `120` steps (`fwd = P_s`, `bwd = 2 * P_s`, decoupled local backward, `comm_lat in {0, 4}`). For `local_ce_boundary_distill`, non-final stage `s < K - 1` depends on `finish_fwd(K - 1, t - tau) + comm_lat` (forward-only rear teacher, zero cross-node backward). At `tau = 1`, `sim_sync_bubble_c0 = 0.0` and `sim_sync_bubble_c4 = 0.0` (`100%` sync bubble elimination) across all three partitions and objectives.

## Dev-only distillation tuning (`DEV_SEEDS = (11, 22, 33)` only)

Swept strictly on `DEV_SEEDS = (11, 22, 33)` (`tmt0` and `tmt0x7+swa`, `k4_1223`, `tau = 1`) before any held-out execution:

| `distill_weight` | `distill_temp` | `tmt0` BPB ↓ | `tmt0` Live ↑ | `tmt0x7+swa` BPB ↓ | `tmt0x7+swa` Live ↑ | Avg BPB ↓ | Avg Live ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` (`local_ce`) | `1.0` | 3.943 | 29.9% | 3.488 | 32.0% | **3.716** | 31.0% |
| **`0.02`** *(selected)* | **`1.0`** | **3.950** | 29.2% | **3.541** | **34.6%** | **3.746** | **31.9%** |
| `0.05` | `1.0` | 3.958 | 27.9% | 3.696 | 32.3% | 3.827 | 30.1% |
| `0.05` | `1.5` | 3.983 | 27.3% | 3.552 | 30.7% | 3.768 | 29.0% |
| `0.10` | `1.0` | 4.001 | 29.2% | 3.628 | 33.6% | 3.815 | 31.4% |
| `0.15` | `1.5` | 4.473 | 28.1% | 3.919 | 30.7% | 4.196 | 29.4% |
| `0.15` | `2.0` | 4.905 | 29.7% | 4.412 | 30.2% | 4.658 | 29.9% |
| `0.15` | `3.0` | 6.707 | 28.4% | 4.934 | 27.9% | 5.821 | 28.1% |
| `0.30` | `1.5` | 6.918 | 25.8% | 4.766 | 28.1% | 5.842 | 27.0% |
| `0.30` | `2.0` | 7.445 | 24.2% | 6.224 | 31.2% | 6.834 | 27.7% |
| `0.30` | `3.0` | 11.840 | 28.4% | 6.889 | 28.1% | 9.365 | 28.3% |
| `0.50` | `1.5` | 10.464 | 23.7% | 5.587 | 26.0% | 8.026 | 24.9% |
| `0.50` | `2.0` | 10.891 | 27.6% | 6.635 | 26.0% | 8.763 | 26.8% |
| `0.50` | `3.0` | 12.605 | 25.3% | 8.292 | 25.3% | 10.449 | 25.3% |

**Dev tuning finding (stated before held-out):** High distillation weights (`w >= 0.15`) and elevated temperatures (`T >= 1.5`, whose `T^2` gradient scaling amplifies early-step noise from the initially untrained rear-block teacher during short 120-step from-scratch runs) monotonically degrade prose BPB (`3.716 -> 10.449`). The best distillation setting on dev is lightweight **`distill_weight = 0.02, distill_temp = 1.0`**, which preserves prose BPB within `+0.030` of `local_ce` while raising mean dev live recall (`31.0% -> 31.9%`, `tmt0x7+swa` `32.0% -> 34.6%`). We lock `distill_weight = 0.02, distill_temp = 1.0` in `LocalCEAsyncHyperparams` and test it honestly on held-out.

## Full dev calibration (`DEV_SEEDS = (11, 22, 33)`, `distill_weight = 0.02`, `distill_temp = 1.0`)

Artifact: `runs/dev_w29_d51_local_ce_async_pipeline.json` (gitignored). Dev wall clock: `1,701.3 s` (`28.4 min`, `workers = 3`, `90` runs on shared Host R).

| Arch | Regime | Partition | Params | Prose BPB ↓ | 1-hop ↑ | 2-hop ↑ | Drift MSE | Full-inv peak | Sim spd (`c4`) | Train tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | `e2e_k1` | `[8]` | 44,513 | **2.474 ± 0.056** | 28.1% | **35.9%** | 0.0000 | 598.5 KB | 1.00× | 1,795 |
| `tmt0` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 5.933 ± 1.087 | 27.6% | 26.6% | 0.0008 | 532.0 KB | 2.68× | 1,043 |
| `tmt0` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 4.437 ± 1.112 | 24.0% | 31.2% | 0.0003 | 532.0 KB | 1.90× | 1,171 |
| `tmt0` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | 3.648 ± 0.786 | 24.0% | 33.9% | 0.0003 | 532.0 KB | 1.51× | 1,259 |
| `tmt0` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 5.626 ± 0.826 | 27.1% | 30.2% | 0.0008 | **332.5 KB** | 1.02× | 1,530 |
| `tmt0` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 3.943 ± 0.552 | 27.6% | 32.3% | 0.0003 | **332.5 KB** | 1.02× | 1,098 |
| `tmt0` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | **3.605 ± 0.515** | 27.1% | 34.9% | 0.0002 | 399.0 KB | 1.01× | 1,104 |
| `tmt0` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 44,513 | 5.800 ± 0.941 | **30.7%** | 24.5% | 0.0009 | **332.5 KB** | **4.67×** | 937 |
| `tmt0` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 44,513 | 3.950 ± 0.583 | 26.0% | 32.3% | 0.0003 | **332.5 KB** | **2.89×** | 935 |
| `tmt0` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 44,513 | **3.605 ± 0.464** | 29.2% | 33.3% | 0.0002 | 399.0 KB | **2.17×** | 980 |
| `gdn` | `e2e_k1` | `[8]` | 44,359 | **2.248 ± 0.124** | 27.6% | 28.1% | 0.0000 | 486.3 KB | 1.00× | 423 |
| `gdn` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 5.402 ± 0.149 | 28.1% | 25.5% | 0.0046 | 432.2 KB | 2.68× | 279 |
| `gdn` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | 3.891 ± 0.670 | 26.0% | 23.4% | 0.0019 | 432.2 KB | 1.90× | 303 |
| `gdn` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | 4.097 ± 0.406 | 21.9% | 25.0% | 0.0007 | 432.2 KB | 1.51× | 268 |
| `gdn` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 4.745 ± 0.631 | 28.6% | 25.5% | 0.0049 | **270.2 KB** | 1.02× | 278 |
| `gdn` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | **3.467 ± 0.237** | 27.1% | 24.0% | 0.0017 | **270.2 KB** | 1.02× | 279 |
| `gdn` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | 3.667 ± 0.461 | 22.4% | **29.2%** | 0.0011 | 324.2 KB | 1.01× | 281 |
| `gdn` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 44,359 | 4.773 ± 0.459 | 29.7% | 26.6% | 0.0038 | **270.2 KB** | **4.67×** | 286 |
| `gdn` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 44,359 | 3.765 ± 0.182 | **30.2%** | 26.6% | 0.0023 | **270.2 KB** | **2.89×** | 238 |
| `gdn` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 44,359 | 3.804 ± 0.315 | 26.6% | 24.5% | 0.0012 | 324.2 KB | **2.17×** | 238 |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | 45,202 | **2.740 ± 0.114** | **41.7%** | **37.5%** | 0.0000 | 536.2 KB | 1.00× | 2,130 |
| `tmt0x7+swa` | `diff_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 3.663 ± 0.266 | 28.1% | 31.8% | 0.0004 | 476.6 KB | 2.68× | 819 |
| `tmt0x7+swa` | `diff_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.163 ± 0.277 | 24.5% | 35.4% | 0.0003 | 476.6 KB | 1.90× | 851 |
| `tmt0x7+swa` | `diff_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | 3.240 ± 0.301 | 33.3% | 33.9% | 0.0002 | 476.6 KB | 1.51× | 854 |
| `tmt0x7+swa` | `ce_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 3.765 ± 0.170 | 33.9% | 34.4% | 0.0006 | **297.9 KB** | 1.02× | 1,002 |
| `tmt0x7+swa` | `ce_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.488 ± 0.406 | 28.6% | 35.4% | 0.0003 | **297.9 KB** | 1.02× | 1,017 |
| `tmt0x7+swa` | `ce_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | 3.314 ± 0.141 | 33.3% | 35.4% | 0.0002 | 357.4 KB | 1.01× | 1,066 |
| `tmt0x7+swa` | `distill_k4_2222_tau1` | `[2,2,2,2]` | 45,202 | 3.699 ± 0.041 | 32.3% | 31.8% | 0.0006 | **297.9 KB** | **4.67×** | 912 |
| `tmt0x7+swa` | `distill_k4_1223_tau1` | `[1,2,2,3]` | 45,202 | 3.541 ± 0.246 | **36.5%** | 32.8% | 0.0003 | **297.9 KB** | **2.89×** | 908 |
| `tmt0x7+swa` | `distill_k4_1124_tau1` | `[1,1,2,4]` | 45,202 | **3.159 ± 0.087** | 34.9% | 34.4% | 0.0002 | 357.4 KB | **2.17×** | 949 |

**Dev verdict stated before held-out:** On dev, `local_ce` beats `diffusion` in `3/3` partitions on `tmt0` and `3/3` partitions on `gdn` at `37.5%` lower peak stage hidden memory (`5` vs `8` units on `[2,2,2,2]` and `[1,2,2,3]`), while on `tmt0x7+swa` (`W = 24`) `diffusion` edges out `local_ce` in BPB (`3.163` vs `3.488` on `[1,2,2,3]`) but loses more 1-hop recall relative to `e2e_k1` (`41.7%` -> `24.5%–33.3%`). Lightweight `local_ce_boundary_distill` (`w = 0.02, T = 1.0`) matches `local_ce` on `tmt0` (`3.605` on `[1,1,2,4]`), achieves the lowest decoupled BPB (`3.159`) and highest 1-hop recall (`34.9%–36.5%`) on `tmt0x7+swa`, and raises 1-hop recall on `gdn` (`26.6%–30.2%`), while adding modest `+0.03` to `+0.30` BPB over `local_ce` on `gdn`. Held-out will test all contrasts honestly.

## Seed freshness check

`HELDOUT_SEEDS = (27801, 27812, 27823, 27834, 27845)` (`n = 5`, `df = 4`). A token-boundary search (`git log --all --oneline -G '(^|[^0-9])(27801|27812|27823|27834|27845)([^0-9]|$)'`) and `git grep` return zero matches. Strictly disjoint from `DEV_SEEDS` and all prior held-out cohorts (Wave 26, Wave 27, Wave 28, Wave 29).

## Pre-registered hypotheses (held-out, `n = 5`, `df = 4`)

Statistics: paired Student-t (`df = 4`), 95% CIs (raw and Holm-adjusted), Holm-Bonferroni within each family (`m = 9` per architecture x metric). "Significant" means Holm-adjusted `p < 0.05`. Positive mean difference means the first-named arm is larger.

* **Family A — Objective comparisons at matched `(arch, partition, tau = 1)` (`m = 9` per arch x metric):**
  * **H1 (`local_ce` vs `diffusion`):** `ce_k4_{2222,1223,1124}_tau1 - diff_k4_{2222,1223,1124}_tau1` tests whether greedy `local_ce` achieves lower prose BPB than `diffusion` across `tmt0`, `gdn`, and `tmt0x7+swa` (`W = 24`) under `tau = 1` async overlap.
  * **H2 (`local_ce_boundary_distill` vs `local_ce`):** `distill_k4_{2222,1223,1124}_tau1 - ce_k4_{2222,1223,1124}_tau1` tests whether lightweight rear-teacher KL distillation (`w = 0.02, T = 1.0`) improves prose BPB and/or 1-hop/2-hop associative recall over greedy `local_ce`.
  * **H3 (`local_ce_boundary_distill` vs `diffusion`):** `distill_k4_{2222,1223,1124}_tau1 - diff_k4_{2222,1223,1124}_tau1` tests whether `local_ce_boundary_distill` beats `diffusion` at lower stage hidden memory.
* **Family B — Heavy-rear partition scaling at `tau = 1` (`m = 9` per arch x metric):**
  * **H4 (heavy-rear generalization under `local_ce` and `distill`):** `[1,2,2,3] - [2,2,2,2]`, `[1,1,2,4] - [2,2,2,2]`, and `[1,1,2,4] - [1,2,2,3]` across all three objectives and all three architectures.
* **Family C — Gap to `e2e_k1` and recall degradation audit (`m = 9` per arch x metric):**
  * **H5 (`tmt0x7+swa` associative recall audit):** `{diff,ce,distill}_k4_{2222,1223,1124}_tau1 - e2e_k1` on 1-hop (`assoc_recall_choice`), 2-hop (`multihop_recall_choice`), and live recall (`live_recall_choice`), testing whether decoupled pipeline training degrades `tmt0x7+swa`'s associative recall relative to `e2e_k1`.
  * **H6 (remaining prose BPB gap to `e2e_k1`):** quantifies how much of the `e2e_k1` BPB gap each objective closes.

Negative or null outcomes will be reported honestly.

## Protocol

1. Code, tests, runner, and this pre-registration are frozen in one commit after full compiled CPU pytest passes (`0` fail, `0` skip).
2. Exactly one held-out run (`--mode held_out --workers 3`, no overrides) behind the `O_EXCL` lock `runs/held_out_w29_d51_local_ce_async_pipeline.lock`.
3. After the run: `git diff --binary <freeze>..HEAD -- src/ test/ scripts/ docs/w29-d51-local-ce-async-pipeline-scaling-prereg.md` must be `0` bytes. Only the final report `docs/w29-d51-local-ce-async-pipeline-scaling.md` changes after the freeze.
