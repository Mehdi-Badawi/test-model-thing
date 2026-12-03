# Wave 33 Partner (`D#51 x D#52`) Report: Stabilizing Bimodal Early-Stage `SalienceKV` Recall in Zero-Cross-Stage-Gradient `K = 4` Pipelines (`n = 8`, `df = 7`)

Follow-up to `f01d8a2ba7c0edd9189402fdf032790b3b6b47d9` (Wave 32). Freeze commit `5106d76240817779c321716fa9b0a2bace422186` (pre-registration `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` committed in the same freeze commit, before any held-out seed ran). Single `O_EXCL` held-out run on `HELDOUT_SEEDS = (41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278)` (`cohort_sha = 3cd66856aeaba979`), `--workers 3`, `nice -n 10`, wall `406.3 s`, Host R WSL1 `Ubuntu` (CPU MLX, single host).

## Headline (read this first)

1. **Null result: stabilization is not demonstrated.** None of the three Stage-0 interventions (`warm25`, `warm50`, `warm_explore`) differs significantly from the Wave 32 reference `pair_lnh0_k4_2123_tau1` on any metric, under either per-metric Holm or pooled-family Holm (every Family A `p_holm` is `1.00000`; every `95%` CI spans zero). On the pre-declared primary metric, beyond-window recall, the deltas are `+6.71 pp` (`warm25`, CI `[-19.53, +32.94]`), `-0.20 pp` (`warm50`, `[-26.31, +25.92]`) and `+4.04 pp` (`warm_explore`, `[-16.20, +24.27]`). With per-arm SD `17-30 pp` at `df = 7`, only effects `>= ~25 pp` are detectable, so this is *absence of confirmation*, not evidence of no effect.
2. **Reliability (P2, descriptive): the best arm looks better, the dose arms do not.** Seeds with beyond-window recall `<= 30%` ("collapsed") out of `8`: reference `4`, `warm25` `2`, `warm50` `4`, `warm_explore` `5`. Beyond-recall SD: reference `26.48 pp`, `warm25` `23.73`, `warm50` `16.51`, `warm_explore` `30.04`. The pre-declared reliability criterion (lower collapse count **and** lower SD than the reference) is met *descriptively by `warm25` only*; `warm25` vs reference on collapse count (`2/8` vs `4/8`) is not distinguishable from chance (paired exact McNemar `p = 0.625`, `3` vs `1` discordant same-seed pairs; Fisher exact two-sided `p = 0.60839`, `2/8` vs `4/8`), and the longer warm-up (`warm50`) and the exploration arm do not reproduce it. Only `1/8` seeds reach the `>= 90%` "bound" level for the reference, `warm25` and `warm_explore`, and `0/8` for `warm50`. **The bimodality is not removed.**
3. **BPB did not regress, and did not improve measurably (P3).** Prose BPB deltas vs the reference are `-0.0260` (`warm25`, CI `[-0.0925, +0.0404]`), `-0.0219` (`warm50`) and `-0.0395` (`warm_explore`), all `p_raw >= 0.385`. The pre-declared non-inferiority convention (upper CI bound `< +0.10` BPB) is met by all three arms; this is a reporting convention, not a Holm-gated test.
4. **The remaining BPB gap to E2E is unchanged in sign and not closed (P4).** Versus `early_stage_kv::e2e_k1` (`0.684 +- 0.115`), the reference is `+0.1637` BPB (CI `[-0.0440, +0.3714]`, `p_holm = 0.24426`), and the three interventions are `+0.1377` (`warm25`), `+0.1418` (`warm50`) and `+0.1242` (`warm_explore`), none significant (`p_holm = 0.24426` each; the Wave 32 contrast was `+0.148`, `p_holm = 0.03586`). The direction replicates the Wave 32 gap (`+0.12..+0.16` here vs `+0.148`), but significance did not replicate at this cohort's larger BPB SD (`0.209` for the reference). No gap-closure claim was pre-registered, and none is made.
5. **The dev diagnosis was real on one seed and did not generalize (post-hoc, see below).** The Stage-0 "gate sign collapse" that explained dev seed `33` appears in `0/8` reference seeds on the held-out cohort (`4/32` decoupled arm-seeds overall, of which `3` collapsed in recall). Most held-out recall collapses (`10/15` over the four decoupled early arms) are bank *misses* with a positive digit-salience gap, and `5/15` are retrieval failures with the digit already in the bank. A warm-up of the salience gate cannot be expected to fix those, which is the most likely reason the dev gain did not carry over. This explanation is post-hoc and untested.
6. **Not a decoupling-only problem.** `early_stage_kv::e2e_k1` is itself bimodal on this cohort (`53.06 +- 26.49%` beyond recall, per-seed `21.9%..85.9%`, `2/8` collapsed, SD `26.49 pp`), as it was in Wave 32 (`49.15 +- 28.81%`). Seed-level binding variance is a property of this task/optimization regime, not only of the zero-cross-stage-gradient pipeline.
7. **Hard invariants (scope-corrected, H1):** `0 / 1600` records how often the frozen float32 sum-of-squares verifier flagged a cross-stage gradient leak (`> 0.0`) per decoupled cell (`8` seeds x `200` steps, checked every step). It does **not** establish an exact `0.0` gradient on every decoupled step: that check could not flag a `NaN` (`nan > 0.0` is `False`) nor a real gradient with `|g| < ~1e-23` (float32 squares underflow); the hardened verifier (`not math.isfinite` and `max_abs > 0.0`) is covered by unit tests only and was not rerun on held-out. Also `1.10%` backbone parameter spread, `0B` freeze diff, `0B` diff on every Wave 26-32 file.

## Metric Scope & Disclosures

- **Selection and optimism.** The three interventions were chosen after two dev screening rounds on `DEV_SEEDS` (`12` arm configurations, `n = 3`), and the headline arm (`warm25`) was the best dev arm. Its dev advantage (`+12.5 pp`, `0` collapsed seeds of `3`) shrank to `+6.7 pp` (CI spanning zero) on the held-out cohort: a typical winner's-curse pattern. Dev results are not evidence.
- **Multiplicity.** The confirmatory columns are **per-metric Holm** (`m = 3 / 4 / 4` contrasts per metric for Families A / B / C), as pre-registered. The `p_holm (pooled)` column adjusts across all `5 x m` tests in a family (`15 / 20 / 20`) and is the conservative sensitivity analysis. Nothing is significant under either (the smallest per-metric Holm value in the whole report is `0.15426`, Family C `recall_span48`; the smallest pooled value is `0.77129`). `recall_span16/48/80` rows are descriptive.
- **No `holm_ci`.** CIs are plain `95%` paired `t` intervals (`t_{0.975,7} = 2.365`), not simultaneous.
- **Parameter parity.** Backbone spread `1.10%` (`28,305` vs `28,616`; hard gate `<= 2.00%`); no intervention adds an inference parameter. Training-only `LocalCEHead` modules (`25,635` params at `dim = 32`, `24,081` at `dim = 30`) are discarded at inference and **not** inside the gate; the total training-parameter spread across all cells is `88.50%`. Decoupled-vs-E2E contrasts therefore compare a decoupled run with extra training-only capacity against an E2E run without it.
- **Training-time-only controls.** Gate warm-up and exploration noise act only inside Stage 0's own local-CE loss during training; evaluation, the rear residual, and the analytic schedules are unchanged. `Stage-0` forward with every control off is bit-identical to `tmt.model.salience_kv.batched_forward`, and the trainer with every control off reproduces the Wave 32 trainer bit-for-bit (both unit-tested). The held-out JSON confirms the schedules actually ran (`stage0_gate_sg_steps`: `0 / 400 / 800 / 400`, `stage0_noise_steps`: `0 / 0 / 0 / 800` for reference / `warm25` / `warm50` / `warm_explore`, i.e. `50` and `100` warm steps and `100` noise steps per seed).
- **Trainer lag (`trainer_lag_impl = 'lagged_weight_recomputation'`):** the CPU trainer recomputes the upstream forward with `theta_{t-1}`; `Train tok/s` of decoupled cells (`~2.1-2.2k`) vs E2E (`~3.9k`) includes that extra forward **and** the per-step cross-stage gradient verification. It is not a multi-device throughput measurement.
- **Analytic DAG schedule (`sim_schedule_kind = 'analytic_discrete_event_dag'`):** `Sim Bubble` and `Sim Speedup` are deterministic analytic models with `tau = 1` cached boundary buffers, not multi-GPU measurements.
- **Analytic stage memory (`stage_mem_kind = 'analytic_full_inventory'`):** `(B, T, D)` fp32 ceilings, vocab logits excluded (`300.9 KB` for every `[2,1,2,3]` arm vs `451.4 KB` E2E at held-out shapes). Measured `Peak RSS` is per spawn worker and reported separately.
- **Cross-cohort variability.** The Wave 32 reference (`pair_lnh0_k4_2123_tau1`) reached `56.77%` beyond recall on its cohort and `39.84%` here; BPB replicated (`0.836` vs `0.848`). Absolute recall levels are cohort-dependent; only within-cohort paired contrasts are interpreted.
- **Single host, `n = 8`.** One CPU MLX host; no GPU or cross-host replication is claimed.
- **Table generation.** The tables below were produced with the script's `report` subcommand output of the same run (the run's stdout), from the published held-out JSON (SHA-256 below).

## Held-Out Tables

Seeds: `[41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278]` (`n = 8`, `df = 7`, `cohort_sha = 3cd66856aeaba979`), wall `406.3s`, workers `3`.

### Parameter Parity

| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa | 32 | 28,305 | +0.00% | 0.00 KB |
| `early_stage_kv` | salience_kv + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa | 30 | 28,616 | +1.10% | 2.19 KB |

Backbone parameter spread: **1.10%** (`<= 2.00%`).

Training-only `LocalCEHead` parameters (discarded at inference; not part of the backbone gate):

| Cell | Backbone params | `LocalCEHead` params | Total training params | Leak steps / checked steps |
| --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa::local_ce_k4_1124_tau1` | 28,305 | 25,635 | 53,940 | 0 / 1600 |
| `early_stage_kv::e2e_k1` | 28,616 | 0 | 28,616 | 0 / 0 |
| `early_stage_kv::pair_lnh0_k4_2123_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::warm_k4_2123_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::warm50_k4_2123_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::warm_explore_k4_2123_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |

Total training-parameter spread across all cells (backbone + heads): **88.50%** (disclosed, not gated).

### Stage-0 Interventions per Arm

| Backbone | Regime | Partition | Gate warm-up | Explore noise (anneal) | Stage-0 assoc-row mult |
| --- | --- | :---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 0.00 | 0.00 (0.00) | 1.0x |
| `early_stage_kv` | `e2e_k1` | `[8]` | 0.00 | 0.00 (0.00) | 1.0x |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | 0.00 | 0.00 (0.00) | 1.0x |
| `early_stage_kv` | `warm_k4_2123_tau1` | `[2,1,2,3]` | 0.25 | 0.00 (0.00) | 1.0x |
| `early_stage_kv` | `warm50_k4_2123_tau1` | `[2,1,2,3]` | 0.50 | 0.00 (0.00) | 1.0x |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | `[2,1,2,3]` | 0.25 | 2.00 (0.50) | 1.0x |

### Aggregate Performance, Analytic Stage Memory & Discrete-Event DAG Metrics

| Backbone | Regime | Partition | Cross-Stage Grad | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Salience Gap (digit - other) | Peak Stage Mem | Sim Bubble (c=0/4) | Sim Speedup (c=0/4) | Peak RSS | Train tok/s |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 0.0 | 29.17 ± 4.49% | 26.43 ± 4.16% | 26.95 ± 4.84% | 26.69 ± 3.86% | 0.849 ± 0.089 | n/a | n/a | 321.0 KB | 0.0% / 0.0% | 1.00x / 1.01x | 166.4 MB | 2,220 ± 88 |
| `early_stage_kv` | `e2e_k1` | `[8]` | E2E | 54.04 ± 29.31% | 54.04 ± 27.56% | 52.08 ± 25.83% | 53.06 ± 26.49% | 0.684 ± 0.115 | 83.9% / 65.8% | +1.94 ± 1.40 | 451.4 KB | 0.0% / 0.0% | 1.00x / 1.00x | 167.6 MB | 3,909 ± 153 |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | 0.0 | 40.62 ± 24.93% | 41.02 ± 26.70% | 38.67 ± 26.48% | 39.84 ± 26.48% | 0.848 ± 0.209 | 88.9% / 72.7% | +3.04 ± 1.57 | 300.9 KB | 0.0% / 0.0% | 1.00x / 1.01x | 166.1 MB | 2,123 ± 86 |
| `early_stage_kv` | `warm_k4_2123_tau1` | `[2,1,2,3]` | 0.0 | 48.70 ± 25.12% | 46.61 ± 22.91% | 46.48 ± 24.88% | 46.55 ± 23.73% | 0.822 ± 0.136 | 88.3% / 73.2% | +3.11 ± 1.99 | 300.9 KB | 0.0% / 0.0% | 1.00x / 1.01x | 173.0 MB | 2,142 ± 43 |
| `early_stage_kv` | `warm50_k4_2123_tau1` | `[2,1,2,3]` | 0.0 | 42.06 ± 16.37% | 39.84 ± 17.15% | 39.45 ± 16.23% | 39.65 ± 16.51% | 0.826 ± 0.140 | 70.8% / 54.9% | +1.74 ± 2.36 | 300.9 KB | 0.0% / 0.0% | 1.00x / 1.01x | 168.9 MB | 2,140 ± 46 |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | `[2,1,2,3]` | 0.0 | 42.45 ± 30.76% | 44.92 ± 30.12% | 42.84 ± 30.02% | 43.88 ± 30.04% | 0.808 ± 0.107 | 83.2% / 64.8% | +2.65 ± 2.63 | 300.9 KB | 0.0% / 0.0% | 1.00x / 1.01x | 176.2 MB | 2,155 ± 33 |

### Binding Reliability (beyond-window recall per seed)

| Backbone | Regime | Bound (`>= 90%`) | Collapsed (`<= 30%`) | Middle | Beyond SD |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | 0/8 | 6/8 | 2/8 | 3.86 pp |
| `early_stage_kv` | `e2e_k1` | 0/8 | 2/8 | 6/8 | 26.49 pp |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | 1/8 | 4/8 | 3/8 | 26.48 pp |
| `early_stage_kv` | `warm_k4_2123_tau1` | 1/8 | 2/8 | 5/8 | 23.73 pp |
| `early_stage_kv` | `warm50_k4_2123_tau1` | 0/8 | 4/8 | 4/8 | 16.51 pp |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | 1/8 | 5/8 | 2/8 | 30.04 pp |

### Per-Seed Breakdown (`early_stage_kv`: Beyond-Window Recall / Prose BPB)

| Seed | `e2e_k1` | `pair_lnh0_k4_2123_tau1` | `warm_k4_2123_tau1` | `warm50_k4_2123_tau1` | `warm_explore_k4_2123_tau1` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `41201` | 30.7% / 0.550 | 54.7% / 1.109 | 38.0% / 0.967 | 39.6% / 1.053 | 29.2% / 0.838 |
| `41212` | 38.5% / 0.637 | 31.2% / 0.614 | 33.3% / 0.687 | 23.4% / 0.685 | 25.0% / 0.658 |
| `41223` | 72.4% / 0.724 | 20.8% / 0.896 | 55.2% / 0.871 | 59.4% / 0.887 | 26.0% / 0.876 |
| `41234` | 62.0% / 0.747 | 100.0% / 0.719 | 67.7% / 0.727 | 44.3% / 0.735 | 100.0% / 0.747 |
| `41245` | 85.9% / 0.634 | 25.0% / 0.602 | 92.7% / 0.633 | 67.7% / 0.624 | 83.9% / 0.705 |
| `41256` | 21.9% / 0.660 | 34.4% / 0.757 | 23.4% / 0.772 | 25.0% / 0.833 | 28.6% / 0.858 |
| `41267` | 27.6% / 0.601 | 29.2% / 1.141 | 34.4% / 0.993 | 28.1% / 0.931 | 31.8% / 0.995 |
| `41278` | 85.4% / 0.921 | 23.4% / 0.945 | 27.6% / 0.925 | 29.7% / 0.860 | 26.6% / 0.790 |

### Family A — Stage-0 Stabilization vs Wave 32 Reference `pair_lnh0_k4_2123_tau1` (`m = 3` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `warm25 - w32_ref_2123` | +8.07 pp | [-15.97, +32.11] | +0.79 | 0.45320 | 1.00000 | 1.00000 | 4/3/1 | no |
| `recall_span16` | `warm50 - w32_ref_2123` | +1.43 pp | [-22.39, +25.26] | +0.14 | 0.89097 | 1.00000 | 1.00000 | 5/3/0 | no |
| `recall_span16` | `warm_explore - w32_ref_2123` | +1.82 pp | [-16.97, +20.62] | +0.23 | 0.82518 | 1.00000 | 1.00000 | 2/6/0 | no |
| `recall_span48` | `warm25 - w32_ref_2123` | +5.60 pp | [-21.29, +32.48] | +0.49 | 0.63748 | 1.00000 | 1.00000 | 4/3/1 | no |
| `recall_span48` | `warm50 - w32_ref_2123` | -1.17 pp | [-27.94, +25.60] | -0.10 | 0.92046 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span48` | `warm_explore - w32_ref_2123` | +3.91 pp | [-17.61, +25.42] | +0.43 | 0.68056 | 1.00000 | 1.00000 | 4/3/1 | no |
| `recall_span80` | `warm25 - w32_ref_2123` | +7.81 pp | [-18.09, +33.72] | +0.71 | 0.49884 | 1.00000 | 1.00000 | 5/3/0 | no |
| `recall_span80` | `warm50 - w32_ref_2123` | +0.78 pp | [-25.02, +26.58] | +0.07 | 0.94492 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span80` | `warm_explore - w32_ref_2123` | +4.17 pp | [-15.08, +23.41] | +0.51 | 0.62441 | 1.00000 | 1.00000 | 3/4/1 | no |
| `recall_beyond` | `warm25 - w32_ref_2123` | +6.71 pp | [-19.53, +32.94] | +0.60 | 0.56470 | 1.00000 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `warm50 - w32_ref_2123` | -0.20 pp | [-26.31, +25.92] | -0.02 | 0.98639 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_beyond` | `warm_explore - w32_ref_2123` | +4.04 pp | [-16.20, +24.27] | +0.47 | 0.65148 | 1.00000 | 1.00000 | 4/3/1 | no |
| `prose_bpb` | `warm25 - w32_ref_2123` | -0.0260 | [-0.0925, +0.0404] | -0.93 | 0.38545 | 1.00000 | 1.00000 | 4/4/0 | no |
| `prose_bpb` | `warm50 - w32_ref_2123` | -0.0219 | [-0.1007, +0.0569] | -0.66 | 0.53225 | 1.00000 | 1.00000 | 4/4/0 | no |
| `prose_bpb` | `warm_explore - w32_ref_2123` | -0.0395 | [-0.1534, +0.0743] | -0.82 | 0.43850 | 1.00000 | 1.00000 | 4/4/0 | no |

### Family B — Remaining Gap Relative to `early_stage_kv::e2e_k1` (`m = 4` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `early: w32_ref_2123 - e2e_k1` | -13.41 pp | [-46.19, +19.37] | -0.97 | 0.36557 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span16` | `early: warm25 - e2e_k1` | -5.34 pp | [-28.99, +18.32] | -0.53 | 0.61010 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span16` | `early: warm50 - e2e_k1` | -11.98 pp | [-32.66, +8.70] | -1.37 | 0.21312 | 0.85248 | 1.00000 | 2/6/0 | no |
| `recall_span16` | `early: warm_explore - e2e_k1` | -11.59 pp | [-38.82, +15.64] | -1.01 | 0.34773 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span48` | `early: w32_ref_2123 - e2e_k1` | -13.02 pp | [-47.68, +21.64] | -0.89 | 0.40381 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span48` | `early: warm25 - e2e_k1` | -7.42 pp | [-26.56, +11.72] | -0.92 | 0.38965 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span48` | `early: warm50 - e2e_k1` | -14.19 pp | [-32.74, +4.36] | -1.81 | 0.11334 | 0.45336 | 1.00000 | 2/6/0 | no |
| `recall_span48` | `early: warm_explore - e2e_k1` | -9.11 pp | [-35.72, +17.49] | -0.81 | 0.44462 | 1.00000 | 1.00000 | 3/4/1 | no |
| `recall_span80` | `early: w32_ref_2123 - e2e_k1` | -13.41 pp | [-45.49, +18.67] | -0.99 | 0.35576 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span80` | `early: warm25 - e2e_k1` | -5.60 pp | [-24.16, +12.96] | -0.71 | 0.49875 | 1.00000 | 1.00000 | 5/3/0 | no |
| `recall_span80` | `early: warm50 - e2e_k1` | -12.63 pp | [-28.27, +3.01] | -1.91 | 0.09789 | 0.39155 | 1.00000 | 3/5/0 | no |
| `recall_span80` | `early: warm_explore - e2e_k1` | -9.24 pp | [-34.32, +15.83] | -0.87 | 0.41227 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_beyond` | `early: w32_ref_2123 - e2e_k1` | -13.22 pp | [-46.43, +20.00] | -0.94 | 0.37806 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_beyond` | `early: warm25 - e2e_k1` | -6.51 pp | [-25.22, +12.20] | -0.82 | 0.43774 | 1.00000 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `early: warm50 - e2e_k1` | -13.41 pp | [-30.13, +3.31] | -1.90 | 0.09963 | 0.39854 | 1.00000 | 3/5/0 | no |
| `recall_beyond` | `early: warm_explore - e2e_k1` | -9.18 pp | [-34.92, +16.56] | -0.84 | 0.42699 | 1.00000 | 1.00000 | 3/5/0 | no |
| `prose_bpb` | `early: w32_ref_2123 - e2e_k1` | +0.1637 | [-0.0440, +0.3714] | +1.86 | 0.10463 | 0.24426 | 1.00000 | 5/3/0 | no |
| `prose_bpb` | `early: warm25 - e2e_k1` | +0.1377 | [-0.0084, +0.2838] | +2.23 | 0.06106 | 0.24426 | 1.00000 | 6/2/0 | no |
| `prose_bpb` | `early: warm50 - e2e_k1` | +0.1418 | [-0.0205, +0.3041] | +2.07 | 0.07764 | 0.24426 | 1.00000 | 5/3/0 | no |
| `prose_bpb` | `early: warm_explore - e2e_k1` | +0.1242 | [-0.0172, +0.2655] | +2.08 | 0.07645 | 0.24426 | 1.00000 | 6/2/0 | no |

### Family C — `early_stage_kv` Decoupled Arms vs `tmt0x7+swa::local_ce_k4_1124_tau1` (`m = 4` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `w32_ref_2123 vs swa_1124` | +11.46 pp | [-10.83, +33.74] | +1.22 | 0.26346 | 0.52693 | 1.00000 | 5/2/1 | no |
| `recall_span16` | `warm25 vs swa_1124` | +19.53 pp | [-3.59, +42.66] | +2.00 | 0.08597 | 0.34388 | 1.00000 | 5/3/0 | no |
| `recall_span16` | `warm50 vs swa_1124` | +12.89 pp | [-2.92, +28.70] | +1.93 | 0.09513 | 0.34388 | 1.00000 | 5/3/0 | no |
| `recall_span16` | `warm_explore vs swa_1124` | +13.28 pp | [-13.72, +40.28] | +1.16 | 0.28284 | 0.52693 | 1.00000 | 4/4/0 | no |
| `recall_span48` | `w32_ref_2123 vs swa_1124` | +14.58 pp | [-9.99, +39.15] | +1.40 | 0.20324 | 0.27296 | 1.00000 | 4/3/1 | no |
| `recall_span48` | `warm25 vs swa_1124` | +20.18 pp | [+1.41, +38.96] | +2.54 | 0.03856 | 0.15426 | 0.77129 | 7/1/0 | no |
| `recall_span48` | `warm50 vs swa_1124` | +13.41 pp | [+0.28, +26.54] | +2.42 | 0.04639 | 0.15426 | 0.88144 | 6/2/0 | no |
| `recall_span48` | `warm_explore vs swa_1124` | +18.49 pp | [-7.51, +44.49] | +1.68 | 0.13648 | 0.27296 | 1.00000 | 6/2/0 | no |
| `recall_span80` | `w32_ref_2123 vs swa_1124` | +11.72 pp | [-12.36, +35.80] | +1.15 | 0.28759 | 0.39114 | 1.00000 | 4/4/0 | no |
| `recall_span80` | `warm25 vs swa_1124` | +19.53 pp | [-1.84, +40.91] | +2.16 | 0.06755 | 0.27021 | 1.00000 | 7/1/0 | no |
| `recall_span80` | `warm50 vs swa_1124` | +12.50 pp | [-1.53, +26.53] | +2.11 | 0.07321 | 0.27021 | 1.00000 | 6/2/0 | no |
| `recall_span80` | `warm_explore vs swa_1124` | +15.89 pp | [-10.37, +42.14] | +1.43 | 0.19557 | 0.39114 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `w32_ref_2123 vs swa_1124` | +13.15 pp | [-11.00, +37.30] | +1.29 | 0.23874 | 0.32511 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `warm25 vs swa_1124` | +19.86 pp | [+0.00, +39.71] | +2.37 | 0.04996 | 0.19984 | 0.89930 | 6/1/1 | no |
| `recall_beyond` | `warm50 vs swa_1124` | +12.96 pp | [-0.25, +26.16] | +2.32 | 0.05335 | 0.19984 | 0.90700 | 6/2/0 | no |
| `recall_beyond` | `warm_explore vs swa_1124` | +17.19 pp | [-8.85, +43.23] | +1.56 | 0.16256 | 0.32511 | 1.00000 | 5/3/0 | no |
| `prose_bpb` | `w32_ref_2123 vs swa_1124` | -0.0014 | [-0.1995, +0.1967] | -0.02 | 0.98731 | 1.00000 | 1.00000 | 3/5/0 | no |
| `prose_bpb` | `warm25 vs swa_1124` | -0.0274 | [-0.1631, +0.1083] | -0.48 | 0.64777 | 1.00000 | 1.00000 | 2/6/0 | no |
| `prose_bpb` | `warm50 vs swa_1124` | -0.0233 | [-0.1756, +0.1291] | -0.36 | 0.72853 | 1.00000 | 1.00000 | 5/3/0 | no |
| `prose_bpb` | `warm_explore vs swa_1124` | -0.0409 | [-0.1686, +0.0868] | -0.76 | 0.47326 | 1.00000 | 1.00000 | 4/4/0 | no |


## Post-Hoc Diagnostics (NOT pre-registered; descriptive, `n = 8` per arm)

Computed after unblinding from the held-out JSON (per-seed `sal_digit_gap`, `bank_hit_span48/80`, `recall_beyond`). Thresholds (`bank_hit_span48 >= 0.9`) and correlations are post-hoc, uncorrected, and not evidence about the interventions. They are reported because they bear on *why* the pre-registered interventions did not help.

| Arm | Seeds with negative digit-salience gap | Collapsed seeds (`<= 30%`) | Collapsed with bank hit @48 `>= 0.9` (retrieval failure) | Collapsed with bank hit @48 `< 0.9` (bank miss) | Pearson `r` (beyond recall, salience gap) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pair_lnh0_k4_2123_tau1` (reference) | `0/8` | `4` | `1` | `3` | `+0.84` |
| `warm_k4_2123_tau1` | `1/8` | `2` | `1` | `1` | `+0.63` |
| `warm50_k4_2123_tau1` | `2/8` | `4` | `1` | `3` | `+0.84` |
| `warm_explore_k4_2123_tau1` | `1/8` | `5` | `2` | `3` | `+0.59` |
| **Pooled (32 arm-seeds)** | **`4/32`** (`3` of them collapsed) | **`15`** | **`5`** | **`10`** | n/a |

- **The diagnosed mechanism is rare here.** On dev seed `33` the reference's digit salience ended *below* non-digit salience (gap `-0.68`, bank hit `46%`). On the eight held-out reference seeds the gap is positive on all of them (`+0.55 .. +6.01`). The warm-up therefore targets a failure that mostly was not present.
- **What does track recall is the digit-salience margin / bank rank.** Across the four decoupled early arms, per-seed beyond recall correlates `+0.59 .. +0.84` with the digit-minus-other salience gap, and the mean rank of the queried value token among eligible tokens is `1.5` on the one fully-bound reference seed and `6.0 .. 12.6` on its four collapsed seeds. This suggests (as a hypothesis for a future wave, not a result) that the lever is the scorer's margin and the bank capacity versus the number of competing salient tokens, plus the retrieval readout (`5/15` collapses had the digit in the bank), rather than the early sign of the gate.
- **The reference seed-to-seed pattern is not stable across training variants.** The per-seed beyond recall of the reference and of `warm25` are only weakly correlated across the eight seeds (`r = +0.22`), and the reference is uncorrelated with `e2e_k1` (`r = -0.13`) while `warm25` is moderately correlated with it (`r = +0.61`). With `n = 8` this is suggestive at best, and it was not a pre-registered claim.

## Reproducibility & Integrity

- Held-out JSON (outside the git tree, `runs/` untracked): `/var/tmp/tmt-w33-d51-d52-early-kv-stab/held_out_w33_d51_d52_early_kv_stability.json`, SHA-256 `ff3567b75bc9a654781b4a67a269e9e8cbb29351678d5f769fc9e0a185165018`. Canonical lock: `/var/tmp/tmt-w33-d51-d52-early-kv-stab/held_out_w33_d51_d52_early_kv_stability_3cd66856aeaba979.lock`. Single attempt; no rerun.
- Freeze diff: `git diff --binary 5106d76 -- src/ test/ scripts/ docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` = **`0` bytes** as of `a8fd132` (the Post-Audit Remediation Note below intentionally changes `src/` and `test/`; the pre-registration stays `0` bytes); the base-to-HEAD diff (`git diff --name-status f01d8a2 a8fd132`) is additive-only across **`5` files** (`5` added, `0` modified, `0` deleted: the four Wave 33 freeze files **plus this report**), so every other file (all Wave 26-32 files) has **`0` bytes** diff versus `f01d8a2`; `git ls-files runs` = `0`; `git ls-files swarm` = `0`; `0` `.local` author/committer emails.
- LF-normalized SHA-256 of the four freeze files (identical to the committed git blobs at `5106d76`):

| File | SHA-256 (LF) |
| --- | --- |
| `src/tmt/runtime/w33_early_kv_stability.py` | `4cc843bcdb5979e3c70d45bb90f8532d17037c32e74f2db31df4bbdf7562bd4d` |
| `scripts/run_w33_early_kv_stability.py` | `ef694c0ac3a74e0a68c4ba8b4587f7f1655661b338cdeb455bd1162c77f668f6` |
| `test/runtime/test_w33_early_kv_stability.py` | `c37760f1283f1f1d3f400a692ab15bce0f0ee8aa4996133ccd509a65397690e8` |
| `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` | `42067f68bc6bd0987502bbc98e071744d6a2661385f5a70f32c6e1486e367d1e` |

- Held-out seeds verified unused: `git grep -w` of each seed over cutoff `HEAD` finds `0` hits outside the Wave 33 code files; the only `git log --all -S` matches are digit substrings of unrelated floating-point results (whole-word `git grep -w` of those commits finds `0` hits).
- CLI hardening (all unit-tested): `held_out --lock` exits `2` before any work for non-canonical paths, cyclic symlinks (both `RuntimeError` and `OSError` flavours) and embedded NULs, with no traceback; the lock is `O_CREAT | O_EXCL`; the JSON is published atomically (temp + `fsync` + no-overwrite `os.link`); per-metric Holm **and** pooled-family Holm are both reported.
- Full suite on Host R WSL1 `Ubuntu` (gated compiler wrapper + `/var/tmp` MLX cache, exact command in the pre-registration): pre-freeze `797 passed` (`0` failed, `0` skipped; `754` existing + `43` Wave 33) in `350.18 s`; post-report: `797 passed` (`0` failed, `0` skipped) in `414.46 s`, run with this report file present.
- Commits authored as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; pushed only to `origin` (`feat/w33-d51-d52-early-kv-bimodal-stability`); `upstream` never touched.

## Post-Audit Remediation Note (`VPS-AUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY`, `5e743dc9`)

Closes the `2` High / `2` Medium / `2` Low findings against `HEAD == a8fd132fdcdb87343950947e9dcbd69af95abbca`. **No held-out experiment was re-run**: seeds `41201..41278` were not executed again, `/var/tmp/tmt-w33-d51-d52-early-kv-stab/` was not touched, and no held-out table row, model, training, evaluation or statistical code changed. The pre-registration is byte-identical to the freeze (`git diff --binary 5106d76 -- docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` = **`0` bytes**). Wave 26-32 files are untouched (the hardened verifier lives in the Wave 33 module, not in `w32_*`).

| Finding | Fix (all in `src/tmt/runtime/w33_early_kv_stability.py`, tests in `test/runtime/test_w33_early_kv_stability.py`) |
| --- | --- |
| **H1** gradient-leak verifier | New `max_abs_upstream_gradient` / `verify_zero_cross_stage_gradient`: explicit `mx.isnan` / `mx.isinf` rejection **before** `mx.max`, and elementwise `max(abs(g))` (no squaring). The trainer now calls this verifier. Rows carry `cross_stage_grad_max_abs` (authoritative); the legacy key `cross_stage_grad_max_sq_norm` is kept only as an alias of the same max-abs value. Tests: `NaN`, `+Inf`, `-Inf`, float32 `1e-30` (`g * g == 0.0` but `max(abs(g)) == 1e-30`), clean steps, final-stage entries ignored, trainer abort on a tiny leak. |
| **H2** direct `run_benchmark(mode='held_out')` | `_guard_heldout_call` runs **before** `acquire_heldout_lock`: `resolve_pinned_lock`; `type(hp) is W33Hyperparams` and every field equal to the default with identical concrete type (`updates=200.0` and `bool` rejected, recursively for `eval_spans`); `seeds` exactly `HELDOUT_SEEDS` with `type(s) is int`; exact frozen `cell_pairs` (all `str`); `type(workers) is int` and `>= 1`; pre-existing `out_path` (including dangling symlinks, via `os.path.lexists`). `22` parametrized failure cases assert the lock file is never created and `acquire_heldout_lock` is never called. |
| **M1** `resolve_pinned_lock` | Compares `Path.resolve()` of the request against the canonical path only (no lexical `normpath`), inside `try/except (RuntimeError, OSError, ValueError)` -> `ValidationError` (CLI exit `2`). Regression tests: `<canonical-dir>/link/../<name>` (lexically canonical, really elsewhere), cyclic symlinks (bare, as a component, and with `..`), the CLI exit code. |
| **M2** `NaN` in JSON | Inapplicable fields (E2E cross-stage value, SWA `sal_digit_gap`) are serialized as `null` via `json_safe` at the output boundary (after every statistic is computed, so no statistic changes); `write_json_excl` and the dev writer use `allow_nan = False`. The test parses the written file with a `json.loads(parse_constant=...)` that fails on `NaN`/`Infinity`. |
| **L1** | Report headline item 2 now gives paired exact McNemar `p = 0.625` (`3` vs `1` discordant same-seed pairs) next to Fisher's two-sided `p = 0.60839` (`2/8` vs `4/8`). |
| **L2** | Freeze-diff bullet now states the base-to-HEAD diff is additive-only across `5` files (the four freeze files **plus this report**). |

**What the frozen `0 / 1600` held-out check did and did not measure (H1 disclosure).** The frozen verifier (`w32.verify_zero_cross_stage_gradient`) summed `g * g` in float32 per stage and took `max` with a plain `>` comparison. So `0 / 1600` (and the held-out JSON field `cross_stage_grad_max_sq_norm = 0.0`) records only how often the frozen verifier flagged a leak (`> 0.0`); it does not assert that every upstream float32 sum-of-squares was exactly `0.0`. It therefore (a) could not distinguish an exact-zero gradient from a real gradient with `|g| < ~1e-23` (squares underflow), and (b) would have let a `NaN` gradient pass (`nan > 0.0` is `False`; `+-Inf` would have been flagged). The `0 / 1600` result is therefore a statement about that float32 sum-of-squares, not about elementwise `max|g|`, and not a finiteness check. By construction the boundary is `stop_gradient`-detached, so a leak is not expected, and the unit test that runs the *hardened* verifier (`not math.isfinite` and `max_abs > 0.0`) on every decoupled arm (`test_exact_zero_cross_stage_backward_all_decoupled_arms`) returns `0.0` on its small inputs - but the hardened verifier was **not** run on the held-out seeds and the held-out JSON was not re-derived. The legacy JSON field name in the frozen held-out file is unchanged and keeps its original (sum-of-squares) meaning there; in new runs it is an alias of `cross_stage_grad_max_abs`. The frozen held-out JSON also still contains non-RFC-8259 `NaN` tokens for the inapplicable fields (E2E, SWA); it was not rewritten.

**Exact digests (LF-normalized SHA-256).**

Freeze files at `5106d76240817779c321716fa9b0a2bace422186` (`git show 5106d76:<path> | sha256sum`; identical to the digests above):

| File | SHA-256 (LF) |
| --- | --- |
| `src/tmt/runtime/w33_early_kv_stability.py` | `4cc843bcdb5979e3c70d45bb90f8532d17037c32e74f2db31df4bbdf7562bd4d` |
| `scripts/run_w33_early_kv_stability.py` | `ef694c0ac3a74e0a68c4ba8b4587f7f1655661b338cdeb455bd1162c77f668f6` |
| `test/runtime/test_w33_early_kv_stability.py` | `c37760f1283f1f1d3f400a692ab15bce0f0ee8aa4996133ccd509a65397690e8` |
| `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` | `42067f68bc6bd0987502bbc98e071744d6a2661385f5a70f32c6e1486e367d1e` |

Files updated by this remediation (`git show a8fd132:<path> | sha256sum` vs the post-remediation file `tr -d '\r' < <path> | sha256sum`; the CLI script is unchanged):

| File | SHA-256 at `a8fd132` | SHA-256 after remediation |
| --- | --- | --- |
| `src/tmt/runtime/w33_early_kv_stability.py` | `4cc843bcdb5979e3c70d45bb90f8532d17037c32e74f2db31df4bbdf7562bd4d` | `d8fc4fb6a7824bb699146b34ec7cb394ef01b08ce24c1944a9c5990250a50c15` |
| `test/runtime/test_w33_early_kv_stability.py` | `c37760f1283f1f1d3f400a692ab15bce0f0ee8aa4996133ccd509a65397690e8` | `c7b5933f5c7cd529c56f5a1d9b19a85f6f4a408a2e8f8897b69d9c19f9f6ab99` |
| `scripts/run_w33_early_kv_stability.py` | `ef694c0ac3a74e0a68c4ba8b4587f7f1655661b338cdeb455bd1162c77f668f6` | `ef694c0ac3a74e0a68c4ba8b4587f7f1655661b338cdeb455bd1162c77f668f6` |

Report: the pre-note report at `a8fd132fdcdb87343950947e9dcbd69af95abbca` has SHA-256 `dcbfe9853c0c6030f93b6b676862fa65280385c2738679c297c3c626037da2a7` (`git show a8fd132:docs/w33-d51-d52-early-kv-bimodal-stability.md | sha256sum`, `204` lines). The only in-place edits to that text are the two sentences closing **L1** (headline item 2) and **L2** (Freeze-diff bullet) plus the `0 bytes as of a8fd132` qualifier on the freeze-diff command; no table row was changed (`git diff -U0 a8fd132 -- docs/w33-d51-d52-early-kv-bimodal-stability.md` shows only those lines and this note). The report prefix that precedes this note (everything above this heading, `204` lines) has SHA-256 `22ce2d345990dceab37319fb58e7f50acc1d6e0ec55fd7d35b25ff866101f2de`; exact cut expression: `head -n 204 docs/w33-d51-d52-early-kv-bimodal-stability.md | tr -d '\r' | sha256sum`.

Verification: full suite on Host R WSL1 `Ubuntu` with the exact command from the pre-registration: `824 passed, 1 failed`; the single failure is `test/runtime/test_parallel_sweep.py::test_parallel_sweep_matches_serial`, a hard-coded `90 s` subprocess timeout in a file this change does not touch, hit because the host ran about `2.6x` slower than for the pre-freeze run. That test passes in isolation (`8 passed` in `139 s` on this tree, and `8 passed` on an untouched `a8fd132` checkout); it was not skipped, weakened or edited.. The `0` failed gate was therefore NOT met on this run; `0` skipped; wall 1077.64 s (previously `797 passed`; the new tests are additive). Prereg diff versus `5106d76` = `0` bytes; `0` held-out table lines changed; `0` `.local` author/committer emails; `git ls-files runs` / `git ls-files swarm` = `0`.

## Post-Audit Remediation Note 2 (`VPS-REAUDIT-CODEX-W33-D51-D52-BIMODAL-STABILITY`, `mcp:af75138a-e5ee-4ae8-b332-e3adc535c06a`)

Closes the re-audit's `1` High / `2` Medium findings on `eea5bcfaa22f72def5c69d7a1ad87e968e997e46`. The held-out benchmark was **not** rerun; no result, table row or pre-registration text changed.

| Finding | Closure |
| --- | --- |
| **H2** (High) | (a) New `reject_out_path_overlapping_lock` runs inside `_guard_heldout_call` (and in the CLI) before any lock: an output path that equals, sits inside, or contains the lock path (compared lexically and via `realpath`, so `..` and symlinks cannot hide it) raises `ValidationError` / CLI exit `2`, creating no lock or temp file. (b) `seeds`, `cell_pairs` and every pair must be exactly `tuple`/`list` (`type(x) in (tuple, list)`; subclasses rejected); `_guard_heldout_call` materializes immutable `tuple` snapshots once and returns them, and `run_benchmark` uses only those for the lock and for job dispatch. |
| **M1** (Medium) | `resolve_pinned_lock` rejects any `..` in `Path(raw).parts`, `lstat`s every prefix of the raw path and rejects any symlink component or non-`ENOENT` `OSError` (e.g. `ELOOP` from `a -> b -> a`), then still requires the resolved path to equal the canonical lock. The CLI maps all of these to exit `2`. |
| **H1 scope** (Medium) | Headline item 7 and the H1 disclosure paragraph no longer claim an unconditional exact `0.0` gradient: `0 / 1600` records how often the frozen float32 sum-of-squares verifier flagged a leak (`> 0.0`), which cannot flag `NaN` or sub-`~1e-23` underflow; the hardened verifier (`not math.isfinite`, `max_abs > 0.0`) is unit-tested only and was not rerun on held-out. |

Tests: `test/runtime/test_w33_early_kv_bimodal_stability.py` (new) covers out-path/lock overlap, container subclasses and tuple snapshots, and `..` / symlink-cycle locks (library and CLI). One assertion in `test_resolve_pinned_lock_rejects_symlink_dotdot_escape_and_cycles` changed: a benign `real_sub/..` round-trip is now rejected by design.

LF-normalized SHA-256 (`tr -d '\r' < <path> | sha256sum`):

| Item | SHA-256 |
| --- | --- |
| Parent report at `eea5bcfa` (`git show eea5bcfa:docs/w33-d51-d52-early-kv-bimodal-stability.md`) | `4fe067f1bea347293135d51e389b23f134ee5b80a249acaf5e2a674510bfab3d` |
| Report prefix before this note (first `242` lines, `head -n 242 docs/w33-d51-d52-early-kv-bimodal-stability.md`) | `5924008bc2a6e35f355f8fe0f8846491cecdbefcf43cc4add3c2ce8e220b7698` |
| `src/tmt/runtime/w33_early_kv_stability.py` | `068c1cef57f61add0598f8df35fc91899eecd97c71fa3f59732ffcdc5ab0f841` |
| `scripts/run_w33_early_kv_stability.py` | `a848136ce5746d4aa58fd15dfe29175f2ca506a90bc2009ae137e96971e7ec21` |
| `test/runtime/test_w33_early_kv_stability.py` | `7c220379dd0c1a578ad3a74fa0b53fa2ce4baf5d456e9ca4d191a7fa58fdce24` |
| `test/runtime/test_w33_early_kv_bimodal_stability.py` | `f1a89f91e0dc17d9df8da401e7d54ecf3f830d5aa1f5d920304e5d0eca90a6ef` |

Verification (Host R WSL1): new test file `32 passed`; both W33 test files `103 passed`; full suite `857 passed` (`0` failed, `0` skipped). Prereg diff versus `5106d76` = `0` bytes.

## Post-Audit Remediation Note 3 (`VPS-REAUDIT2-CODEX-W33-D51-D52-BIMODAL-STABILITY`, `mcp:eaa37dab-8b87-4511-a599-75043308eaa5`)

Closes the second re-audit's sole remaining `1` High (`H2`) finding on `48ee9c343d1983dbeaf2c3f055305a4898d19a66`. The held-out benchmark was **not** rerun; no result, table row or pre-registration text changed.

| Finding | Closure |
| --- | --- |
| **H2** (High) | `reject_out_path_overlapping_lock` previously compared only `abspath` / `realpath` views, so `<lock>/../output.json` collapsed to a sibling of the lock and passed, while the JSON writer opened the raw path and failed with `ENOTDIR` after the single-attempt lock had been taken. It now runs (before any lock, in `_guard_heldout_call` and in the CLI): (a) rejects any `..` in `Path(out_path).parts`; (b) `lstat`s every prefix of the raw path and rejects an existing entry at `out_path` (including a dangling symlink pointing elsewhere), any symlink component, and any `OSError` other than `ENOENT` (`ENOTDIR` non-directory ancestor, `ELOOP`, ...); (c) keeps the lexical + `realpath` equal / inside / contains checks against the canonical lock; (d) returns the validated `Path`, which `run_benchmark` hands to `write_json_excl`. Every rejection is a `ValidationError` / CLI exit `2` with no lock, temp or output file created. |
| Defensive: snapshot order | `_guard_heldout_call` checks the exact container types (`type(x) in (tuple, list)`) of `seeds`, `cell_pairs` and each pair, copies them into immutable `tuple` snapshots first, and only then checks pair length `== 2` and exact `str` / `int` element types, on the snapshots (never on the mutable caller lists). |
| Defensive: lock resolver | `resolve_pinned_lock` treats only `errno.ENOENT` as a missing prefix component; `ENOTDIR` (and `ELOOP`, ...) raise `ValidationError` / CLI exit `2`. |

Tests (additive, `test/runtime/test_w33_early_kv_bimodal_stability.py`): `<lock>/../output.json` (API and CLI exit `2`), existing dangling output symlink (API and CLI), existing regular file and symlinked-directory component, `ENOTDIR` ancestor on both `out_path` and the lock path (API and CLI), `ELOOP`, a non-`ENOENT` `lstat` error, and snapshot-first element-type validation on nested `cell_pairs`. One expected message changed wording (`output file` -> `output path already exists`); no assertion was weakened.

LF-normalized SHA-256 (`tr -d '\r' < <path> | sha256sum`):

| Item | SHA-256 |
| --- | --- |
| Parent report at `48ee9c34` (`git show 48ee9c34:docs/w33-d51-d52-early-kv-bimodal-stability.md`) | `07909ab25be549996727d91f4fe02cf30bc6184cbdbaf55a9dedb470ea889ddc` |
| Report prefix before this note (first `267` lines, `head -n 267 docs/w33-d51-d52-early-kv-bimodal-stability.md`; identical to the parent) | `07909ab25be549996727d91f4fe02cf30bc6184cbdbaf55a9dedb470ea889ddc` |
| `src/tmt/runtime/w33_early_kv_stability.py` | `47a707618628850b9f6876c73cdec3914b6c7497554fb17d41fe197c01fde033` |
| `scripts/run_w33_early_kv_stability.py` (unchanged) | `a848136ce5746d4aa58fd15dfe29175f2ca506a90bc2009ae137e96971e7ec21` |
| `test/runtime/test_w33_early_kv_stability.py` (unchanged) | `7c220379dd0c1a578ad3a74fa0b53fa2ce4baf5d456e9ca4d191a7fa58fdce24` |
| `test/runtime/test_w33_early_kv_bimodal_stability.py` | `c38b6fa1ba6ae6f4b2660e83c00a2eefdd2710f12fefa57d2f3d25d71405fda3` |

Verification (Host R WSL1): new tests `8` added in the bimodal file (both W33 test files `111 passed`); full suite `865 passed` (`0` failed, `0` skipped), `573.37 s`. Prereg diff versus `5106d76` = `0` bytes.

## Post-Audit Remediation Note 4 (`VPS-REAUDIT3-CODEX-W33-D51-D52-BIMODAL-STABILITY`, `mcp:4a6fc291-9cc0-461a-9062-532d670a1ac8`)

Closes the `1 High / 1 Medium / 1 Low` findings of the third re-audit of `27e9c42c`. The held-out benchmark was NOT rerun, no held-out seed was touched, the prereg and all Wave 31 / Wave 32 files are byte-identical to the freeze `5106d762`, and the `120` original table lines and Notes `1-3` above are unchanged.

| Finding | Fix |
| --- | --- |
| High `H1`: after the first `ENOENT` the `lstat` walk stopped, so a non-`ENOENT` error (`ENAMETOOLONG`, `ENOTDIR`, `ELOOP`, ...) on a descendant under a missing parent slipped past the pre-lock check; a valid 255-byte basename also failed with `ENAMETOOLONG` after the lock because the temp name embedded `out_path.name` | `reject_out_path_overlapping_lock` and `resolve_pinned_lock` now `continue` past `ENOENT` and `lstat` EVERY remaining prefix through the leaf, so any other `OSError` is rejected pre-lock (`ValidationError` / CLI exit `2`, zero lock / dir / temp created). A lexical `NAME_MAX` (255-byte) component check covers the overlong case the kernel cannot report under a missing parent. `write_json_excl` now uses a short fixed-length sibling temp name (`.w33tmp.<pid>.<time_ns>.<token_hex(4)>.tmp`) independent of the output basename |
| Medium `M1`: `run_benchmark` re-converted the caller's `out_path` after the guard, so a stateful `Path` subclass could redirect output after lock acquisition; `type(x) in (tuple, list)` used `==`, so a metaclass `__eq__` bypassed it | `_guard_heldout_call` accepts only exact `str` / plain `Path` (concrete `type(Path())`), copies it ONCE into a fresh plain `Path`, validates that, and returns it as a 4th element; `run_benchmark` passes that exact validated `Path` to `write_json_excl` and never re-converts the argument. All container checks are now identity checks (`type(x) is tuple or type(x) is list`) |
| Low `L1`: no direct `ELOOP` test on `out_path` | Added a test that monkeypatches `os.lstat` to raise `ELOOP` on `out_path`; the symlink-cycle test is kept |

Tests (additive, `test/runtime/test_w33_early_kv_bimodal_stability.py`, `8` new): overlong leaf / middle component under a missing parent (API and CLI exit `2`, zero lock), injected `ENAMETOOLONG` on a descendant under a missing parent for both `out_path` and the lock, 255-byte basename published cleanly by `write_json_excl` with no stray temp, stateful `Path` subclass rejected before the lock, the guard returns a fresh plain `Path` that `run_benchmark` hands to the writer, custom-`__eq__` metaclass containers (`seeds`, `cell_pairs`, nested pairs) rejected, and injected `ELOOP` directly on `out_path`. Existing guard-unpacking call sites were updated for the 4-tuple return; no assertion was weakened.

LF-normalized SHA-256 (`tr -d '\r' < <path> | sha256sum`):

| Item | SHA-256 |
| --- | --- |
| Parent report at `27e9c42c` (`git show 27e9c42c:docs/w33-d51-d52-early-kv-bimodal-stability.md`) | `7944332a2b4c8ecd5442e13aa8f8d6ce51ab2f3ca255a6767ec2488117718570` |
| Report prefix before this note (first `292` lines, `head -n 292 docs/w33-d51-d52-early-kv-bimodal-stability.md`; identical to the parent) | `7944332a2b4c8ecd5442e13aa8f8d6ce51ab2f3ca255a6767ec2488117718570` |
| `src/tmt/runtime/w33_early_kv_stability.py` | `b917a942b3f28fc4a8b809a5574db826669cbb2b81487bf22de7cf527c442747` |
| `scripts/run_w33_early_kv_stability.py` (unchanged) | `a848136ce5746d4aa58fd15dfe29175f2ca506a90bc2009ae137e96971e7ec21` |
| `test/runtime/test_w33_early_kv_stability.py` (unchanged) | `7c220379dd0c1a578ad3a74fa0b53fa2ce4baf5d456e9ca4d191a7fa58fdce24` |
| `test/runtime/test_w33_early_kv_bimodal_stability.py` | `053a15b9587c917a1b2f1564d85844b752ab1fcd671e1fed01a9a7909a616497` |

Verification (Host R WSL1, `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`, gated venv Python): both W33 test files `119 passed`; full suite `872 passed, 1 failed` (`547.07 s`). The single failure, `test/model/test_model.py::test_optimizer_traces_once` (`assert 20 <= 2`), is unrelated to Wave 33: it fails identically on an untouched `git archive` of the parent `27e9c42c` and when run alone, and no W33 file touches it. Prereg diff versus `5106d76` = `0` bytes (also `0` bytes on all Wave 31 / Wave 32 files); `120/120` original table lines from `a8fd132f` match; the first `292` lines match parent `27e9c42c`.

## Post-Audit Remediation Note 5 (`VPS-REAUDIT4-CODEX-W33`)

Closes the `1 Medium / 2 Low` findings of the fourth re-audit of `1a9e41d2`. The held-out benchmark was NOT rerun, no held-out seed was touched, the prereg and all Wave 31 / Wave 32 files are byte-identical to the freeze `5106d762` (`0` bytes of diff), and lines `1..317` of this report are byte-identical to `1a9e41d2` (all `120` original table lines untouched; Note 5 is append-only).

| Finding | Closure |
| --- | --- |
| Medium `M1`: the variable-width temp name (`.w33tmp.<pid>.<time_ns>.<hex>.tmp`, `47+` bytes) could push an accepted `out_path` over `PATH_MAX` only after the lock had been acquired | `write_json_excl` now uses the fixed-width `24`-byte sibling basename `.w33tmp.<16 hex>` (`_TMP_PREFIX` `8` bytes + `secrets.token_hex(8)`), independent of PID, time and the target name. New `_PATH_MAX = 4095` (Linux `PATH_MAX` `4096` includes the trailing NUL). Before any lock, directory or temp file, `reject_out_path_overlapping_lock` checks the raw and `abspath` byte length of `out_path`, the raw and `abspath` byte length of the worst-case sibling `raw.with_name('.w33tmp.' + '0' * 16)`, and `os.lstat` of that sibling (any non-`ENOENT` `OSError`, e.g. `ENAMETOOLONG`, is a `ValidationError` / CLI exit `2`). `resolve_pinned_lock` applies the same `<= 4095` raw and absolute check to the lock path, and `write_json_excl` re-checks its output and temp paths against `_PATH_MAX` before creating anything |
| Low `L1`: an unpaired surrogate (`Path('\ud800')`, `'a/\ud800'`) leaked a raw `UnicodeEncodeError` from `os.fsencode` | New `_fsbytes` wraps `os.fsencode` in `try/except (TypeError, ValueError, UnicodeError)` and raises `ValidationError`; it is used for every encode in the `NAME_MAX` / `PATH_MAX` checks and explicitly on the raw `out_path` and `lock_path` in both `reject_out_path_overlapping_lock` and `resolve_pinned_lock` |
| Low `L2`: the `out_path` handoff test asserted only equality | The test now spies on `_guard_heldout_call` and asserts `seen[0] is validated[0]` (exact object identity) between the guard's validated `Path` and what `write_json_excl` receives |

Tests (additive, `test/runtime/test_w33_early_kv_bimodal_stability.py`, `13` new cases, no assertion weakened): `_PATH_MAX == 4095` and fixed `24`-byte `.w33tmp.<16hex>` name shape; `write_json_excl` links from the fixed-width basename and leaves no stray temp; `write_json_excl` rejects a `4095`-byte target whose sibling exceeds `4095` bytes with the tree unchanged; a `4095`-byte `out_path` with an over-long sibling is rejected before lock acquisition on the Python API and the CLI (exit `2`, no traceback, zero lock / directory / temp created) while a `24`-byte-name `4095`-byte path is accepted at the boundary; injected `ENAMETOOLONG` on the sibling `lstat`; a lock path over `PATH_MAX`; unpaired-surrogate `out_path` (`4` forms) and `lock_path` (`3` forms) raise `ValidationError` on every API entry point and the CLI exits `2` with no traceback. A real-CLI smoke with a `4095`-byte `out_path` exited `2` (`error: held-out output path sibling temp file raw path is longer than 4095 bytes`) with nothing created; a CLI argument of non-UTF-8 bytes decodes via `surrogateescape` to a valid, round-trippable path and is correctly accepted by validation.

Verification (Host R WSL1 `Ubuntu`, gated venv Python, `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"`, kept light because long experiments are running): only the targeted files were run. `pytest test/runtime/test_w33_early_kv_bimodal_stability.py` = `61 passed`; with `test/runtime/test_w33_early_kv_stability.py` = `132 passed in 38.95s` (previously `119 passed`). The full suite was deliberately NOT run on WSL1 (to spare Host R and because of the unrelated pre-existing WSL1 `test/model/test_model.py::test_optimizer_traces_once` failure); full-suite verification will run natively on the Linux VPS in the next re-audit. The report references `scripts/run_w33_early_kv_stability.py`; there is no separate `*_run.py` / `*_report.py` pair in this wave (the CLI has `report` as a sub-command).

LF-normalized SHA-256 (`tr -d '\r' < <path> | sha256sum`):

| Item | SHA-256 |
| --- | --- |
| Report prefix before this note (first `317` lines, `head -n 317 docs/w33-d51-d52-early-kv-bimodal-stability.md`; identical to `1a9e41d2`) | `6dc115fadc09b8327a81cca42b447344eaecdf12dae8f1ace404d0f78fff12fa` |
| `src/tmt/runtime/w33_early_kv_stability.py` | `a374f618f187cb06fcef5b012befa779c0e16bd719c3a9fb97aea7a7ee1581d6` |
| `test/runtime/test_w33_early_kv_bimodal_stability.py` | `c78c15d17546b6a30256bede35cba18dd4ecdaa0a3d9da66b321636aa8a22d92` |
| `test/runtime/test_w33_early_kv_stability.py` (unchanged) | `7c220379dd0c1a578ad3a74fa0b53fa2ce4baf5d456e9ca4d191a7fa58fdce24` |
| `scripts/run_w33_early_kv_stability.py` (unchanged) | `a848136ce5746d4aa58fd15dfe29175f2ca506a90bc2009ae137e96971e7ec21` |
| `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` (unchanged) | `42067f68bc6bd0987502bbc98e071744d6a2661385f5a70f32c6e1486e367d1e` |

The digest of this report file including Note 5 cannot be embedded in itself; it is reported in the commit message and the hand-off message.
